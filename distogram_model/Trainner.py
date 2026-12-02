import os
import sys
import time
import numpy as np
import gc
from copy import deepcopy
from collections import OrderedDict
from contextlib import ExitStack

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from dataloader import RandomClusterFlowDataset, RandomClusterFlow_collate
from flow_model import FlowMatchingModule
from util import *

# 3) optional utils (scheduler/clip_grad)
from utils.scheduler import get_stepwise_decay_schedule_with_warmup

mp.set_sharing_strategy('file_system')

USE_AMP = False
N_PRINT_TRAIN = 50
LOAD_PARAM = {'num_workers': 2, 'pin_memory': True}

class EMA(nn.Module):
    def __init__(self, model, decay=0.99):
        super().__init__()
        self.decay = decay
        self.model = model
        self.shadow = deepcopy(model)
        for p in self.shadow.parameters():
            p.detach_()

    @torch.no_grad()
    def update(self):
        if not self.training:
            return
        model_params = dict(self.model.named_parameters())
        shadow_params = dict(self.shadow.named_parameters())
        for k in model_params.keys():
            shadow_params[k].sub_((1.0 - self.decay) * (shadow_params[k] - model_params[k]))

        # copy buffers
        for b_name, b_val in self.model.named_buffers():
            self.shadow.state_dict()[b_name].copy_(b_val)

    def forward(self, *args, **kwargs):
        if self.training:
            return self.model(*args, **kwargs)
        else:
            return self.shadow(*args, **kwargs)

class Trainer:
    def __init__(self, args):
        self.model_name = args["train_param"]['model_name']
        self.use_trained_model = args["train_param"]['use_trained_model']
        self.n_epoch = args["train_param"]['num_epochs']
        self.init_lr = args["train_param"]['lr']
        self.batch_size = args["train_param"]['batch_size']
        self.accum_steps = args["train_param"].get('accum', 1)
        self.l2_coeff = args["train_param"].get('l2_coeff', 1e-3)
        self.world_size = args["train_param"].get('world_size', 1)
        self.port = args["train_param"]['port']
        self.interactive = args["train_param"]['interactive']
        self.SE3_aug = args["train_param"].get('SE3_aug', 24)
        self.time_aug = args["train_param"].get('time_aug', 8)

        # model param
        self.model_param = args["model_param"]

        # random seed
        seed = args["train_param"].get('seed', 0)
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # optional
        self.ema_decay = args["train_param"].get('ema_decay', 0.99)
        self.n_steps_per_epoch = args["train_param"].get('n_steps_per_epoch', 10000)

    def load_checkpoint(self, ddp_model, optimizer, scaler, scheduler, rank):
        chk_fn = f"{self.model_name}_last.pt"
        if not os.path.isfile(chk_fn):
            print(f"[rank={rank}] No checkpoint found: {chk_fn}")
            return -1, 999999.9
        
        print(f"[rank={rank}] Load checkpoint: {chk_fn}")
        map_location = {"cuda:%d" % 0: f"cuda:{rank}"}
        ckpt = torch.load(chk_fn, map_location=map_location)

        # load model
        ddp_model.module.shadow.load_state_dict(ckpt['model_state_dict'], strict=False)
        ddp_model.module.model.load_state_dict(ckpt['final_state_dict'], strict=False)

        # load others
        epoch = ckpt.get('epoch', -1)
        if 'optimizer_state_dict' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scaler_state_dict' in ckpt:
            scaler.load_state_dict(ckpt['scaler_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])

        return epoch

    def run_training(self):
        """ main entry: spawn or call train_model depending on slurm or interactive """
        if 'MASTER_ADDR' not in os.environ:
            os.environ['MASTER_ADDR'] = 'localhost'
        if 'MASTER_PORT' not in os.environ:
            os.environ['MASTER_PORT'] = str(self.port)

        # check slurm or interactive
        if (not self.interactive 
            and "SLURM_NTASKS" in os.environ 
            and "SLURM_PROCID" in os.environ):
            world_size = int(os.environ["SLURM_NTASKS"])
            rank = int(os.environ["SLURM_PROCID"])
            print("Launched from slurm", rank, world_size)
            self.train_model(rank, world_size)
        else:
            print("Launched from interactive")
            if self.world_size == 1:
                self.train_model(0, 1)
            else:
                mp.spawn(self.train_model, args=(self.world_size,), nprocs=self.world_size, join=True)

    def train_model(self, rank, world_size):
        import os
        if not self.interactive:
            pass

        # DDP init
        os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)
        torch.cuda.set_device(rank)
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

        # 1) Dataset & Dataloader
        big_dict_path = "distogram_data.pkl"  # sample path
        train_dataset = RandomClusterFlowDataset(big_dict_path, num_samples=self.n_steps_per_epoch*self.batch_size)

        train_sampler = DistributedSampler(train_dataset, shuffle=False, num_replicas=world_size, rank=rank)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            sampler=train_sampler,
            collate_fn=RandomClusterFlow_collate,
            **LOAD_PARAM
        )

        # 2) Model
        device = torch.device(f"cuda:{rank}")
        raw_model = FlowMatchingModule(**self.model_param).to(device)
        ema_model = EMA(raw_model, decay=self.ema_decay)
        ddp_model = DDP(ema_model, device_ids=[rank], output_device=rank, find_unused_parameters=False)

        # 3) Optimizer / Scheduler / AMP scaler
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=self.init_lr, weight_decay=self.l2_coeff)
        scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
        scheduler = get_stepwise_decay_schedule_with_warmup(optimizer, warmup=1000, max_steps=15000, gamma=0.95)

        # 4) Optionally load checkpoint
        if self.use_trained_model:
            loaded_epoch = self.load_checkpoint(ddp_model, optimizer, scaler, scheduler, rank)
            start_epoch = loaded_epoch + 1
        else:
            start_epoch = 0

        # 5) Train loop
        for epoch in range(start_epoch, self.n_epoch):
            train_sampler.set_epoch(epoch)
            train_loss = self.train_cycle(ddp_model, train_loader, optimizer, scaler, scheduler, device, epoch, rank, world_size)

            if rank == 0:
                ckpt_path = f"{self.model_name}_last.pt"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": ddp_model.module.shadow.state_dict(),
                    "final_state_dict": ddp_model.module.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "best_loss": train_loss,
                }, ckpt_path)
                print(f"[Epoch {epoch}] Saved checkpoint at {ckpt_path} | train_loss={train_loss:.4f}")

        dist.destroy_process_group()

    def _prepare_input(self, inputs, gpu):
        coords     = inputs['coordinates'].to(gpu)     # (B, L, 3)
        distogram  = inputs['distogram'].to(gpu)       # (B, L, L, 64)
        label_seq  = inputs['label_seq_id'].to(gpu)    # (B, L)

        B, L, _ = coords.shape
        
        # for flow matching, generate noisy structure
        flow_time = torch.rand((self.time_aug,), device=gpu) * (1-1e-4) # (T)

        true_Ca = coords
        true_Ca_mask = torch.ones(L,device=gpu)
        true_Ca = CentreRandomAugmentation(true_Ca, true_Ca_mask.bool(), N_aug=self.SE3_aug) # (SE3, B, L, 3)

        # second, sample noise from N(0,1)
        sigma_data = 16
        prior = sigma_data * torch.randn_like(true_Ca) # (SE3, B, L, 3)

        # flow_time: (T,) -> (T, 1, 1, 1, 1)
        flow_time_expanded = flow_time.view(self.time_aug, 1, 1, 1, 1) # (T, 1, 1, 1, 1)

        # Broadcast so that we get shape: (T, SE3, B, L, 3)
        noisy_structure = flow_time_expanded * true_Ca.unsqueeze(0) + (1 - flow_time_expanded) * prior.unsqueeze(0) # (T, SE3, B, L, 3)
        flow_time = flow_time.unsqueeze(1).expand(self.time_aug, self.SE3_aug) # (T, SE3)
        true_Ca = true_Ca.unsqueeze(0).expand(self.time_aug, self.SE3_aug, B, L, 3) # (T, SE3, B, L, 3)
        noisy_structure = noisy_structure.reshape(self.time_aug*self.SE3_aug, B, L, 3) # (T*SE3, B, L, 4, 3)
        flow_time = flow_time.reshape(self.time_aug*self.SE3_aug) # (T*SE3,)
        true_Ca = true_Ca.reshape(self.time_aug*self.SE3_aug, B, L, 3) # (T*SE3, B, L, 3)

        # A := T*SE3

        # scailing
        scailing_factor = 100.0
        noisy_structure = noisy_structure / scailing_factor

        noisy_structure = noisy_structure.permute(1,0,2,3) # (B, A, L, 3)
        true_Ca = true_Ca.permute(1,0,2,3) # (B, A, L, 3)
        flow_time = flow_time.unsqueeze(0).expand(B, -1) # (B, A)

        input_dicts = {}
        input_dicts['noisy_structure'] = noisy_structure  # (B,A,L,3)
        input_dicts['time'] = flow_time                # (B,A)

        d_token_single = self.model_param.get("d_token_single", 256)
        token_single = torch.zeros((B, self.SE3_aug, L, d_token_single), device=gpu)  # (B,A,L,d_token_single)
        token_pair   = distogram  # (B,L,L,64)

        return input_dicts, token_single, token_pair, true_Ca

    def _get_model_input(self, network_input, output_i, i_cycle, use_checkpoint=False):
        input_i = {}
        feat_dicts = network_input['feat']
        # template_dicts = network_input['template']
        msa_dicts = network_input['msa']

        input_i['msa_dicts'] = {}

        for key in msa_dicts:
            if key in ['msa_sampled', 'msa_zero_pos']:
                input_i['msa_dicts'][key] = msa_dicts[key][:,i_cycle]
            else:
                input_i['msa_dicts'][key] = msa_dicts[key]

        if output_i is not None:
            self_cond_dicts = {}
            self_cond_dicts['token_single'] = output_i['token_single']
            self_cond_dicts['token_pair'] = output_i['token_pair']
            input_i['self_cond_dicts'] = self_cond_dicts
        else :
            input_i['self_cond_dicts'] = None

        input_i['feat_dicts'] = feat_dicts
        input_i['template_dicts'] = None
        input_i['use_conditioning_module'] = network_input['use_conditioning_module']
        return input_i
    
    def _get_loss(self, pred_Ca, true_Ca, flow_time):
        # true_Ca : (B, A, L, 3)
        # pred_Ca : (B, L)
        device = pred_Ca.device
        B = pred_Ca.shape[1]

        # rescailing
        scailing_factor = 100.0 # TODO
        pred_Ca = pred_Ca * scailing_factor
        
        CFM_loss = torch.nn.functional.mse_loss(pred_Ca, true_Ca, reduction='none') # (B, A, L, 3)
        flow_time_clamped = torch.clamp(flow_time, 0.0, 0.9) # ref. FrameFlow
        CFM_loss = CFM_loss / ((1-flow_time_clamped[:,:, None, None]) **2) # (B, A, L, 3)
        CFM_loss = CFM_loss.sum(dim=-1).mean() # (1,)

        return CFM_loss
    
    def train_cycle(self, ddp_model, train_loader, optimizer, scaler, scheduler, device, epoch, rank, world_size):
        ddp_model.train()
        local_loss = 0.0
        local_count = 0

        optimizer.zero_grad()
        step_start = time.time()

        for step, batch in enumerate(train_loader):
            if "error" in batch:
                continue

            input_dicts, token_single, token_pair, true_Ca = self._prepare_input(batch, device)
            pred_Ca = ddp_model(input_dicts, token_single, token_pair)
            cfm_loss = self._get_loss(pred_Ca, true_Ca)

            # (3) backward
            optimizer.zero_grad()
            scaler.scale(cfm_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ddp_model.module.update()

            local_loss += cfm_loss.item()
            local_count += 1

            # (4) 로그
            if (step+1) % N_PRINT_TRAIN == 0 and rank==0:
                avg_loss = local_loss / float(local_count)
                took = time.time() - step_start
                print(f"[Epoch {epoch}] step {step+1}, avg_loss={avg_loss:.4f}, took={took:.1f}s")
                local_loss = 0.0
                local_count = 0
                step_start = time.time()

        # return epoch 평균
        if local_count > 0:
            return local_loss / float(local_count)
        else:
            return 0.0

