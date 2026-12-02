import sys, os
import time
import numpy as np
import gc
from copy import deepcopy
from collections import OrderedDict
from contextlib import ExitStack

import torch
import torch.nn as nn
from torch.utils import data
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from dataloader.MiniWorld_dataloader import MiniWorld_Dataset, DistributedWeightedSampler, MiniWorld_collate
from models.MiniWorld_v2.main_model  import FlowMatchingModel
from utils.kinematics import xyz_to_Ca_distogram_log, Ca_distogram_to_bins_log
from utils.scheduler import get_stepwise_decay_schedule_with_warmup
from utils.clip_grad import *
from utils.util_module import CentreRandomAugmentation
from utils.util import get_train_valid_data_dir_dictionary
from utils.chemical import UNK_IDX
from loss.MiniWorld_loss import calc_Ca_distogram_loss

# distributed data parallel
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

#torch.autograd.set_detect_anomaly(True)
mp.set_sharing_strategy('file_system')

USE_AMP = False
NUM_CLASSES = 23
N_PRINT_TRAIN = (200 // 12)
#BATCH_SIZE = 1 * torch.cuda.device_count()

# num structs per epoch
# must be divisible by #GPUs
# n_example_per_epoch = 3*3200
# n_example_per_epoch = 3200 # -1 for all


LOAD_PARAM = {'shuffle': False,
              'num_workers': 0,
              'pin_memory': True}

def add_weight_decay(model, l2_coeff):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        #if len(param.shape) == 1 or name.endswith(".bias"):
        if "norm" in name or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return [{'params': no_decay, 'weight_decay': 0.0}, {'params': decay, 'weight_decay': l2_coeff}]

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class EMA(nn.Module):
    # From RF2
    def __init__(self, model, decay):
        super().__init__()
        self.decay = decay

        self.model = model
        self.shadow = deepcopy(self.model)

        for param in self.shadow.parameters():
            param.detach_()

    @torch.no_grad()
    def update(self):
        if not self.training:
            # print("EMA update should only be called during training", file=stderr, flush=True)
            print("EMA update should only be called during training")
            return

        model_params = OrderedDict(self.model.named_parameters())
        shadow_params = OrderedDict(self.shadow.named_parameters())


        # check if both model contains the same set of keys
        try :
            assert model_params.keys() == shadow_params.keys()
        except AssertionError as e:
            breakpoint()

        for name, param in model_params.items():
            # see https://www.tensorflow.org/api_docs/python/tf/train/ExponentialMovingAverage
            # shadow_variable -= (1 - decay) * (shadow_variable - variable)
            shadow_params[name].sub_((1. - self.decay) * (shadow_params[name] - param)) # in-place subtraction

        model_buffers = OrderedDict(self.model.named_buffers()) 
        shadow_buffers = OrderedDict(self.shadow.named_buffers())

        # check if both model contains the same set of keys
        assert model_buffers.keys() == shadow_buffers.keys()

        for name, buffer in model_buffers.items():
            # buffers are copied
            shadow_buffers[name].copy_(buffer)

    def forward(self, *args, **kwargs):
        if self.training:
            return self.model(*args, **kwargs)
        else:
            return self.shadow(*args, **kwargs)

class Trainer():
    def __init__(self, args):
        self.model_name = args.train_param['model_name']
        self.use_trained_model = args.train_param['use_trained_model']
        self.n_epoch = args.train_param['num_epochs']
        self.init_lr = args.train_param['lr']
        self.l2_coeff = args.train_param.get('l2_coeff', 1.0e-2)
        self.port = args.train_param['port']
        self.interactive = args.train_param['interactive']

        self.data_dir_dictionary = args.data_dir_dict
        self.model_param = args.model_param
        self.train_loader_param = args.train_loader_param
        self.valid_loader_param = args.valid_loader_param

        self.loss_param = args.loss_param
        self.ACCUM_STEP = args.train_param['accum']
        self.batch_size = args.train_param['batch_size']
        self.use_FB = args.train_param['use_FB']
        self.n_example_per_epoch = args.train_param['n_example_per_epoch']
        self.SE3_aug = args.train_param.get('SE3_aug', 24)
        self.time_aug = args.train_param.get('time_aug', 8)
        self.backend = args.train_param.get('backend', 'nccl')
        self.optimizer = args.train_param.get('optimizer', 'AdamW')
        self.world_size = args.train_param.get('world_size', 1)

        seed = args.train_param.get('seed', 0)
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
        torch.backends.cudnn.deterministic = True  # to ensure that CUDA's RNG is also fixed
        torch.backends.cudnn.benchmark = False


    def load_model(self, model, optimizer, scheduler, scaler, model_name, rank, suffix='last', resume_train=True, rename_model=False):
        chk_fn = "%s.pt"%(model_name)
        loaded_epoch = -1
        best_valid_loss = 999999.9
        if not os.path.exists(chk_fn):
            print ('no model found', model_name)
            return -1, best_valid_loss
        print(f"load model : {chk_fn}")
        map_location = {"cuda:%d"%0: "cuda:%d"%rank}
        checkpoint = torch.load(chk_fn, map_location=map_location)
        # rename_model = False

        new_chk = {}
        missing_layer_num = 0
        for param in model.module.model.state_dict():
           if param not in checkpoint['model_state_dict']:
            #    print ('missing',param)
               rename_model=True
               missing_layer_num += 1
           elif (checkpoint['model_state_dict'][param].shape == model.module.model.state_dict()[param].shape):
               new_chk[param] = checkpoint['model_state_dict'][param]
           else:
               print (
                   'wrong size',param,
                   checkpoint['model_state_dict'][param].shape,
                    model.module.model.state_dict()[param].shape )
                    
        print(f"missing_layer_num : {missing_layer_num}")
        model.module.model.load_state_dict(new_chk, strict=False)
        model.module.shadow.load_state_dict(new_chk, strict=False)
        if resume_train and (not rename_model):
            loaded_epoch = checkpoint['epoch']
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            if 'scheduler_state_dict' in checkpoint:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            else:
                scheduler.last_epoch = loaded_epoch + 1
        return loaded_epoch, best_valid_loss

    def checkpoint_fn(self, model_name, description):
        if not os.path.exists("saved_models"):
            os.mkdir("saved_models")
        name = "%s_%s.pt"%(model_name, description)
        return name
    
    # main entry function of training
    # 1) make sure ddp env vars set
    # 2) figure out if we launched using slurm or interactively
    #   - if slurm, assume 1 job launched per GPU
    #   - if interactive, launch one job for each GPU on node
    def run_model_training(self):
        world_size = self.world_size
        if ('MASTER_ADDR' not in os.environ):
            os.environ['MASTER_ADDR'] = 'localhost' # multinode requires this set in submit script
        if ('MASTER_PORT' not in os.environ):
            os.environ['MASTER_PORT'] = '%d'%self.port

        if (not self.interactive and "SLURM_NTASKS" in os.environ and "SLURM_PROCID" in os.environ):
            world_size = int(os.environ["SLURM_NTASKS"])
            rank = int (os.environ["SLURM_PROCID"])
            print ("Launched from slurm", rank, world_size)
            self.train_model(rank, world_size)
        else:
            print("Launched from interactive")
            print(f"world_size : {world_size}")
            if world_size == 1:
                self.train_model(0, world_size)
            else:
                mp.spawn(self.train_model, args=(world_size,), nprocs=world_size, join=True)

    def train_model(self, rank, world_size):
        # set up distributed training
        cpu_count = os.cpu_count()
        thread_per_gpu = max(cpu_count // world_size - 1, 1) # 1 for safety 
        torch.set_num_threads(thread_per_gpu)
        
        gpu = (rank+1) % torch.cuda.device_count()

        if self.backend == 'nccl':
            dist.init_process_group(backend="nccl", world_size=world_size, rank=rank)
        elif self.backend == 'gloo':
            dist.init_process_group(backend="gloo", world_size=world_size, rank=rank)
        else:
            raise ValueError("Unknown backend %s"%self.backend)
        
        torch.cuda.set_device("cuda:%d"%gpu)        

        #define dataset & data loader
        pdb_weights, FB_weights = self.train_loader_param['loader_weights']
        self.n_train = self.n_example_per_epoch
        
        train_data_dir_dictionary, valid_PDB_monomer_data_dir_dictionary, valid_PDB_complex_data_dir_dictionary = get_train_valid_data_dir_dictionary(self.data_dir_dictionary)

        valid_PDB_monomer_loader_param = deepcopy(self.valid_loader_param)
        valid_PDB_complex_loader_param = deepcopy(self.valid_loader_param)
        train_data_dir_dictionary["use_FB"] = self.use_FB
        valid_PDB_monomer_loader_param["pdb_predict_monomer_prob"] = 1.0
        valid_PDB_monomer_loader_param["use_FB"] = False
        valid_PDB_complex_loader_param["pdb_predict_monomer_prob"] = 0.0
        valid_PDB_complex_loader_param["use_FB"] = False
        
        train_set = MiniWorld_Dataset(train_data_dir_dictionary, self.train_loader_param)
        valid_PDB_monomer_set = MiniWorld_Dataset(valid_PDB_monomer_data_dir_dictionary, valid_PDB_monomer_loader_param)
        valid_PDB_complex_set = MiniWorld_Dataset(valid_PDB_complex_data_dir_dictionary, valid_PDB_complex_loader_param)

        PDB_monomer_size = len(valid_PDB_monomer_set)
        PDB_complex_size = len(valid_PDB_complex_set)

        train_sampler = DistributedWeightedSampler(train_set, pdb_weights, FB_weights,
                                                   use_FB = self.use_FB,
                                                   num_example_per_epoch=self.n_example_per_epoch,
                                                   num_replicas=world_size, rank=rank) # TODO Check
        valid_PDB_monomer_sampler = data.distributed.DistributedSampler(valid_PDB_monomer_set, num_replicas=world_size, rank=rank)
        valid_PDB_complex_sampler = data.distributed.DistributedSampler(valid_PDB_complex_set, num_replicas=world_size, rank=rank)
        
        train_loader = data.DataLoader(train_set, sampler=train_sampler, batch_size=self.batch_size, collate_fn=MiniWorld_collate, **LOAD_PARAM)
        valid_PDB_monomer_loader = data.DataLoader(valid_PDB_monomer_set, sampler=valid_PDB_monomer_sampler, collate_fn=MiniWorld_collate, **LOAD_PARAM)
        valid_PDB_complex_loader = data.DataLoader(valid_PDB_complex_set, sampler=valid_PDB_complex_sampler, collate_fn=MiniWorld_collate, **LOAD_PARAM)

        # define model
        model = EMA(FlowMatchingModel(**self.model_param).to(gpu), 0.99)

        ddp_model = DDP(model, device_ids=[gpu], find_unused_parameters=False)
        #ddp_model._set_static_graph() # required to use gradient checkpointing w/ shared parameters
        # if rank == 0:
        #     print ("# of parameters:", count_parameters(ddp_model))
        
        # define optimizer and scheduler
        opt_params = add_weight_decay(ddp_model, self.l2_coeff)

        # Adam or AdamW
        if self.optimizer == 'Adam':
            optimizer = torch.optim.Adam(opt_params, lr=self.init_lr)
        elif self.optimizer == 'AdamW':
            optimizer = torch.optim.AdamW(opt_params, lr=self.init_lr)
        else:
            raise ValueError("Unknown optimizer %s"%self.optimizer)

        scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

        # load model
        if self.use_trained_model :
            scheduler = get_stepwise_decay_schedule_with_warmup(optimizer, 0, 10000, 0.95) # Finetuing
            loaded_epoch, best_valid_loss = self.load_model(ddp_model, optimizer, scheduler, scaler, 
                                                            self.model_name, gpu, resume_train=True, rename_model=False)
            print(f"loaded_epoch : {loaded_epoch}")
        else :
            scheduler = get_stepwise_decay_schedule_with_warmup(optimizer, 1000, 15000, 0.95)
            loaded_epoch = -1
            best_valid_loss = 999999.9

        assert loaded_epoch <= self.n_epoch, "loaded epoch is larger than n_epoch"

        valid_PDB_monomer_sampler.set_epoch(0)
        valid_PDB_complex_sampler.set_epoch(0)
        
        for epoch in range(loaded_epoch+1, self.n_epoch):
            train_sampler.set_epoch(epoch)
            valid_PDB_monomer_sampler.set_epoch(epoch)
            valid_PDB_complex_sampler.set_epoch(epoch)

            train_tot, train_loss = self.train_cycle(ddp_model, train_loader, \
                                                                optimizer, scheduler, scaler, \
                                                                rank, gpu, world_size, epoch)
            
            model_name = "_".join(self.model_name.split("_")[:-1])

            if rank == 0 :
                torch.save({'epoch': epoch,
                            'model_state_dict': ddp_model.module.shadow.state_dict(),
                            'final_state_dict': ddp_model.module.model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'scaler_state_dict': scaler.state_dict(),
                            'train_loss': train_loss,
                            },
                            self.checkpoint_fn(model_name, "_last"))
        
            train_tot, train_loss = -1, -1
            torch.cuda.empty_cache()

            valid_PDB_monomer_tot, valid_PDB_monomer_loss = self.valid_cycle(ddp_model, valid_PDB_monomer_loader, rank, gpu, world_size, epoch, "Valid_monomer")
            valid_PDB_complex_tot, valid_PDB_complex_loss = self.valid_cycle(ddp_model, valid_PDB_complex_loader, rank, gpu, world_size, epoch, "Valid_complex")

            valid_tot = (valid_PDB_monomer_tot*PDB_monomer_size + valid_PDB_complex_tot*PDB_complex_size )
            valid_loss = (valid_PDB_monomer_loss*PDB_monomer_size + valid_PDB_complex_loss*PDB_complex_size )
            valid_tot /= (PDB_monomer_size + PDB_complex_size)
            valid_loss /= (PDB_monomer_size + PDB_complex_size)


            if rank == 0: # save model
                if valid_tot < best_valid_loss:
                    best_valid_loss = valid_tot
                    torch.save({'epoch': epoch,
                                'model_state_dict': ddp_model.module.shadow.state_dict(),
                                'optimizer_state_dict': optimizer.state_dict(),
                                'scheduler_state_dict': scheduler.state_dict(),
                                'scaler_state_dict': scaler.state_dict(),
                                'best_loss': best_valid_loss,
                                'train_loss': train_loss,
                                'valid_loss': valid_loss,
                                },
                                self.checkpoint_fn(model_name, '_best'))

            print(f"train_tot, train_loss: {train_tot}, {train_loss}")
            torch.cuda.empty_cache()
            gc.collect()
                
        dist.destroy_process_group()
    
    def _prepare_input(self, inputs, gpu):
        """
        Input
        {
            'msa' : {
                'sample_seq': torch.tensor,                     # (Batch, MAXCYCLE, params['CROP'])
                'sample_msa_species': torch.tensor,             # (Batch, MAXCYCLE, params['CROP'])
                'sample_msa_clust': torch.tensor,               # (Batch, MAXCYCLE, params['MAX_SEED_MSA'], params['CROP'])
                'sample_msa_seed': torch.tensor,                # (Batch, MAXCYCLE, params['MAX_SEED_MSA'], params['CROP'], 23 + 1)
                'sample_mask_pos': torch.tensor,                 # (Batch, MAXCYCLE, params['MAX_SEED_MSA'], params['CROP'])
                'chain_to_msa_depth': list of dictionary,       # non-batched (chain_idx : msa_depth)
            },
            'template' : {
                'xyz' : torch.tensor                            # (Batch, params['N_PICK_GLOBAL'], params['CROP'], 27, 3)
                'template_1D' : torch.tensor                    # (Batch, params['N_PICK_GLOBAL'], params['CROP'], NUM_CLASSES + 1)
                'template_atom_mask': torch.tensor              # (Batch, params['N_PICK_GLOBAL'], params['CROP'], 27)
            },
            'crop_idx' : torch.tensor,                          # (Batch, params['CROP'])

            'label' : 
            list of
                {
                    'sequence' : torch.tensor,                      # non-batched (Model, params['CROP']), This is query sequence
                    'structure' : {
                        'xyz' : list of torch.tensor,               # non-batched (Model, params['CROP'], 14, 3)
                        'atom_mask' : list of torch.tensor,         # non-batched (Model, params['CROP'], 14)
                    },
                    'occupancy' : occupancy,                        # non-batched (Model, params['CROP'], 14)
                },
                or
            'symmetry_related_info' : list,                     # non-batched
            'chain_break' : list of dictionary,                 # non-batched, (N_chain, 2)
            'ID' : list of string,                              # non-batched
            'has_label_structure' : list of bool,               # non-batched
            'source' : list of string,                          # non-batched
        }       
        data_type = "Train" or "Valid"
        """
        label_list = inputs['label']

        sample_seq = inputs['msa']['sample_seq'].float()
        sample_msa_species = inputs['msa']['sample_msa_species'].float()
        sample_msa_cluster = inputs['msa']['sample_msa_clust'].float()
        sample_msa_seed = inputs['msa']['sample_msa_seed'].float()
        sample_mask_pos = inputs['msa']['sample_mask_pos'].float()
        sample_zero_pos = sample_msa_cluster == UNK_IDX | sample_mask_pos.bool() # (B, MAX_CYCLE, MAX_SEED_MSA, CROP)
        
        sample_seq = sample_seq.long().to(gpu, non_blocking=True)
        sample_msa_species = sample_msa_species.long().to(gpu, non_blocking=True)
        sample_msa_cluster = sample_msa_cluster.float().to(gpu, non_blocking=True)
        sample_msa_seed = sample_msa_seed.float().to(gpu, non_blocking=True)
        sample_zero_pos = sample_zero_pos.bool().to(gpu, non_blocking=True)
        sample_mask_pos = sample_mask_pos.float().to(gpu, non_blocking=True)

        sample_seq = label_list[0].sequence.sequence


        # transfer inputs to device
        B, L = sample_seq.shape # _ for MAX_CYCLE

        if B > 1 :
            sample_seq = sample_seq[0].unsqueeze(0)
            B = 1

        crop_idx = inputs['crop_idx']
        chain_break_list = inputs['chain_break']
        ID_list = inputs['ID']

        same_chain_info = inputs['same_chain_info'][0]

        same_chain = torch.zeros((B,L,L), dtype=torch.bool, device=gpu)
        query_sequence = sample_seq[0]

        for bb, chain_break in enumerate(chain_break_list) :
            for ii, chain_ID_ii in enumerate(chain_break.keys()):
                for jj, chain_ID_jj in enumerate(chain_break.keys()):
                    chain_start_ii, chain_end_ii = chain_break[chain_ID_ii]
                    chain_start_jj, chain_end_jj = chain_break[chain_ID_jj]

                    if chain_end_ii-chain_start_ii != chain_end_jj-chain_start_jj : continue

                    crop_seq_ii = query_sequence[chain_start_ii:chain_end_ii+1]
                    crop_seq_jj = query_sequence[chain_start_jj:chain_end_jj+1]
                    is_same = (same_chain_info[ii,jj].item()==1 and (crop_seq_ii == crop_seq_jj).all())
                    if is_same :
                        same_chain[bb,chain_start_ii:chain_end_ii+1, chain_start_jj:chain_end_jj+1] = True

        crop_idx = crop_idx.float().to(gpu, non_blocking=True) # (B, L)
        for label in label_list:
            if isinstance(label,str) : continue
            M = label.sequence.sequence.shape[0]
            model_idx = torch.randint(0, M, (B,), device=gpu)
            label.sequence.sequence = label.sequence.sequence.float().to(gpu, non_blocking=True) # (M, L)
            label.structure.xyz = label.structure.xyz.float().to(gpu, non_blocking=True) # (M, L, 14, 3)
            label.structure.atom_mask = label.structure.atom_mask.float().to(gpu, non_blocking=True) # (M, L, 14)

            # fix model_idx
            label.sequence.sequence = label.sequence.sequence[model_idx] # (B, L)
            label.structure.xyz = label.structure.xyz[model_idx] # (B, L, 14, 3)
            label.structure.atom_mask = label.structure.atom_mask[model_idx] # (B, L, 14)

        # for flow matching, generate noisy structure
        flow_time = torch.rand((self.time_aug,), device=gpu) * (1-1e-4) # (T)

        true_Ca = label_list[0].structure.xyz[:,:,1] # (B, L, 3) (B=1 TODO)
        true_Ca_mask = label_list[0].structure.atom_mask[:,:,1] # (B, L)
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

        # deepspeed issue (I don't know why but batch dimension should be 1)

        # scailing
        scailing_factor = 100.0
        noisy_structure = noisy_structure / scailing_factor

        noisy_structure = noisy_structure.permute(1,0,2,3) # (B, A, L, 3)
        true_Ca = true_Ca.permute(1,0,2,3) # (B, A, L, 3)
        flow_time = flow_time.unsqueeze(0).expand(B, -1) # (B, A)

        # generate chain_mask (B, L, L)
        chain_mask = torch.zeros((B, L, L), dtype=torch.bool)
        model_input_idx = crop_idx.clone()[:,:L]
        chain_break_idx_added = 100 # TODO : Check
        for bb, chain_break in enumerate(chain_break_list) :
            for ii, (key, value) in enumerate(chain_break.items()):
                chain_start, chain_end = value
                idxs = torch.arange(chain_start, chain_end+1)
                chain_mask[bb, idxs[:, None], idxs] = True
                if ii == 0 : continue
                model_input_idx[bb, idxs[0]:] += chain_break_idx_added
        chain_mask = chain_mask.to(gpu, non_blocking=True)

        sample_seq = sample_seq.long().to(gpu, non_blocking=True)

        network_input = {}
        network_input['feat'] = {}
        network_input['template'] = {}
        network_input['msa'] = {}

        network_input['feat']['idx'] = model_input_idx # (B, L)
        network_input['feat']['query_sequence'] = sample_seq # (B, L)
        network_input['feat']['chain_mask'] = chain_mask # (B, L, L)
        network_input['feat']['same_chain'] = same_chain # (B, L, L)
        network_input['feat']['time'] = flow_time # (B,A,)
        network_input['feat']['noisy_structure'] = noisy_structure # (B, A, L, 3)

        network_input['msa']['msa_sampled'] = sample_msa_seed # (B, cycle, N, L, 24)
        network_input['msa']['msa_zero_pos'] = sample_zero_pos # (B, cycle, N, L)
        
        # randomly drop condition 50%
        use_conditioning_module = torch.rand(1).item() < 0.5
        # use_conditioning_module = torch.rand(1).item() < 0.0 # always False
        network_input['use_conditioning_module'] = use_conditioning_module

        return network_input, true_Ca, true_Ca_mask, flow_time, ID_list
   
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
        # input_i['use_checkpoint'] = use_checkpoint
        return input_i
    
    def _get_loss_and_misc(self, output_i, true_Ca, true_Ca_mask, input_noisy_structure, flow_time):
        # true_Ca : (A, B, L, 3)
        # true_Ca_mask : (B, L)
        denoised_Ca_structure = output_i['denoised_Ca_structure'] # (B, A, L, 3)
        device = denoised_Ca_structure.device
        B = denoised_Ca_structure.shape[1]

        # rescailing
        scailing_factor = 100.0 # TODO
        denoised_Ca_structure = denoised_Ca_structure * scailing_factor
        
        distogram_logits = output_i['distogram_logits']

        @torch.no_grad()
        def kabsch_align(ref, mov, mask):
            # ref : (A, B, L, N, 3)
            # mov : (A, B, L, N, 3)
            # mask : (B, L, N)
            # calculate R,T
            A, B, L, N, _ = ref.shape

            # first, A,B->A*B
            ref = ref.view(A*B, L, N, 3)
            mov = mov.view(A*B, L, N, 3)

            # mask out atoms
            mask = mask.unsqueeze(-1).expand(A*B,-1,-1,3) # (B, L, N, 1)
            ref = ref[mask].view(A*B, -1, 3) # (A*B, Total_N, 3)
            mov = mov[mask].view(A*B, -1, 3) # (A*B, Total_N, 3)

            ref_center = ref.mean(dim=1, keepdim=True) # (A*B, 1, 3)
            mov_center = mov.mean(dim=1, keepdim=True)
            T = mov_center - ref_center # (A*B, 1, 3)
            T = T.unsqueeze(1) # (A*B, 1, 1, 3)

            ref_centered = ref - ref_center # (A*B, Total_N, 3)
            mov_centered = mov - mov_center # (A*B, Total_N, 3)

            H = torch.bmm(ref_centered.transpose(1,2), mov_centered) # (A*B, 3, 3)
            U, _, V = torch.svd(H)
            d = torch.sign(torch.det(torch.bmm(V, U.transpose(1,2))))
            R = torch.bmm(V, U.transpose(1,2)) * d.unsqueeze(-1).unsqueeze(-1) # (A*B, 3, 3)

            R = R.view(A, B, 3, 3)
            T = T.view(A, B, 3)
            mov_center = mov_center.view(A, B, 1,1,3)
            ref_center = ref_center.view(A, B, 1,1,3)

            return R, mov_center, ref_center
        
        loss_s = list()

        CFM_loss = torch.nn.functional.mse_loss(denoised_Ca_structure, true_Ca, reduction='none') # (B, A, L, 3)
        Ca_mask = true_Ca_mask.unsqueeze(1).unsqueeze(-1) # (B, 1, L)
        CFM_loss = CFM_loss * Ca_mask # (B, A, L, N_bb_atoms, 3)
        flow_time_clamped = torch.clamp(flow_time, 0.0, 0.9) # ref. FrameFlow
        CFM_loss = CFM_loss / ((1-flow_time_clamped[:,:, None, None]) **2) # (B, A, L, 3)
        CFM_loss = CFM_loss.sum(dim=-1).mean() # (1,)

        loss_s.append(CFM_loss)

        # pairwise distance loss for fine structure ref. FrameDiff
        # denoised_Ca_structure : (B, A, L, 3)
        # true_Ca : (B, A, L, 3)
        w_pairwise_distance = 0.25
        # w_pairwise_distance = 0.0
        flow_time_pair_dist_mask = flow_time < 0.25 # (B, A,)

        denoised_pairwise_distance = torch.norm(denoised_Ca_structure[:, :, :, None] - denoised_Ca_structure[:, :, None], dim=-1) # (B, A, L, L)
        true_pairwise_distance = torch.norm(true_Ca[:, :, :, None] - true_Ca[:, :, None], dim=-1) # (B, A, L, L)
        # indicator = I(0.0<d_ij < 6.0)
        mask_pair_dist = (true_pairwise_distance > 0.0) & (true_pairwise_distance < 6.0) # (B, A, L, L)
        mask_pair_dist = mask_pair_dist & flow_time_pair_dist_mask[:,:,None, None] # (B, A, L, L)
        mask_pair_dist = mask_pair_dist.float()
        pairwise_distance_loss = torch.nn.functional.mse_loss(denoised_pairwise_distance, true_pairwise_distance, reduction='none') # (B, A, L, L)
        pairwise_distance_loss = pairwise_distance_loss * mask_pair_dist # (B, A, L, L)
        # pairwise_distance_loss = pairwise_distance_loss / ((1-flow_time_clamped[:,None,None]) **2) # (B, A, L, L)
        normalize_constant = mask_pair_dist.sum() + 1e-3# (1,)
        pairwise_distance_loss = pairwise_distance_loss.sum() / normalize_constant # (1,)


        if pairwise_distance_loss.item() > 1e4 :
            torch.save(true_pairwise_distance, f"true_pairwise_distance_test.pt")
            torch.save(denoised_pairwise_distance, f"denoised_pairwise_distance_test.pt")
            torch.save(mask_pair_dist, f"mask_pair_dist_test.pt")
            torch.save(denoised_Ca_structure, f"denoised_Ca_structure_test.pt")
            torch.save(true_Ca, f"true_Ca_test.pt")
            torch.save(true_Ca_mask, f"true_Ca_mask_test.pt")
            assert 1==0

        loss_s.append(pairwise_distance_loss)

        # clash loss
        w_clash = 0.1
        # w_clash = 0.0
        d_clash_threshold = 6.0
        flow_time_clash_mask = flow_time < 0.25

        denoised_pairwise_distance = torch.norm(denoised_Ca_structure[:, :, :, None] - denoised_Ca_structure[:, :, None], dim=-1) # (B, A, L, L)
        true_pairwise_distance = torch.norm(true_Ca[:, :, :, None] - true_Ca[:, :, None], dim=-1) # (B, A, L, L)
        # mask for "should be > 6Å" in the true structure
        mask_clash = true_pairwise_distance > d_clash_threshold
        mask_clash = mask_clash & flow_time_clash_mask[:,: , None, None] # (B, A, L, L)
        mask_clash = mask_clash.float()
        # clamp the part that's below 6 to 0, then square
        clash_penalty = torch.nn.functional.relu(d_clash_threshold - denoised_pairwise_distance)
        clash_loss = (clash_penalty ** 2 * mask_clash) # (B, A, L, L)
        # clash_loss = clash_loss / ((1-flow_time_clamped[:,None,None]) **2) # (A, B, L, L)
        # normalize_constant = mask_clash.sum() + 1e-3 # (1,)
        # clash_loss = clash_loss.sum() / normalize_constant # (1,)
        clash_loss = clash_loss.mean(dim=(0,1))# (L, L)
        clash_loss = clash_loss.sum() # (1,)

        # clamp at 1e4 to prevent explosion
        clash_loss = torch.clamp(clash_loss, 0.0, 1e4)

        loss_s.append(clash_loss)

        # col 1~4: c6d loss (distogram, orientogram prediction)
        true_Ca_distogram  = xyz_to_Ca_distogram_log(true_Ca[:,0]) # (B, L, L, 1)
        true_Ca_distogram = Ca_distogram_to_bins_log(true_Ca_distogram) # (B, L, L, 1)
        mask_2d = true_Ca_mask.unsqueeze(1) * true_Ca_mask.unsqueeze(2) # (B, L, L)
        distogram_loss = calc_Ca_distogram_loss(distogram_logits, true_Ca_distogram, mask_2d) # (B,)
        distogram_loss = distogram_loss.mean() # (1,)
        loss_s.append(distogram_loss)

        # torch.save(loss_s, f"loss_s_test.pt")

        loss_s = torch.stack(loss_s) # (2,)
        # loss = 0.01 * (CFM_loss + w_pairwise_distance*pairwise_distance_loss+w_clash*clash_loss) + 0.1 * distogram_loss # 0.01 for loss scale
        loss = 0.01 * (CFM_loss) + 0.1 * distogram_loss # 0.01 for loss scale

        return loss, loss_s

    def train_cycle(self, ddp_model, train_loader, 
                    optimizer, scheduler, scaler, 
                    rank, gpu, world_size, epoch):
        # Turn on training mode
        ddp_model.train()
        
        # clear gradients
        optimizer.zero_grad()
        start_time = time.time()
        
        # For intermediate logs
        local_tot = 0.0
        local_loss = None
        train_tot = 0.0
        train_loss = None

        counter = 0

        # Initial setting
        accum_gradient = None

        for inputs in train_loader:
            if inputs is None : continue # TODO Handle Error ID
            network_input, true_Ca, true_Ca_mask, flow_time, ID_list = self._prepare_input(inputs, gpu)

            counter += 1
            # N_cycle ~ Unif(1,2)
            N_cycle = 1 if torch.rand(1).item() < 0.5 else 2
            dt = 1/1000
            output_i = None
            
            for i_cycle in range(N_cycle):
                with ExitStack() as stack:
                    if i_cycle < N_cycle - 1:
                        stack.enter_context(torch.no_grad())
                        stack.enter_context(ddp_model.no_sync())
                        use_checkpoint=False
                    else:
                        # use_checkpoint=True
                        use_checkpoint=False

                    # adjust time
                    network_input['feat']['time'] = flow_time + (i_cycle - N_cycle + 1) * dt

                    input_i = self._get_model_input(network_input, output_i, i_cycle=0)
                    input_i['use_checkpoint'] = False
                    output_i = ddp_model(**input_i)

                    if i_cycle < N_cycle - 1:
                        continue
                    
                    loss, loss_s = self._get_loss_and_misc(output_i, true_Ca, true_Ca_mask, network_input['feat']['noisy_structure'], flow_time)

            loss = loss / self.ACCUM_STEP

            try:
                scaler.scale(loss).backward()
            except :
                # save model and input data
                torch.save(input_i, f"error_item/input_i_{rank}_{counter}.pt")
                torch.save(output_i, f"error_item/output_i_{rank}_{counter}.pt")
                torch.save(network_input, f"error_item/network_input_{rank}_{counter}.pt")
                torch.save(ddp_model.module.state_dict(), f"error_item/model_{rank}_{counter}.pt")
                torch.save({'N_cycle': N_cycle, 
                            'loss': loss,
                            'loss_s': loss_s,}, f"error_item/loss_{rank}_{counter}.pt")
                # print cuda memory state
                print(f"cuda memory state : {torch.cuda.memory_summary()}")
                raise ValueError("Error in loss.backward()")

            # # check parameters with no grad
            # if rank == 0:
            #     for n, p in ddp_model.named_parameters():
            #         if p.grad is None and p.requires_grad is True:
            #             print('Parameter not used:', n, p.shape)  # prints unused parameters. Remove them from your model

            if accum_gradient is None :
                clipped_gradient = get_gradient_dict(ddp_model.module)
                clip_grad_norm_dict(clipped_gradient, 0.2) # for test
                accum_gradient = clipped_gradient
                ddp_model.module.zero_grad()
            else : 
                clipped_gradient = get_gradient_dict(ddp_model.module)
                clip_grad_norm_dict(clipped_gradient, 0.2) # for test
                accum_gradient = add_gradient(accum_gradient, clipped_gradient)
                ddp_model.module.zero_grad()

            if counter%self.ACCUM_STEP == 0:  
                update_gradient(ddp_model.module, accum_gradient)
                # gradient clipping
                scaler.unscale_(optimizer)
                # torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 0.2)
                scaler.step(optimizer)
                scale = scaler.get_scale()
                scaler.update()
                skip_lr_sched = (scale != scaler.get_scale())

                optimizer.zero_grad()
                accum_gradient = None
                if not skip_lr_sched:
                    scheduler.step()
                ddp_model.module.update() # apply EMA
            
            local_tot += loss.detach()*self.ACCUM_STEP
            if local_loss == None:
                local_loss = torch.zeros_like(loss_s.detach())
            local_loss += loss_s.detach()

            train_tot += loss.detach()*self.ACCUM_STEP
            if train_loss == None:
                train_loss = torch.zeros_like(loss_s.detach())
            train_loss += loss_s.detach()

            if counter % N_PRINT_TRAIN == 0:
                # print(f"counter : {counter}, Test What the Hell is going on")
                if rank == 0:
                    # max_mem = torch.cuda.max_memory_reserved()/1e9
                    max_mem = torch.cuda.max_memory_allocated()/1e9
                    train_time = time.time() - start_time
                    local_tot /= float(N_PRINT_TRAIN)
                    local_loss /= float(N_PRINT_TRAIN)
                    
                    local_tot = local_tot.detach().cpu()
                    local_loss = local_loss.detach().cpu().numpy()

                    sys.stdout.write("\nLocal: [%04d/%04d] Batch: [%05d/%05d] Time: %16.1f | total_loss: %8.4f | %s | Max mem %.4f\n"%(\
                            epoch, self.n_epoch, counter*self.batch_size*world_size, self.n_train, train_time, local_tot, \
                            " ".join(["%8.4f"%l for l in local_loss]), max_mem))
                    sys.stdout.flush()
                    local_tot = 0.0
                    local_loss = None 
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.empty_cache()
                 
        # write total train loss
        train_tot /= float(counter * world_size)
        train_loss /= float(counter * world_size)

        dist.all_reduce(train_tot, op=dist.ReduceOp.SUM)
        dist.all_reduce(train_loss, op=dist.ReduceOp.SUM)

        train_tot = train_tot.detach().cpu()
        train_loss = train_loss.detach().cpu().numpy()

        if rank == 0:
            train_time = time.time() - start_time
            print("Train: [%04d/%04d] Batch: [%05d/%05d] Time: %16.1f | total_loss: %8.4f | %s"%(\
                    epoch, self.n_epoch, counter*self.batch_size*world_size, self.n_train, train_time, train_tot, \
                    " ".join(["%6.3f"%l for l in train_loss])))
            
        return train_tot, train_loss
        
    def valid_cycle(self, ddp_model, valid_loader, rank, gpu, world_size, epoch, data_type):
        valid_tot = 0.0
        valid_loss = None
        counter = 0
        
        start_time = time.time()
        with torch.no_grad(): # no need to calculate gradient
            ddp_model.eval() # change it to eval mode
            for inputs in valid_loader:
                network_input, true_Ca, true_Ca_mask, flow_time, ID_list = self._prepare_input(inputs, gpu)

                counter += 1              
                N_cycle = 2          
                output_i = None

                for i_cycle in range(N_cycle):
                    with ExitStack() as stack:
                        stack.enter_context(torch.no_grad())
                        stack.enter_context(ddp_model.no_sync())

                        input_i = self._get_model_input(network_input, output_i, i_cycle=0)
                        input_i['use_checkpoint'] = False
                        output_i = ddp_model(**input_i)

                        if i_cycle < N_cycle - 1:
                            continue

                        loss, loss_s = self._get_loss_and_misc(output_i, true_Ca, true_Ca_mask, network_input['feat']['noisy_structure'], flow_time)
                
                valid_tot += loss.detach()
                if valid_loss == None:
                    valid_loss = torch.zeros_like(loss_s.detach())
                valid_loss += loss_s.detach()

        valid_tot /= float(counter*world_size)
        valid_loss /= float(counter*world_size)
        
        dist.all_reduce(valid_tot, op=dist.ReduceOp.SUM)
        dist.all_reduce(valid_loss, op=dist.ReduceOp.SUM)
        
        valid_tot = valid_tot.detach().cpu().numpy()
        valid_loss = valid_loss.detach().cpu().numpy()
        
        if rank == 0:
            train_time = time.time() - start_time
            sys.stdout.write("%s: [%04d/%04d] Batch: [%05d/%05d] Time: %16.1f | total_loss: %8.4f | %s \n"%(\
                    data_type, epoch, self.n_epoch, counter*world_size, counter*world_size, 
                    train_time, valid_tot, \
                    " ".join(["%8.4f"%l for l in valid_loss]),))
            sys.stdout.flush()
        return valid_tot, valid_loss


if __name__ == "__main__":
    from training.arguments import get_args
    args = get_args()
    
    with torch.autograd.set_detect_anomaly(False):
        # set random seed
        mp.freeze_support()
        train = Trainer(args)
        train.run_model_training()
