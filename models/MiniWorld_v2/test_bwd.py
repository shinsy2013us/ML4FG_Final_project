import torch
import torch.nn as nn
import torch.nn.functional as F
from models.MiniWorld_v2.constant import EPS # 1e-8
from models.MiniWorld_v2.util_module import init_lecun_normal, Dropout
from models.MiniWorld_v2.attention_module import Transition, OuterProductMean, MSAPairWeigthedAveraging, \
                            AttentionPairBiasAugmented, AttentionPairBias,\
                            TriangleMultiplication, TriangleAttention, \
                            ConditionedTriangleMultiplication, ConditionedTriangleAttention, ConditionedTransitionBlock, AllAtomAttention
import torch.utils.checkpoint as checkpoint
from models.MiniWorld_v2.util_module import *
from models.MiniWorld_v2.attention_module import AdaptiveLayerNorm
from deepspeed.ops.deepspeed4science import DS4Sci_EvoformerAttention

from models.MiniWorld_v2.main_model import FlowMatchingModel

def generate_res_mask(B,N,L, device):
    # in deepspeed, res_mask is used as an input for masking valid residue where batch size is larger than 1 (maybe?)
    # in this version, batch size is fixed to 1 or have same q_len for all batches so just generating full of true tensor.
    return torch.ones((B,N,1,1,L),device=device).half()

class AttentionPairBiasAugmented(nn.Module):
    '''
    Algorithm 24, DiffusionAttention with pair bias and mask

    (PSK) 
    Even if beta(mask for local attention) is given, the memory complexity will be O(L_atom^2) because pseudocode just use -10^10 for masked region.
    In this reason, I split this algorithm to 1. AttentionPairBias and 2. AttnetionPairBiasWithMask.
    '''

    def __init__(self, d_single_rep, d_single_cond, d_pair_cond, use_AdaLN, N_head):
        super(AttentionPairBiasAugmented, self).__init__()
        self.use_AdaLN = use_AdaLN # Bool
        self.N_head = N_head # Number of head for multi-head attention
        self.d_single_rep = d_single_rep # Dimension of single representation, a_i
        self.d_single_cond = d_single_cond # Dimension of single condition, s_i
        self.d_pair_cond = d_pair_cond # Dimension of pair condition, s_ij

        self.dim_head = d_single_rep // N_head # Dimension of head

        if self.use_AdaLN:
            self.layer_norm_single_rep = AdaptiveLayerNorm(d_single_rep, d_single_cond)
            self.linear_cond_to_rep = nn.Linear(d_single_cond, d_single_rep)
        else :
            self.layer_norm_single_rep = nn.LayerNorm(d_single_rep)

        self.to_query_rep = nn.Linear(d_single_rep, d_single_rep) # In AF3, only this layer has bias in this module. Why?
        self.to_key_rep = nn.Linear(d_single_rep, d_single_rep, bias=False)
        self.to_value_rep = nn.Linear(d_single_rep, d_single_rep, bias=False)

        self.layer_norm_pair_cond = nn.LayerNorm(d_pair_cond)
        self.to_bias = nn.Linear(d_pair_cond, N_head,bias=False)
        self.to_gate = nn.Linear(d_single_rep, N_head,bias=False)

        self.to_out = nn.Linear(d_single_rep, d_single_rep, bias=False)

        # self.reset_parameters()

    def reset_parameters(self):
        if self.use_AdaLN:
            # inital bias of linear_cond_to_rep set to -2
            self.linear_cond_to_rep = init_lecun_normal(self.linear_cond_to_rep)
            self.linear_cond_to_rep.bias.data.fill_(-2)
        
        # query/key/value projection: Glorot uniform / Xavier uniform
        nn.init.xavier_uniform_(self.to_query_rep.weight)
        nn.init.xavier_uniform_(self.to_key_rep.weight)
        nn.init.xavier_uniform_(self.to_value_rep.weight)

        # zero bias for to_query_rep <- I don't know why only this layer has bias so I just set it to zero.
        self.to_query_rep.bias.data.zero_()

        # bias projection: normal distribution
        self.to_bias = init_lecun_normal(self.to_bias)

        # gate projection : zero initialization <- open half of the gate. I think it's not a good way.
        nn.init.zeros_(self.to_gate.weight)

        # output projection: zero initialization right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.to_out.weight)

    def forward(self, single_rep, single_cond, pair_cond):
        '''
        Inputs:
            - single_rep : Single token/atom representation, (B,A,L,d_single_rep) | L = L_token or L_atom
            - single_cond : Single token/atom condition, (B,L,d_single_cond) -> It can be None
            - pair_cond : Pair token/atom condition, (B,L,L,d_pair_cond) -> It's not always condition feature.
        '''
        B, A = single_rep.shape[0:2]
        AB, L_atom = A*B, single_rep.shape[2]

        single_cond = single_cond.unsqueeze(1).expand(-1,A,-1,-1) # (B,A,L,d_single_cond)

        # # single_rep, single_cond : (B,A,L,d_single_rep) -> (B*A,L,d_single_rep)
        # single_rep = single_rep.view(-1,single_rep.shape[-2],single_rep.shape[-1])
        # single_cond = single_cond.view(-1,single_cond.shape[-2],single_cond.shape[-1])

        if self.use_AdaLN:
            assert single_cond is not None
            single_rep = self.layer_norm_single_rep(single_rep, single_cond) # (B,A,L,d_single_rep)
        
        else :
            single_rep = self.layer_norm_single_rep(single_rep)

        # get QKV for single_rep
        query = self.to_query_rep(single_rep) # (B,A,L,d_single_rep)
        key = self.to_key_rep(single_rep) # (B,A,L,d_single_rep)
        value = self.to_value_rep(single_rep) # (B,A,L,d_single_rep)

        # get bias using pair_cond
        pair_cond = self.layer_norm_pair_cond(pair_cond)
        pair_bias = self.to_bias(pair_cond) # (B,L,L,N_head)

        # get gate using single_rep
        gate = self.to_gate(single_rep).unsqueeze(-1) # (B,A,L,N_head,1)
        
        # use deepspeed algorithm
        query = query.view(B,A,L_atom,self.N_head,self.dim_head) # (B,A,L,N_head,dim_head)
        key = key.view(B,A,L_atom,self.N_head,self.dim_head) # (B,A,L,N_head,dim_head)
        value = value.view(B,A,L_atom,self.N_head,self.dim_head) # (B,A,L,N_head,dim_head)

        res_mask = generate_res_mask(B,A,L_atom,query.device) # (B,A,1,1,L)
        pair_bias = pair_bias.permute(0,3,1,2).unsqueeze(0) # (1,1,N_head,L,L)
        
        query, key, value, pair_bias = query.half(), key.half(), value.half(), pair_bias.half()
        output = DS4Sci_EvoformerAttention(query,key,value,[res_mask,pair_bias]) # (B,A,L,N_head,dim_head)
        output = output.float()
        output = sigmoid_gate(gate, output.squeeze(0)) # (B,A,L,N_head,dim_head)
        output = output.reshape(B,A,L_atom,self.N_head*self.dim_head)
        output = self.to_out(output) # (B,A,L,d_single_rep)

        # TODO
        if self.use_AdaLN:
            output = sigmoid_gate(self.linear_cond_to_rep(single_cond), output)

        # # output : (A*B,L,d_single_rep) -> (A,B,L,d_single_rep)
        # output = output.view(B,A,-1,output.shape[-1])

        return output # (B,A,L,d_single_rep)


class AttentionPairBiasAugmented2(nn.Module):
    '''
    Algorithm 24, DiffusionAttention with pair bias and mask

    (PSK) 
    Even if beta(mask for local attention) is given, the memory complexity will be O(L_atom^2) because pseudocode just use -10^10 for masked region.
    In this reason, I split this algorithm to 1. AttentionPairBias and 2. AttnetionPairBiasWithMask.
    '''

    def __init__(self, d_single_rep, d_single_cond, d_pair_cond, use_AdaLN, N_head):
        super(AttentionPairBiasAugmented2, self).__init__()
        self.use_AdaLN = use_AdaLN # Bool
        self.N_head = N_head # Number of head for multi-head attention
        self.d_single_rep = d_single_rep # Dimension of single representation, a_i
        self.d_single_cond = d_single_cond # Dimension of single condition, s_i
        self.d_pair_cond = d_pair_cond # Dimension of pair condition, s_ij

        self.dim_head = d_single_rep // N_head # Dimension of head

        if self.use_AdaLN:
            self.layer_norm_single_rep = AdaptiveLayerNorm(d_single_rep, d_single_cond)
            self.linear_cond_to_rep = nn.Linear(d_single_cond, d_single_rep)
        else :
            self.layer_norm_single_rep = nn.LayerNorm(d_single_rep)

        self.to_query_rep = nn.Linear(d_single_rep, d_single_rep) # In AF3, only this layer has bias in this module. Why?
        self.to_key_rep = nn.Linear(d_single_rep, d_single_rep, bias=False)
        self.to_value_rep = nn.Linear(d_single_rep, d_single_rep, bias=False)

        self.layer_norm_pair_cond = nn.LayerNorm(d_pair_cond)
        self.to_bias = nn.Linear(d_pair_cond, N_head,bias=False)
        self.to_gate = nn.Linear(d_single_rep, N_head,bias=False)

        self.to_out = nn.Linear(d_single_rep, d_single_rep, bias=False)

        # self.reset_parameters()

    def reset_parameters(self):
        if self.use_AdaLN:
            # inital bias of linear_cond_to_rep set to -2
            self.linear_cond_to_rep = init_lecun_normal(self.linear_cond_to_rep)
            self.linear_cond_to_rep.bias.data.fill_(-2)
        
        # query/key/value projection: Glorot uniform / Xavier uniform
        nn.init.xavier_uniform_(self.to_query_rep.weight)
        nn.init.xavier_uniform_(self.to_key_rep.weight)
        nn.init.xavier_uniform_(self.to_value_rep.weight)

        # zero bias for to_query_rep <- I don't know why only this layer has bias so I just set it to zero.
        self.to_query_rep.bias.data.zero_()

        # bias projection: normal distribution
        self.to_bias = init_lecun_normal(self.to_bias)

        # gate projection : zero initialization <- open half of the gate. I think it's not a good way.
        nn.init.zeros_(self.to_gate.weight)

        # output projection: zero initialization right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.to_out.weight)

    def forward(self, single_rep, single_cond, pair_cond):
        '''
        Inputs:
            - single_rep : Single token/atom representation, (A,B,L,d_single_rep) | L = L_token or L_atom
            - single_cond : Single token/atom condition, (B,L,d_single_cond) -> It can be None
            - pair_cond : Pair token/atom condition, (B,L,L,d_pair_cond) -> It's not always condition feature.
        '''
        A,B = single_rep.shape[0:2]
        single_cond = single_cond.unsqueeze(0).expand(A,-1,-1,-1) # (A,B,L,d_single_cond)

        # single_rep, single_cond : (A,B,L,d_single_rep) -> (A*B,L,d_single_rep)
        single_rep = single_rep.view(-1,single_rep.shape[-2],single_rep.shape[-1])
        single_cond = single_cond.view(-1,single_cond.shape[-2],single_cond.shape[-1])

        if self.use_AdaLN:
            assert single_cond is not None
            single_rep = self.layer_norm_single_rep(single_rep, single_cond) # (A*B,L,d_single_rep)
        
        else :
            single_rep = self.layer_norm_single_rep(single_rep)

        # get QKV for single_rep
        query = self.to_query_rep(single_rep) # (A*B,L,d_single_rep)
        key = self.to_key_rep(single_rep) # (A*B,L,d_single_rep)
        value = self.to_value_rep(single_rep) # (A*B,L,d_single_rep)

        # split heads
        AB,L_atom,_ = query.shape
        query = query.view(AB,L_atom,self.N_head,self.dim_head) # (A*B,L,N_head,dim_head)
        key = key.view(AB,L_atom,self.N_head,self.dim_head) # (A*B,L,N_head,dim_head)
        value = value.view(AB,L_atom,self.N_head,self.dim_head) # (A*B,L,N_head,dim_head)

        # get bias using pair_cond
        pair_cond = self.layer_norm_pair_cond(pair_cond)
        pair_bias = self.to_bias(pair_cond) # (B,L,L,N_head)

        # get gate using single_rep
        gate = nn.Sigmoid()(self.to_gate(single_rep)) # (A*B,L,N_head)
        
        # # use deepspeed algorithm
        # query = query.unsqueeze(1) # (A*B,1,L,N_head,dim_head)
        # key = key.unsqueeze(1) # (A*B,1,L,N_head,dim_head)
        # value = value.unsqueeze(1) # (A*B,1,L,N_head,dim_head)
        # res_mask = generate_res_mask(AB,1,L_atom,query.device) # (A*B,1,1,1,L)
        # pair_bias = pair_bias.permute(0,3,1,2).unsqueeze(1).expand(AB,-1,-1,-1,-1) # (A*B,1,N_head,L,L)
        
        # query, key, value, pair_bias = query.half(), key.half(), value.half(), pair_bias.half()
        # output = DS4Sci_EvoformerAttention(query,key,value,[res_mask,pair_bias]) # (B,1,L,N_head,dim_head)
        # output = output.float()
        # output = gate.unsqueeze(-1) * output.squeeze(1) # (A*B,L,N_head,dim_head)
        # output = output.view(AB,L_atom,self.d_single_rep)
        # output = self.to_out(output) # (A*B,L,d_single_rep)

        # get attention
        attn = torch.einsum('bihd,bjhd->bijh',query,key) # (A*B,L,L,N_head)
        attn = 1/(self.dim_head**0.5) * attn + pair_bias # (A*B,L,L,N_head)
        attn = F.softmax(attn,dim=2) # (A*B,L,L,N_head)

        # get output
        value = torch.einsum('bijh,bjhd->bihd',attn,value) # (A*B,L,N_head,dim_head)
        value = gate.unsqueeze(-1) * value # (A*B,L,N_head,dim_head)
        value = value.view(AB,L_atom,self.d_single_rep) # (A*B,L,d_single_rep)
        output = self.to_out(value) # (A*B,L,d_single_rep)

        if self.use_AdaLN:
            output = nn.Sigmoid()(self.linear_cond_to_rep(single_cond)) * output

        # output : (A*B,L,d_single_rep) -> (A,B,L,d_single_rep)
        output = output.view(A,B,-1,output.shape[-1])

        return output # (A,B,L,d_single_rep)


def generate_random_full_input(N_aug, length, device):
    template_dicts = None
    msa_dicts = None
    self_cond_dicts = None
    cond_dicts = None
    use_self_conditioning_module = False
    use_conditioning_module = False
    use_checkpoint = False
    is_train = True

    feat_dicts = {}
    feat_dicts['idx'] = torch.arange(length, device=device).unsqueeze(0)
    feat_dicts['chain_mask'] = torch.ones(1, length,length, device=device, dtype=torch.bool)
    feat_dicts['same_chain'] = torch.ones(1, length,length, device=device, dtype=torch.bool)
    feat_dicts['noisy_structure'] = 1000 * torch.randn(1, N_aug, length, 3, device=device) # B = 1
    feat_dicts['time'] = torch.randn(N_aug, device=device) # B = 1

    model_inputs = {
        'template_dicts': template_dicts,
        'msa_dicts': msa_dicts,
        'self_cond_dicts': self_cond_dicts,
        'cond_dicts': cond_dicts,
        'use_self_conditioning_module': use_self_conditioning_module,
        'use_conditioning_module': use_conditioning_module,
        'use_checkpoint': use_checkpoint,
        'is_train': is_train,
        'feat_dicts': feat_dicts
    }

    return model_inputs



def test_bwd(module_name:str, length:int, num_iter:int=10,random_length = False):
    '''
    Test the GPU memory usage of a module
    '''
    if module_name == 'AttentionPairBiasAugmented':
        model = AttentionPairBiasAugmented(384, 384, 512, False, 16)
    elif module_name == 'full':
        model = FlowMatchingModel(only_unconditional=True)
    else :
        model = eval(module_name)(384, 384, 512, 16)
    model = model.cuda()
    model = model.train()


    # warm up
    for i in range(5):
        if module_name == 'AttentionPairBiasAugmented':
            token_single_cond = torch.randn(384, 1, length, 384, requires_grad=True).cuda()
            token_pair_cond = torch.randn(1, length, length, 512, requires_grad=True).cuda()
            token_single_cond, _ = model(token_single_cond, token_pair_cond)
            token_single_cond.sum().backward()
        elif module_name == 'full':
            model_inputs = generate_random_full_input(384, length, 'cuda')
            outputs = model(**model_inputs)
            outputs['denoised_Ca_structure'].sum().backward()
        else :
            token_single_cond = torch.randn(1, length, 384, requires_grad=True).cuda()
            token_pair_cond = torch.randn(1, length, length, 512, requires_grad=True).cuda()
            token_single_cond, token_pair_cond = model(token_single_cond, token_pair_cond)
            # backward
            token_single_cond.sum().backward()
            token_pair_cond.sum().backward()

    # test
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for i in range(num_iter):
        if random_length:
            _length = np.random.randint(17,length)
        else:
            _length = length

        if module_name == 'AttentionPairBiasAugmented':
            token_single_cond = torch.randn(384, 1, _length, 384, requires_grad=True).cuda()
            token_pair_cond = torch.randn(1, _length, _length, 512, requires_grad=True).cuda()
            token_single_cond, _ = model(token_single_cond, token_pair_cond)
            token_single_cond.sum().backward()
        elif module_name == 'full':
            model_inputs = generate_random_full_input(384, _length, 'cuda')
            outputs = model(**model_inputs)
            outputs['denoised_Ca_structure'].sum().backward()

        else :
            token_single_cond = torch.randn(1, _length, 384, requires_grad=True).cuda()
            token_pair_cond = torch.randn(1, _length, _length, 512, requires_grad=True).cuda()
            token_single_cond, token_pair_cond = model(token_single_cond, token_pair_cond)
            # backward
            token_single_cond.sum().backward()
            token_pair_cond.sum().backward()

        if i % 10 == 0:
            print(f'{module_name} with length {_length} iteration {i} done')

    torch.cuda.empty_cache()
    print(f'{module_name} with length {length} peak memory: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB')
    return torch.cuda.max_memory_allocated() / 1024 ** 3

def test_AttentionPairBiasAugmented(length:int, num_iter:int=10):
    '''
    Test the GPU memory usage of a module
    '''

    seed = 0
    def set_seed(seed):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(seed)

    def model_param_diff(model1, model2):
        diff = 0
        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            diff += torch.abs(p1 - p2).sum()
        return diff

    set_seed(seed)
    model1 = AttentionPairBiasAugmented(384, 384, 512, False, 16)
    optimizer1 = torch.optim.Adam(model1.parameters(), lr=1e-3)
    set_seed(seed)
    model2 = AttentionPairBiasAugmented2(384, 384, 512, False, 16)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    # test output fwd / bwd
    model1 = model1.cuda()
    model2 = model2.cuda()

    model1 = model1.train()
    model2 = model2.train()

    for _ in range(num_iter):
        optimizer1.zero_grad()
        optimizer2.zero_grad()
        random_single_rep_1 = torch.randn(1, 384, length, 384).cuda()
        random_single_cond_1 = torch.randn(1, length, 384).cuda()
        random_pair_cond_1 = torch.randn(1, length, length, 512).cuda()

        random_single_rep_2 = random_single_rep_1.clone().detach().requires_grad_()
        random_single_cond_2 = random_single_cond_1.clone().detach().requires_grad_()
        random_pair_cond_2 = random_pair_cond_1.clone().detach().requires_grad_()

        random_single_rep_1.requires_grad_()
        random_single_cond_1.requires_grad_()
        random_pair_cond_1.requires_grad_()

        output1 = model1(random_single_rep_1, random_single_cond_1, random_pair_cond_1)
        output2 = model2(random_single_rep_2, random_single_cond_2, random_pair_cond_2)

        (1-output1.sum()).backward()
        (1-output2.sum()).backward()
        
        if _ == 0 :
            print(f"\n\n\n\n\n")


        input_diff = torch.abs(random_single_rep_1 - random_single_rep_2).sum() \
                    + torch.abs(random_single_cond_1 - random_single_cond_2).sum() \
                    + torch.abs(random_pair_cond_1 - random_pair_cond_2).sum()
        diff = torch.abs(output1 - output2).sum()
        diff_grad = torch.abs(random_single_rep_1.grad - random_single_rep_2.grad).sum()

        print(f'{_}th diff: {diff}, diff_grad: {diff_grad} | input_diff: {input_diff} | param_diff: {model_param_diff(model1, model2)}')

        if _ == 0 :
            breakpoint()

        optimizer1.step()
        optimizer2.step()

# test_gpu_memory('PairformerBlock', 192)
# test_gpu_memory('TriangleMultiplicationBlock', 192)
test_bwd('full', 256, 1024 * 30, random_length=True)
# test_AttentionPairBiasAugmented(192, 10)