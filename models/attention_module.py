import torch
import torch.nn as nn
import torch.nn.functional as F
from models.MiniWorld_v2.constant import EPS # 1e-8
from models.MiniWorld_v2.util_module import init_lecun_normal
import math
# from DeepSpeed.deepspeed.ops.deepspeed4science import DS4Sci_EvoformerAttention
from deepspeed.ops.deepspeed4science import DS4Sci_EvoformerAttention
# from models.MiniWorld_v2.kernel_fuse import adaptive_multiplication_fused, MSAWeightedAveragingFused
# from models.MiniWorld_v2.kernel_fuse import swish_fused as swish
# from models.MiniWorld_v2.kernel_fuse import sigmoid_gate_fused as sigmoid_gate
from models.MiniWorld_v2.util_module import sigmoid_gate, swish
'''
This module contains classes & functions for attention & transformers
The codes are written based on the pseudo-code provided in AlphaFold3 paper.

Written by Minkyung Baek
'''

def generate_res_mask(B,N,L, device):
    # in deepspeed, res_mask is used as an input for masking valid residue where batch size is larger than 1 (maybe?)
    # in this version, batch size is fixed to 1 or have same q_len for all batches so just generating full of true tensor.
    return torch.ones((B,N,1,1,L),device=device).half()

class Attention(nn.Module):
    # calculate multi-head attention
    def __init__(self, d_query, d_key, n_head, d_hidden, d_out, p_drop=0.1):
        super(Attention, self).__init__()
        self.h = n_head
        self.dim = d_hidden
        #
        self.to_q = nn.Linear(d_query, n_head*d_hidden, bias=False)
        self.to_k = nn.Linear(d_key, n_head*d_hidden, bias=False)
        self.to_v = nn.Linear(d_key, n_head*d_hidden, bias=False)
        #
        self.to_out = nn.Linear(n_head*d_hidden, d_out)
        self.scaling = 1/math.sqrt(d_hidden)
        #
        # initialize all parameters properly
        self.reset_parameter()

    def reset_parameter(self):
        # query/key/value projection: Glorot uniform / Xavier uniform
        nn.init.xavier_uniform_(self.to_q.weight)
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.to_v.weight)

        # to_out: right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

    def forward(self, query, key, value):
        B, Q = query.shape[:2]
        B, K = key.shape[:2]

        breakpoint()
        #
        query = self.to_q(query).reshape(B, Q, self.h, self.dim)
        key = self.to_k(key).reshape(B, K, self.h, self.dim)
        value = self.to_v(value).reshape(B, K, self.h, self.dim)
        #
        query = query * self.scaling
        attn = torch.einsum('bqhd,bkhd->bhqk', query, key)
        attn = F.softmax(attn, dim=-1)
        #
        out = torch.einsum('bhqk,bkhd->bqhd', attn, value)
        out = out.reshape(B, Q, self.h*self.dim)
        #
        out = self.to_out(out)

        return out

class AttentionPairBias(nn.Module):
    '''
    Algorithm 24, DiffusionAttention with pair bias and mask

    (PSK) 
    Even if beta(mask for local attention) is given, the memory complexity will be O(L_atom^2) because pseudocode just use -10^10 for masked region.
    In this reason, I split this algorithm to 1. AttentionPairBias and 2. AttnetionPairBiasWithMask.
    '''

    def __init__(self, d_single_rep, d_single_cond, d_pair_cond, use_AdaLN, N_head):
        super(AttentionPairBias, self).__init__()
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

        self.reset_parameters()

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
            - single_rep : Single token/atom representation, (B,L,d_single_rep) | L = L_token or L_atom
            - single_cond : Single token/atom condition, (B,L,d_single_cond) -> It can be None
            - pair_cond : Pair token/atom condition, (B,L,L,d_pair_cond) -> It's not always condition feature.
        '''

        if self.use_AdaLN:
            assert single_cond is not None
            single_rep = self.layer_norm_single_rep(single_rep, single_cond) # (B,L,d_single_rep)
        
        else :
            single_rep = self.layer_norm_single_rep(single_rep)

        # get QKV for single_rep
        query = self.to_query_rep(single_rep) # (B,L,d_single_rep)
        key = self.to_key_rep(single_rep) # (B,L,d_single_rep)
        value = self.to_value_rep(single_rep) # (B,L,d_single_rep)

        # split heads
        B,L_atom,_ = query.shape
        query = query.view(B,L_atom,self.N_head,self.dim_head) # (B,L,N_head,dim_head)
        key = key.view(B,L_atom,self.N_head,self.dim_head) # (B,L,N_head,dim_head)
        value = value.view(B,L_atom,self.N_head,self.dim_head) # (B,L,N_head,dim_head)

        # get bias using pair_cond
        pair_cond = self.layer_norm_pair_cond(pair_cond)
        pair_bias = self.to_bias(pair_cond) # (B,L,L,N_head)

        # get gate using single_rep
        gate = nn.Sigmoid()(self.to_gate(single_rep)) # (B,L,N_head)

        # use deepspeed algorithm
        query = query.unsqueeze(1) # (B,1,L,N_head,dim_head)
        key = key.unsqueeze(1) # (B,1,L,N_head,dim_head)
        value = value.unsqueeze(1) # (B,1,L,N_head,dim_head)
        res_mask = generate_res_mask(B,1,L_atom,query.device) # (B,1,1,1,L)
        pair_bias = pair_bias.permute(0,3,1,2).unsqueeze(1) # (B,1,N_head,L,L)

        query, key, value, pair_bias = query.half(), key.half(), value.half(), pair_bias.half()
        output = DS4Sci_EvoformerAttention(query,key,value,[res_mask,pair_bias]) # (B,1,L,N_head,dim_head)
        output = output.float()
        output = gate.unsqueeze(-1) * output.squeeze(1) # (B,L,N_head,dim_head)
        output = output.view(B,L_atom,self.d_single_rep)
        output = self.to_out(output) # (B,L,d_single_rep)

        if self.use_AdaLN:
            output = nn.Sigmoid()(self.linear_cond_to_rep(single_cond)) * output

        return output

# class AttentionPairBiasAugmented(nn.Module):
#     '''
#     Algorithm 24, DiffusionAttention with pair bias and mask

#     (PSK) 
#     Even if beta(mask for local attention) is given, the memory complexity will be O(L_atom^2) because pseudocode just use -10^10 for masked region.
#     In this reason, I split this algorithm to 1. AttentionPairBias and 2. AttnetionPairBiasWithMask.
#     '''

#     def __init__(self, d_single_rep, d_single_cond, d_pair_cond, use_AdaLN, N_head):
#         super(AttentionPairBiasAugmented, self).__init__()
#         self.use_AdaLN = use_AdaLN # Bool
#         self.N_head = N_head # Number of head for multi-head attention
#         self.d_single_rep = d_single_rep # Dimension of single representation, a_i
#         self.d_single_cond = d_single_cond # Dimension of single condition, s_i
#         self.d_pair_cond = d_pair_cond # Dimension of pair condition, s_ij

#         self.dim_head = d_single_rep // N_head # Dimension of head

#         if self.use_AdaLN:
#             self.layer_norm_single_rep = AdaptiveLayerNorm(d_single_rep, d_single_cond)
#             self.linear_cond_to_rep = nn.Linear(d_single_cond, d_single_rep)
#         else :
#             self.layer_norm_single_rep = nn.LayerNorm(d_single_rep)

#         self.to_query_rep = nn.Linear(d_single_rep, d_single_rep) # In AF3, only this layer has bias in this module. Why?
#         self.to_key_rep = nn.Linear(d_single_rep, d_single_rep, bias=False)
#         self.to_value_rep = nn.Linear(d_single_rep, d_single_rep, bias=False)

#         self.query_RMS_norm = nn.modules.normalization.RMSNorm(d_single_rep)
#         self.key_RMS_norm = nn.modules.normalization.RMSNorm(d_single_rep)

#         self.layer_norm_pair_cond = nn.LayerNorm(d_pair_cond)
#         self.to_bias = nn.Linear(d_pair_cond, N_head,bias=False)
#         self.to_gate = nn.Linear(d_single_rep, N_head,bias=False)

#         self.to_out = nn.Linear(d_single_rep, d_single_rep, bias=False)

#         self.reset_parameters()

#     def reset_parameters(self):
#         if self.use_AdaLN:
#             # inital bias of linear_cond_to_rep set to -2
#             self.linear_cond_to_rep = init_lecun_normal(self.linear_cond_to_rep)
#             self.linear_cond_to_rep.bias.data.fill_(-2)
        
#         # query/key/value projection: Glorot uniform / Xavier uniform
#         nn.init.xavier_uniform_(self.to_query_rep.weight)
#         nn.init.xavier_uniform_(self.to_key_rep.weight)
#         nn.init.xavier_uniform_(self.to_value_rep.weight)

#         # zero bias for to_query_rep <- I don't know why only this layer has bias so I just set it to zero.
#         self.to_query_rep.bias.data.zero_()

#         # bias projection: normal distribution
#         self.to_bias = init_lecun_normal(self.to_bias)

#         # gate projection : zero initialization <- open half of the gate. I think it's not a good way.
#         nn.init.zeros_(self.to_gate.weight)

#         # output projection: zero initialization right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
#         nn.init.zeros_(self.to_out.weight)

#     def forward(self, single_rep, single_cond, pair_cond):
#         '''
#         Inputs:
#             - single_rep : Single token/atom representation, (B,A,L,d_single_rep) | L = L_token or L_atom
#             - single_cond : Single token/atom condition, (B,L,d_single_cond) -> It can be None
#             - pair_cond : Pair token/atom condition, (B,L,L,d_pair_cond) -> It's not always condition feature.
#         '''
#         B, A = single_rep.shape[0:2]
#         AB, L_atom = A*B, single_rep.shape[2]

#         single_cond = single_cond.unsqueeze(1).expand(-1,A,-1,-1) # (B,A,L,d_single_cond)

#         # # single_rep, single_cond : (B,A,L,d_single_rep) -> (B*A,L,d_single_rep)
#         # single_rep = single_rep.view(-1,single_rep.shape[-2],single_rep.shape[-1])
#         # single_cond = single_cond.view(-1,single_cond.shape[-2],single_cond.shape[-1])

#         if self.use_AdaLN:
#             assert single_cond is not None
#             single_rep = self.layer_norm_single_rep(single_rep, single_cond) # (B,A,L,d_single_rep)
        
#         else :
#             single_rep = self.layer_norm_single_rep(single_rep)

#         # get QKV for single_rep
#         query = self.to_query_rep(single_rep) # (B,A,L,d_single_rep)
#         key = self.to_key_rep(single_rep) # (B,A,L,d_single_rep)
#         value = self.to_value_rep(single_rep) # (B,A,L,d_single_rep)

#         # RMS normalization
#         query = self.query_RMS_norm(query)
#         key = self.key_RMS_norm(key)

#         # get bias using pair_cond
#         pair_cond = self.layer_norm_pair_cond(pair_cond)
#         pair_bias = self.to_bias(pair_cond) # (B,L,L,N_head)

#         # get gate using single_rep
#         gate = self.to_gate(single_rep).unsqueeze(-1) # (B,A,L,N_head,1)
        
#         # use deepspeed algorithm
#         query = query.view(B,A,L_atom,self.N_head,self.dim_head) # (B,A,L,N_head,dim_head)
#         key = key.view(B,A,L_atom,self.N_head,self.dim_head) # (B,A,L,N_head,dim_head)
#         value = value.view(B,A,L_atom,self.N_head,self.dim_head) # (B,A,L,N_head,dim_head)

#         res_mask = generate_res_mask(B,A,L_atom,query.device) # (B,A,1,1,L)
#         pair_bias = pair_bias.permute(0,3,1,2).unsqueeze(0) # (1,1,N_head,L,L)
        
#         query, key, value, pair_bias = query.half(), key.half(), value.half(), pair_bias.half()
        
#         # for debugging

#         output = DS4Sci_EvoformerAttention(query,key,value,[res_mask,pair_bias]) # (B,A,L,N_head,dim_head)
#         output = output.float()

#         output = sigmoid_gate(gate, output) # (B,A,L,N_head,dim_head)
#         output = output.view(B,A,L_atom,self.N_head*self.dim_head)
#         output = self.to_out(output) # (B,A,L,d_single_rep)

#         # TODO

#         if self.use_AdaLN:
#             output = sigmoid_gate(self.linear_cond_to_rep(single_cond), output)

#         # # output : (A*B,L,d_single_rep) -> (A,B,L,d_single_rep)
#         # output = output.view(B,A,-1,output.shape[-1])

#         return output # (B,A,L,d_single_rep)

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

        self.reset_parameters()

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

class AttentionPairBiasWithMask(nn.Module):
    '''
    Algorithm 24, DiffusionAttention with pair bias and mask

    (PSK) 
    Even if beta(mask for local attention) is given, the memory complexity will be O(L_atom^2) because pseudocode just use -10^10 for masked region.
    In this reason, I split this algorithm to 1. AttentionPairBias and 2. AttnetionPairBiasWithMask.
    '''

    def __init__(self, d_single_rep, d_single_cond, d_pair_cond,use_AdaLN,N_head):
        super(AttentionPairBiasWithMask, self).__init__()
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

        self.to_query_rep = nn.Linear(d_single_rep, d_single_rep)
        self.to_key_rep = nn.Linear(d_single_rep, d_single_rep, bias=False)
        self.to_value_rep = nn.Linear(d_single_rep, d_single_rep, bias=False)

        self.layer_norm_pair_cond = nn.LayerNorm(d_pair_cond)
        self.to_bias = nn.Linear(d_pair_cond, N_head,bias=False)
        self.to_gate = nn.Linear(d_single_rep, N_head,bias=False)

        self.to_out = nn.Linear(d_single_rep, d_single_rep, bias=False)

        self.reset_parameters()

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

    def forward(self, single_rep, single_cond, pair_cond_neighbor, mask):
        '''
        Inputs:
            - single_rep : Single token/atom representation, (B,L,d_single_rep) | L = L_token or L_atom
            - single_cond : Single token/atom condition, (B,L,d_single_cond) | It can be None
            - pair_cond_neighbor : Pair token/atom condition, (B,L,K,d_pair_cond) | Not LxL because of memory issue. Always given K neighbors.
            - mask : Mask for local attention, (B,L,L), beta_ij
        
        (PSK) In AF3 paper, beta_ij is 0 or -10^10. In this implementation, I use mask for beta_ij(True or False).
        '''

        if self.use_AdaLN:
            assert single_cond is not None
            single_rep = self.layer_norm_single_rep(single_rep, single_cond) # (B,L,d_single_rep)
        
        else :
            single_rep = self.layer_norm_single_rep(single_rep)

        # Get neighbor using mask | mask -> idx, (B,L,L) -> (B,L,K) where K is the number of neighbors
        K = mask.sum(dim=-1).max().item()  # Max number of neighbors
        K = int(K)
        neighbor_idx = torch.argsort(mask, dim=-1, descending=True) # (B,L,L)
        neighbor_idx = neighbor_idx[:, :, :K] # (B,L,K)

        # get QKV for single_rep
        query = self.to_query_rep(single_rep) # (B,L,d_single_rep)
        key = self.to_key_rep(single_rep) # (B,L,d_single_rep)
        value = self.to_value_rep(single_rep) # (B,L,d_single_rep)

        # split heads
        B,L_atom,_ = query.shape
        query = query.view(B,L_atom,self.N_head,self.dim_head) # (B,L,N_head,dim_head)
        key = key.view(B,L_atom,self.N_head,self.dim_head) # (B,L,N_head,dim_head)
        value = value.view(B,L_atom,self.N_head,self.dim_head) # (B,L,N_head,dim_head)

        # get key neighbor and value neighbor
        key = key.unsqueeze(2).expand(B,L_atom,K,self.N_head,self.dim_head) # (B,L,K,N_head,dim_head)
        value = value.unsqueeze(2).expand(B,L_atom,K,self.N_head,self.dim_head) # (B,L,K,N_head,dim_head
        neighbor_expanded = neighbor_idx[:,:,:,None,None].expand(B,L_atom,K,self.N_head,self.dim_head) # (B,L,K,N_head,dim_head)

        key_neighbor = torch.gather(key, 1, neighbor_expanded) # (B,L,K,N_head,dim_head)
        value_neighbor = torch.gather(value, 1, neighbor_expanded) # (B,L,K,N_head,dim_head)        
        breakpoint()

        # get bias using pair_cond
        pair_cond = self.layer_norm_pair_cond(pair_cond_neighbor) # (B,L,K,d_pair_cond)
        pair_bias = self.to_bias(pair_cond) # (B,L,K,N_head)

        # get gate using single_rep
        gate = self.to_gate(single_rep).unsqueeze(-1) # (B,L,N_head)

        # get attention
        attn = torch.einsum('bihd,bijhd->bijh',query,key_neighbor) # (B,L,K,N_head)
        attn = 1/(self.dim_head**0.5) * attn + pair_bias
        attn = F.softmax(attn,dim=2) # (B,L,K,N_head)

        # get output
        value = torch.einsum('bijh,bijhd->bihd',attn,value_neighbor) # (B,L,N_head,dim_head)
        value = sigmoid_gate(gate,value) # (B,L,N_head,dim_head)
        value = value.view(B,L_atom,self.d_single_rep) # (B,L,d_single_rep)
        output = self.to_out(value) # (B,L,d_single_rep)

        if self.use_AdaLN:
            output = nn.Sigmoid()(self.linear_cond_to_rep(single_cond)) * output

        return output
  
class AllAtomAttention(nn.Module):
    def __init__(self,d_atom_single=128, N_head=4,hidden_dim=32):
        super(AllAtomAttention, self).__init__()
        self.N_head = N_head
        self.dim_head = hidden_dim
        self.to_query = nn.Linear(d_atom_single, N_head*hidden_dim, bias=False)
        self.to_key = nn.Linear(d_atom_single, N_head*hidden_dim, bias=False)
        self.to_value = nn.Linear(d_atom_single, N_head*hidden_dim, bias=False)
        self.to_out = nn.Linear(N_head*hidden_dim, d_atom_single)
        self.scaling = 1/math.sqrt(hidden_dim)
        self.reset_parameters()

    def reset_parameters(self):
        # query/key/value projection: Glorot uniform / Xavier uniform
        nn.init.xavier_uniform_(self.to_query.weight)
        nn.init.xavier_uniform_(self.to_key.weight)
        nn.init.xavier_uniform_(self.to_value.weight)

        # output projection: zero initialization right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.to_out.weight)

    def forward(self, atom_single):
        '''
        Inputs:
            - atom_single : Atom representation, (A,B,L_atom,N_atom,d_atom_single)
        '''
        A,B,L_atom,N_atom,_ = atom_single.shape
        atom_single = atom_single.view(A,B,L_atom*N_atom,-1) # (A,B,L_atom*N_atom,d_atom_single)
        # get QKV for atom_single
        query = self.to_query(atom_single) # (A,B,L_atom*N_atom,N_head*hidden_dim)
        key = self.to_key(atom_single) # (A,B,L_atom*N_atom,N_head*hidden_dim)
        value = self.to_value(atom_single) # (A,B,L_atom*N_atom,N_head*hidden_dim)

        # split
        query = query.view(A,B,L_atom*N_atom,self.N_head,self.dim_head) # (A,B,L_atom*N_atom,N_head,dim_head)
        key = key.view(A,B,L_atom*N_atom,self.N_head,self.dim_head) # (A,B,L_atom*N_atom,N_head,dim_head)
        value = value.view(A,B,L_atom*N_atom,self.N_head,self.dim_head) # (A,B,L_atom*N_atom,N_head,dim_head)

        # get attention
        attn = torch.einsum('abnhd,abmhd->abnmh',query,key) # (A,B,L_atom*N_atom,L_atom*N_atom,N_head)
        attn = attn * self.scaling
        attn = F.softmax(attn,dim=-2) # (A,B,L_atom*N_atom,L_atom*N_atom,N_head)

        # get output
        output = torch.einsum('abnmh,abmhd->abnhd',attn,value) # (A,B,L_atom*N_atom,N_head,dim_head)
        output = output.reshape(A,B,L_atom*N_atom,-1) # (A,B,L_atom*N_atom,d_atom_single)

        output = self.to_out(output) # (A,B,L_atom*N_atom,d_atom_single)
        output = output.reshape(A,B,L_atom,N_atom,-1) # (A,B,L_atom,N_atom,d_atom_single)

        return output

class Transition(nn.Module):
    '''
    Algorithm 11, Transition
    '''
    def __init__(self, dim, n=4):
        super(Transition, self).__init__()
        self.layer_norm = nn.LayerNorm(dim)
        self.expand_a = nn.Linear(dim, dim*n, bias=False)
        self.expand_b = nn.Linear(dim, dim*n, bias=False)
        self.squeeze = nn.Linear(dim*n, dim, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        # expand_a, expand_b : normal distribution
        self.expand_a = init_lecun_normal(self.expand_a)
        self.expand_b = init_lecun_normal(self.expand_b)

        # squeeze : zero initialization right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.squeeze.weight)

    def forward(self, x):
        '''
        Inputs:
            - x : Input tensor, (B,L,dim)
        Outputs:
            - x : Output tensor, (B,L,dim)
        '''
        x = self.layer_norm(x) # (B,L,dim)
        a = self.expand_a(x) # (B,L,dim*n)
        b = self.expand_b(x) # (B,L,dim*n)
        x = swish(a,b) # (B,L,dim*n)
        x = self.squeeze(x) # (B,L,dim)
        return x
    
class ConditionedTransitionBlock(nn.Module):
    '''
    Algorithm 25, Conditioned Transition Block

    20240808 (PSK) : I don't use sigmoid gating and bias because I want AdaptiveLayerNorm(x,cond=0) = LayerNorm(x)
    '''
    def __init__(self, d_rep, d_cond, n_expand=2):
        super(ConditionedTransitionBlock, self).__init__()
        self.adaptive_layer_norm = AdaptiveLayerNorm(d_rep=d_rep, d_cond = d_cond)
        self.linear_rep_expand_1 = nn.Linear(d_rep, d_rep*n_expand, bias=False)
        self.linear_rep_expand_2 = nn.Linear(d_rep, d_rep*n_expand, bias=False)
        self.linear_rep_squeeze_3 = nn.Linear(d_rep*n_expand, d_rep, bias=False)
        self.linear_rep_to_cond = nn.Linear(d_cond, d_rep, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        # linear_rep_to_cond : zero initialization
        nn.init.zeros_(self.linear_rep_to_cond.weight)
        
        # linear_rep_expand1, 2 : normal distribution
        self.linear_rep_expand_1 = init_lecun_normal(self.linear_rep_expand_1)
        self.linear_rep_expand_2 = init_lecun_normal(self.linear_rep_expand_2)

        # linear_rep_squeeze_3 : zero initialization right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.linear_rep_squeeze_3.weight)

    def forward(self, rep, cond):
        '''
        Inputs:
            - rep : representation, (B,...,d_rep)
            - cond : condition, (B,...,d_cond)
        '''
        rep = self.adaptive_layer_norm(rep, cond) # (B,...,d_rep)
        rep_expand1 = self.linear_rep_expand_1(rep) # (B,...,d_rep*n_expand)
        rep_expand2 = self.linear_rep_expand_2(rep) # (B,...,d_rep*n_expand)
        rep = swish(rep_expand1, rep_expand2) # (B,...,d_rep*n_expand)
        rep = self.linear_rep_squeeze_3(rep) # (B,...,d_rep)
        rep = (1+self.linear_rep_to_cond(cond)) * rep # (B,...,d_rep)
        return rep

class CustomLayerNorm(nn.Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super(CustomLayerNorm, self).__init__()
        self.layer_norm = nn.LayerNorm(normalized_shape, eps, elementwise_affine=True)
        # Disable the offset (bias) by setting it to zero and detaching it from the computation graph
        self.layer_norm.bias.data.zero_()
        self.layer_norm.bias.requires_grad = False

    def forward(self, x):
        return self.layer_norm(x)

class AdaptiveLayerNorm(nn.Module):
    '''
    Algorithm 26, Adaptive LayerNorm
    20240808 (PSK) : I don't use sigmoid gating and bias because I want AdaptiveLayerNorm(x,cond=0) = LayerNorm(x) (ref. DiT)
    '''
    def __init__(self, d_rep, d_cond):
        super(AdaptiveLayerNorm, self).__init__()
        self.d_rep = d_rep # Dimension of representation
        self.d_cond = d_cond # Dimension of condition
        self.layer_norm_rep = nn.LayerNorm(d_rep, elementwise_affine=False) # LayerNorm with offset=False, scale=False
        self.layer_norm_cond = CustomLayerNorm(d_cond) # LayerNorm with offset=False
        self.linear1_cond = nn.Linear(d_cond, d_rep, bias=False)
        self.linear2_cond = nn.Linear(d_cond, d_rep, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        # linear1_cond, linear2_cond : zero initialization
        nn.init.zeros_(self.linear1_cond.weight)
        nn.init.zeros_(self.linear2_cond.weight)

        # # bias of linear1_cond set to -2 <- (PSK)
        # self.linear1_cond.bias.data.fill_(-2)

    def forward(self, rep, cond):
        '''
        Inputs :
            - rep : Representation, (B,...,d_rep)
            - cond : Condition, (B,...,d_cond)
        '''

        rep = self.layer_norm_rep(rep) # (B,...,d_rep)
        cond = self.layer_norm_cond(cond) # (B,...,d_cond)

        # rep = nn.Sigmoid()(self.linear1_cond(cond)) * rep + self.linear2_cond(cond) # (B,...,d_rep)
        rep = (1+self.linear1_cond(cond)) * rep + self.linear2_cond(cond) # (B,...,d_rep)
        return rep
    
class ConditionedOuterProjection(nn.Module):
    '''
    20240808 (PSK) : I don't use sigmoid gating and bias because I want ConditionedOuterProection(x,cond=0) = x
    '''
    def __init__(self, d_rep, d_cond):
        super(ConditionedOuterProjection, self).__init__()
        self.d_rep = d_rep # Dimension of representation
        self.d_cond = d_cond # Dimension of condition
        self.linear_cond = nn.Linear(d_cond, d_rep, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        # zero weight
        nn.init.zeros_(self.linear_cond.weight)
        
    def forward(self, rep, cond):
        '''
        Inputs :
            - rep : Representation, (B,...,d_rep)
            - cond : Condition, (B,...,d_cond)
        Outputs :
            - rep : Updated representation, (B,...,d_rep)
        '''

        rep = (1+self.linear_cond(cond)) * rep # (B,...,d_rep)
        return rep # (B,...,d_rep)

class TriangleMultiplication(nn.Module):
    '''
    Algorithm 12, 13 Triangular multiplicative update using “outgoing” edges
    '''
    def __init__(self, d_token_pair_cond=128, d_hidden=128, outgoing=True):
        super(TriangleMultiplication, self).__init__()
        self.layer_norm_token_pair = nn.LayerNorm(d_token_pair_cond)
        self.to_left = nn.Linear(d_token_pair_cond, d_hidden, bias=False)
        self.to_right = nn.Linear(d_token_pair_cond, d_hidden, bias=False)
        self.to_gate_left = nn.Linear(d_token_pair_cond, d_hidden, bias=False)
        self.to_gate_right = nn.Linear(d_token_pair_cond, d_hidden, bias=False)
        #
        self.to_gate_out = nn.Linear(d_token_pair_cond, d_token_pair_cond, bias=False)
        self.layer_norm_out = nn.LayerNorm(d_hidden)
        self.to_out = nn.Linear(d_hidden, d_token_pair_cond, bias=False)

        self.d_hidden = d_hidden

        self.outgoing = outgoing
        
        self.reset_parameter()

    def reset_parameter(self):
        # normal distribution for regular linear weights
        self.to_left = init_lecun_normal(self.to_left)
        self.to_right = init_lecun_normal(self.to_right)
        
        # gating: zero weights, one biases (mostly open gate at the begining)
        nn.init.zeros_(self.to_gate_left.weight)
        nn.init.zeros_(self.to_gate_right.weight)
        nn.init.zeros_(self.to_gate_out.weight)

        # to_out: right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.to_out.weight)
    
    def forward(self, token_pair_cond):
        '''
        Inputs:
            - token_pair_cond : Pair token condition, (B,L_token,L_token,d_token_pair_cond)
        Outputs:
            - out : Updated pair token condition, (B,L,L,d_token_pair_cond)
        '''

        token_pair_cond = self.layer_norm_token_pair(token_pair_cond)
        B,L = token_pair_cond.shape[:2]

        left = self.to_left(token_pair_cond) # (B, L, L, d_hidden)
        left_gate = self.to_gate_left(token_pair_cond)
        left = sigmoid_gate(left_gate, left) # (B, L, L, d_hidden)
    
        right = self.to_right(token_pair_cond) # (B, L, L, d_hidden)
        right_gate = self.to_gate_right(token_pair_cond)
        right = sigmoid_gate(right_gate, right) # (B, L, L, d_hidden)
    
        if self.outgoing:
            out = torch.einsum('bikd,bjkd->bijd', left, right/float(L))
        else:
            out = torch.einsum('bkid,bkjd->bijd', left, right/float(L))
        out = self.layer_norm_out(out)
        out = self.to_out(out)

        gate = self.to_gate_out(token_pair_cond) # (B,L,L,d_token_pair_cond)
        out = sigmoid_gate(gate, out)

        return out # (B,L,L,d_token_pair_cond)

class TriangleAttention(nn.Module):
    '''
    Algorithm 14, 15 Triangular gated self-attention around "starting" node & Triangular gated self-attention around "ending" node
    '''
    def __init__(self, d_token_pair_cond=128, d_hidden=32, N_head=4, starting=True):
        super(TriangleAttention, self).__init__()
        self.layer_norm_token_pair = nn.LayerNorm(d_token_pair_cond)

        self.d_hidden = d_hidden
        self.N_head = N_head

        self.to_query = nn.Linear(d_token_pair_cond, d_hidden * N_head, bias=False)
        self.to_key = nn.Linear(d_token_pair_cond, d_hidden * N_head, bias=False)
        self.to_value = nn.Linear(d_token_pair_cond, d_hidden * N_head, bias=False)
        self.to_bias = nn.Linear(d_token_pair_cond, N_head, bias=False)
        self.to_gate = nn.Linear(d_token_pair_cond, N_head, bias=False)
        self.to_out = nn.Linear(d_hidden * N_head, d_token_pair_cond, bias=False)

        self.starting = starting

        self.reset_parameters()

    def reset_parameters(self):
        # query/key/value projection: Glorot uniform / Xavier uniform
        nn.init.xavier_uniform_(self.to_query.weight)
        nn.init.xavier_uniform_(self.to_key.weight)
        nn.init.xavier_uniform_(self.to_value.weight)

        # bias: normal distribution
        self.to_bias = init_lecun_normal(self.to_bias)

        # gating: zero weights, zero biases (mostly open gate at the begining), PSK AF3 doesn't say about the initialization of the gate
        nn.init.zeros_(self.to_gate.weight)

        # to_out: right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.to_out.weight)

    def forward(self, token_pair_cond):
        '''
        Inputs:
            - token_pair_cond : Pair token condition, (B,L_token,L_token,d_token_pair_cond)
        Outputs:
            - out : Updated pair token condition, (B,L_token,L_token,d_token_pair_cond)
        '''

        token_pair_cond = self.layer_norm_token_pair(token_pair_cond)
        B,L = token_pair_cond.shape[:2]

        # get QKV
        query = self.to_query(token_pair_cond).view(B,L,L,self.N_head,self.d_hidden) # (B,L_token,L_token,N_head,d_hidden)
        key = self.to_key(token_pair_cond).view(B,L,L,self.N_head,self.d_hidden) # (B,L_token,L_token,N_head,d_hidden)
        value = self.to_value(token_pair_cond).view(B,L,L,self.N_head,self.d_hidden) # (B,L_token,L_token,N_head,d_hidden)

        # get bias and gate using pair_cond
        bias = self.to_bias(token_pair_cond) # (B,L_token,L_token,N_head)
        gate = self.to_gate(token_pair_cond).unsqueeze(-1) # (B,L_token,L_token,N_head)

        res_mask = generate_res_mask(B,L,L,query.device)
        bias = bias.permute(0,3,1,2).unsqueeze(1) # (B,1,N_head,L_token,L_token)

        
        query, key, value, bias = query.half(), key.half(), value.half(), bias.half()

        if self.starting :
            out = DS4Sci_EvoformerAttention(query,key,value,[res_mask,bias]) # (B,L_token,L_token,N_head,d_hidden)
            out = out.float()
            out = sigmoid_gate(gate, out) # (B,L_token,L_token,N_head,d_hidden)
        else :
            query = query.transpose(1,2)
            key = key.transpose(1,2)
            value = value.transpose(1,2)
            bias = bias.transpose(-1,-2)
            out = DS4Sci_EvoformerAttention(query,key,value,[res_mask,bias]) # (B,L_token,L_token,N_head,d_hidden)
            out = out.float()
            out = out.transpose(1,2) # (B,L_token,L_token,N_head,d_hidden)
            out = sigmoid_gate(gate, out) # (B,L_token,L_token,N_head,d_hidden)
        
        # # for test
        # with torch.no_grad():
        #     q_mean = query.abs().mean()
        #     k_mean = key.abs().mean()
        #     v_mean = value.abs().mean()
        #     pb_mean = bias.abs().mean()
        #     o_mean = out.abs().mean()
        #     tot = q_mean + k_mean + v_mean + pb_mean + o_mean
        #     if tot > 0:
        #         print(f"Triangle attention abs.mean | Q : {q_mean}, K : {k_mean}, V : {v_mean}, PB : {pb_mean}, O : {o_mean}")
        # concat heads
        out = out.view(B,L,L,self.N_head*self.d_hidden) # (B,L_token,L_token,N_head*d_hidden)
        out = self.to_out(out) # (B,L_token,L_token,d_token_pair_cond)

        return out
    

class ConditionedTriangleMultiplication(nn.Module):
    '''
    Algorithm 12, 13 Triangular multiplicative update using “outgoing” edges
    '''
    def __init__(self, d_token_pair=128, d_token_pair_cond=128, d_hidden=128, outgoing=True):
        super(ConditionedTriangleMultiplication, self).__init__()
        self.layer_norm_token_pair = AdaptiveLayerNorm(d_token_pair, d_token_pair_cond)
        self.to_left = nn.Linear(d_token_pair, d_hidden, bias=False)
        self.to_right = nn.Linear(d_token_pair, d_hidden, bias=False)
        self.to_gate_left = nn.Linear(d_token_pair, d_hidden, bias=False)
        self.to_gate_right = nn.Linear(d_token_pair, d_hidden, bias=False)
        
        self.to_gate_out = nn.Linear(d_token_pair, d_token_pair, bias=False)
        self.layer_norm_out = nn.LayerNorm(d_hidden)
        self.to_out = nn.Linear(d_hidden, d_token_pair, bias=False)

        self.conditioned_outer_projection = ConditionedOuterProjection(d_token_pair, d_token_pair_cond)

        self.d_hidden = d_hidden

        self.outgoing = outgoing
        
        self.reset_parameter()

    def reset_parameter(self):
        # normal distribution for regular linear weights
        self.to_left = init_lecun_normal(self.to_left)
        self.to_right = init_lecun_normal(self.to_right)
        
        # gating: zero weights, one biases (mostly open gate at the begining)
        nn.init.zeros_(self.to_gate_left.weight)
        nn.init.zeros_(self.to_gate_right.weight)
        nn.init.zeros_(self.to_gate_out.weight)

        # to_out: right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.to_out.weight)
    
    def forward(self, token_pair, token_pair_cond):
        '''
        Inputs:
            - token_pair : Pair token, (B,L,L,d_token_pair)
            - token_pair_cond : Pair token condition, (B,L_token,L_token,d_token_pair_cond)
        Outputs:
            - out : Updated token pair, (B,L,L,d_token_pair)
        '''

        token_pair = self.layer_norm_token_pair(token_pair, token_pair_cond)
        B,L = token_pair.shape[:2]

        left = self.to_left(token_pair) # (B, L, L, d_hidden)
        left_gate = self.to_gate_left(token_pair)
        left = sigmoid_gate(left_gate, left) # (B, L, L, d_hidden)
    
        right = self.to_right(token_pair) # (B, L, L, d_hidden)
        right_gate = self.to_gate_right(token_pair)
        right = sigmoid_gate(right_gate, right) # (B, L, L, d_hidden)
    
        if self.outgoing:
            out = torch.einsum('bikd,bjkd->bijd', left, right/float(L))
        else:
            out = torch.einsum('bkid,bkjd->bijd', left, right/float(L))
        out = self.layer_norm_out(out)
        out = self.to_out(out)

        gate = self.to_gate_out(token_pair) # (B,L,L,d_token_pair)
        out = sigmoid_gate(gate, out) 

        out = self.conditioned_outer_projection(out, token_pair_cond) # (B,L,L,d_token_pair)

        return out # (B,L,L,d_token_pair)

class ConditionedTriangleAttention(nn.Module):
    '''
    Algorithm 14, 15 Triangular gated self-attention around "starting" node & Triangular gated self-attention around "ending" node
    '''
    def __init__(self, d_token_pair=128, d_token_pair_cond=128, d_hidden=32, N_head=4, starting=True):
        super(ConditionedTriangleAttention, self).__init__()
        self.layer_norm_token_pair = AdaptiveLayerNorm(d_token_pair, d_token_pair_cond)

        self.d_hidden = d_hidden
        self.N_head = N_head

        self.to_query = nn.Linear(d_token_pair, d_hidden * N_head, bias=False)
        self.to_key = nn.Linear(d_token_pair, d_hidden * N_head, bias=False)
        self.to_value = nn.Linear(d_token_pair, d_hidden * N_head, bias=False)
        self.to_bias = nn.Linear(d_token_pair, N_head, bias=False)
        self.to_gate = nn.Linear(d_token_pair, N_head, bias=False)
        self.to_out = nn.Linear(d_hidden * N_head, d_token_pair, bias=False)

        self.conditioned_outer_projection = ConditionedOuterProjection(d_token_pair, d_token_pair_cond)

        self.starting = starting

        self.reset_parameters()

    def reset_parameters(self):
        # query/key/value projection: Glorot uniform / Xavier uniform
        nn.init.xavier_uniform_(self.to_query.weight)
        nn.init.xavier_uniform_(self.to_key.weight)
        nn.init.xavier_uniform_(self.to_value.weight)

        # bias: normal distribution
        self.to_bias = init_lecun_normal(self.to_bias)

        # gating: zero weights, zero biases (mostly open gate at the begining), PSK AF3 doesn't say about the initialization of the gate
        nn.init.zeros_(self.to_gate.weight)

        # to_out: right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.to_out.weight)

    def forward(self, toekn_pair, token_pair_cond):
        '''
        Inputs:
            - token_pair : Pair token, (B,L_token,L_token,d_token_pair)
            - token_pair_cond : Pair token condition, (B,L_token,L_token,d_token_pair_cond)
        Outputs:
            - out : Updated pair token condition, (B,L_token,L_token,d_token_pair)
        '''

        toekn_pair = self.layer_norm_token_pair(toekn_pair, token_pair_cond)
        B,L = toekn_pair.shape[:2]

        # get QKV
        query = self.to_query(toekn_pair).view(B,L,L,self.N_head,self.d_hidden) # (B,L_token,L_token,N_head,d_hidden)
        key = self.to_key(toekn_pair).view(B,L,L,self.N_head,self.d_hidden) # (B,L_token,L_token,N_head,d_hidden)
        value = self.to_value(toekn_pair).view(B,L,L,self.N_head,self.d_hidden) # (B,L_token,L_token,N_head,d_hidden)

        # get bias and gate using pair_cond
        bias = self.to_bias(toekn_pair) # (B,L_token,L_token,N_head)
        gate = self.to_gate(toekn_pair).unsqueeze(-1) # (B,L_token,L_token,N_head)

        res_mask = generate_res_mask(B,L,L,query.device)
        bias = bias.permute(0,3,1,2).unsqueeze(1) # (B,1,N_head,L_token,L_token)

        query, key, value, bias = query.half(), key.half(), value.half(), bias.half()

        if self.starting :
            out = DS4Sci_EvoformerAttention(query,key,value,[res_mask,bias]) # (B,L_token,L_token,N_head,d_hidden)
            out = out.float()
            out = sigmoid_gate(gate, out) # (B,L_token,L_token,N_head,d_hidden)
        else :
            query = query.transpose(1,2)
            key = key.transpose(1,2)
            value = value.transpose(1,2)
            bias = bias.transpose(-1,-2)
            out = DS4Sci_EvoformerAttention(query,key,value,[res_mask,bias]) # (B,L_token,L_token,N_head,d_hidden)
            out = out.float()
            out = out.transpose(1,2) # (B,L_token,L_token,N_head,d_hidden)
            out = sigmoid_gate(gate, out) # (B,L_token,L_token,N_head,d_hidden)
        
        # concat heads
        out = out.view(B,L,L,self.N_head*self.d_hidden) # (B,L_token,L_token,N_head*d_hidden)
        out = self.to_out(out) # (B,L_token,L_token,d_token_pair)

        # conditioned outer projection
        out = self.conditioned_outer_projection(out, token_pair_cond) # (B,L_token,L_token,d_token_pair)

        return out
    

class OuterProductMean(nn.Module):
    '''
    Algorithm 9, Outer product mean
    '''
    def __init__(self, d_msa_hidden=64,d_hidden=32,d_token_pair_cond=128):
        super(OuterProductMean, self).__init__()
        self.layer_norm_msa = nn.LayerNorm(d_msa_hidden)
        self.to_left = nn.Linear(d_msa_hidden, d_hidden, bias=False)
        self.to_right = nn.Linear(d_msa_hidden, d_hidden, bias=False)
        self.to_out = nn.Linear(d_hidden*d_hidden, d_token_pair_cond, bias=True)

        self.reset_parameters()

    def reset_parameters(self):
        self.to_left = init_lecun_normal(self.to_left)
        self.to_right = init_lecun_normal(self.to_right)

        # to_out : zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

    def forward(self, msa):
        '''
        Inputs:
            - msa : MSA features, (B,N,L_token,d_msa_hidden)
        Outputs:
            - pair : Pair features, (B,L_token,L_token,d_token_pair_cond)
        '''
        B, N, L = msa.shape[:3]
        msa = self.layer_norm_msa(msa) # (B,N,L_token,d_msa_hidden)

        left = self.to_left(msa) # (B,N,L_token,d_hidden)
        right = self.to_right(msa) # (B,N,L_token,d_hidden)

        out = torch.einsum('bnid,bnje->bijde', left, right) # (B,L_token,L_token,d_hidden,d_hidden)
        out = 1/N * out # (B,L_token,L_token,d_hidden,d_hidden)
        out = out.reshape(B,L,L,-1) # (B,L_token,L_token,d_hidden*d_hidden)

        pair = self.to_out(out) # (B,L_token,L_token,d_token_pair_cond)

        return pair # (B,L_token,L_token,d_token_pair_cond)



class MSAPairWeigthedAveraging(nn.Module):
    '''
    Algorithm 10, MSA pair weighted averaging with gating
    '''
    def __init__(self, d_msa_hidden=64, d_token_pair_cond=128,d_hidden=32,N_head=8):
        super(MSAPairWeigthedAveraging, self).__init__()

        self.d_hidden = d_hidden
        self.N_head = N_head
        self.layer_norm_msa = nn.LayerNorm(d_msa_hidden)
        self.layer_norm_pair = nn.LayerNorm(d_token_pair_cond)

        self.to_value = nn.Linear(d_msa_hidden, d_hidden * N_head, bias=False)
        self.to_bias = nn.Linear(d_token_pair_cond, N_head, bias=False)
        self.to_gate = nn.Linear(d_msa_hidden, d_hidden*N_head, bias=False)

        self.to_out = nn.Linear(d_hidden*N_head, d_msa_hidden, bias=False)

        self.reset_parameters() # TODO

    def reset_parameters(self):
        # value projection: Glorot uniform / Xavier uniform
        nn.init.xavier_uniform_(self.to_value.weight)

        # bias: normal distribution
        self.to_bias = init_lecun_normal(self.to_bias)

        # gate: zero weights <- (PSK)
        nn.init.zeros_(self.to_gate.weight)

        # to_out: right before residual connection: zero initialize -- to make it sure residual operation is same to the Identity at the begining
        nn.init.zeros_(self.to_out.weight)

    def forward(self, msa, token_pair_cond):
        '''
        Inputs:
            - msa : MSA features, (B,N,L_token,d_msa_hidden)
            - token_pair_cond : Pair features, (B,L_token,L_token,d_token_pair_cond)
        Outputs:
            - msa : MSA features, (B,N,L_token,d_msa_hidden)
        '''
        B, N, L = msa.shape[:3]
        # layer norm
        msa = self.layer_norm_msa(msa) # (B,N,L_token,d_msa_hidden)
        token_pair_cond = self.layer_norm_pair(token_pair_cond) # (B,L_token,L_token,d_token_pair_cond)

        # value, bias, gate
        value = self.to_value(msa) # (B,N,L_token,d_hidden*N_head)
        value = value.view(B,N,L,self.N_head,self.d_hidden) # (B,N,L_token,N_head,d_hidden)
        bias = self.to_bias(token_pair_cond) # (B,L_token,L_token,N_head)
        gate = self.to_gate(msa) # (B,N,L_token,d_hidden*N_head)


        if True :
            # weight
            weight = F.softmax(bias, dim=2) # (B,L_token,L_token,N_head)

            # out
            out = torch.einsum('bijh,bnjhd->bnihd', weight, value) # (B,N,L_token,N_head,d_hidden)
            out = out.reshape(B,N,L,-1) # (B,N,L_token,d_hidden*N_head)
            out = sigmoid_gate(gate, out) # (B,N,L_token,N_head,d_hidden)
        else :
            # triton kernel
            value = value.view(B,N,L,self.N_head,self.d_hidden) # (B,N,L_token,N_head,d_hidden)
            gate = gate.view(B,N,L,self.N_head,self.d_hidden) # (B,N,L_token,N_head,d_hidden)
            out = MSAWeightedAveragingFused(value, bias, gate) # (B,N,L_token,N_head,d_hidden)
        out = self.to_out(out) # (B,N,L_token,d_msa_hidden)

        return out

if __name__ == "__main__":
    # Test code
    # 1. AtomAttentionEncoder

    B = 1
    L_atom=8
    L_token=4
    K = 2

    d_token_single_inputs = 512
    d_token_single_rep = 768
    d_token_single_cond = 384
    d_token_pair_cond = 128
    d_atom_single = 128
    d_atom_pair = 192
    d_msa_input = 128

    xyz = torch.randn(B,L_atom,3)
    dist_map = torch.cdist(xyz,xyz) # (B,L_atom,L_atom)

    neighbor_atom_idx = torch.argsort(dist_map,dim=-1,descending=False) # (B,L_atom,L_atom)
    neighbor_atom_idx = neighbor_atom_idx[:,:,:K] # (B,L_atom,K)

    mask = torch.zeros(B,L_atom,L_atom)
    # Using neighbor_atom_idx, make mask without for loop
    mask = mask.scatter(2,neighbor_atom_idx,1) # (B,L_atom,L_atom)
    
    # dummy input
    feat_dicts = {
        'ref_pos': torch.randn(B,L_atom,3),
        'ref_charge': torch.randn(B,L_atom,1),
        'ref_mask': torch.randn(B,L_atom,1),
        'ref_element': torch.randn(B,L_atom,128),
        'ref_name_chars': torch.randn(B,L_atom,4,64),
        'ref_space_uid': torch.randint(0,128,(B,L_atom))
    }

    tok_idx = torch.randint(0,L_token,(B,L_atom))

    atom_noisy_structure = torch.randn(B,L_atom,3)
    time = torch.randn(B)
    token_msa = torch.randn(B,16,L_token,128)
    token_single_inputs = torch.randn(B,L_token,d_token_single_inputs)
    token_single_cond = torch.randn(B,L_token,d_token_single_cond)
    token_pair_cond = torch.randn(B,L_token,L_token,d_token_pair_cond)

    atom_single_rep_skip = torch.randn(B,L_atom,d_atom_single)
    atom_single_cond_skip = torch.randn(B,L_atom,d_atom_single)
    atom_pair_cond_skip = torch.randn(B,L_atom,K,d_atom_pair)

