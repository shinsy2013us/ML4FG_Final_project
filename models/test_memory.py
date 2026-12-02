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

class PairformerBlock(nn.Module):
    '''
    Algorithm 17, Block for Pairformer stack
    '''
    def __init__(self, d_token_single_cond=384, d_token_pair_cond=512, d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                 N_head_in_tri_attention=4,N_head_attention=16,p_drop=0.25, use_single_cond=False):
        super(PairformerBlock, self).__init__()

        self.drop_row = Dropout(broadcast_dim=1, p_drop=p_drop)
        self.drop_col = Dropout(broadcast_dim=2, p_drop=p_drop)

        self.triangle_multiplication_outgoing = TriangleMultiplication(d_token_pair_cond=d_token_pair_cond,
                                                             d_hidden=d_hidden_tri_multi, outgoing=True)
        self.triangle_multiplication_incoming = TriangleMultiplication(d_token_pair_cond=d_token_pair_cond,
                                                                d_hidden=d_hidden_tri_multi, outgoing=False)
        self.triangle_attention_starting = TriangleAttention(d_token_pair_cond=d_token_pair_cond,
                                                   d_hidden=d_hidden_tri_attention,
                                                   N_head=N_head_in_tri_attention,
                                                   starting=True)
        self.triangle_attention_ending = TriangleAttention(d_token_pair_cond=d_token_pair_cond,
                                                    d_hidden=d_hidden_tri_attention,
                                                    N_head=N_head_in_tri_attention,
                                                    starting=False)
        self.transition_pair = Transition(dim=d_token_pair_cond)
        if use_single_cond:
            self.token_pair_to_token_single_cond = AttentionPairBias(d_single_rep=d_token_single_cond,
                                                                        d_single_cond=None,
                                                                        d_pair_cond=d_token_pair_cond,
                                                                        N_head=N_head_attention,
                                                                        use_AdaLN = False)
            self.transition_single = Transition(dim=d_token_single_cond)

        self.use_single_cond = use_single_cond

    def forward(self, token_single_cond, token_pair_cond):
        '''
        Inputs :
            - token_single_cond : Single token level features , (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        Outputs :
            - token_single_cond : Single token level features, (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        '''

        token_pair_cond = token_pair_cond + self.drop_row(self.triangle_multiplication_outgoing(token_pair_cond)) # (B,L_token,L_token,d_token_pair_cond)
        token_pair_cond = token_pair_cond + self.drop_row(self.triangle_multiplication_incoming(token_pair_cond)) # (B,L_token,L_token,d_token_pair_cond)
        token_pair_cond = token_pair_cond + self.drop_row(self.triangle_attention_starting(token_pair_cond)) # (B,L_token,L_token,d_token_pair_cond)
        token_pair_cond = token_pair_cond + self.drop_col(self.triangle_attention_ending(token_pair_cond))

        token_pair_cond = token_pair_cond + self.transition_pair(token_pair_cond)
        if self.use_single_cond :
            token_single_cond = token_single_cond + self.token_pair_to_token_single_cond(token_single_cond, None, token_pair_cond) # (B,L_token,d_token_single_cond)
            token_single_cond = token_single_cond + self.transition_single(token_single_cond)

        return token_single_cond, token_pair_cond # (B,L_token,d_token_single_cond), (B,L_token,L_token,d_token_pair_cond)

class TriangleMultiplicationBlock(nn.Module):
    '''
    Algorithm 17, Block for Pairformer stack
    '''
    def __init__(self, d_token_single_cond=384, d_token_pair_cond=512, d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                 N_head_in_tri_attention=4,N_head_attention=16,p_drop=0.25, use_single_cond=False):
        super(TriangleMultiplicationBlock, self).__init__()

        self.drop_row = Dropout(broadcast_dim=1, p_drop=p_drop)
        self.drop_col = Dropout(broadcast_dim=2, p_drop=p_drop)

        self.triangle_multiplication_outgoing = TriangleMultiplication(d_token_pair_cond=d_token_pair_cond,
                                                             d_hidden=d_hidden_tri_multi, outgoing=True)
        self.triangle_multiplication_incoming = TriangleMultiplication(d_token_pair_cond=d_token_pair_cond,
                                                                d_hidden=d_hidden_tri_multi, outgoing=False)
        self.transition_pair = Transition(dim=d_token_pair_cond)
        if use_single_cond:
            self.token_pair_to_token_single_cond = AttentionPairBias(d_single_rep=d_token_single_cond,
                                                                        d_single_cond=None,
                                                                        d_pair_cond=d_token_pair_cond,
                                                                        N_head=N_head_attention,
                                                                        use_AdaLN = False)
            self.transition_single = Transition(dim=d_token_single_cond)

        self.use_single_cond = use_single_cond

    def forward(self, token_single_cond, token_pair_cond):
        '''
        Inputs :
            - token_single_cond : Single token level features , (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        Outputs :
            - token_single_cond : Single token level features, (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        '''

        token_pair_cond = token_pair_cond + self.drop_row(self.triangle_multiplication_outgoing(token_pair_cond)) # (B,L_token,L_token,d_token_pair_cond)
        token_pair_cond = token_pair_cond + self.drop_row(self.triangle_multiplication_incoming(token_pair_cond)) # (B,L_token,L_token,d_token_pair_cond)

        # token_pair_cond = token_pair_cond + self.transition_pair(token_pair_cond)
        if self.use_single_cond :
            token_single_cond = token_single_cond + self.token_pair_to_token_single_cond(token_single_cond, None, token_pair_cond) # (B,L_token,d_token_single_cond)
            token_single_cond = token_single_cond + self.transition_single(token_single_cond)

        return token_single_cond, token_pair_cond # (B,L_token,d_token_single_cond), (B,L_token,L_token,d_token_pair_cond)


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

    def forward(self, single_rep, pair_cond):
        '''
        Inputs:
            - single_rep : Single token/atom representation, (A,B,L,d_single_rep) | L = L_token or L_atom
            - single_cond : Single token/atom condition, (B,L,d_single_cond) -> It can be None
            - pair_cond : Pair token/atom condition, (B,L,L,d_pair_cond) -> It's not always condition feature.
        '''
        A,B = single_rep.shape[0:2]
        AB, L_atom = A*B, single_rep.shape[2]


        # single_rep, single_cond : (A,B,L,d_single_rep) -> (A*B,L,d_single_rep)
        single_rep = single_rep.view(-1,single_rep.shape[-2],single_rep.shape[-1])
        single_rep = self.layer_norm_single_rep(single_rep)

        # get QKV for single_rep
        query = self.to_query_rep(single_rep) # (A*B,L,d_single_rep)
        key = self.to_key_rep(single_rep) # (A*B,L,d_single_rep)
        value = self.to_value_rep(single_rep) # (A*B,L,d_single_rep)

        # get bias using pair_cond
        pair_cond = self.layer_norm_pair_cond(pair_cond)
        pair_bias = self.to_bias(pair_cond) # (B,L,L,N_head)

        # get gate using single_rep
        gate = self.to_gate(single_rep).unsqueeze(-1) # (A*B,L,N_head,1)
        
        # use deepspeed algorithm
        query = query.view(A,B,L_atom,self.N_head,self.dim_head) # (A,B,L,N_head,dim_head)
        key = key.view(A,B,L_atom,self.N_head,self.dim_head) # (A,B,L,N_head,dim_head)
        value = value.view(A,B,L_atom,self.N_head,self.dim_head) # (A,B,L,N_head,dim_head)

        query, key, value = query.permute(1,0,2,3,4), key.permute(1,0,2,3,4), value.permute(1,0,2,3,4) # (B,A,L,N_head,dim_head)

        res_mask = generate_res_mask(B,A,L_atom,query.device) # (B,A,1,1,L)
        pair_bias = pair_bias.permute(0,3,1,2).unsqueeze(0) # (1,1,N_head,L,L)
        
        query, key, value, pair_bias = query.half(), key.half(), value.half(), pair_bias.half()
        output = DS4Sci_EvoformerAttention(query,key,value,[res_mask,pair_bias]) # (B,A,L,N_head,dim_head)
        output = output.float()
        output = output.permute(1,0,2,3,4) # (A,B,L,N_head,dim_head)
        output = output.view(AB,L_atom,self.N_head,self.dim_head) # (A*B,L,d_single_rep)
        output = sigmoid_gate(gate, output.squeeze(0)) # (A*B,L,N_head,dim_head)
        output = output.view(AB,L_atom,self.d_single_rep)
        output = self.to_out(output) # (A*B,L,d_single_rep)

        # TODO

        # output : (A*B,L,d_single_rep) -> (A,B,L,d_single_rep)
        output = output.view(A,B,-1,output.shape[-1])

        return output, None # (A,B,L,d_single_rep)




def test_gpu_memory(module_name:str, length:int):
    '''
    Test the GPU memory usage of a module
    '''
    if module_name == 'PairformerBlock':
        model = PairformerBlock()
    elif module_name == 'TriangleMultiplicationBlock':
        model = TriangleMultiplicationBlock()
    elif module_name == 'AttentionPairBiasAugmented':
        model = AttentionPairBiasAugmented(384, 384, 512, False, 16)
    model = model.cuda()
    model = model.train()

    # warm up
    for i in range(5):
        if module_name == 'AttentionPairBiasAugmented':
            token_single_cond = torch.randn(384, 1, length, 384, requires_grad=True).cuda()
            token_pair_cond = torch.randn(1, length, length, 512, requires_grad=True).cuda()
            token_single_cond, _ = model(token_single_cond, token_pair_cond)
            token_single_cond.sum().backward()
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
    for i in range(10):
        if module_name == 'AttentionPairBiasAugmented':
            token_single_cond = torch.randn(384, 1, length, 384, requires_grad=True).cuda()
            token_pair_cond = torch.randn(1, length, length, 512, requires_grad=True).cuda()
            token_single_cond, _ = model(token_single_cond, token_pair_cond)
            token_single_cond.sum().backward()
        else :
            token_single_cond = torch.randn(1, length, 384, requires_grad=True).cuda()
            token_pair_cond = torch.randn(1, length, length, 512, requires_grad=True).cuda()
            token_single_cond, token_pair_cond = model(token_single_cond, token_pair_cond)
            # backward
            token_single_cond.sum().backward()
            token_pair_cond.sum().backward()

    torch.cuda.empty_cache()
    print(f'{module_name} with length {length} peak memory: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB')

    return torch.cuda.max_memory_allocated() / 1024 ** 3

# test_gpu_memory('PairformerBlock', 192)
# test_gpu_memory('TriangleMultiplicationBlock', 192)
test_gpu_memory('AttentionPairBiasAugmented', 1024)