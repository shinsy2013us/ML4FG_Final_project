from torch import nn
from util import *
import torch.nn.functional as F
from deepspeed.ops.deepspeed4science import DS4Sci_EvoformerAttention

def generate_res_mask(B,N,L, device):
    # in deepspeed, res_mask is used as an input for masking valid residue where batch size is larger than 1 (maybe?)
    # in this version, batch size is fixed to 1 or have same q_len for all batches so just generating full of true tensor.
    return torch.ones((B,N,1,1,L),device=device).half()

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