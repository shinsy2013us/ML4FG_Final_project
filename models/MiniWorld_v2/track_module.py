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

'''
This module contains classes & functions for Encoder or Decoder. TODO
The codes are written based on the pseudo-code provided in AlphaFold3 paper.

Written by Sanggeun Park
'''

class MSAModuleBlock(nn.Module):
    '''
    Algirothm 8, Block for MSA module
    '''
    def __init__(self, d_msa_hidden=64, d_token_pair_cond=128,  d_hidden_tri_multi=128, d_hidden_tri_attention=32, d_hidden_MSA = 8,
                 N_head_in_tri_attention=4,N_head_attention=16,
                 p_drop_MSA=0.15,p_drop_pair=0.25,
                 is_last_block=False):
        super(MSAModuleBlock, self).__init__()

        self.drop_row_pair = Dropout(broadcast_dim=1, p_drop=p_drop_pair)
        self.drop_col_pair = Dropout(broadcast_dim=2, p_drop=p_drop_pair)

        self.outer_product_mean = OuterProductMean(d_msa_hidden=d_msa_hidden,
                                                   d_token_pair_cond=d_token_pair_cond,)

        self.is_last_block = is_last_block
        if not is_last_block:
            self.drop_row_msa = Dropout(broadcast_dim=1, p_drop=p_drop_MSA)
            self.msa_pair_weighted_averaging = MSAPairWeigthedAveraging(d_msa_hidden=d_msa_hidden,
                                                                        d_token_pair_cond=d_token_pair_cond,
                                                                        d_hidden=d_hidden_MSA, # In the pseudocode, default value is 32 but initialized as 8 wtf.. maybe a typo
                                                                        N_head=N_head_attention)
            
            self.msa_transition = Transition(dim=d_msa_hidden)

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
        self.pair_transition = Transition(dim=d_token_pair_cond)

    def forward(self, token_msa, token_pair_cond):
        '''
        Inputs :
            - token_msa : MSA features, (B,N,L_token,d_msa_hidden)
            - token_single_inputs : Single token level features from input feature embedders, (B,L_token,d_token_single_inputs)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        Outputs :
            - token_msa : MSA features, (B,N,L_token,d_msa_hidden)
            - token_single_inputs : Single token level features, (B,L_token,d_token_single_inputs)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        '''

        # MSA
        token_pair_cond = token_pair_cond + self.outer_product_mean(token_msa) # (B,L_token,L_token,d_token_pair_cond)

        if not self.is_last_block:
            token_msa = token_msa + self.drop_row_msa(self.msa_pair_weighted_averaging(token_msa, token_pair_cond)) # (B,N,L_token,d_msa_hidden)
            token_msa = token_msa + self.msa_transition(token_msa) # (B,N,L_token,d_msa_hidden)

        token_pair_cond = token_pair_cond + self.drop_row_pair(self.triangle_multiplication_outgoing(token_pair_cond))
        token_pair_cond = token_pair_cond + self.drop_row_pair(self.triangle_multiplication_incoming(token_pair_cond))
        token_pair_cond = token_pair_cond + self.drop_row_pair(self.triangle_attention_starting(token_pair_cond))
        token_pair_cond = token_pair_cond + self.drop_col_pair(self.triangle_attention_ending(token_pair_cond))

        token_pair_cond = token_pair_cond + self.pair_transition(token_pair_cond)

        return token_msa, token_pair_cond

class MSAModule(nn.Module):
    '''
    Algorithm 8, MSA module
    '''
    def __init__(self, d_msa_input=25, d_msa_hidden=64, d_token_single_inputs=768, d_token_pair_cond=128,  d_hidden_tri_multi=128, d_hidden_tri_attention=32, d_hidden_MSA = 8,
                 N_head_in_tri_attention=4,N_head_attention=16, N_block=4,
                 p_drop_MSA=0.15,p_drop_pair=0.25):
        super(MSAModule, self).__init__()

        self.linear_msa = nn.Linear(d_msa_input, d_msa_hidden, bias=False)
        self.linear_single_to_msa = nn.Linear(d_token_single_inputs, d_msa_hidden, bias=False)

        self.MSA_module_blocks = []
        for _ in range(N_block-1):
            self.MSA_module_blocks.append(MSAModuleBlock(d_msa_hidden=d_msa_hidden,
                                                         d_token_pair_cond=d_token_pair_cond,
                                                         d_hidden_tri_multi=d_hidden_tri_multi,
                                                         d_hidden_tri_attention=d_hidden_tri_attention,
                                                         d_hidden_MSA=d_hidden_MSA,
                                                         N_head_in_tri_attention=N_head_in_tri_attention,
                                                         N_head_attention=N_head_attention,
                                                         p_drop_MSA=p_drop_MSA,
                                                         p_drop_pair=p_drop_pair,
                                                         is_last_block=False))
            
        self.last_MSA_module_block = MSAModuleBlock(d_msa_hidden=d_msa_hidden,
                                                    d_token_pair_cond=d_token_pair_cond,
                                                    d_hidden_tri_multi=d_hidden_tri_multi,
                                                    d_hidden_tri_attention=d_hidden_tri_attention,
                                                    d_hidden_MSA=d_hidden_MSA,
                                                    N_head_in_tri_attention=N_head_in_tri_attention,
                                                    N_head_attention=N_head_attention,
                                                    p_drop_MSA=p_drop_MSA,
                                                    p_drop_pair=p_drop_pair,
                                                    is_last_block=True)
        
        self.MSA_module_blocks.append(self.last_MSA_module_block)
        
        self.MSA_module_blocks = nn.ModuleList(self.MSA_module_blocks)

        self.reset_parameters()

    def reset_parameters(self):
        # regular linear : normal distribution
        self.linear_msa = init_lecun_normal(self.linear_msa)

        # linear_single_to_msa : zero initialization right before residual connection
        nn.init.zeros_(self.linear_single_to_msa.weight)


    def forward(self, msa_dicts, token_pair_cond, token_single_inputs):
        '''
        Inputs :
            - msa_dicts : Dictionary contains MSA features
            - token_single_inputs : Single token level features from input feature embedders, (B,L_token,d_token_single_inputs)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        Outputs :
            - token_msa : MSA features, (B,N,L_token,d_msa_input)
            - token_single_inputs : Single token level features, (B,L_token,d_token_single_inputs)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        '''

        token_msa_sampled = msa_dicts['msa_sampled'] # (B,N,L_msa,d_msa_sampled=24)
        token_msa_zero_pos = msa_dicts['msa_zero_pos'] # (B,N,L_msa)
        token_msa = torch.concat([token_msa_sampled, token_msa_zero_pos.unsqueeze(-1)], dim=-1) # (B,N,L_msa,d_msa_input)

        token_msa = self.linear_msa(token_msa) # (B,N,L_token,d_msa_hidden)
        token_single_inputs = self.linear_single_to_msa(token_single_inputs) # (B,L_token,d_msa_hidden)
        token_msa = token_msa + token_single_inputs.unsqueeze(1) # (B,N,L_token,d_msa_hidden)

        for block in self.MSA_module_blocks:
            token_msa, token_pair_cond = block(token_msa, token_pair_cond)

        return token_pair_cond # (B,L_token,L_token,d_token_pair_cond)

class PairformerBlock(nn.Module):
    '''
    Algorithm 17, Block for Pairformer stack
    '''
    def __init__(self, d_token_single_cond=384, d_token_pair_cond=512, d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                 N_head_in_tri_attention=4,N_head_attention=16,p_drop=0.25, use_single_cond=True):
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

class Pairformer(nn.Module):
    '''
    Algorithm 17, Pairformer stack
    [Notice] At the paper, the token_single_cond is not used at pairformer in template embedder. So I add option 'use_single_cond' to use token_single_cond in pairformer.
    '''
    def __init__(self, d_token_single_cond=384, d_token_pair_cond=128, d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                 N_head_in_tri_attention=4,N_head_attention=16, N_block_pairformer=4, p_drop=0.25, use_single_cond = True,): # N_block in AF3 is 48, but I just set default value as 4 for memory issue
        super(Pairformer, self).__init__()
        pairformer_blocks = []
        self.N_block_pairformer = N_block_pairformer
        for _ in range(N_block_pairformer):
            pairformer_blocks.append(PairformerBlock(d_token_single_cond=d_token_single_cond,
                                                     d_token_pair_cond=d_token_pair_cond,
                                                     d_hidden_tri_multi=d_hidden_tri_multi,
                                                     d_hidden_tri_attention=d_hidden_tri_attention,
                                                     N_head_in_tri_attention=N_head_in_tri_attention,
                                                     N_head_attention=N_head_attention,
                                                     p_drop=p_drop,
                                                     use_single_cond=use_single_cond))
        self.pairformer_blocks = nn.ModuleList(pairformer_blocks)

    def forward(self, token_single_cond, token_pair_cond, use_checkpoint = False):
        '''
        Inputs :
            - token_single_cond : Single token level features from, (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair)
        Outputs :
            - token_single_cond : Single token level features, (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair)
        '''

        # for test
        use_checkpoint = False # don't use checkpoint for now

        for i_block in range(self.N_block_pairformer):
            if use_checkpoint : 
                token_single_cond, token_pair_cond = checkpoint.checkpoint(create_custom_forward(self.pairformer_blocks[i_block]), token_single_cond, token_pair_cond)
            else :
                token_single_cond, token_pair_cond = self.pairformer_blocks[i_block](token_single_cond, token_pair_cond)

        return token_single_cond, token_pair_cond # (B,L_token,d_token_single_cond), (B,L_token,L_token,d_token_pair)

class ConditionedPairformerBlock(nn.Module):
    '''
    Conditioning Pairformer block (No single update)
    '''
    def __init__(self, d_token_pair=128, d_token_pair_cond=128, 
                 d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                 N_head_in_tri_attention=4,p_drop=0.25):
        super(ConditionedPairformerBlock, self).__init__()

        self.drop_row = Dropout(broadcast_dim=1, p_drop=p_drop)
        self.drop_col = Dropout(broadcast_dim=2, p_drop=p_drop)

        self.triangle_multiplication_outgoing = ConditionedTriangleMultiplication(d_token_pair=d_token_pair, d_token_pair_cond=d_token_pair_cond,
                                                                                  d_hidden=d_hidden_tri_multi, outgoing=True)
        self.triangle_multiplication_incoming = ConditionedTriangleMultiplication(d_token_pair=d_token_pair, d_token_pair_cond=d_token_pair_cond,
                                                                                  d_hidden=d_hidden_tri_multi, outgoing=False)
        self.triangle_attention_starting = ConditionedTriangleAttention(d_token_pair=d_token_pair,
                                                             d_token_pair_cond=d_token_pair_cond,
                                                             d_hidden=d_hidden_tri_attention,
                                                             N_head=N_head_in_tri_attention,
                                                             starting=True)
        self.triangle_attention_ending = ConditionedTriangleAttention(d_token_pair=d_token_pair,
                                                             d_token_pair_cond=d_token_pair_cond,
                                                             d_hidden=d_hidden_tri_attention,
                                                             N_head=N_head_in_tri_attention,
                                                             starting=False)
        self.transition_pair = ConditionedTransitionBlock(d_rep=d_token_pair, d_cond=d_token_pair_cond)

    def forward(self, token_pair, token_pair_cond):
        '''
        Inputs :
            - token_single_cond : Single token level features , (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        Outputs :
            - token_single_cond : Single token level features, (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        '''

        token_pair = token_pair + self.drop_row(self.triangle_multiplication_outgoing(token_pair, token_pair_cond)) # (B,L_token,L_token,d_token_pair_cond)
        token_pair = token_pair + self.drop_row(self.triangle_multiplication_incoming(token_pair, token_pair_cond)) # (B,L_token,L_token,d_token_pair_cond)
        token_pair = token_pair + self.drop_row(self.triangle_attention_starting(token_pair, token_pair_cond)) # (B,L_token,L_token,d_token_pair_cond)
        token_pair = token_pair + self.drop_col(self.triangle_attention_ending(token_pair, token_pair_cond))

        token_pair = token_pair + self.transition_pair(token_pair, token_pair_cond)

        return token_pair # (B,L_token,L_token,d_token_pair)



class FlowBlock(nn.Module):
    def __init__(self, 
                 d_token_single = 512, d_token_pair = 128,
                 d_token_single_cond = 384, d_token_pair_cond = 128, 
                 d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                 N_head_in_tri_attention=4,N_head_attention=16, p_drop=0.25,
                 is_last_block=False):
        super(FlowBlock, self).__init__()

        self.attention_pair_bias = AttentionPairBiasAugmented(d_single_rep=d_token_single,
                                                        d_single_cond=d_token_single_cond,
                                                        d_pair_cond=d_token_pair,
                                                        N_head=N_head_attention,
                                                        use_AdaLN = True)
        

        self.pairformer = ConditionedPairformerBlock(d_token_pair = d_token_pair,
                                                     d_token_pair_cond=d_token_pair_cond,
                                                     d_hidden_tri_multi=d_hidden_tri_multi,
                                                     d_hidden_tri_attention=d_hidden_tri_attention,
                                                     N_head_in_tri_attention=N_head_in_tri_attention,
                                                     p_drop=p_drop)
        
        self.layer_norm_token_single = nn.LayerNorm(d_token_single)

        self.to_structure = nn.Linear(d_token_single, 3, bias=False)
        self.is_last_block = is_last_block
        self.reset_parameters()
        
    def centering(self, structure):
        # structure : (B, A, L_token, 3)
        B, A, L_token, _ = structure.size()
        return structure - structure.view(B, A, L_token,3).mean(dim=-2, keepdim=True).detach()

    def reset_parameters(self):
        # to_structure : zero initialization
        nn.init.zeros_(self.to_structure.weight)


    def forward(self, 
                noisy_structure, # (B, A, L_token, 3)
                time, # (B, A)
                token_single, # (B, A, L_token+1,d_single)
                token_pair, # (B,L_token,L_token,d_pair)
                token_single_cond, # (B,L_token+1,d_single_cond)
                token_pair_cond, # (B,L_token,L_token,d_pair_cond)
                use_checkpoint = False,
                is_train = True,
                ):
        A, B, L_token, _ = noisy_structure.size()

        if use_checkpoint :
            token_pair = checkpoint.checkpoint(create_custom_forward(self.pairformer), token_pair, token_pair_cond) # (B,L_token,L_token,d_token_pair)
        else :
            token_pair = self.pairformer(token_pair, token_pair_cond) # (B,L_token,L_token,d_token_pair)

        token_pair_padded = F.pad(token_pair, (0,0,1,0,1,0), mode='constant', value=0) # (B,L_token+1,L_token+1,d_token_pair_cond)

        token_single = token_single + self.attention_pair_bias(token_single, token_single_cond, token_pair_padded) # (B, A, L_token+1,d_token_single)

        token_single = self.layer_norm_token_single(token_single) # (B, A, L_token+1,d_token_single)

        structure_hidden = token_single[:,:,1:] # (B,A,L_token,, d_token_single)
        structure_update = self.to_structure(structure_hidden) # (B,A,L_token,3)

        noisy_structure = noisy_structure + time[:,:,None,None].detach() * structure_update # (B,A,L_token,3)
        # noisy_structure = noisy_structure +  structure_update # (B,A,L_token,3)
        # noisy_structure = self.centering(noisy_structure) # TODO I should center output structure and true structure!!!

        return token_single, token_pair, noisy_structure

# class Ca2BackboneBlock(nn.Module):
#     # simple transformer block
#     def __init__(self, 
#                  N_bb_atom=4,
#                  d_token_single = 512, d_token_pair = 128,
#                  d_token_single_cond = 384, N_head_attention=16, p_drop=0.25,
#                 ):
#         super(Ca2BackboneBlock, self).__init__()
#         self.N_bb_atom = N_bb_atom

#         self.attention_pair_bias = AttentionPairBiasAugmented(d_single_rep=d_token_single,
#                                                         d_single_cond=d_token_single_cond,
#                                                         d_pair_cond=d_token_pair,
#                                                         N_head=N_head_attention,
#                                                         use_AdaLN = True)
#         self.layer_norm_single = nn.LayerNorm(d_token_single)
#         self.to_structure = nn.Linear(d_token_single, 3*(N_bb_atom-1), bias=False) # -1 <- Ca coordinates are fixed

#         self.reset_parameters()

#     def reset_parameters(self):
#         # to_structure : zero initialization
#         nn.init.zeros_(self.to_structure.weight)

#     def forward(self, 
#                 nosiy_BB_structure, # (A, B, L_token, N_bb_atom, 3) (N,Ca,C,O) if N_bb_atom=4 and always second dimension is Ca
#                 token_single, # (A, B, L_token+1,d_single)
#                 token_pair, # (B,L_token+1,L_token+1,d_pair)
#                 token_single_cond, # (B,L_token+1,d_single_cond)
#                 is_train = True,
#                 ):
        
#         A, B, L_token, N_bb_atom, _ = nosiy_BB_structure.size()

#         token_single = token_single + self.attention_pair_bias(token_single, token_single_cond, token_pair) # (A, B,L_token+1,d_token_single)

#         token_single = self.layer_norm_single(token_single) # (A, B, L_token+1,d_token_single)
#         structure_hidden = token_single[:,:,1:] # (A,B,L_token, d_token_single)
#         structure_update = self.to_structure(structure_hidden) # (A,B,L_token,3*(N_bb_atom-1))
#         structure_update = structure_update.view(A,B,L_token,N_bb_atom-1,3) # (A,B,L_token,N_bb_atom-1,3)

#         # update N, C, O atoms, dim=-2
#         nosiy_BB_structure_clone = nosiy_BB_structure.clone()
#         nosiy_BB_structure_clone[:,:,:,0] = nosiy_BB_structure[:,:,:,0] + structure_update[:,:,:,0] # N
#         nosiy_BB_structure_clone[:,:,:,2] = nosiy_BB_structure[:,:,:,2] + structure_update[:,:,:,1] # C
#         nosiy_BB_structure_clone[:,:,:,3] = nosiy_BB_structure[:,:,:,3] + structure_update[:,:,:,2] # O
#         nosiy_BB_structure = nosiy_BB_structure_clone

#         # print(f"WTF? noisy_BB_structure[0,0,0,0] : {nosiy_BB_structure[0,0,0,0]}")
#         # print(f"WTF? noisy_BB_structure[0,0,0,1] : {nosiy_BB_structure[0,0,0,1]}")
#         # print(f"WTF? noisy_BB_structure[0,0,0,2] : {nosiy_BB_structure[0,0,0,2]}")
#         # print(f"WTF? noisy_BB_structure[0,0,0,3] : {nosiy_BB_structure[0,0,0,3]}")

#         return token_single, nosiy_BB_structure


# class Ca2Backbone(nn.Module):
#     # simple transformer blocks
#     def __init__(self, N_bb_atom=4, N_block=2, d_token_single=512, d_token_pair=128, d_token_single_cond=384, N_head=16, p_drop=0.25):
#         super(Ca2Backbone, self).__init__()
#         self.N_bb_atom = N_bb_atom
#         self.N_block = N_block
#         self.blocks = nn.ModuleList([Ca2BackboneBlock(N_bb_atom=N_bb_atom, d_token_single=d_token_single, d_token_pair=d_token_pair, d_token_single_cond=d_token_single_cond, N_head_attention=N_head, p_drop=p_drop) for _ in range(N_block)])

#     def forward(self, nosiy_Ca_structure, token_single, token_pair, token_single_cond, is_train=True):
#         # nosiy_Ca_structure : (A, B, L_token, 3)
#         # Before generating bb atoms, all bb atoms coordinates are set to Ca atom coordinates
#         noisy_BB_structure = nosiy_Ca_structure.unsqueeze(-2).expand(-1,-1,-1,self.N_bb_atom,-1) # (A, B, L_token, N_bb_atom, 3)
#         for block in self.blocks:
#             token_single, noisy_BB_structure = block(noisy_BB_structure, token_single, token_pair, token_single_cond, is_train=is_train)

#         return token_single, noisy_BB_structure



if __name__ == "__main__":
    # Test code
    # 1. AtomAttentionEncoder

    B = 2
    L_atom=1024
    L_token=64
    K = 128

    d_token_single_inputs = 512
    d_token_single_rep = 768
    d_token_single_cond = 384
    d_token_pair_cond = 128
    d_atom_single = 128
    d_atom_pair = 192
    d_msa_input = 128

    xyz = torch.randn(B,L_atom,3)
    dist_map = torch.cdist(xyz,xyz) # (B,L_atom,L_atom)

    neighbor_atom_idx = torch.argsort(dist_map,dim=-1,descending=True) # (B,L_atom,L_atom)
    neighbor_atom_idx = neighbor_atom_idx[:,:,1:K+1] # (B,L_atom,K)

    mask = torch.zeros(B,L_atom,L_atom)
    # Using neighbor_atom_idx, make mask without for loop
    mask = mask.scatter(2,neighbor_atom_idx,1) # (B,L_atom,L_atom)
    
    msa_module = MSAModule(d_msa_input=128, d_msa_hidden=64, d_token_single_inputs=d_token_single_inputs, d_token_pair_cond=d_token_pair_cond,  d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                           N_head_in_tri_attention=4,N_head_attention=16,N_block=4, p_drop_MSA=0.15,p_drop_pair=0.25)
    
    pairformer = Pairformer(d_token_single_cond=d_token_single_cond, d_token_pair_cond=d_token_pair_cond, d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                            N_head_in_tri_attention=4,N_head_attention=16, N_block_pairformer=4, p_drop=0.25)
    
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

    print("===> Before msa_module")
    print(f"token_msa : {token_msa.size()}")
    print(f"token_single_feat_inputs : {token_single_inputs.size()}")
    print(f"token_pair_feat_trunks : {token_pair_cond.size()}")
    print()

    token_pair_cond_after_msa_module = msa_module(token_msa, token_single_inputs, token_pair_cond)


    print("===> After msa_module")
    print(f"token_msa : {token_msa.size()}")
    print(f"token_single_cond : {token_single_cond.size()}")
    print()


    # Test parameter initialization
    diff_token_pair_cond = token_pair_cond_after_msa_module - token_pair_cond
    print("===> Test parameter initialization")
    print(f"norm of diff_token_pair_cond : {torch.norm(diff_token_pair_cond)}")
    print()

    token_single_trunks, token_pair_cond_trunks = pairformer(token_single_cond, token_pair_cond_after_msa_module)

    diff_token_pair_cond_trunks = token_pair_cond_trunks - token_pair_cond_after_msa_module
    print("===> Test parameter initialization")
    print(f"norm of diff_token_pair_cond_trunks : {torch.norm(diff_token_pair_cond_trunks)}")
    print()

    print("===> After Pairformer")
    print(f"token_single_inputs : {token_single_inputs.size()}")
    print(f"token_pair_cond : {token_pair_cond.size()}")
    print()



