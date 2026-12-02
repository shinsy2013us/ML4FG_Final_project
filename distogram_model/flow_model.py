import torch.nn as nn
import torch.nn.functional as F
from model_block import *
from embedding import *

class DistogramToSingleEmbedder(nn.Module):
    def __init__(self, L_token, d_in=64, d_single=256, A=1):
        super().__init__()
        self.A = A
        
        self.linear_proj = nn.Linear(L_token* d_in, d_single)

    def forward(self, distogram, masking):
        B, L, _, C = distogram.shape

        feat = distogram * masking  # (B,L,L,64)
        feat = feat.view(B, L, L*C)  # (B, L, L*64)
        feat = feat.unsqueeze(1).expand(-1, self.A, -1, -1)  # (B,A,L,L*C)
        out = self.linear_proj(feat)  # (B,L,d_single)

        return out


class FlowBlock(nn.Module):
    def __init__(self, 
                 d_token_single = 512, d_token_pair = 128,
                 d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                 N_head_in_tri_attention=4,N_head_attention=16, p_drop=0.25,
                 is_last_block=False):
        super(FlowBlock, self).__init__()

        self.attention_pair_bias = AttentionPairBiasAugmented(d_single_rep=d_token_single,
                                                        d_pair_cond=d_token_pair,
                                                        N_head=N_head_attention,
                                                        use_AdaLN = True)
        

        self.pairformer = Pairformer(d_token_single=d_token_single, 
                                     d_token_pair=d_token_pair, 
                                     d_hidden_tri_multi=d_hidden_tri_multi, 
                                     d_hidden_tri_attention=d_hidden_tri_attention, 
                                     N_head_in_tri_attention=N_head_in_tri_attention,
                                     N_head_attention=N_head_attention, 
                                     N_block_pairformer=4, 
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
                token_single, # (B, A, L_token,d_single)
                token_pair, # (B,L_token,L_token,d_pair)
                is_train = True,
                ):

        token_single, token_pair = self.pairformer(token_single, token_pair) # (B,L_token,L_token,d_token_pair)

        token_single = token_single + self.attention_pair_bias(token_single, None, token_pair) # (B, A, L_token,d_token_single)

        token_single = self.layer_norm_token_single(token_single) # (B, A, L_token,d_token_single)

        structure_hidden = token_single[:,:,:] # (B,A,L_token, d_token_single)
        structure_update = self.to_structure(structure_hidden) # (B,A,L_token,3)

        #noisy_structure = noisy_structure + time[:,:,None,None].detach() * structure_update # (B,A,L_token,3)
        noisy_structure = noisy_structure +  structure_update # (B,A,L_token,3)
        # noisy_structure = self.centering(noisy_structure) # TODO I should center output structure and true structure!!!

        return token_single, token_pair, noisy_structure


class FlowMatchingModule(nn.Module):
    '''
    Flow Matching Model
    '''
    def __init__(self, 
                 d_token_single=256, d_token_pair=128, 
            
                 d_hidden_tri_multi = 128, d_hidden_tri_attention = 32,
                 N_head_in_tri_attention = 4, N_head_attention = 16, 

                 N_atoms = 4,

                 N_block_flow = 4,
                 p_drop_pair = 0.25,
                 mode = 'train',
                ):
        super(FlowMatchingModule, self).__init__()
                 
        self.single_fourier_embedding = FourierEmbedder(d_time=d_token_single)
        self.to_time_rep = nn.Linear(d_token_single, d_token_single, bias=False)

        self.distogra_embedder = nn.Linear(64, d_token_pair)
        self.structure_embedder = nn.Linear(3, d_token_single, bias=False)

        self.flow_blocks = [FlowBlock(d_token_single=d_token_single,
                                                    d_token_pair=d_token_pair,
                                                    d_hidden_tri_multi=d_hidden_tri_multi,
                                                    d_hidden_tri_attention=d_hidden_tri_attention,
                                                    N_head_in_tri_attention=N_head_in_tri_attention,
                                                    N_head_attention=N_head_attention,
                                                    p_drop=p_drop_pair,
                                                    ) for _ in range(N_block_flow-1)]

        self.flow_blocks.append(FlowBlock(d_token_single=d_token_single,
                                                    d_token_pair=d_token_pair,
                                                    d_hidden_tri_multi=d_hidden_tri_multi,
                                                    d_hidden_tri_attention=d_hidden_tri_attention,
                                                    N_head_in_tri_attention=N_head_in_tri_attention,
                                                    N_head_attention=N_head_attention,
                                                    p_drop=p_drop_pair,
                                                    is_last_block=True,
                                                    ))

        self.flow_blocks = nn.ModuleList(self.flow_blocks)
        
        self.reset_parameters()

    def reset_parameters(self):
        # normal distribution
        self.structure_embedder = init_lecun_normal(self.structure_embedder)
        # pass

    def forward(self, 
                input_dicts,
                token_single,
                token_pair,
                use_checkpoint = False,):
        '''
        cond_dicts : Dictionary contains conditional information or None (classifier free guidance)
        input_dicts : {
            'noisy_structure' : (B,A,L_token,3),
            'time' : (B,A)
        }
        '''
        noisy_structure = input_dicts['noisy_structure'] # (B,A,L_token,3)
        time = input_dicts['time'] # (B,A,)

        token_pair = self.distogra_embedder(token_pair)
        single_time_embedding = nn.LayerNorm(self.single_fourier_embedding(input_dicts)) # (A,d_token_single_inputs)

        token_single_to_add = self.structure_embedder(noisy_structure) # (B,A,L_token, N_atom, d_token_single)
        token_single_to_add += self.to_time_rep(single_time_embedding.unsqueeze(0)) # (B,A,L_token,d_token_single)
        token_single = token_single + token_single_to_add # (B,A,L_token,d_token_single)

        # Flow Blocks
        for flow_block in self.flow_blocks:
            token_single, token_pair, noisy_structure = flow_block(noisy_structure, time, token_single, token_pair, use_checkpoint)

        denoised_structure = noisy_structure # (B,A,L_token,3)

        return denoised_structure # (B,A,L_token,3)