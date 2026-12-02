import torch
import torch.nn as nn
import torch.nn.functional as F
from models.MiniWorld_v2.embedding import InputFeatureEmbedder, TemplateEmbedder, RelativePositionEncoding, \
                                                Templ_emb, PairDistanceEmbedding, FourierEmbedder, AllAtomEmbedder
from models.MiniWorld_v2.track_module import MSAModule, Pairformer, FlowBlock
from models.MiniWorld_v2.util_module import *
from models.MiniWorld_v2.auxiliary import CaDistogramHead
import torch.utils.checkpoint as checkpoint
import time

class ConditioningModule(nn.Module):
    '''
    Algorithm 1, AlphaFold3
    '''
    def __init__(self, 
                 d_msa_input = 25, d_msa_hidden=64, d_template_hidden=64,
                 d_token_single_inputs = 512, d_token_single_cond = 384, d_token_pair_cond = 128, 
                 d_hidden_MSA=8,d_hidden_tri_multi = 128, d_hidden_tri_attention = 32,
                 N_head_in_MSA_module = 8, N_head_in_tri_attention = 4, N_head_attention = 16, 
                 N_block_template_embedder = 2, N_block_MSA_module=4, N_block_pairformer = 4,
                 N_bin_plddt = 50, N_bin_pae=64, N_bin_pde=64, N_bin_resloved = 2, N_bin_distogram = 37, 
                 p_drop_MSA = 0.15, p_drop_pair = 0.25,
                 mode = 'train',
                ):
        super(ConditioningModule, self).__init__()
        
        self.input_feature_embedder = InputFeatureEmbedder(d_token_single_inputs=d_token_single_inputs) # TODO

        self.token_single_inputs_to_token_single_init = nn.Linear(d_token_single_inputs, d_token_single_cond, bias=False)
        self.single_inputs_to_token_pair_init_left = nn.Linear(d_token_single_inputs, d_token_pair_cond, bias=False)
        self.single_inputs_to_token_pair_init_right = nn.Linear(d_token_single_inputs, d_token_pair_cond, bias=False)

        self.relative_position_encoding = RelativePositionEncoding(d_token_pair_cond=d_token_pair_cond) #TODO

        # self.linear_token_bonds_to_token_pair = nn.Linear(1, d_token_pair_cond, bias=False)

        # self.layer_norm_token_pair_recycle = nn.LayerNorm(d_token_pair_cond)
        # self.recycle_token_pair = nn.Linear(d_token_pair_cond, d_token_pair_cond, bias=False)

        # self.layer_norm_token_single_recycle = nn.LayerNorm(d_token_single_cond)
        # self.recycle_token_single = nn.Linear(d_token_single_cond, d_token_single_cond, bias=False)


        # self.template_embedder = TemplateEmbedder() # TODO
    
        self.N_block_template_embedder = N_block_template_embedder

        if self.N_block_template_embedder > 0 :
            self.template_embedder = Templ_emb(d_pair=d_token_pair_cond, 
                                   d_templ=d_template_hidden, d_state=d_token_single_cond,
                                   n_block=N_block_template_embedder,
                                   n_head=N_head_in_tri_attention,
                                   d_hidden=d_template_hidden, p_drop=0.25)
        
        self.msa_module = MSAModule(d_msa_input = d_msa_input, 
                                    d_msa_hidden = d_msa_hidden,
                                    d_token_single_inputs = d_token_single_inputs,
                                    d_token_pair_cond = d_token_pair_cond,
                                    d_hidden_tri_multi = d_hidden_tri_multi,
                                    d_hidden_tri_attention = d_hidden_tri_attention,
                                    d_hidden_MSA=d_hidden_MSA,
                                    N_head_in_tri_attention = N_head_in_tri_attention,
                                    N_head_attention = N_head_in_MSA_module,
                                    N_block = N_block_MSA_module, 
                                    p_drop_MSA = p_drop_MSA,
                                    p_drop_pair=p_drop_pair,)
        
        self.pairformer = Pairformer(d_token_single_cond = d_token_single_cond,
                                    d_token_pair_cond = d_token_pair_cond,
                                    d_hidden_tri_multi = d_hidden_tri_multi,
                                    d_hidden_tri_attention = d_hidden_tri_attention,
                                    N_head_in_tri_attention = N_head_in_tri_attention,
                                    N_head_attention = N_head_attention,
                                    N_block_pairformer = N_block_pairformer,
                                    p_drop = p_drop_pair,
                                    use_single_cond = True,
                                    )
        
        self.reset_parameters()

    def reset_parameters(self):
        # regular linear : normal distribution
        self.token_single_inputs_to_token_single_init = init_lecun_normal(self.token_single_inputs_to_token_single_init)
        self.single_inputs_to_token_pair_init_left = init_lecun_normal(self.single_inputs_to_token_pair_init_left)
        self.single_inputs_to_token_pair_init_right = init_lecun_normal(self.single_inputs_to_token_pair_init_right)

    def forward(self, 
                feat_dicts, 
                template_dicts,
                msa_dicts, 
                use_checkpoint = False,
                is_train = True,
                ):
        '''
        Inputs :
            - feat_dicts : Dictionary contains atom-wise or token-wise features
            - template_dicts : Dictionary contains template features
            - msa_dicts : Dictionary contains MSA features
            - nosiy_dicts : Dictionary contains noisy atom structures
            - time_step : Time step, default value (B,)
            - is_train : Train or inference
        Outputs :
            - confidence_dict : Dictionary contains confidence values, 
                                pae : (B,N_bin_pae, L_token, L_token),
            - logit_distogram : Logit distogram (B,L_token,L_token,37)
        '''

        # Input Feature Embedding
        token_single_inputs = self.input_feature_embedder(feat_dicts) # (B,L_token,d_token_single_inputs)

        # Initial token features
        # token_single_init = self.token_single_inputs_to_token_single_init(token_single_inputs) # (B,L_token,d_token_single_cond)

        token_pair_init_left = self.single_inputs_to_token_pair_init_left(token_single_inputs) # (B,L_token,d_token_pair_cond)
        token_pair_init_right = self.single_inputs_to_token_pair_init_right(token_single_inputs) # (B,L_token,d_token_pair_cond)
        token_pair_init = token_pair_init_left.unsqueeze(2) + token_pair_init_right.unsqueeze(1) # (B,L_token,L_token,d_token_pair_cond)

        # Add positional information & bond information
        relative_position_encoding = self.relative_position_encoding(feat_dicts) #TODO # (B,L_token,L_token,d_token_pair_cond)
        # bond_info = self.linear_token_bonds_to_token_pair(feat_dicts['token_bonds']) # (B,L_token,L_token,d_token_pair_cond)

        token_pair_cond = token_pair_init + relative_position_encoding # (B,L_token,L_token,d_token_pair_cond)
        token_single_cond = self.token_single_inputs_to_token_single_init(token_single_inputs) # (B,L_token,d_token_single_cond)
        # token_pair_init = token_pair_init + bond_info

        # Add template information
        # token_template_features, token_single_cond = self.template_embedder(template_dicts, token_pair_cond, token_single_cond) # (B,L_token,L_token,d_token_pair_cond)
        if self.N_block_template_embedder > 0 :
            token_template_features = self.template_embedder(template_dicts, token_pair_cond) # (B,L_token,L_token,d_token_pair_cond)
            token_pair_cond = token_pair_cond + token_template_features # (B,L_token,L_token,d_token_pair_cond)

        # Add MSA information
        token_pair_cond = token_pair_cond + self.msa_module(msa_dicts, token_pair_cond, token_single_inputs) # (B,L_token,L_token,d_token_pair_cond)


        # Pairformer
        token_single_cond, token_pair_cond = self.pairformer(token_single_cond, token_pair_cond, use_checkpoint) # (B,L_token,d_token_single_cond), (B,L_token,L_token,d_token_pair_cond)

        return token_single_cond, token_pair_cond

class FlowMatchingModule(nn.Module):
    '''
    Flow Matching Model
    '''
    def __init__(self, 
                 d_token_single=256, d_token_pair=128, 
                 d_token_single_cond = 384, d_token_pair_cond = 128, 
            
                 d_hidden_tri_multi = 128, d_hidden_tri_attention = 32,
                 N_head_in_tri_attention = 4, N_head_attention = 16, 

                 N_atoms = 4,

                 N_block_flow = 4,
                 p_drop_pair = 0.25,
                 mode = 'train',
                ):
        super(FlowMatchingModule, self).__init__()

        self.d_token_single_cond = d_token_single_cond
        self.d_token_pair_cond = d_token_pair_cond
                 
        self.relative_position_encoding = RelativePositionEncoding(d_token_pair_cond=d_token_pair)
        # self.pair_distance_embedding = PairDistanceEmbedding(d_token_pair_cond=d_token_pair)
        # self.pair_fourier_embedding = FourierEmbedder(d_time=d_token_pair)
        self.single_fourier_embedding = FourierEmbedder(d_time=d_token_single)

        self.structure_embedder = nn.Linear(3, d_token_single, bias=False)
        # self.structure_embedder = AllAtomEmbedder(d_atom=d_token_single)

        self.flow_blocks = [FlowBlock(d_token_single=d_token_single,
                                                    d_token_pair=d_token_pair,
                                                    d_token_single_cond=d_token_single_cond,
                                                    d_token_pair_cond=d_token_pair_cond,
                                                    d_hidden_tri_multi=d_hidden_tri_multi,
                                                    d_hidden_tri_attention=d_hidden_tri_attention,
                                                    N_head_in_tri_attention=N_head_in_tri_attention,
                                                    N_head_attention=N_head_attention,
                                                    p_drop=p_drop_pair,
                                                    ) for _ in range(N_block_flow-1)]

        self.flow_blocks.append(FlowBlock(d_token_single=d_token_single,
                                                    d_token_pair=d_token_pair,
                                                    d_token_single_cond=d_token_single_cond,
                                                    d_token_pair_cond=d_token_pair_cond,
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
                cond_dicts,
                input_dicts,
                token_single,
                token_pair,
                use_checkpoint = False,):
        '''
        cond_dicts : Dictionary contains conditional information or None (classifier free guidance)
        input_dicts : {
            'idx' : (B,L_token),
            'chain_mask' : (B,L_token,L_token),
            'same_chain' : (B,L_token,L_token),
            'noisy_structure' : (B,A,L_token,3),
            'time' : (B,A)
        }
        '''

        noisy_structure = input_dicts['noisy_structure'] # (B,A,L_token,3)
        time = input_dicts['time'] # (B,A,)
        B, A, L_token, _ = noisy_structure.shape

        if cond_dicts is not None:
            token_single_cond = cond_dicts['token_single_cond'] # (B,L_token,d_token_single_cond)
            token_pair_cond = cond_dicts['token_pair_cond'] # (B,L_token,L_token,d_token_pair_cond)
        else:
            token_single_cond = torch.zeros((B,L_token,self.d_token_single_cond), device=input_dicts['idx'].device)
            token_pair_cond = torch.zeros((B,L_token,L_token,self.d_token_pair_cond), device=input_dicts['idx'].device)
        
        toke_pair_rel_pos = self.relative_position_encoding(input_dicts) # (B,L_token,L_token,d_token_pair_input)
        # TODO I removed pair distance embedding
        # token_pair_dist = self.pair_distance_embedding(input_dicts) # (B,L_token,L_token,d_token_pair_input)
        # token_pair = toke_pair_rel_pos + token_pair_dist # (B,L_token,L_token,d_token_pair_input)
        token_pair = token_pair + toke_pair_rel_pos # (B,L_token,L_token,d_token_pair_input)
        # pair_time_embedding = self.pair_fourier_embedding(input_dicts) # (A,d_token_pair_input)
        single_time_embedding = self.single_fourier_embedding(input_dicts) # (A,d_token_single_inputs)

        # Add time embedding
        
        # token_pair = F.pad(token_pair, (0,0,1,0,1,0), mode='constant', value=0) # (B,L_token+1,L_token+1,d_token_pair_input)


        token_single_to_add = self.structure_embedder(noisy_structure) # (B,A,L_token, N_atom, d_token_single)
        token_single_to_add = F.pad(token_single_to_add, (0,0,1,0), mode='constant', value=0) # (B,A,L_token+1,d_token_single)
        token_single_to_add[:,:,0] = single_time_embedding.unsqueeze(0) # (B,A,L_token+1,d_token_single)
        token_single = token_single + token_single_to_add # (B,A,L_token+1,d_token_single)

        # token_pair_cond = F.pad(token_pair_cond, (0,0,1,0,1,0), mode='constant', value=0) # (B,L_token+1,L_token+1,d_token_pair_cond)
        token_single_cond = F.pad(token_single_cond, (0,0,1,0), mode='constant', value=0) # (B,L_token+1,d_token_single_cond)

        # Flow Blocks
        for flow_block in self.flow_blocks:
            token_single, token_pair, noisy_structure = flow_block(noisy_structure, time, token_single, token_pair, token_single_cond, token_pair_cond, use_checkpoint)

        denoised_structure = noisy_structure # (B,A,L_token,3)

        return denoised_structure, token_single, token_pair # (B,A,L_token,3), (B,L_token,3)
    
class SelfConditioningModule(nn.Module):
    def __init__(self, 
                 d_token_single=512, d_token_pair=128, 
                ):
        super(SelfConditioningModule, self).__init__()

        self.layer_norm_token_single_self_cond = nn.LayerNorm(d_token_single)
        self.self_cond_token_single = nn.Linear(d_token_single, d_token_single, bias=False)

        self.layer_norm_token_pair_self_cond = nn.LayerNorm(d_token_pair)
        self.self_cond_token_pair = nn.Linear(d_token_pair, d_token_pair, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        # zero initialization
        self.self_cond_token_single.weight.data.zero_()
        self.self_cond_token_pair.weight.data.zero_()

    def forward(self, token_single_self_cond, token_pair_self_cond):
        token_single_self_cond = token_single_self_cond + self.self_cond_token_single(self.layer_norm_token_single_self_cond(token_single_self_cond)) # (B,L_token,d_token_single_cond)
        token_pair_self_cond = token_pair_self_cond + self.self_cond_token_pair(self.layer_norm_token_pair_self_cond(token_pair_self_cond)) # (B,L_token,L_token,d_token_pair_cond)

        return token_single_self_cond, token_pair_self_cond
    
class FlowMatchingModel(nn.Module):
    '''
    Flow Matching Model
    '''
    def __init__(self, 
                 d_msa_input = 25, d_msa_hidden=64, d_template_hidden=64,
                 d_token_single_inputs = 512, d_token_single_cond = 384, d_token_pair_cond = 128, 
                 d_token_single=512, d_token_pair=128, 
                 d_hidden_tri_multi = 128, d_hidden_tri_attention = 32,
                 N_head_in_MSA_module = 8, N_head_in_tri_attention = 4, N_head_attention = 16, 
                 N_block_template_embedder = 0, N_block_MSA_module=4, N_block_pairformer = 4, N_block_Ca2Backbone = 2,
                 N_block_flow = 4,
                 p_drop_MSA = 0.15, p_drop_pair = 0.25,
                 mode = 'train', only_unconditional = False,
                 use_self_conditioning_module = True,
                ):
        super(FlowMatchingModel, self).__init__()

        self.only_unconditional = only_unconditional
        self.d_token_single = d_token_single
        self.d_token_pair = d_token_pair
        self.d_token_single_cond = d_token_single_cond
        self.d_token_pair_cond = d_token_pair_cond

        if not only_unconditional:
            self.conditioning_module = ConditioningModule(d_msa_input = d_msa_input, 
                        d_msa_hidden=d_msa_hidden, d_template_hidden=d_template_hidden,
                        d_token_single_inputs = d_token_single_inputs, d_token_single_cond = d_token_single_cond, d_token_pair_cond=d_token_pair_cond,
                        d_hidden_MSA=8,d_hidden_tri_multi = d_hidden_tri_multi, d_hidden_tri_attention = d_hidden_tri_attention,
                        N_head_in_MSA_module = N_head_in_MSA_module, N_head_in_tri_attention = N_head_in_tri_attention, N_head_attention = N_head_attention,
                        N_block_template_embedder = N_block_template_embedder, N_block_MSA_module=N_block_MSA_module, N_block_pairformer = N_block_pairformer,
                        p_drop_MSA = p_drop_MSA, p_drop_pair = p_drop_pair,
                        mode = mode,
                    )
        if use_self_conditioning_module:
            self.self_conditioning_module = SelfConditioningModule(d_token_single=d_token_single,
                                                                    d_token_pair=d_token_pair, 
            )
        
        self.flow_matching_module = FlowMatchingModule(d_token_single=d_token_single, d_token_pair=d_token_pair,
                    d_token_single_cond = d_token_single_cond, d_token_pair_cond = d_token_pair_cond,
                    d_hidden_tri_multi = d_hidden_tri_multi, d_hidden_tri_attention = d_hidden_tri_attention,
                    N_head_in_tri_attention = N_head_in_tri_attention, N_head_attention = N_head_attention,
                    N_block_flow = N_block_flow,
                    p_drop_pair = p_drop_pair,
                    mode = mode,
                )
        
        self.distogram_head = CaDistogramHead(n_feat=d_token_pair_cond, p_drop=0.1)
        
    def forward(self,
                feat_dicts, 
                self_cond_dicts,
                template_dicts,
                msa_dicts, 
                cond_dicts = None,
                use_self_conditioning_module = True,
                use_conditioning_module = True,
                use_checkpoint = False,
                is_train=True,
                ):
        '''
        Inputs :
            - feat_dicts : Dictionary contains atom-wise or token-wise features
            - self_cond_dicts : Dictionary contains self-conditional information
            - template_dicts : Dictionary contains template features
            - msa_dicts : Dictionary contains MSA features
            - nosiy_dicts : Dictionary contains noisy atom structures
            - time_step : Time step, default value (A,)
            - is_train : Train or inference
        Outputs :
            - confidence_dict : Dictionary contains confidence values, 
                                pae : (B,N_bin_pae, L_token, L_token),
            - logit_distogram : Logit distogram (B,L_token,L_token,37)
        '''

        B, L = feat_dicts['idx'].shape
        # if use_conditioning_module and not self.only_unconditional:
        if cond_dicts is None:
            if not self.only_unconditional:
                token_single_cond, token_pair_cond = self.conditioning_module(feat_dicts, template_dicts, msa_dicts, use_checkpoint, is_train=is_train)
            else:
                d_single = self.d_token_single_cond
                d_pair = self.d_token_pair_cond
                token_single_cond = torch.zeros((B,L,d_single), device=feat_dicts['idx'].device)
                token_pair_cond = torch.zeros((B,L,L,d_pair), device=feat_dicts['idx'].device)
                
            if use_conditioning_module:
                cond_dicts = {
                    'token_single_cond' : token_single_cond,
                    'token_pair_cond' : token_pair_cond
                }
            else :
                cond_dicts = {
                    'token_single_cond' : token_single_cond * 0.0,
                    'token_pair_cond' : token_pair_cond * 0.0,
                }
        else:
            assert 'token_single_cond' in cond_dicts and 'token_pair_cond' in cond_dicts
        
        if not use_self_conditioning_module or self_cond_dicts is None:
            token_single_self_cond = torch.zeros((B,L+1,self.d_token_single), device=feat_dicts['idx'].device)
            token_pair_self_cond = torch.zeros((B,L,L,self.d_token_pair), device=feat_dicts['idx'].device)
        else :
            token_single_self_cond = self_cond_dicts['token_single'] # (B,L_token+1,d_token_single_cond)
            token_pair_self_cond = self_cond_dicts['token_pair'] # (B,L_token,L_token,d_token_pair_cond)

        token_single, token_pair = self.self_conditioning_module(token_single_self_cond, token_pair_self_cond)

        input_dicts = {
            'idx' : feat_dicts['idx'],
            'chain_mask' : feat_dicts['chain_mask'],                                                                                                                                                                               
            'same_chain' : feat_dicts['same_chain'],
            'noisy_structure' : feat_dicts['noisy_structure'],
            'time' : feat_dicts['time']
        } # No sequence information
        denoised_Ca_structure, token_single, token_pair = self.flow_matching_module(cond_dicts, input_dicts, token_single, token_pair, use_checkpoint=use_checkpoint)
        logits_dist = self.distogram_head(token_pair_cond) # (B,L_token,L_token,37), (B,L_token,L_token,64), (B,L_token,L_token,37), (B,L_token,L_token,37)
        # # To all backbone atoms including N, Ca, C, O ,Cb
        # token_single_cond = F.pad(token_single_cond, (0,0,1,0), mode='constant', value=0) # (B,L_token+1,d_token_single_cond)
        # token_single, denoised_BB_structure = self.to_all_bb_atoms(denoised_Ca_structure, token_single, token_pair, token_single_cond, use_checkpoint)

        output_dicts = {
            'denoised_Ca_structure' : denoised_Ca_structure,
            'token_single' : token_single,
            'token_pair' : token_pair,
            'distogram_logits' : logits_dist,
        }

        return output_dicts

if __name__ == "__main__":
    B = 1
    N_augment = 48
    L = 64
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device : {device}')

    input_dicts = {
                    "idx": torch.arange((B,L), device=device).unsqueeze(0).repeat(B, 1),  # (B, L)
                    "chain_mask": torch.ones((B, L, L), dtype=torch.bool, device=device),
                    "same_chain": torch.ones((B, L, L), dtype=torch.bool, device=device),
                    "noisy_structure": torch.randn((B, 4, L, 3), device=device),  # Noisy input
                    "time": torch.rand((B,4), device=device)  # Time embedding
                }
    cond_dicts = {
        "token_pair_cond": torch.randn((B,L,L,128),device=device),
        "token_single_cond": torch.zeros((B, L, 384), device=device),  # Example
    }
    token_single = torch.zeros((B,L,256), device=device)
    token_pair  = torch.zeros((B,L,L,128), device=device)

    flow_matching_module = FlowMatchingModule(
        d_token_single=256,
        d_token_pair=128,
        d_token_single_cond=384,
        d_token_pair_cond=128,
        d_hidden_tri_multi=128,
        d_hidden_tri_attention=32,
        N_head_in_tri_attention=4,
        N_head_attention=16,
        N_atoms=4,
        N_block_flow=4,
        p_drop_pair=0.25,
        mode="train",
    )

    # 3. Forward pass
    pred_coords, _, _ = flow_matching_module(
        cond_dicts, 
        input_dicts, 
        token_single, 
        token_pair, 
        use_checkpoint=False
    )
    
    print(pred_coords.shape)
    