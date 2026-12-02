import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from models.MiniWorld_v2.util_module import init_lecun_normal, rbf, init_lecun_normal
from models.MiniWorld_v2.attention_module import Attention
from models.MiniWorld_v2.track_module import Pairformer
import torch.utils.checkpoint as checkpoint

'''
This module contains classes & functions for input embeddings
The codes are written based on the pseudo-code provided in AlphaFold3 paper.

Written by Minkyung Baek
'''

NUM_CLASSES = 23

# for gradient checkpointing
def create_custom_forward(module, **kwargs):
    def custom_forward(*inputs):
        return module(*inputs, **kwargs)
    return custom_forward

class InputFeatureEmbedder(nn.Module):
    def __init__(self,d_token_single_inputs=128):
        super(InputFeatureEmbedder, self).__init__()
        self.embedding = nn.Embedding(NUM_CLASSES, d_token_single_inputs)
        self.reset_parameters()

    def reset_parameters(self):
        # regular embedding : normal distribution
        self.embedding = init_lecun_normal(self.embedding)

    def forward(self, feat_dicts):
        '''
        Inputs:
            - feat_dicts: Dictionary contains input features
        '''
        query_sequence = feat_dicts['query_sequence'] # (B, L)
        token_single_input = self.embedding(query_sequence) # (B, L, d_token_single_inputs)
        return token_single_input

class RelativePositionEncoding(nn.Module):
    # Add relative positional encoding to pair features
    def __init__(self, d_token_pair_cond, minpos=-31, maxpos=31, topk=2):
        super(RelativePositionEncoding, self).__init__()
        self.minpos = minpos
        self.maxpos = maxpos
        self.nbin = abs(minpos)+maxpos + 1 + 1 
        self.emb = nn.Embedding(self.nbin, d_token_pair_cond)
        self.emb_chain = nn.Embedding(topk+2, d_token_pair_cond) # 2 = 1 for self, 1 for distance > topk 
        self.topk = topk

    @torch.no_grad()
    def get_chain_break_from_mask(self, chain_mask):
        _, L, _ = chain_mask.shape

        # Extract the upper diagonal
        upper_diagonal = torch.diagonal(chain_mask[0], offset=1, dim1=-2, dim2=-1)

        # Identify breaks in the chain where the upper diagonal is 0
        breaks = (upper_diagonal == 0).nonzero(as_tuple=False).squeeze(-1)

        # Prepare starts and ends of chains based on breaks
        starts = torch.cat([torch.tensor([0], device=chain_mask.device), breaks + 1])
        ends = torch.cat([breaks, torch.tensor([L-1], device=chain_mask.device)])

        # Create the chain_break dictionary
        chain_break = {i: (start, end) for i, (start, end) in enumerate(zip(starts.tolist(), ends.tolist()))}

        return chain_break

    @torch.no_grad()
    def get_chain_embedding(self, chain_mask, same_chain, topk=2):
        B, L, _ = chain_mask.shape
        chain_break = self.get_chain_break_from_mask(chain_mask) # assume that B = 1
        C = len(chain_break)  # Number of chains

        chain_idx_1D = torch.zeros((B,L), dtype=torch.long, device=chain_mask.device)

        for i, (start, end) in enumerate(chain_break.values()):
            chain_idx_1D[:, start:end+1] = i

        chain_idx_2D = chain_idx_1D[:, None, :] - chain_idx_1D[:, :, None]  # (B, L, L)
        chain_idx_2D = chain_idx_2D.abs().clamp(max=topk)  # (B, L, L)

        chain_idx_2D[~same_chain] = topk + 1  # Set the rest to topk+1
        return chain_idx_2D # (B, L, L), 0~topk+1
    
    def forward(self, feat_dicts):
        '''
        Inputs :
            - feat_dicts : Dictionary contains atom-wise or token-wise features
        '''
        idx = feat_dicts['idx'] # (B,L)
        chain_mask = feat_dicts['chain_mask'] # (B,L,L)
        same_chain = feat_dicts['same_chain'] # (B,L,L)
        B, L = idx.shape[:2]

        bins = torch.arange(self.minpos, self.maxpos, device=idx.device)

        seqsep = torch.full((B,L,L),100, device=idx.device)
        seqsep = idx[:,None,:] - idx[:,:,None] # (B, L, L)

        #
        ib = torch.bucketize(seqsep, bins).long() # (B, L, L)
        # PSK 20230913: interchain -> 64
        chain_mask = chain_mask.to(torch.bool)
        ib[~chain_mask] = self.nbin - 1
        emb = self.emb(ib) #(B, L, L, d_model)
        chain_idx_2D = self.get_chain_embedding(chain_mask, same_chain, self.topk) # (B, L, L)
        emb_chain = self.emb_chain(chain_idx_2D) # (B, L, L, d_model)
        return emb + emb_chain
        
class PairDistanceEmbedding(nn.Module):
    # Add pair distance embedding to pair features
    def __init__(self, d_token_pair_cond, d_rbf=64):
        super(PairDistanceEmbedding, self).__init__()
        self.d_rbf = d_rbf
        self.emb = nn.Linear(d_rbf, d_token_pair_cond, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        # regular linear : normal distribution
        self.emb = init_lecun_normal(self.emb)

    def forward(self, feat_dicts):
        '''
        Inputs :
            - feat_dicts : Dictionary contains atom-wise or token-wise features
        '''
        noisy_structure = feat_dicts['noisy_structure'][0] # (B,L_token,3)
        distance_map = torch.norm(noisy_structure.unsqueeze(2) - noisy_structure.unsqueeze(1), dim=-1) # (B,L_token,L_token)
        rbf_feat = rbf(distance_map, D_count=self.d_rbf) # (B,L_token,L_token,d_rbf)
        return self.emb(rbf_feat) # (B,L_token,L_token,d_token_pair_cond)

class FourierEmbedder(nn.Module):
    '''
    Algorithm 22. Fourier Embedding
    It constructs a time embedding
    '''

    def __init__(self, d_time=256):
        super(FourierEmbedder, self).__init__()

        self.W = torch.randn(d_time)
        self.b = torch.randn(d_time)
        self.W = nn.Parameter(self.W, requires_grad=False)
        self.b = nn.Parameter(self.b, requires_grad=False)

    def forward(self, feat_dicts):
        '''
        Inputs:
            - time : Time step, default value (B,T,)
        Outputs:
            - time_emb : Time embedding, (B,T,d_time)
        '''
        time = feat_dicts['time']
        time_emb = torch.cos(2*math.pi*(time[:,:,None] * self.W + self.b))
        return time_emb

class TemplateEmbedder(nn.Module):
    '''
    Algorithm 16. Template embedder
    
    '''

    def __init__(self, 
                 d_token_pair_cond, 
                 d_template_feat, # TODO calculate manually.
                 N_block=2):
        super(TemplateEmbedder, self).__init__()
        self.pairformer = Pairformer(d_token_pair_cond=d_token_pair_cond, 
                                     N_block_pairformer=N_block,
                                     use_single_cond=False)
        self.layer_norm_token_pair = nn.LayerNorm(d_token_pair_cond)
        self.linear_token_pair = nn.Linear(d_token_pair_cond, d_token_pair_cond, bias=False)
        self.linear_token_pair_template = nn.Linear(d_template_feat, d_token_pair_cond, bias=False)
        self.layer_norm_token_pair_template = nn.LayerNorm(d_token_pair_cond)

        self.relu = nn.ReLU()
        self.linear_final = nn.Linear(d_token_pair_cond, d_token_pair_cond, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        # regular linear : normal distribution
        self.linear_token_pair = init_lecun_normal(self.linear_token_pair)
        self.linear_token_pair_template = init_lecun_normal(self.linear_token_pair_template)

        # linear_time : zero initialization right before residual connection
        nn.init.zeros_(self.linear_final.weight)
    
    def featurize(self, template_dicts):
        # TODO
        return None 

    def forward(self, template_dicts, token_pair_cond):
        '''
        Inputs :
            - template_dicts : Dictionary contains template information
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        '''

        # TODO
        template_num = template_dicts['template_num']
        template_feat_list = self.featurize(template_dicts) # list of (), len = template_num

        token_pair_template_list = []

        '''
        (PSK), I use for loop for now because the memory complexity here is O(N_Template * L^3).
        '''

        token_pair_cond = self.layer_norm_token_pair(token_pair_cond) # (B,L_token,L_token,d_token_pair_cond)
        token_pair_cond = self.linear_token_pair(token_pair_cond) # (B,L_token,L_token,d_token_pair_cond)

        for ii in range(template_num):
            token_pair_template = token_pair_cond + self.linear_token_pair_template(template_feat_list[ii]) # (B,L_token,L_token,d_token_pair_cond)
            token_pair_template = token_pair_template + self.pairformer(None, token_pair_template) # (B,L_token,L_token,d_token_pair_cond)
            token_pair_template = self.layer_norm_token_pair_template(token_pair_template) # (B,L_token,L_token,d_token_pair_cond)
            token_pair_template_list.append(token_pair_template)

        # avearge pooling
        token_pair_template_out = sum(token_pair_template_list) / template_num

        # final projection
        token_pair_template_out = self.relu(token_pair_template_out)
        token_pair_template_out = self.linear_final(token_pair_template_out)

        return token_pair_template_out


class TemplatePairStack(nn.Module):
    # process template pairwise features
    # use structure-biased attention
    def __init__(self, n_block=2, d_templ=64, n_head=4, d_hidden=16, d_t1d=NUM_CLASSES+1, d_state=32, p_drop=0.25):
        super(TemplatePairStack, self).__init__()
        self.n_block = n_block
        # self.proj_t1d = nn.Linear(d_t1d, d_state)
        self.pairformer = Pairformer(d_token_pair_cond=d_templ, 
                                    d_hidden_tri_multi=d_hidden,
                                    N_block_pairformer=n_block, 
                                    N_head_in_tri_attention=n_head, 
                                    p_drop=p_drop, 
                                    use_single_cond=False)
        self.norm = nn.LayerNorm(d_templ)

    def forward(self, templ, rbf_feat, t1d, use_checkpoint=False, symmids=None):
        B, T, L = templ.shape[:3]
        templ = templ.reshape(B*T, L, L, -1)
        # t1d = t1d.reshape(B*T, L, -1)
        # state = self.proj_t1d(t1d)
        _, templ = self.pairformer(None, templ)
        return self.norm(templ).reshape(B, T, L, L, -1)

class Templ_emb(nn.Module):
    # Get template embedding
    # Features are
    #   t2d:
    #   - 37 distogram bins + 6 orientations (43)
    #   - Mask (missing/unaligned) (1)
    #   t1d:
    #   - tiled AA sequence (20 standard aa + gap)
    #   - confidence (1)
    #   
    def __init__(self, d_t1d=NUM_CLASSES+1, d_t2d=43+1, d_tor=30, d_pair=128, d_state=384, 
                 n_block=2, d_templ=64,
                 n_head=4, d_hidden=16, p_drop=0.25):
        super(Templ_emb, self).__init__()
        # process 2D features
        self.emb = nn.Linear(d_t1d*2+d_t2d, d_templ)
        self.templ_stack = TemplatePairStack(n_block=n_block, d_templ=d_templ, n_head=n_head,
                                             d_hidden=d_hidden, p_drop=p_drop)
        
        # self.attn = Attention(d_pair, d_templ, n_head, d_hidden, d_pair, p_drop=p_drop)
        
        self.proj_templ = nn.Linear(d_templ, d_pair)

        # process torsion angles
        # self.proj_t1d = nn.Linear(d_t1d+d_tor, d_state)

        self.reset_parameter()
    
    def reset_parameter(self):
        self.emb = init_lecun_normal(self.emb)
        nn.init.zeros_(self.emb.bias)

        nn.init.kaiming_normal_(self.proj_templ.weight, nonlinearity='relu')
        nn.init.zeros_(self.proj_templ.bias)

        # nn.init.kaiming_normal_(self.proj_t1d.weight, nonlinearity='relu')
        # nn.init.zeros_(self.proj_t1d.bias)
    
    def _get_templ_emb(self, t1d, t2d):
        B, T, L, _ = t1d.shape
        # Prepare 2D template features
        left = t1d.unsqueeze(3).expand(-1,-1,-1,L,-1)
        right = t1d.unsqueeze(2).expand(-1,-1,L,-1,-1)
        #
        templ = torch.cat((t2d, left, right), -1) # (B, T, L, L, NUM_CLASSES * 4)
        return self.emb(templ) # Template templures (B, T, L, L, d_templ)
        
    def _get_templ_rbf(self, xyz_t, mask_t):
        B, T, L = xyz_t.shape[:3]

        # process each template features
        xyz_t = xyz_t.reshape(B*T, L, 3)
        mask_t = mask_t.reshape(B*T, L, L)
        diff = xyz_t.unsqueeze(2) - xyz_t.unsqueeze(1) # (B*T, L, L, 3)

        rbf_feat = rbf(torch.norm(diff,dim=-1)).to(xyz_t.dtype) * mask_t[...,None] # (B*T, L, L, d_rbf)
        return rbf_feat
    
    def forward(self, template_feat_dict, token_pair_cond, use_checkpoint=False, symmids=None):
        # Input
        #   - t1d: 1D template info (B, T, L, NUM_CLASSES)
        #   - t2d: 2D template info (B, T, L, L, 44)
        #   - alpha_t: torsion angle info (B, T, L, 30)
        #   - xyz_t: template CA coordinates (B, T, L, 3)
        #   - mask_t: is valid residue pair? (B, T, L, L)
        #   - pair: query pair features (B, L+1, L+1, d_pair)
        #   - state: query state features (B, L+1, d_state)

        t1d = template_feat_dict['template_1D']
        t2d = template_feat_dict['template_2D']
        alpha_t = template_feat_dict['template_alpha']
        xyz_t = template_feat_dict['template_xyz']
        mask_t = template_feat_dict['mask_t']

        B, T, L, _ = t1d.shape
        
        templ = self._get_templ_emb(t1d, t2d)
        rbf_feat = self._get_templ_rbf(xyz_t, mask_t)

        # Prepare 1D template torsion angle features
        # t1d = torch.cat((t1d, alpha_t), dim=-1) # (B, T, L, NUM_CLASSES+30)
        # t1d = self.proj_t1d(t1d) # (B, T, L, d_state)
        
        # process each template pair feature
        templ = self.templ_stack(
            templ, rbf_feat, t1d, use_checkpoint=use_checkpoint, symmids=symmids
        ).to(token_pair_cond.dtype) # (B, T, L,L, d_templ)

        
        # token_single_cond = token_single_cond + t1d.mean(dim=1) # (B, L, d_state)

        # mixing query pair features to template information (Template pointwise attention)
        templ = templ.permute(0, 2, 3, 1, 4).reshape(B*L*L, T, -1)
        
        out = templ.mean(dim=-2).reshape(B, L, L, -1) # (B,L,L,d_templ)
        out = self.proj_templ(out) # (B, L, L, d_pair)
        token_pair_cond = token_pair_cond + out

        # return token_pair_cond, token_single_cond
        return token_pair_cond

class AllAtomEmbedder(nn.Module):
    def __init__(self,
                 d_atom=128, 
                 n_atoms=4):
        super(AllAtomEmbedder, self).__init__()
        self.structure_embedder = nn.Linear(3, d_atom, bias=False)
        self.atom_embedder = nn.Embedding(n_atoms, d_atom)
        self.reset_parameters()

    def reset_parameters(self):
        # strcuture embedder : zero initialization
        # regular embedding : normal distribution
        nn.init.zeros_(self.structure_embedder.weight)
        self.atom_embedder = init_lecun_normal(self.atom_embedder)

    def forward(self, noisy_structure):
        '''
        Inputs:
            - noisy_structure: Noisy structure information, (A,B,L_token,N_atoms,3)
        '''

        # at now, we only use N, CA, C, O atoms
        A, B, L_token, N_atoms, _ = noisy_structure.shape
        atom_idx = torch.zeros((B,L_token,N_atoms), dtype=torch.long, device=noisy_structure.device)
        atom_idx[:,:,0] = 0
        atom_idx[:,:,1] = 1
        atom_idx[:,:,2] = 2
        atom_idx[:,:,3] = 3
        atom_embed = self.atom_embedder(atom_idx) # (B,L_token,N_atoms,d_atom)
        atom_structure_embed = self.structure_embedder(noisy_structure) # (A,B,L_token,N_atoms,d_atom)
        atom_structure_embed = atom_structure_embed + atom_embed.unsqueeze(0) # (A,B,L_token,N_atoms,d_atom)
        token_structure_embed = atom_structure_embed.mean(dim=-2) # (A,B,L_token,d_atom)

        return atom_structure_embed, token_structure_embed
