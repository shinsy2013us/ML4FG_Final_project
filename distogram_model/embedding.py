import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from util import *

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
