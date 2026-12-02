from torch import nn
from util import *
from attention_module import *

class PairformerBlock(nn.Module):
    '''
    Algorithm 17, Block for Pairformer stack
    '''
    def __init__(self, d_token_single=384, d_token_pair=512, d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                 N_head_in_tri_attention=4,N_head_attention=16,p_drop=0.25):
        super(PairformerBlock, self).__init__()

        self.drop_row = Dropout(broadcast_dim=1, p_drop=p_drop)
        self.drop_col = Dropout(broadcast_dim=2, p_drop=p_drop)

        self.triangle_multiplication_outgoing = TriangleMultiplication(d_token_pair_cond=d_token_pair,
                                                             d_hidden=d_hidden_tri_multi, outgoing=True)
        self.triangle_multiplication_incoming = TriangleMultiplication(d_token_pair_cond=d_token_pair,
                                                                d_hidden=d_hidden_tri_multi, outgoing=False)
        self.triangle_attention_starting = TriangleAttention(d_token_pair_cond=d_token_pair,
                                                   d_hidden=d_hidden_tri_attention,
                                                   N_head=N_head_in_tri_attention,
                                                   starting=True)
        self.triangle_attention_ending = TriangleAttention(d_token_pair_cond=d_token_pair,
                                                    d_hidden=d_hidden_tri_attention,
                                                    N_head=N_head_in_tri_attention,
                                                    starting=False)
        self.transition_pair = Transition(dim=d_token_pair)
        
        self.token_pair_to_token_single_cond = AttentionPairBias(d_single_rep=d_token_single,
                                                                    d_single_cond=None,
                                                                    d_pair_cond=d_token_pair,
                                                                    N_head=N_head_attention,
                                                                    use_AdaLN = False)
        self.transition_single = Transition(dim=d_token_single)

    def forward(self, token_single, token_pair):
        '''
        Inputs :
            - token_single_cond : Single token level features , (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        Outputs :
            - token_single_cond : Single token level features, (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair_cond)
        '''

        token_pair = token_pair + self.drop_row(self.triangle_multiplication_outgoing(token_pair)) # (B,L_token,L_token,d_token_pair_cond)
        token_pair = token_pair + self.drop_row(self.triangle_multiplication_incoming(token_pair)) # (B,L_token,L_token,d_token_pair_cond)
        token_pair = token_pair + self.drop_row(self.triangle_attention_starting(token_pair)) # (B,L_token,L_token,d_token_pair_cond)
        token_pair = token_pair + self.drop_col(self.triangle_attention_ending(token_pair))

        token_pair = token_pair + self.transition_pair(token_pair)
        token_single = token_single + self.token_pair_to_token_single_cond(token_single, None, token_pair) # (B,L_token,d_token_single_cond)
        token_single = token_single + self.transition_single(token_single)

        return token_single, token_pair # (B,L_token,d_token_single_cond), (B,L_token,L_token,d_token_pair_cond)


class Pairformer(nn.Module):
    '''
    Algorithm 17, Pairformer stack
    [Notice] At the paper, the token_single_cond is not used at pairformer in template embedder. So I add option 'use_single_cond' to use token_single_cond in pairformer.
    '''
    def __init__(self, d_token_single=384, d_token_pair=128, d_hidden_tri_multi=128, d_hidden_tri_attention=32, 
                 N_head_in_tri_attention=4,N_head_attention=16, N_block_pairformer=4, p_drop=0.25): # N_block in AF3 is 48, but I just set default value as 4 for memory issue
        super(Pairformer, self).__init__()
        pairformer_blocks = []
        self.N_block_pairformer = N_block_pairformer
        for _ in range(N_block_pairformer):
            pairformer_blocks.append(PairformerBlock(d_token_single=d_token_single,
                                                     d_token_pair=d_token_pair,
                                                     d_hidden_tri_multi=d_hidden_tri_multi,
                                                     d_hidden_tri_attention=d_hidden_tri_attention,
                                                     N_head_in_tri_attention=N_head_in_tri_attention,
                                                     N_head_attention=N_head_attention,
                                                     p_drop=p_drop))
        self.pairformer_blocks = nn.ModuleList(pairformer_blocks)

    def forward(self, token_single, token_pair):
        '''
        Inputs :
            - token_single_cond : Single token level features from, (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair)
        Outputs :
            - token_single_cond : Single token level features, (B,L_token,d_token_single_cond)
            - token_pair_cond : Pair token level features, (B,L_token,L_token,d_token_pair)
        '''

        
        for i_block in range(self.N_block_pairformer):
                token_single, token_pair = self.pairformer_blocks[i_block](token_single, token_pair)

        return token_single, token_pair # (B,L_token,d_token_single_cond), (B,L_token,L_token,d_token_pair)