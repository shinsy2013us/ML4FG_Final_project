import torch
import torch.nn as nn
import torch.nn.functional as F

class DistogramHead(nn.Module):
    def __init__(self, n_feat, p_drop=0.1):
        super(DistogramHead, self).__init__()
        #
        self.proj_symm = nn.Linear(n_feat, 64+37)
        self.proj_asymm = nn.Linear(n_feat, 37+19)
    
        self.reset_parameter()
    
    def reset_parameter(self):
        # initialize linear layer for final logit prediction
        nn.init.zeros_(self.proj_symm.weight)
        nn.init.zeros_(self.proj_asymm.weight)
        nn.init.zeros_(self.proj_symm.bias)
        nn.init.zeros_(self.proj_asymm.bias)

    def forward(self, x):
        # input: pair info (B, L, L, C)

        # predict theta, phi (non-symmetric)
        logits_asymm = self.proj_asymm(x)
        logits_theta = logits_asymm[:,:,:,:37].permute(0,3,1,2)
        logits_phi = logits_asymm[:,:,:,37:].permute(0,3,1,2)

        # predict dist, omega
        logits_symm = self.proj_symm(x) # (B, L, L, 64+37)
        logits_symm = logits_symm + logits_symm.permute(0,2,1,3)
        logits_dist = logits_symm[:,:,:,:64].permute(0,3,1,2)
        logits_omega = logits_symm[:,:,:,64:].permute(0,3,1,2)

        return logits_dist, logits_omega, logits_theta, logits_phi


class CaDistogramHead(nn.Module):
    def __init__(self, n_feat, p_drop=0.1):
        super(CaDistogramHead, self).__init__()
        #
        self.proj_symm = nn.Linear(n_feat, 64)
    
        self.reset_parameter()
    
    def reset_parameter(self):
        # initialize linear layer for final logit prediction
        nn.init.zeros_(self.proj_symm.weight)
        nn.init.zeros_(self.proj_symm.bias)

    def forward(self, x):
        # input: pair info (B, L, L, C)

        # predict dist, omega
        logits_symm = self.proj_symm(x) # (B, L, L, 64+37)
        logits_symm = logits_symm + logits_symm.permute(0,2,1,3)
        logits_dist = logits_symm[:,:,:,:64].permute(0,3,1,2)

        return logits_dist