import torch
import torch.nn as nn
import numpy as np
from torch import einsum
from utils.chemical import aa2num, aa2long
from utils.util import rigid_from_3_points, extract_tip_atom_xyz
from utils.kinematics import get_dih
from utils.scoring import HbHybType 

# Loss functions for the training
# 1. BB rmsd loss
# 2. distance loss (or 6D loss?)
# 3. bond geometry loss
# 4. predicted lddt loss

def calc_rmsd(pred, true, mask):
    # pred (N,B,Lasu,natom,3)
    # true (B,Lasu,natom,3)
    # mask (B,Lasu,natom)
    def rmsd(V, W, eps=1e-4):
        L = V.shape[1]
        return torch.sqrt(torch.sum((V-W)*(V-W), dim=(1,2)) / L + eps)
    def centroid(X):
        return X.mean(dim=-2, keepdim=True)

    N, B, L, Natm = pred.shape[:4]
    resmask = mask[0,:,1]
    pred = pred[:,:,resmask,1].squeeze(1)
    true = true[:,resmask,1]
    cP = centroid(pred)
    cT = centroid(true)
    pred = pred - cP
    true = true - cT
    C = torch.einsum('bji,njk->bik', pred, true)
    V, S, W = torch.svd(C)
    d = torch.ones([N,3,3], device=pred.device)
    d[:,:,-1] = torch.sign(torch.det(V)*torch.det(W)).unsqueeze(1)
    U = torch.matmul(d*V, W.permute(0,2,1)) # (IB, 3, 3)
    rpred = torch.matmul(pred, U) # (IB, L*3, 3)
    rms = rmsd(rpred, true).reshape(N)
    return rms, U, cP, cT

@torch.no_grad()
def get_Local_Alignment_Rotation_matrix(X, Y, mask_2d, chain_mask, d_clamp = 15.0):
    '''
    X: set of points (B, L, N, 3)
    Y: set of points (I, B, L, N, 3) 
    mask_2d : (B, L, L)
    chain_mask : (B, L, L)
    N = num of atoms
    '''
    I, B, L, N, _ = Y.shape
    X = X.detach()
    Y = Y.detach()

    # Half precision -> Single precision 

    B, L = X.shape[:2]
    X_Ca = X[:,:,1,:] # Ca, (B, L, 3)
    Y_Ca = Y[:,:,:,1,:] # Ca, (I, B, L, 3)
    # Get idx tensor for each residue that < d_clamp
    if d_clamp is None :
        d_clamp = 9999.0
    distance_map = torch.sqrt(torch.square(X_Ca[:, :, None, :] - X_Ca[:, None, :, :]).sum(dim=-1) +1e-4)# (M, L, L)
    MASK = torch.where(distance_map < d_clamp, torch.ones_like(distance_map), torch.zeros_like(distance_map)) # (B, L, L)
    MASK = MASK * mask_2d.bool() # (B, L, L)
    if chain_mask is not None :
        MASK = MASK * chain_mask.bool()
    X = X.unsqueeze(-3).repeat(1, 1, L, 1, 1).transpose(1,2) # (B, L, L, N, 3)
    Y = Y.unsqueeze(-3).repeat(1, 1, 1, L, 1, 1).transpose(2,3) # (I, B, L, L, N, 3)
    X = X * MASK.unsqueeze(-1).unsqueeze(-1) # (B, L, L, N, 3)
    Y = Y * MASK.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) # (I, B, L, L, N, 3)

    # Local Centering
    X = X.reshape(B, L, N*L, 3) # (B, L, N*L, 3)
    Y = Y.reshape(I, B, L, N*L, 3) # (I, B, L, N*L, 3)
    valid_atom = N * MASK.sum(dim=-1) # (B, L)
    # X_center = X.sum(dim=(-2)) / valid_atom.unsqueeze(-1) # (B, L, 3)
    # Y_center = Y.sum(dim=(-2)) / valid_atom.unsqueeze(-1) # (I, B, L, 3)

    # 20240103 PSK
    X_center = X_Ca
    Y_center = Y_Ca

    X = X - X_center.unsqueeze(-2) # (B, L, N*L, 3)
    Y = Y - Y_center.unsqueeze(-2) # (I, B, L, N*L, 3)

    X = X.reshape(B, L, L, N, 3) # (B, L, L, N, 3)
    Y = Y.reshape(I, B, L, L, N, 3) # (I, B, L, L, N, 3)
    X = X * MASK.unsqueeze(-1).unsqueeze(-1)
    Y = Y * MASK.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
    X = X.reshape(B, L, L*N, 3) # (B, L, L*N, 3)
    Y = Y.reshape(I, B, L, L*N, 3)
    H = torch.einsum("bijx, abijy -> abixy", X, Y) # (I, B, L, 3, 3)
    I, B, L = H.shape[:3]
    H = H.reshape(I*B*L, 3, 3).float() # (I * B * L, 3, 3)
    U, S, V = torch.svd(H) # U : (I * B * L, 3, 3), S : (I * B * L, 3), V : (I * B * L, 3, 3)
    # Ensure a proper rotation matrix
    VU = V @ U.transpose(-1, -2)
    d = torch.sign(torch.det(VU.float())) # (I * B * L, 1)
    S = torch.eye(3).unsqueeze(0).repeat(I*B*L, 1, 1) # (I * B * L, 3, 3)
    S = S.to(X.device)
    S[:, 2, 2] = d
    R = V @ S @ U.transpose(-1, -2) # (I * B * L, 3, 3)
    R = R.reshape(I, B, L, 3, 3) # (I, B, L, 3, 3)
    return R.detach() # (I, B, L, 3, 3)

def calc_LocalAlignment_Backbone_Displacement_Loss(true, pred, mask_crds, mask_2d, chain_mask, d_clamp = 10.0, d_clamp_inter=30.0, A = 3 * 10.0, reduction = "mean",eps=1e-4):
    '''
    true: set of points (B, L, 27, 3)
    pred: set of points (I, B, L, 27, 3)
    mask_2d: (B, L, L)
    chain_mask: (B, L, L)
    '''
    I, B, L, n_atoms, _ = pred.shape
    assert B == 1

    # true[~mask_crds] = 0.0
    # pred[:, ~mask_crds] = 0.0

    true = true.detach()
    # pred = pred[:,mask_BB].unsqueeze(1)
    true_backbone = true[:,:,:3,:] # (B, L, 3, 3)
    pred_backbone = pred[:,:,:,:3,:] # (I, B, L, 3, 3)


    Local_Alignment_Rotation_matrix = get_Local_Alignment_Rotation_matrix(true_backbone, pred_backbone, mask_2d, chain_mask, d_clamp=15.0) # (I, B, L, 3, 3)
    
    t_true = true_backbone[:,None,:,:,:] - true_backbone[:,:,None,:,:] # (B, L, L, 27, 3)

    t_pred = pred_backbone[:,:,None,:,:,:] - pred_backbone[:,:,:,None,:,:] # (I, B, L, L, 27, 3)
    # t_pred = torch.einsum('ablmij, abmjk -> ablmik', t_pred, Local_Alignment_Rotation_matrix) # (I, B, L, L, 3, 3)
    t_pred = torch.einsum('ablmij, abljk -> ablmik', t_pred, Local_Alignment_Rotation_matrix) # (I, B, L, L, 3, 3)
    t_map_list = [t_true[0], t_pred[0,0]]
    
    # Centering is not needed because we use displacement.
    l2 = torch.square(t_true - t_pred).sum(dim=-1) # (I, B, L, L, 3)

    if d_clamp is not None :
        clamp = torch.where(chain_mask.bool(), d_clamp ** 2, d_clamp_inter ** 2) # (B, L, L)
        # clamp = clamp[None] # (1, B, L, L)

        clamp = clamp.unsqueeze(0).unsqueeze(-1).float() # (1, B, L, L, 1)
        l2 = torch.clamp(l2, max= clamp)
    l2 = torch.sum(l2,dim=(-1)) # (I, B, L, L)
    # PSK 20231217
    l2 = l2 * mask_2d.unsqueeze(0).float()
    Displacement_Loss = torch.sqrt(l2 +1e-4)# (I, B, L, L)
    Displacement_Loss = Displacement_Loss / A
    # visualize_2D_heatmap(Displacement_Loss[0,0], file_name = "Displacement_Loss_"+file_name, heatmap_dir = "LADE_visualize/")
    Displacement_Loss = Displacement_Loss.sum(dim=(-1,-2)) / (mask_2d.sum()+eps) # (I, B)
    Displacement_Loss = 0.5 * Displacement_Loss.mean(dim=0) + 0.5 * Displacement_Loss[-1] # (B)
    if reduction == "none":
        return Displacement_Loss # (B)
    elif reduction == "mean":
        return Displacement_Loss.mean() # (1)
    # Actually, in my model batch size is always 1, so I don't need to consider batch size.

def calc_LocalAlignment_AllAtom_Displacement_Loss(true, pred, mask_crds, mask_2d, chain_mask, d_clamp = 10.0, d_clamp_inter=30.0, A = 3 * 10.0, reduction = "mean", eps=1e-4):
    '''
    This version does not use batch-wise calculation.
    true: set of points (L, 27, 3)
    pred: set of points (L, 27, 3)
    mask_2d: (L, L)
    chain_mask: (L, L)
    '''
    L, n_atoms, _ = pred.shape
    # mask_crds = mask_crds.unsqueeze(-1).repeat(1,1,3).bool()
    mask_crds = mask_crds.unsqueeze(-1).repeat(1,1,3).bool() # (L, 27, 3)
    mask_crds[:,:3,:] = True # (L, 27, 3)

    if torch.isnan(pred).any() :
        print("pred has nan")
        print(f"pred : {pred}")

    mask_2d = mask_2d.unsqueeze(0).bool()
    if chain_mask is not None :
        chain_mask = chain_mask.unsqueeze(0).bool()
    true = true.detach()


    # pred = pred[:,mask_BB].unsqueeze(1)
    # pred = pred[-1].unsqueeze(0)
    true[~mask_crds] = 0.0
    pred[~mask_crds] = 0.0

    # This is for my convenience.
    true = true.unsqueeze(0) # (1, L, 27, 3)
    pred = pred.unsqueeze(0).unsqueeze(0) # (1, 1, L, 27, 3)

    true_backbone = true[:,:,:3,:] # (1, L, 3, 3)
    pred_backbone = pred[:,:,:,:3,:] # (1, 1, L, 3, 3)

    Local_Alignment_Rotation_matrix = get_Local_Alignment_Rotation_matrix(true_backbone, pred_backbone, mask_2d, chain_mask, d_clamp=15.0) # (I, B, L, 3, 3)
    t_true = true[:,None,:,:,:] - true[:,:,None,:,:] # (B, L, L, 27, 3)
    t_pred = pred[:,:,None,:,:,:] - pred[:,:,:,None,:,:] # (I, B, L, L, 27, 3)
    t_pred = torch.einsum('ablmij, abmjk -> ablmik', t_pred, Local_Alignment_Rotation_matrix) # (I, B, L, L, 27, 3)
    
    # Centering is not needed because we use displacement.
    l2 = torch.square(t_true - t_pred).sum(dim=-1) # (I, B, L, L, 27)

    # This is for my convenience.
    l2 = l2.squeeze(0).squeeze(0) # (L, L, 27)

    if d_clamp is not None :
        if chain_mask is not None :
            clamp = torch.where(chain_mask.bool(), d_clamp ** 2, d_clamp_inter ** 2) # (L, L)
            # clamp = clamp[None] # (1, B, L, L)
            clamp = clamp.unsqueeze(-1).float() # (L, L, 1)
            l2 = torch.clamp(l2, max= clamp)
        else :
            l2 = torch.clamp(l2, max= d_clamp ** 2)
    # This is for my convenience.
    l2 = l2.unsqueeze(0).unsqueeze(0) # (1, 1, L, L, 27)
    l2 = torch.sum(l2,dim=(-1)) # (I, B, L, L)
    l2 = l2 * mask_2d.unsqueeze(0).float() # (I, B, L, L)
    Displacement_Loss = torch.sqrt(l2 +1e-4)# (I, B, L, L)
    # if chain_mask is not None :
    #     Displacement_Loss = Displacement_Loss * chain_mask.unsqueeze(0).float()

    Displacement_Loss = Displacement_Loss / A
    if chain_mask is not None :
        Displacement_Loss = Displacement_Loss.sum(dim=(-1,-2)) / (chain_mask.sum().sum()+eps) # (I, B)
    else :
        Displacement_Loss = Displacement_Loss.sum(dim=(-1,-2)) / float(L*L) # (I, B)
    Displacement_Loss = Displacement_Loss.mean(dim=0) # (B)
    if reduction == "none":
        return Displacement_Loss # (B)
    elif reduction == "mean":
        return Displacement_Loss.mean() # (1)
    # Actually, in my model batch size is always 1, so I don't need to consider batch size.

@torch.no_grad()
def get_Chain_Alignment_Rotation_matrix(X, Y, mask_2d, chain_mask):
    '''
    X: set of points (B, L, N, 3)
    Y: set of points (I, B, L, N, 3)
    mask_2d : (B, L, L)
    chain_mask : (B, L, L)
    N = num of atoms
    '''
    I, B, L, N, _ = Y.shape
    X = X.detach()
    Y = Y.detach()
    MASK = mask_2d.bool() * chain_mask.bool() # (B, L, L)


    # Half precision -> Single precision 
    X = X.float()
    Y = Y.float()

    
    X = X.unsqueeze(-3).repeat(1, 1, L, 1, 1).transpose(1,2) # (B, L, L, N, 3)
    Y = Y.unsqueeze(-3).repeat(1, 1, 1, L, 1, 1).transpose(2,3) # (I, B, L, L, N, 3)
    X = X * MASK.unsqueeze(-1).unsqueeze(-1) # (B, L, L, N, 3)
    Y = Y * MASK.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) # (I, B, L, L, N, 3)

    # Local Centering
    X = X.reshape(B, L, N*L, 3) # (B, L, N*L, 3)
    Y = Y.reshape(I, B, L, N*L, 3) # (I, B, L, N*L, 3)

    valid_atom = N * MASK.sum(dim=-1) # (B, L)
    X_center = X.sum(dim=(-2)) / valid_atom.unsqueeze(-1) # (B, L, 3)
    Y_center = Y.sum(dim=(-2)) / valid_atom.unsqueeze(-1) # (I, B, L, 3)
    X = X - X_center.unsqueeze(-2) # (B, L, N*L, 3)
    Y = Y - Y_center.unsqueeze(-2) # (I, B, L, N*L, 3)
    X = X.reshape(B, L, L, N, 3) # (B, L, L, N, 3)
    Y = Y.reshape(I, B, L, L, N, 3) # (I, B, L, L, N, 3)
    X = X * MASK.unsqueeze(-1).unsqueeze(-1)
    Y = Y * MASK.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
    X = X.reshape(B, L, N*L, 3) # (B, L, N*L, 3)
    Y = Y.reshape(I, B, L, N*L, 3) # (I, B, L, N*L, 3)
    H = torch.einsum("bijx, abijy -> abixy", X, Y) # (I, B, L, 3, 3)
    I, B, L = H.shape[:3]
    H = H.reshape(I*B*L, 3, 3).float() # (I * B * L, 3, 3)
    U, S, V = torch.svd(H) # U : (I * B * L, 3, 3), S : (I * B * L, 3), V : (I * B * L, 3, 3)
    # Ensure a proper rotation matrix
    VU = V @ U.transpose(-1, -2)
    d = torch.sign(torch.det(VU.float())) # (I * B * L, 1)
    S = torch.eye(3).unsqueeze(0).repeat(I*B*L, 1, 1) # (I * B * L, 3, 3)
    S = S.to(X.device)
    S[:, 2, 2] = d
    R = V @ S @ U.transpose(-1, -2) # (I * B * L, 3, 3)
    R = R.reshape(I, B, L, 3, 3) # (I, B, L, 3, 3)
    return R.detach() # (I, B, L, 3, 3)


def calc_ChainAlignment_Backbone_Displacement_Loss(true, pred, mask_2d, chain_mask, d_clamp = 10.0, d_clamp_inter=30.0, A = 3 * 10.0, gamma=1.0, reduction = "sum", eps=1e-4):
    '''
    true: set of points (B, L, 27, 3)
    pred: set of points (I, B, L, 27, 3)
    mask_2d : (B, L, L)
    chain_mask: (B, L, L)
    '''
    I, B, L, n_atoms, _ = pred.shape
    assert B == 1

    true = true.detach()
    # pred = pred[:,mask_BB].unsqueeze(1)
    true_backbone = true[:,:,:3,:] # (B, L, 3, 3)
    pred_backbone = pred[:,:,:,:3,:] # (I, B, L, 3, 3)

    Chain_Alignment_Rotation_matrix = get_Chain_Alignment_Rotation_matrix(true_backbone, pred_backbone, mask_2d, chain_mask) # (I, B, L, 3, 3)
    t_true = true_backbone[:,None,:,:,:] - true_backbone[:,:,None,:,:] # (B, L, L, 27, 3)

    t_pred = pred_backbone[:,:,None,:,:,:] - pred_backbone[:,:,:,None,:,:] # (I, B, L, L, 27, 3)
    # t_pred = torch.einsum('ablmij, abmjk -> ablmik', t_pred, Chain_Alignment_Rotation_matrix) # (I, B, L, L, 3, 3)
    t_pred = torch.einsum('ablmij, abljk -> ablmik', t_pred, Chain_Alignment_Rotation_matrix) # (I, B, L, L, 3, 3)
    
    # Centering is not needed because we use displacement.
    l2 = torch.square(t_true - t_pred).sum(dim=-1) # (I, B, L, L, 3)

    # Chain Length Penalty
    chain_avg = chain_mask.sum(dim=-1) # (B, L)
    chain_avg = torch.ones_like(chain_mask) / chain_avg.unsqueeze(-1) # (B, L, L)
    idxs = torch.arange(L-1)
    chain_num = L - torch.sum(chain_mask[:,idxs,idxs+1])

    # ignore intra-chain loss
    intra_chain_mask = ~chain_mask.bool() # (B, L, L)
    l2 = l2 * intra_chain_mask.unsqueeze(0).unsqueeze(-1) # (I, B, L, L, 3)

    if d_clamp is not None :
        clamp = torch.where(chain_mask.bool(), d_clamp ** 2, d_clamp_inter ** 2) # (B, L, L)
        # clamp = clamp[None] # (1, B, L, L)

        clamp = clamp.unsqueeze(0).unsqueeze(-1).float() # (1, B, L, L, 1)
        l2 = torch.clamp(l2, max= clamp)
    l2 = torch.sum(l2,dim=(-1)) # (I, B, L, L)
    l2 = l2 * mask_2d.unsqueeze(0).float() # (I, B, L, L)
    Displacement_Loss = torch.sqrt(l2 +1e-4)# (I, B, L, L)
    Displacement_Loss = Displacement_Loss * chain_avg.unsqueeze(0) # (I, B, L, L)
    Displacement_Loss = Displacement_Loss / A
    # visualize_2D_heatmap(Displacement_Loss[0,0], file_name = "Displacement_Loss_"+file_name, heatmap_dir = "LADE_visualize/")
    # Displacement_Loss = Displacement_Loss.sum(dim=(-1,-2)) / float(L*L) # (I, B)
    Displacement_Loss = Displacement_Loss.sum(dim=(-1,-2)) / float(L) # (I, B)
    Displacement_Loss = Displacement_Loss / chain_num # (I, B)

    # weighting loss
    Displacement_Loss = 0.5 * torch.mean(Displacement_Loss, dim=0) + 0.5 * Displacement_Loss[-1] # (B)
    return Displacement_Loss
    # Actually, in my model batch size is always 1, so I don't need to consider batch size.

def calc_inner_str_loss(R_residue, T_residue, true, mask_2d, chain_mask, A = 10.0, gamma = 1.0, reduction = "sum"):
    true = true.detach()
    # Inner FAPE
    t_true = get_t(true[:,0,:], true[:,1,:], true[:,2,:])
    t_pred = T_residue[:,:,None,:] - T_residue[:,:,:,None] # (I, B, L, L, 3)
    t_pred = torch.einsum('iblkj, iblmk -> iblmj', R_residue, t_pred) # (I, B, L, L, 3)    
    diff = torch.sqrt(torch.square(t_true-t_pred).sum(dim=-1) + 1e-4) # (I, B, L, L)
    diff = diff * chain_mask.unsqueeze(0).float()
    diff = diff / A

    I, B, L = diff.shape[:3]

    # weighting loss
    w_loss = torch.pow(torch.full((I,), gamma, device=true.device), torch.arange(I, device=true.device))
    w_loss = torch.flip(w_loss, (0,))
    w_loss = w_loss / w_loss.sum() # (I)

    if reduction == "sum":
        diff = diff.sum(dim=(1,2,3)) / chain_mask.sum() # (I)
        Inner_FAPE = (w_loss * diff).sum() # (1)
    elif reduction == "none": 
        diff = diff.sum(dim=(2,3)) / chain_mask.sum(dim=(1,2)) # (I, B)
        Inner_FAPE = (w_loss.unsqueeze(-1) * diff).sum(dim=0) # (B)

    # Inner LADE
    R0, T0 = rigid_from_3_points(true[:,:,0], true[:,:,1], true[:,:,2]) # (B,L,3,3), (B,L,3)
    R0_inv = R0.transpose(-1,-2)
    xyz_0 = einsum('blij,blaj->blai', R0_inv, true-T0.unsqueeze(-2)) # (B,L,N,3)
    pred = einsum('iblkj,blaj->iblak', R_residue, xyz_0) + T_residue.unsqueeze(-2) # (I,B,L,N,3)

    # pred = pred[:,mask_BB].unsqueeze(1)
    true_backbone = true[:,:,:3,:] # (B, L, 3, 3)
    pred_backbone = pred[:,:,:,:3,:] # (I, B, L, 3, 3)

    Local_Alignment_Rotation_matrix = get_Local_Alignment_Rotation_matrix(true_backbone, pred_backbone, mask_2d, chain_mask, d_clamp=15.0) # (I, B, L, 3, 3)
    t_true = true_backbone[:,None,:,:,:] - true_backbone[:,:,None,:,:] # (B, L, L, 27, 3)

    t_pred = pred_backbone[:,:,None,:,:,:] - pred_backbone[:,:,:,None,:,:] # (I, B, L, L, 27, 3)
    # t_pred = torch.einsum('ablmij, abmjk -> ablmik', t_pred, Local_Alignment_Rotation_matrix) # (I, B, L, L, 3, 3)
    t_pred = torch.einsum('ablmij, abljk -> ablmik', t_pred, Local_Alignment_Rotation_matrix) # (I, B, L, L, 3, 3)
    t_map_list = [t_true[0], t_pred[0,0]]
    
    # Centering is not needed because we use displacement.
    l2 = torch.square(t_true - t_pred).sum(dim=-1) # (I, B, L, L, 3)

    mask_2d = mask_2d * chain_mask # (B, L, L)

    l2 = torch.sum(l2,dim=(-1)) # (I, B, L, L)
    # PSK 20231217
    l2 = l2 * mask_2d.unsqueeze(0).float()
    Inner_LADE = torch.sqrt(l2 +1e-4)# (I, B, L, L)
    Inner_LADE = Inner_LADE / (3*A)
    # visualize_2D_heatmap(Displacement_Loss[0,0], file_name = "Displacement_Loss_"+file_name, heatmap_dir = "LADE_visualize/")
    Inner_LADE = Inner_LADE.sum(dim=(-1,-2)) / float(L*L) # (I, B)
    Inner_LADE = (w_loss.unsqueeze(-1) * Inner_LADE).sum(dim=0) # (B)
    if reduction == "sum":
        Inner_LADE = Inner_LADE.sum() # (1)
    
    return Inner_FAPE, Inner_LADE

def calc_c6d_loss(logit_s, label_s, mask_2d, eps=1e-5):
    loss_s = list()
    for i in range(len(logit_s)):
        loss = nn.CrossEntropyLoss(reduction='none')(logit_s[i], label_s[...,i]) # (B, L, L)
        loss = (mask_2d*loss).sum(dim=(1,2)) / (mask_2d.sum() + eps) # (I)
        loss = 0.5*loss.mean() + 0.5*loss[-1]
        loss_s.append(loss)
    loss_s = torch.stack(loss_s) # (4)
    return loss_s

def calc_Ca_distogram_loss(distogram_logit, label_s, mask_2d, eps=1e-5):
    loss = nn.CrossEntropyLoss(reduction='none')(distogram_logit, label_s[...,0]) # (B, L, L)
    loss = (mask_2d*loss).sum(dim=(1,2)) / (mask_2d.sum() + eps) # (B,)
    return loss

# use improved coordinate frame generation
def get_t(N, Ca, C, non_ideal=False, eps=1e-5):
    # N, Ca, C :  (I, B, L, 3)
    I,B,L=N.shape[:3]
    Rs = torch.zeros(I, B, L, 3, 3, device=N.device)
    Ts = torch.zeros(I, B, L, 3, device=N.device)
    for bb in range(B):
        Rs[:,bb], Ts[:,bb] = rigid_from_3_points(N[:,bb].view(I,L,3), Ca[:,bb].view(I,L,3), C[:,bb].view(I,L,3), non_ideal=non_ideal, eps=eps)
        
    t = Ts[:,:,None] - Ts[:,:,:,None] # t[0,1] = residue 0 -> residue 1 vector
    return einsum('iblkj, iblmk -> iblmj', Rs, t) # (I,B,L,L,3)

# use improved coordinate frame generation
def get_t_full(xyz_full, seq, non_ideal=False, eps=1e-5):
    # xyz_full : (I,B,L,14,3) or (I,B,L,27,3)
    # seq :  query_sequence : (B, L)
    N, Ca, C = xyz_full[:,:,:,0], xyz_full[:,:,:,1], xyz_full[:,:,:,2]

    tip_atoms = extract_tip_atom_xyz(seq, xyz_full, extract_atom_number=3) # (I,B,L,3,3)
    atom1, atom2, atom3 = tip_atoms[:,:,:,0], tip_atoms[:,:,:,1], tip_atoms[:,:,:,2]
    I,B,L=N.shape[:3]
    R_bb = torch.zeros(I, B, L, 3, 3, device=N.device)
    T_bb = torch.zeros(I, B, L, 3, device=N.device)

    R_sc = torch.zeros(I, B, L, 3, 3, device=N.device)
    T_sc = torch.zeros(I, B, L, 3, device=N.device)

    for bb in range(B):
        R_bb[:,bb], T_bb[:,bb] = rigid_from_3_points(N[:,bb].view(I,L,3), Ca[:,bb].view(I,L,3), C[:,bb].view(I,L,3), non_ideal=non_ideal, eps=eps)
        R_sc[:,bb], T_sc[:,bb] = rigid_from_3_points(atom1[:,bb].view(I,L,3), atom2[:,bb].view(I,L,3), atom3[:,bb].view(I,L,3), non_ideal=non_ideal, eps=eps)

    R_full = torch.cat([R_bb, R_sc], dim=2) # (I,B,2L,3,3)
    T_full = torch.cat([T_bb, T_sc], dim=2) # (I,B,2L,3)
        
    t = T_full[:,:,None] - T_full[:,:,:,None] # t[0,1] = residue 0 -> residue 1 vector
    return einsum('iblkj, iblmk -> iblmj', R_full, t) # (I,B,L,L,3)


# use improved coordinate frame generation
def get_t_Cbeta(N, Ca, C, Cb, non_ideal=False, eps=1e-5):
    I,B,L=N.shape[:3]
    Rs, _ = rigid_from_3_points(N.view(I*B,L,3), Ca.view(I*B,L,3), C.view(I*B,L,3), non_ideal=non_ideal, eps=eps)
    Rs = Rs.view(I,B,L,3,3)
    Ts = Cb
    Ts = Ts.view(I,B,L,3)
    t = Ts[:,:,None] - Ts[:,:,:,None] # t[0,1] = residue 0 -> residue 1 vector
    return einsum('iblkj, iblmk -> iblmj', Rs, t) # (I,B,L,L,3)

def calc_str_loss(pred, true, logit_pae, mask_2d, same_chain, ignore_interchain=[], d_clamp=10.0, d_clamp_inter=30.0, A=10.0, gamma=1.0, eps=1e-4, reduction = 'sum'):
    '''
    Calculate Backbone FAPE loss
    Input:
        - pred: predicted coordinates (I, B, L, n_atom, 3)
        - true: true coordinates (B, L, n_atom, 3)
        - ignore_interchain : (B, )
    Output: str loss
    '''
    I, B = pred.shape[0:2]
    true = true.unsqueeze(0) # (1, B, L, n_atom, 3)
    t_tilde_ij = get_t(true[:,:,:,0], true[:,:,:,1], true[:,:,:,2], non_ideal=True) # (1, B, L, L, 3)
    t_ij = get_t(pred[:,:,:,0], pred[:,:,:,1], pred[:,:,:,2]) # (I, B, L, L, 3)
    
    difference = torch.sqrt(torch.square(t_tilde_ij-t_ij).sum(dim=-1) + eps) # (I, B, L, L)
    eij_label = difference.clone().detach() # (I, B, L, L)

    if d_clamp != None:
        clamp = torch.where(same_chain.bool(), d_clamp, d_clamp_inter)
        clamp = clamp[None]
        difference = torch.clamp(difference, max=clamp)
    loss = difference / A # (I, B, L, L)

    # Get a mask information (ignore missing residue + inter-chain residues)
    # for positive cases, mask = mask_2d
    # for negative cases (non-interacting pairs) mask = mask_2d*same_chain
    mask = mask_2d.clone()
    for bb in range(B):
        ignore_interchain_inner = ignore_interchain[bb]
        if ignore_interchain_inner:
            mask[bb] = mask_2d[bb]*same_chain[bb]
    # calculate masked loss (ignore missing regions when calculate loss)
    if reduction == 'sum' :
        loss = (mask[None]*loss).sum(dim=(1,2,3)) / (mask.sum()+eps) # (I)
        # weighting loss
        w_loss = torch.pow(torch.full((I,), gamma, device=pred.device), torch.arange(I, device=pred.device))
        w_loss = torch.flip(w_loss, (0,))
        w_loss = w_loss / w_loss.sum()
        tot_loss = (w_loss * loss).sum()

    elif reduction == 'none':
        loss = (mask[None]*loss).sum(dim=(2,3)) / (mask.sum(dim=(1,2))+eps) # (I, B)
        # # weighting loss
        # w_loss = torch.pow(torch.full((I,), gamma, device=pred.device), torch.arange(I, device=pred.device)) # (I)
        # w_loss = torch.flip(w_loss, (0,)) # (I)
        # w_loss = w_loss / w_loss.sum() # (I)
        tot_loss = 0.5 * loss.mean(dim=0) + 0.5 * loss[-1] # (B)

    
    # calculate pae loss
    I_pae, nbin, L = logit_pae.shape[:3]
    bin_step = 0.5
    pae_bins = torch.linspace(bin_step, bin_step*(nbin-1), nbin-1, dtype=logit_pae.dtype, device=logit_pae.device)
    true_pae_label = torch.bucketize(eij_label, pae_bins, right=True).long() # (I, B, L, L)
    true_pae_label = true_pae_label.view(I_pae*B,L,L)
    # true_pae_label = true_pae_label.repeat(I_pae,1,1)

    pae_loss = torch.nn.CrossEntropyLoss(reduction='none')(logit_pae, true_pae_label) # (I_pae, L, L)

    if reduction == 'sum':
        pae_loss = (pae_loss * mask).sum() / (mask.sum() + eps)
    elif reduction == 'none':
        pae_loss = (pae_loss * mask).sum(dim=(1,2)) / (mask.sum(dim=(1,2)) + eps) # (I_pae)
        pae_loss = 0.5*pae_loss.mean() + 0.5*pae_loss[-1] # (1)

    return tot_loss, loss.detach(), pae_loss

def calc_str_loss_last(pred, true, logit_pae, mask_2d, same_chain, ignore_interchain=[], d_clamp=10.0, d_clamp_inter=30.0, A=10.0, gamma=1.0, eps=1e-4, reduction = 'sum'):
    '''
    Calculate Backbone FAPE loss
    Input:
        - pred: predicted coordinates (I, B, L, n_atom, 3)
        - true: true coordinates (B, L, n_atom, 3)
        - ignore_interchain : (B, )
    Output: str loss
    '''
    I, B = pred.shape[0:2]
    true = true.unsqueeze(0) # (1, B, L, n_atom, 3)
    t_tilde_ij = get_t(true[:,:,:,0], true[:,:,:,1], true[:,:,:,2], non_ideal=True)
    t_ij = get_t(pred[:,:,:,0], pred[:,:,:,1], pred[:,:,:,2])
    
    difference = torch.sqrt(torch.square(t_tilde_ij-t_ij).sum(dim=-1) + eps)
    eij_label = difference[-1].clone().detach()
    
    if d_clamp != None:
        clamp = torch.where(same_chain.bool(), d_clamp, d_clamp_inter)
        clamp = clamp[None]
        difference = torch.clamp(difference, max=clamp)
    loss = difference / A # (I, B, L, L)

    # Get a mask information (ignore missing residue + inter-chain residues)
    # for positive cases, mask = mask_2d
    # for negative cases (non-interacting pairs) mask = mask_2d*same_chain
    mask = mask_2d.clone()
    for bb in range(B):
        ignore_interchain_inner = ignore_interchain[bb]
        if ignore_interchain_inner:
            mask[bb] = mask_2d[bb]*same_chain[bb]
    # calculate masked loss (ignore missing regions when calculate loss)
    if reduction == 'sum' :
        loss = (mask[None]*loss).sum(dim=(1,2,3)) / (mask.sum()+eps) # (I)
        # weighting loss
        w_loss = torch.pow(torch.full((I,), gamma, device=pred.device), torch.arange(I, device=pred.device))
        w_loss = torch.flip(w_loss, (0,))
        w_loss = w_loss / w_loss.sum()
        tot_loss = (w_loss * loss).sum()

    elif reduction == 'none':
        loss = (mask[None]*loss).sum(dim=(2,3)) / (mask.sum(dim=(1,2))+eps) # (I, B)
        # # weighting loss
        # w_loss = torch.pow(torch.full((I,), gamma, device=pred.device), torch.arange(I, device=pred.device)) # (I)
        # w_loss = torch.flip(w_loss, (0,)) # (I)
        # w_loss = w_loss / w_loss.sum() # (I)
        tot_loss = 0.5 * loss.mean(dim=0) + 0.5 * loss[-1] # (B)

    
    # calculate pae loss
    nbin = logit_pae.shape[1]
    bin_step = 0.5
    pae_bins = torch.linspace(bin_step, bin_step*(nbin-1), nbin-1, dtype=logit_pae.dtype, device=logit_pae.device)
    true_pae_label = torch.bucketize(eij_label, pae_bins, right=True).long()
    pae_loss = torch.nn.CrossEntropyLoss(reduction='none')(
        logit_pae, true_pae_label)

    if reduction == 'sum':
        pae_loss = (pae_loss * mask).sum() / (mask.sum() + eps)
    elif reduction == 'none':
        pae_loss = (pae_loss * mask).sum(dim=(1,2)) / (mask.sum(dim=(1,2)) + eps)

    return tot_loss, loss.detach(), pae_loss



def calc_str_full_loss(pred, true, seq, logit_pae, mask_2d, same_chain, ignore_interchain=[], d_clamp=10.0, d_clamp_inter=30.0, A=10.0, gamma=1.0, eps=1e-4, reduction = 'sum'):
    '''
    Calculate Backbone FAPE loss
    Input:
        - pred: predicted coordinates (I, B, L, n_atom, 3)
        - true: true coordinates (B, L, n_atom, 3)
        - seq : query_sequence : (B, L)
        - logit_pae : logit_pae (I_pae, nbin, B, 2L, 2L)
        - ignore_interchain : (B, )
    Output: str loss
    '''
    I, B, L = pred.shape[0:3]
    true = true.unsqueeze(0) # (1, B, L, n_atom, 3)
    t_tilde_ij = get_t_full(true, seq, non_ideal=True) # (1, B, 2L, 2L, 3)
    t_ij = get_t_full(pred, seq, non_ideal=True) # (I, B, 2L, 2L, 3)

    difference = torch.sqrt(torch.square(t_tilde_ij-t_ij).sum(dim=-1) + eps) # (I, B, 2L, 2L)
    eij_label = difference.clone().detach() # (I, B, 2L, 2L)

    if d_clamp != None:
        clamp_full = torch.zeros(B, 2*L, 2*L, device=pred.device)
        clamp = torch.where(same_chain.bool(), d_clamp, d_clamp_inter)
        clamp_full[:,:L,:L] = clamp
        clamp_full[:,:L,L:] = clamp
        clamp_full[:,L:,L:] = clamp
        clamp_full[:,L:,:L] = clamp
        clamp = clamp_full[None]
        difference = torch.clamp(difference, max=clamp)
    loss = difference / A # (I, B, 2L, 2L)

    # Get a mask information (ignore missing residue + inter-chain residues)
    # for positive cases, mask = mask_2d
    # for negative cases (non-interacting pairs) mask = mask_2d*same_chain
    mask = mask_2d.clone()
    for bb in range(B):
        ignore_interchain_inner = ignore_interchain[bb]
        if ignore_interchain_inner:
            mask[bb] = mask_2d[bb]*same_chain[bb]

    #expand to 2L (L->2L)
    mask_full = torch.zeros(B, 2*L, 2*L, device=mask.device)
    mask_full[:, :L, :L] = mask
    mask_full[:, L:, :L] = mask
    mask_full[:, L:, L:] = mask
    mask_full[:, :L, L:] = mask
    mask = mask_full

    # calculate masked loss (ignore missing regions when calculate loss)
    if reduction == 'sum' :
        loss = (mask[None]*loss).sum(dim=(1,2,3)) / (mask.sum()+eps) # (I)
        # weighting loss
        w_loss = torch.pow(torch.full((I,), gamma, device=pred.device), torch.arange(I, device=pred.device))
        w_loss = torch.flip(w_loss, (0,))
        w_loss = w_loss / w_loss.sum()
        tot_loss = (w_loss * loss).sum()

    elif reduction == 'none':
        loss = (mask[None]*loss).sum(dim=(2,3)) / (mask.sum(dim=(1,2))+eps) # (I, B)
        tot_loss = 0.5 * loss.mean(dim=0) + 0.5 * loss[-1] # (B)


    # calculate pae loss
    I_pae, nbin, = logit_pae.shape[:2]
    bin_step = 0.5
    pae_bins = torch.linspace(bin_step, bin_step*(nbin-1), nbin-1, dtype=logit_pae.dtype, device=logit_pae.device)
    true_pae_label = torch.bucketize(eij_label, pae_bins, right=True).long() # (I, B, L, L)
    true_pae_label = true_pae_label.view(I_pae*B,2*L,2*L)
    # true_pae_label = true_pae_label.repeat(I_pae,1,1)

    pae_loss = torch.nn.CrossEntropyLoss(reduction='none')(logit_pae, true_pae_label) # (I_pae, L, L)

    if reduction == 'sum':
        pae_loss = (pae_loss * mask).sum() / (mask.sum() + eps)
    elif reduction == 'none':
        pae_loss = (pae_loss * mask).sum(dim=(1,2)) / (mask.sum(dim=(1,2)) + eps) # (I_pae)
        pae_loss = 0.5*pae_loss.mean() + 0.5*pae_loss[-1] # (1)

    return tot_loss, loss.detach(), pae_loss

def calc_consistency_loss(pred_sc_alpha, pred_sc, mask):
    # seq : (L,)
    # pred_all : (I,L,3,3)
    # pred_sc : (I,L,3,3)
    # mask : (L,27)
    # calc simple rmsd
    mask = torch.all(mask[:,:3], dim=-1) # (L)
    pred_sc_alpha = pred_sc_alpha[:,mask] # (I,L',3,3)
    pred_sc = pred_sc[:,mask] # (I,L',3,3)
    RMSD = torch.sqrt(torch.square(pred_sc_alpha - pred_sc).mean(dim=(-1,-2,-3))+1e-4) # (I)
    loss = 0.5*RMSD.mean() + 0.5*RMSD[-1]
    return loss


def calc_str_loss_for_PDB(pred, true, logit_pae, mask_2d, same_chain, ignore_interchain_list = [], d_clamp=10.0, d_clamp_inter=30.0, A=10.0, gamma=1.0, eps=1e-4, reduction = 'sum'):
    '''
    Calculate Backbone FAPE loss
    Input:
        - pred: predicted coordinates (I, B, L, n_atom, 3)
        - true: true coordinates (B, L, n_atom, 3)
        - ignore_interchain : (B, )
    Output: str loss
    '''
    I = pred.shape[0]
    B = pred.shape[1]
    true = true.unsqueeze(0)
    t_tilde_ij = get_t(true[:,:,:,0], true[:,:,:,1], true[:,:,:,2], non_ideal=True)
    t_ij = get_t(pred[:,:,:,0], pred[:,:,:,1], pred[:,:,:,2])
    
    difference = torch.sqrt(torch.square(t_tilde_ij-t_ij).sum(dim=-1) + eps)
    eij_label = difference[-1].clone().detach()
    
    if d_clamp != None:
        clamp = torch.where(same_chain.bool(), d_clamp, d_clamp_inter)
        clamp = clamp[None]
        difference = torch.clamp(difference, max=clamp)
    loss = difference / A # (I, B, L, L)

    # Get a mask information (ignore missing residue + inter-chain residues)
    # for positive cases, mask = mask_2d
    # for negative cases (non-interacting pairs) mask = mask_2d*same_chain
    mask = mask_2d.clone()
    for bb in range(B):
        ignore_interchain_inner = ignore_interchain_list[bb]
        if ignore_interchain_inner:
            # mask[bb] = mask_2d[bb]*same_chain[bb]
            mask[bb] = torch.zeros_like(mask_2d[bb])
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device), torch.tensor(0.0, device=pred.device), torch.tensor(0.0, device=pred.device)
    # # calculate masked loss (ignore missing regions when calculate loss)
    # loss = (mask[None]*loss).sum(dim=(1,2,3)) / (mask.sum()+eps) # (I)

    # # weighting loss
    # w_loss = torch.pow(torch.full((I,), gamma, device=pred.device), torch.arange(I, device=pred.device))
    # w_loss = torch.flip(w_loss, (0,))
    # w_loss = w_loss / w_loss.sum()

    # tot_loss = (w_loss * loss).sum()
    
    # # calculate pae loss
    # nbin = logit_pae.shape[1]
    # bin_step = 0.5
    # pae_bins = torch.linspace(bin_step, bin_step*(nbin-1), nbin-1, dtype=logit_pae.dtype, device=logit_pae.device)
    # true_pae_label = torch.bucketize(eij_label, pae_bins, right=True).long()
    # pae_loss = torch.nn.CrossEntropyLoss(reduction='none')(
    #     logit_pae, true_pae_label)

    # pae_loss = (pae_loss * mask).sum() / (mask.sum() + eps)
    # return tot_loss, loss.detach(), pae_loss

    # calculate masked loss (ignore missing regions when calculate loss)
    if reduction == 'sum' :
        loss = (mask[None]*loss).sum(dim=(1,2,3)) / (mask.sum()+eps) # (I)
        # weighting loss
        w_loss = torch.pow(torch.full((I,), gamma, device=pred.device), torch.arange(I, device=pred.device))
        w_loss = torch.flip(w_loss, (0,))
        w_loss = w_loss / w_loss.sum()
        tot_loss = (w_loss * loss).sum()

    elif reduction == 'none':
        loss = (mask[None]*loss).sum(dim=(2,3)) / (mask.sum(dim=(1,2))+eps) # (I, B)
        # weighting loss
        w_loss = torch.pow(torch.full((I,), gamma, device=pred.device), torch.arange(I, device=pred.device))
        w_loss = torch.flip(w_loss, (0,))
        w_loss = w_loss / w_loss.sum()
        tot_loss = (w_loss.unsqueeze(1) * loss).sum(dim=0) # (B)

    
    # calculate pae loss
    nbin = logit_pae.shape[1]
    bin_step = 0.5
    pae_bins = torch.linspace(bin_step, bin_step*(nbin-1), nbin-1, dtype=logit_pae.dtype, device=logit_pae.device)
    true_pae_label = torch.bucketize(eij_label, pae_bins, right=True).long()
    pae_loss = torch.nn.CrossEntropyLoss(reduction='none')(
        logit_pae, true_pae_label)

    if reduction == 'sum':
        pae_loss = (pae_loss * mask).sum() / (mask.sum() + eps)
    elif reduction == 'none':
        pae_loss = (pae_loss * mask).sum(dim=(1,2)) / (mask.sum(dim=(1,2)) + eps)

    return tot_loss, loss.detach(), pae_loss


def calc_value_loss(pred, true, mask_2d, logit_pae_neighbor, E_idx, eps=1e-4, reduction = 'sum'):
    '''
    Calculate Backbone FAPE loss
    Input:
        - pred: predicted coordinates (I, B, L, n_atom, 3)
        - true: true coordinates (B, L, n_atom, 3)
        - ignore_interchain : (B, )
        - logit_pae_neighbor : logit_pae_neighbor (I_pae, nbin, B, L, topk)
        - E_idx : (I, B, L, topk)
    Output: str loss
    '''
    I, B = pred.shape[0:2]
    true = true.unsqueeze(0) # (1, B, L, n_atom, 3)
    t_tilde_ij = get_t(true[:,:,:,0], true[:,:,:,1], true[:,:,:,2], non_ideal=True) # (1, B, L, L, 3)
    t_ij = get_t(pred[:,:,:,0], pred[:,:,:,1], pred[:,:,:,2]) # (I, B, L, L, 3)
    
    difference = torch.sqrt(torch.square(t_tilde_ij-t_ij).sum(dim=-1) + eps) # (I, B, L, L)
    eij_label = difference.clone().detach() # (I, B, L, L)
    
    # Get a mask information (ignore missing residue + inter-chain residues)
    # for positive cases, mask = mask_2d
    # for negative cases (non-interacting pairs) mask = mask_2d*same_chain
    
    eij_label_scattered = torch.gather(eij_label, -1, E_idx.unsqueeze(1)) # (I, B, L, topk)
    mask_2d = mask_2d.unsqueeze(0).repeat(I,1,1,1) # (I, B, L, L)
    mask_scattered = torch.gather(mask_2d, -1, E_idx.unsqueeze(1)) # (I, B, L, topk)
    mask_scattered = mask_scattered.squeeze(1) # Suppose B=1
    
    # calculate pae loss
    I_pae, nbin, L, K = logit_pae_neighbor.shape[:4]
    bin_step = 0.5
    pae_bins = torch.linspace(bin_step, bin_step*(nbin-1), nbin-1, dtype=logit_pae_neighbor.dtype, device=logit_pae_neighbor.device)
    true_pae_label = torch.bucketize(eij_label_scattered, pae_bins, right=True).long() # (I, B, L, topk)
    true_pae_label = true_pae_label.view(I_pae*B,L,K) 
    # true_pae_label = true_pae_label.repeat(I_pae,1,1)

    pae_loss = torch.nn.CrossEntropyLoss(reduction='none')(logit_pae_neighbor, true_pae_label) # (I_pae, L, K)

    if reduction == 'sum':
        pae_loss = (pae_loss * mask_scattered).sum() / (mask_scattered.sum() + eps)
    elif reduction == 'none':
        pae_loss = (pae_loss * mask_scattered).sum(dim=(1,2)) / (mask_scattered.sum(dim=(1,2)) + eps) # (I_pae)
        pae_loss = pae_loss.mean()

    return pae_loss

#resolve rotationally equivalent sidechains
def resolve_symmetry(xs, Rsnat_all, xsnat, Rsnat_all_alt, xsnat_alt, atm_mask):
    dists = torch.linalg.norm( xs[:,:,None,:] - xs[atm_mask,:][None,None,:,:], dim=-1)
    dists_nat = torch.linalg.norm( xsnat[:,:,None,:] - xsnat[atm_mask,:][None,None,:,:], dim=-1)
    dists_natalt = torch.linalg.norm( xsnat_alt[:,:,None,:] - xsnat_alt[atm_mask,:][None,None,:,:], dim=-1)

    drms_nat = torch.sum(torch.abs(dists_nat-dists),dim=(-1,-2))
    drms_natalt = torch.sum(torch.abs(dists_nat-dists_natalt), dim=(-1,-2))

    Rsnat_symm = Rsnat_all
    xs_symm = xsnat

    toflip = drms_natalt<drms_nat

    Rsnat_symm[toflip,...] = Rsnat_all_alt[toflip,...]
    xs_symm[toflip,...] = xsnat_alt[toflip,...]

    return Rsnat_symm, xs_symm

# resolve "equivalent" natives
def resolve_equiv_natives(xs, natstack, maskstack):
    if (len(natstack.shape)==4):
        return natstack, maskstack
    if (natstack.shape[1]==1):
        return natstack[:,0,...], maskstack[:,0,...]
    dx = torch.norm( xs[:,None,:,None,1,:]-xs[:,None,None,:,1,:], dim=-1)
    dnat = torch.norm( natstack[:,:,:,None,1,:]-natstack[:,:,None,:,1,:], dim=-1)
    delta = torch.sum( torch.abs(dnat-dx), dim=(-2,-1))
    return natstack[:,torch.argmin(delta),...], maskstack[:,torch.argmin(delta),...]


# resolve "equivalent" natives
@torch.no_grad()
def resolve_equiv_natives_distogram(logit_s, permuted_true_c6d_stack, permuted_mask_stack):
    # logit_s : (1, 37, L, L) (distance logit map)
    # true_logit_stack : (B, L, L)
    # mask_stack : (B, L, L)

    B = permuted_true_c6d_stack.shape[0]
    permuted_distance_map = permuted_true_c6d_stack[...,0]
    PARAMS = {
        "DMIN"    : 2.0,
        "DMAX"    : 20.0,
        "DBINS"   : 36,
        "ABINS"   : 36,
    }
    dbins = torch.linspace(PARAMS['DMIN'], PARAMS['DMAX'], PARAMS['DBINS']+1, device=logit_s.device)

    p_dist_s = torch.nn.functional.softmax(logit_s, dim=1) # (1, 37, L, L)
    p_dist_s = dbins[None,:,None,None] * p_dist_s # (1, 37, L, L)
    p_dist_s = p_dist_s.unsqueeze(1).expand(-1, B, -1, -1, -1) # (1, B, 37, L, L)
    p_dist_s = p_dist_s.permute(0,1,3,4,2).reshape(-1, PARAMS['DBINS']+1) # (B*L*L, 37)

    cross_entropy = torch.nn.CrossEntropyLoss(reduction='none')
    permuted_distance_map = permuted_distance_map.reshape(-1)
    loss = cross_entropy(p_dist_s, permuted_distance_map.long()) # (B, L*L)
    loss = loss.reshape(B,-1) * permuted_mask_stack.reshape(B, -1) # (B, L*L)
    loss = loss.sum(dim=-1) / (permuted_mask_stack.sum(dim=-1).sum(dim=-1) + 1e-4) # (B, )

    true_idx = loss.argmin() 

    true_c6d = permuted_true_c6d_stack[true_idx].unsqueeze(0)
    mask = permuted_mask_stack[true_idx].unsqueeze(0)

    return true_c6d, mask

@torch.no_grad()
def resolve_equiv_natives_distogram_log_distogram(logit_s, permuted_true_c6d_stack, permuted_mask_stack, same_chain,
                                                  permuted_true_crds = None, permuted_mask_crds_stack=None):
    # logit_s : (1, 37, L, L) (distance logit map)
    # true_logit_stack : (B, L, L)
    # mask_stack : (B, L, L)

    B = permuted_true_c6d_stack.shape[0]
    permuted_distance_map = permuted_true_c6d_stack[...,0]
    PARAMS = {
        "DMIN"    : 2.0,
        "DMAX"    : 84.0,
        "DBINS"   : 64,
        "ABINS"   : 36,
    }

    # Define the bin edges
    bin_edges = [2.5, 12.0, 32.0, 72.0, 84.0]
    bin_steps = [0.5, 1.0, 2.0, 4.0]

    # Initialize bins
    bins = [1.25]
    
    # Create bins for the first range (2.0 - 12.0) with step 0.5
    bins.extend(torch.arange(bin_edges[0], bin_edges[1], bin_steps[0]))
    
    # Create bins for the second range (12.0 - 32.0) with step 1.0
    bins.extend(torch.arange(bin_edges[1], bin_edges[2], bin_steps[1]))
    
    # Create bins for the third range (32.0 - 72.0) with step 2.0
    bins.extend(torch.arange(bin_edges[2], bin_edges[3], bin_steps[2]))
    
    # Create bins for the fourth range (72.0 - 84.0) with step 4.0
    bins.extend(torch.arange(bin_edges[3], bin_edges[4], bin_steps[3]))
    
    # Add the last bin for distances larger than 84
    bins.append(84.0)
    
    bins = torch.tensor(bins, device=logit_s.device, dtype=logit_s.dtype)

    p_dist_s = torch.nn.functional.softmax(logit_s, dim=1) # (1, 37, L, L)
    p_dist_s = bins[None,:,None,None] * p_dist_s # (1, 37, L, L)
    p_dist_s = p_dist_s.unsqueeze(1).expand(-1, B, -1, -1, -1) # (1, B, 37, L, L)
    p_dist_s = p_dist_s.permute(0,1,3,4,2).reshape(-1, PARAMS['DBINS']) # (B*L*L, 37)

    cross_entropy = torch.nn.CrossEntropyLoss(reduction='none')
    permuted_distance_map = permuted_distance_map.reshape(-1)
    loss = cross_entropy(p_dist_s, permuted_distance_map.long()) # (B, L*L)
    loss = loss.reshape(B,-1) * permuted_mask_stack.reshape(B, -1) # (B, L*L)
    loss = loss.sum(dim=-1) / (permuted_mask_stack.sum(dim=-1).sum(dim=-1) + 1e-4) # (B, )

    true_idx = loss.argmin()

    true_c6d = permuted_true_c6d_stack[true_idx].unsqueeze(0)
    mask = permuted_mask_stack[true_idx].unsqueeze(0)
    same_chain = same_chain[true_idx].unsqueeze(0)
    if permuted_true_crds is not None:
        true_xyz = permuted_true_crds[true_idx].unsqueeze(0)
        mask_crds = permuted_mask_crds_stack[true_idx].unsqueeze(0)
        return true_xyz, true_c6d, mask, mask_crds, same_chain
    else:
        return true_c6d, mask, same_chain

def resolve_symmetry_predictions(pred, true, mask, Lasu):
    # pred (N,B,Lpred,natom,3)
    # true (B,Ltrue,natom,3)
    # mask (B,Ltrue,natom)
    # symmR (S,3,3)
    
    N,B,Lpred = pred.shape[:3]
    Ltrue = true.shape[1]
    Opred = Lpred//Lasu
    Otrue = Ltrue//Lasu
    if (Opred < Otrue):
        print (Opred,Otrue,Lpred,Ltrue,Lasu)

    # U[i] rotates layer i pred to native[0]
    r, U, cP, cT = calc_rmsd(pred[:,:,:Lasu].detach(), true[:,:Lasu], mask[:,:Lasu]) # no grads through RMSd

    # get com for each subunit in pred, align to true
    pcoms = (
        torch.sum(
            pred[:,:,:,1].view(N,Opred,Lasu,3).detach()
            *mask[0,:Lasu,1].view(1,1,Lasu,1)
            , dim=-2)
        / torch.sum(mask[0,:Lasu,1].view(1,1,Lasu,1), dim=-2)
    )
    pcoms = torch.einsum('lij,lsj->lsi',U,pcoms-cP)+cT

    # get com for each subunit in true
    ncoms = (
        torch.sum(
            true[0,:,1].view(-1,Lasu,3).detach()
            *mask[0,:,1,None].view(-1,Lasu,1)
            , dim=-2)
        / torch.sum(mask[0,:,1].view(-1,Lasu,1), dim=-2)
    )
    ds = torch.linalg.norm(pcoms[:,None] - ncoms[None,:,None], dim=-1) # (N,Otrue,Opred)

    # find correspondance P->T
    mapping_T_to_P = torch.full((N,Otrue),-1, device=ds.device)
    for i in range(Otrue):
        minj, dj = torch.min(ds, dim=2)
        di = torch.argmin(minj, dim=1)
        dj = dj.gather(1,di[:,None]).squeeze(1)
        mapping_T_to_P.scatter_(1,di[:,None],dj[:,None])
        ds.scatter_(1,di[:,None,None].repeat(1,1,Opred),torch.full((N,1,Opred),9999.0, device=ds.device))
        ds.scatter_(2,dj[:,None,None].repeat(1,Otrue,1),torch.full((N,Otrue,1),9999.0, device=ds.device))

    # convert subunit indices to residue indices
    mapping_T_to_P = torch.repeat_interleave(mapping_T_to_P,Lasu,dim=1)
    mapping_T_to_P = mapping_T_to_P*Lasu + torch.arange(Lasu, device=ds.device).repeat(1,Otrue)
    return mapping_T_to_P

#torsion angle predictor loss
def torsionAngleLoss( alpha, alphanat, alphanat_alt, tors_mask, tors_planar, eps=1e-4 ):
    I = alpha.shape[0]
    lnat = torch.sqrt( torch.sum( torch.square(alpha), dim=-1 ) + eps )
    anorm = alpha / (lnat[...,None] + eps)

    l_tors_ij = torch.min(
            torch.sum(torch.square( anorm - alphanat[None] ),dim=-1),
            torch.sum(torch.square( anorm - alphanat_alt[None] ),dim=-1)
        )

    l_tors = torch.sum( l_tors_ij*tors_mask[None] ) / (torch.sum( tors_mask )*I + eps)
    l_norm = torch.sum( torch.abs(lnat-1.0)*tors_mask[None] ) / (torch.sum( tors_mask )*I + eps)
    l_planar =  torch.abs( alpha[...,0] )*tors_planar[None].float()
    l_planar = torch.sum(l_planar) / (torch.sum( tors_planar )*I + eps)

    return l_tors+0.02*l_norm+0.02*l_planar

def compute_FAPE(Rs, Ts, xs, Rsnat, Tsnat, xsnat, Z=10.0, dclamp=10.0, eps=1e-4):
    # TODO why Ts and xs have different shape?
    # print(f"Rs shape={Rs.shape}, Ts shape={Ts.shape}, xs shape={xs.shape}")
    # Rs : (I, num_of_atom, 3, 3)
    # Ts : (I, num_of_atom, 3)
    # xs : (I, num_of_atom, 3, 3)
    # Rsnat : (num_of_atom, 3, 3)
    # Tsnat : (num_of_atom, 3)
    # xsnat : (num_of_atom, 3, 3)

    # print(f"Rs shape={Rs.shape}, Ts shape={Ts.shape}, xs shape={xs.shape}")
    # print(f"Rsnat shape={Rsnat.shape}, Tsnat shape={Tsnat.shape}, xsnat shape={xsnat.shape}")
    xij = torch.einsum('nrji,nrsj->nrsi', Rs, xs[:,None,...] - Ts[:,:,None,...]) # ( I, n1, n2, 3)
    xij_t = torch.einsum('rji,rsj->rsi', Rsnat, xsnat[None,...] - Tsnat[:,None,...]) # (n1,n2, 3)
    xij_t = xij_t.unsqueeze(0) # (1, num_of_atom, 3, 3)

    diff = torch.sqrt( torch.sum( torch.square(xij-xij_t), dim=-1 ) + eps )
    loss = (1.0/Z) * (torch.clamp(diff, max=dclamp)).mean()

    return loss

def angle(a, b, c, eps=1e-4):
    '''
    Calculate cos/sin angle between ab and cb
    a,b,c have shape of (B, L, 3)
    '''
    B,L = a.shape[:2]

    u1 = a-b
    u2 = c-b

    u1_norm = torch.norm(u1, dim=-1, keepdim=True) + eps
    u2_norm = torch.norm(u2, dim=-1, keepdim=True) + eps

    # normalize u1 & u2 --> make unit vector
    u1 = u1 / u1_norm
    u2 = u2 / u2_norm
    u1 = u1.reshape(B*L, 3)
    u2 = u2.reshape(B*L, 3)

    # sin_theta = norm(a cross b)/(norm(a)*norm(b))
    # cos_theta = norm(a dot b) / (norm(a)*norm(b))
    sin_theta = torch.norm(torch.cross(u1, u2, dim=1), dim=1, keepdim=True).reshape(B, L, 1) # (B,L,1)
    cos_theta = torch.matmul(u1[:,None,:], u2[:,:,None]).reshape(B, L, 1)
    
    return torch.cat([cos_theta, sin_theta], axis=-1) # (B, L, 2)

def length(a, b):
    return torch.norm(a-b, dim=-1)

def torsion(a,b,c,d, eps=1e-4):
    #A function that takes in 4 atom coordinates:
    # a - [B,L,3]
    # b - [B,L,3]
    # c - [B,L,3]
    # d - [B,L,3]
    # and returns cos and sin of the dihedral angle between those 4 points in order a, b, c, d
    # output - [B,L,2]
    u1 = b-a
    u1 = u1 / (torch.norm(u1, dim=-1, keepdim=True) + eps)
    u2 = c-b
    u2 = u2 / (torch.norm(u2, dim=-1, keepdim=True) + eps)
    u3 = d-c
    u3 = u3 / (torch.norm(u3, dim=-1, keepdim=True) + eps)
    #
    t1 = torch.cross(u1, u2, dim=-1) #[B, L, 3]
    t2 = torch.cross(u2, u3, dim=-1)
    t1_norm = torch.norm(t1, dim=-1, keepdim=True)
    t2_norm = torch.norm(t2, dim=-1, keepdim=True)
    
    cos_angle = torch.matmul(t1[:,:,None,:], t2[:,:,:,None])[:,:,0]
    sin_angle = torch.norm(u2, dim=-1,keepdim=True)*(torch.matmul(u1[:,:,None,:], t2[:,:,:,None])[:,:,0])
    
    cos_sin = torch.cat([cos_angle, sin_angle], axis=-1)/(t1_norm*t2_norm+eps) #[B,L,2]
    return cos_sin

def calc_BB_bond_geom(pred, idx, eps=1e-4, ideal_NC=1.329, ideal_CACN=-0.4415, ideal_CNCA=-0.5255, sig_len=0.02, sig_ang=0.05, reduction = "sum"):
    '''
    Calculate backbone bond geometry (bond length and angle) and put loss on them
    Input:
     - pred: predicted coords (B, L, :, 3), 0; N / 1; CA / 2; C
     - true: True coords (B, L, :, 3)
    Output:
     - bond length loss, bond angle loss
    '''
    def cosangle( A,B,C ):
        AB = A-B
        BC = C-B
        ABn = torch.sqrt( torch.sum(torch.square(AB),dim=-1) + eps)
        BCn = torch.sqrt( torch.sum(torch.square(BC),dim=-1) + eps)
        return torch.clamp(torch.sum(AB*BC,dim=-1)/(ABn*BCn), -0.999,0.999)

    B, L = pred.shape[:2]

    bonded = (idx[:,1:] - idx[:,:-1])==1

    # bond length: N-CA, CA-C, C-N
    blen_CN_pred  = length(pred[:,:-1,2], pred[:,1:,0]).reshape(B,L-1) # (B, L-1)
    CN_loss = bonded*torch.clamp( torch.square(blen_CN_pred - ideal_NC) - sig_len**2, min=0.0 )
    if reduction == "sum":
        n_viol = (CN_loss > 0.0).sum()
        blen_loss = CN_loss.sum() / (n_viol + eps)
    elif reduction == "none":
        blen_loss = CN_loss.sum(dim=1) / (CN_loss.sum(dim=1) + eps) # (B,)

    # bond angle: CA-C-N, C-N-CA
    bang_CACN_pred = cosangle(pred[:,:-1,1], pred[:,:-1,2], pred[:,1:,0]).reshape(B,L-1)
    bang_CNCA_pred = cosangle(pred[:,:-1,2], pred[:,1:,0], pred[:,1:,1]).reshape(B,L-1)
    CACN_loss = bonded*torch.clamp( torch.square(bang_CACN_pred - ideal_CACN) - sig_ang**2,  min=0.0 )
    CNCA_loss = bonded*torch.clamp( torch.square(bang_CNCA_pred - ideal_CNCA) - sig_ang**2,  min=0.0 )
    bang_loss = CACN_loss + CNCA_loss
    if reduction == "sum":
        n_viol = (bang_loss > 0.0).sum()
        bang_loss = bang_loss.sum() / (n_viol + eps)
    elif reduction == "none":
        bang_loss = bang_loss.sum(dim=1) / (bang_loss.sum(dim=1) + eps)

    return blen_loss, bang_loss

def calc_intra_inter_c6d_loss(logit_s, label_s, mask_2d, same_chain, eps=1e-4):
    intrachain_loss_s = list()
    interchain_loss_s = list()

    I = logit_s[0].shape[0]
    for i in range(len(logit_s)):
        loss = nn.CrossEntropyLoss(reduction='none')(logit_s[i], label_s[...,i].repeat(I,1,1)) # (B, L, L)
        same_chain = same_chain * mask_2d
        diff_chain = (1 - same_chain)
        intrachain_loss = (same_chain*loss).sum(dim=(1,2)) / (same_chain.sum() + eps)
        interchain_loss = (diff_chain*loss).sum(dim=(1,2)) / (diff_chain.sum() + eps)

        intrachain_loss = 0.5*intrachain_loss.mean() + 0.5*intrachain_loss[-1]
        interchain_loss = 0.5*interchain_loss.mean() + 0.5*interchain_loss[-1]

        intrachain_loss_s.append(intrachain_loss)
        interchain_loss_s.append(interchain_loss)
    intrachain_loss_s = torch.stack(intrachain_loss_s) # (I)
    interchain_loss_s = torch.stack(interchain_loss_s) # (I)
    return intrachain_loss_s, interchain_loss_s

def calc_chain_CoM_loss(pred, true, chain_break, reduction = "sum"):
    # pred : (I, B, L, 14, 3) or (I,B,L,27,3)
    # true : (B, L, 14, 3)
    I = pred.shape[0]
    true = true.detach()
    
    pred_Ca = pred[:,:,:,1] # (I, B, L, 3)
    true_Ca = true[:,:,1] # (B,L,3)

    pred_chain_CoM = []
    true_chain_CoM = []

    chain_num = len(chain_break)
    if chain_num == 1:
        return torch.tensor(0.0, device=pred.device)

    for chain_idx, (chain_start, chain_end) in chain_break.items():
        pred_chain = pred_Ca[:,:,chain_start:chain_end+1].clone() # (I, B, L_chain, 3)
        true_chain = true_Ca[:,chain_start:chain_end+1].clone() # (B, L_chain, 3)
        pred_CoM = torch.mean(pred_chain, dim=2) # (I, B, 3)
        true_CoM = torch.mean(true_chain, dim=1) # (B, 3)
        pred_chain_CoM.append(pred_CoM) # (I, B, 3)
        true_chain_CoM.append(true_CoM) # (B, 3)


    pred_chain_CoM = torch.stack(pred_chain_CoM, dim=2) # (I, B, num_of_chain, 3)
    true_chain_CoM = torch.stack(true_chain_CoM, dim=1) # (B, num_of_chain, 3)
    pred_chain_CoM_map = torch.cdist(pred_chain_CoM, pred_chain_CoM, p=2) # (I, B, num_of_chain, num_of_chain)
    true_chain_CoM_map = torch.cdist(true_chain_CoM, true_chain_CoM, p=2) # (B, num_of_chain, num_of_chain)
    true_chain_CoM_map = true_chain_CoM_map.unsqueeze(0) # (1, B, num_of_chain, num_of_chain)

    # following AF multimer
    scale = 1/20
    dist = 4
    chain_CoM_loss = scale * (pred_chain_CoM_map - true_chain_CoM_map + dist) # (I, B, num_of_chain, num_of_chain)
    chain_CoM_loss = torch.min(chain_CoM_loss, torch.zeros_like(chain_CoM_loss)) # (I, B, num_of_chain, num_of_chain)
    chain_CoM_loss = torch.square(chain_CoM_loss) # (I, B, num_of_chain, num_of_chain)
    chain_CoM_loss = chain_CoM_loss.sum(dim=(1,2,3)) / (chain_num*(chain_num-1)) # (I)

    if reduction == "sum":
        chain_CoM_loss = chain_CoM_loss.sum()
    elif reduction == "none":
        chain_CoM_loss = 0.5*chain_CoM_loss.mean() + 0.5*chain_CoM_loss[-1]

    return chain_CoM_loss




# Rosetta-like version of LJ (fa_atr+fa_rep)
#   lj_lin is switch from linear to 12-6.  Smaller values more sharply penalize clashes
def calc_lj(
    seq, xs, aamask, same_chain, ljparams, ljcorr, num_bonds, use_H=False, ignore_interchain=True,
    lj_lin=0.75, lj_hb_dis=3.0, lj_OHdon_dis=2.6, lj_hbond_hdis=1.75, 
    lj_maxrad=-1.0, eps=1e-4, normalize=True, reswise=False, atom_mask=None,
):
    def ljV(dist, sigma, epsilon, lj_lin, lj_maxrad):
        linpart = dist<lj_lin*sigma
        deff = dist.clone()
        deff[linpart] = lj_lin*sigma[linpart]
        sd = sigma / deff
        sd2 = sd*sd
        sd6 = sd2 * sd2 * sd2
        sd12 = sd6 * sd6
        ljE = epsilon * (sd12 - 2 * sd6)
        ljE[linpart] += epsilon[linpart] * (
            -12 * sd12[linpart]/deff[linpart] + 12 * sd6[linpart]/deff[linpart]
        ) * (dist[linpart]-deff[linpart])
        if (lj_maxrad>0):
            sdmax = sigma / lj_maxrad
            sd2 = sd*sd
            sd6 = sd2 * sd2 * sd2
            sd12 = sd6 * sd6
            ljE = ljE - epsilon * (sd12 - 2 * sd6)
        return ljE

    L = xs.shape[0]

    # mask keeps running total of what to compute
    if atom_mask != None:
        mask = atom_mask[...,None,None]*atom_mask[None,None,...]
    else:
        aamask = aamask[seq]
        if not use_H:
            aamask[...,14:] = False
        mask = aamask[...,None,None]*aamask[None,None,...]
    
    # ignore CYS-CYS (disulfide bonds)
    is_CYS = (seq == aa2num['CYS']) #(L)
    is_CYS_pair = is_CYS[:,None]*is_CYS[None,:]
    is_CYS_pair = is_CYS_pair.view(L,1,L,1)
    mask *= ~is_CYS_pair

    if ignore_interchain:
        # ignore inter-chains
        mask *= same_chain.bool()[:,None,:,None]

    idxes1r = torch.tril_indices(L,L,-1)
    mask[idxes1r[0],:,idxes1r[1],:] = False
    idxes2r = torch.arange(L)
    idxes2a = torch.tril_indices(27,27,0)
    mask[idxes2r[:,None],idxes2a[0:1],idxes2r[:,None],idxes2a[1:2]] = False

    # "countpair" can be enforced by making this a weight
    mask[idxes2r,:,idxes2r,:] *= num_bonds[seq,:,:] > 3 #intra-res
    mask[idxes2r[:-1],:,idxes2r[1:],:] *= (
        num_bonds[seq[:-1],:,2:3] + num_bonds[seq[1:],0:1,:] + 1 > 3 #inter-res
    )
    si,ai,sj,aj = mask.nonzero(as_tuple=True)
    ds = torch.sqrt( torch.sum ( torch.square( xs[si,ai]-xs[sj,aj] ), dim=-1 ) + eps )

    # hbond correction
    use_hb_dis = (
        ljcorr[seq[si],ai,0]*ljcorr[seq[sj],aj,1] 
        + ljcorr[seq[si],ai,1]*ljcorr[seq[sj],aj,0] )
    use_ohdon_dis = ( # OH are both donors & acceptors
        ljcorr[seq[si],ai,0]*ljcorr[seq[si],ai,1]*ljcorr[seq[sj],aj,0] 
        +ljcorr[seq[si],ai,0]*ljcorr[seq[sj],aj,0]*ljcorr[seq[sj],aj,1] 
    )

    ljrs = ljparams[seq[si],ai,0] + ljparams[seq[sj],aj,0]
    ljrs[use_hb_dis] = lj_hb_dis
    ljrs[use_ohdon_dis] = lj_OHdon_dis
    
    if use_H:
        use_hb_hdis = (
            ljcorr[seq[si],ai,2]*ljcorr[seq[sj],aj,1] 
            +ljcorr[seq[si],ai,1]*ljcorr[seq[sj],aj,2] 
        )
        ljrs[use_hb_hdis] = lj_hbond_hdis
    
    # disulfide correction
    potential_disulf = ljcorr[seq[si],ai,3]*ljcorr[seq[sj],aj,3] 

    ljss = torch.sqrt( ljparams[seq[si],ai,1] * ljparams[seq[sj],aj,1] + eps )
    ljss [potential_disulf] = 0.0

    ljval = ljV(ds,ljrs,ljss,lj_lin,lj_maxrad)
    
    if reswise:
        ljval_res = torch.zeros_like(mask.float())
        ljval_res[si,ai,sj,aj] = ljval
        #ljval_res[:,:4,:,:4] = 0.0 # ignore clashes btw backbones?
        ljval_res = ljval_res.sum(dim=(1,3))
        ljval_res = ljval_res + ljval_res.permute(1,0)
        return ljval_res.sum(dim=-1)

    if (normalize):
        return (torch.sum( ljval )/torch.sum(aamask[seq]))
    else:
        return torch.sum( ljval )


def evalpoly( ds, xrange, yrange, coeffs ):
    v = coeffs[...,0]
    for i in range(1,10):
        v = v * ds + coeffs[...,i]
    minmask = ds<xrange[...,0]
    v[minmask] = yrange[minmask][...,0]
    maxmask = ds>xrange[...,1]
    v[maxmask] = yrange[maxmask][...,1]
    return v
    
def cosangle( A,B,C, eps=1e-4 ):
    AB = A-B
    BC = C-B
    ABn = torch.sqrt( torch.sum(torch.square(AB),dim=-1) + eps)
    BCn = torch.sqrt( torch.sum(torch.square(BC),dim=-1) + eps)
    return torch.clamp(torch.sum(AB*BC,dim=-1)/(ABn*BCn), -0.999,0.999)



def calc_hb(
    seq, xs, aamask, hbtypes, hbbaseatoms, hbpolys,
    hb_sp2_range_span=1.6, hb_sp2_BAH180_rise=0.75, hb_sp2_outer_width=0.357, 
    hb_sp3_softmax_fade=2.5, threshold_distance=6.0, eps=1e-4, normalize=True
):

    hbts = hbtypes[seq]
    hbba = hbbaseatoms[seq]

    rh,ah = (hbts[...,0]>=0).nonzero(as_tuple=True)
    ra,aa = (hbts[...,1]>=0).nonzero(as_tuple=True)
    D_xs = xs[rh,hbba[rh,ah,0]][:,None,:]
    H_xs = xs[rh,ah][:,None,:]
    A_xs = xs[ra,aa][None,:,:]
    B_xs = xs[ra,hbba[ra,aa,0]][None,:,:]
    B0_xs = xs[ra,hbba[ra,aa,1]][None,:,:]
    hyb = hbts[ra,aa,2]
    polys = hbpolys[hbts[rh,ah,0][:,None],hbts[ra,aa,1][None,:]]

    AH = torch.sqrt( torch.sum( torch.square( H_xs-A_xs), axis=-1) + eps )
    AHD = torch.acos( cosangle( B_xs, A_xs, H_xs, eps) )
    
    Es = polys[...,0,0]*evalpoly(
        AH,polys[...,0,1:3],polys[...,0,3:5],polys[...,0,5:])
    # fake_loss = torch.zeros_like(Es)
    # return torch.sum(fake_loss)
    Es += polys[...,1,0] * evalpoly(
        AHD,polys[...,1,1:3],polys[...,1,3:5],polys[...,1,5:])

    Bm = 0.5*(B0_xs[:,hyb==HbHybType.RING]+B_xs[:,hyb==HbHybType.RING])
    cosBAH = cosangle( Bm, A_xs[:,hyb==HbHybType.RING], H_xs , eps)
    Es[:,hyb==HbHybType.RING] += polys[:,hyb==HbHybType.RING,2,0] * evalpoly(
        cosBAH, 
        polys[:,hyb==HbHybType.RING,2,1:3], 
        polys[:,hyb==HbHybType.RING,2,3:5], 
        polys[:,hyb==HbHybType.RING,2,5:])

    cosBAH1 = cosangle( B_xs[:,hyb==HbHybType.SP3], A_xs[:,hyb==HbHybType.SP3], H_xs , eps)
    cosBAH2 = cosangle( B0_xs[:,hyb==HbHybType.SP3], A_xs[:,hyb==HbHybType.SP3], H_xs , eps)
    Esp3_1 = polys[:,hyb==HbHybType.SP3,2,0] * evalpoly(
        cosBAH1, 
        polys[:,hyb==HbHybType.SP3,2,1:3], 
        polys[:,hyb==HbHybType.SP3,2,3:5], 
        polys[:,hyb==HbHybType.SP3,2,5:])
    Esp3_2 = polys[:,hyb==HbHybType.SP3,2,0] * evalpoly(
        cosBAH2, 
        polys[:,hyb==HbHybType.SP3,2,1:3], 
        polys[:,hyb==HbHybType.SP3,2,3:5], 
        polys[:,hyb==HbHybType.SP3,2,5:])
    Es[:,hyb==HbHybType.SP3] += torch.log(
        torch.exp(Esp3_1 * hb_sp3_softmax_fade)
        + torch.exp(Esp3_2 * hb_sp3_softmax_fade)
    ) / hb_sp3_softmax_fade

    cosBAH = cosangle( B_xs[:,hyb==HbHybType.SP2], A_xs[:,hyb==HbHybType.SP2], H_xs , eps)
    Es[:,hyb==HbHybType.SP2] += polys[:,hyb==HbHybType.SP2,2,0] * evalpoly(
        cosBAH, 
        polys[:,hyb==HbHybType.SP2,2,1:3], 
        polys[:,hyb==HbHybType.SP2,2,3:5], 
        polys[:,hyb==HbHybType.SP2,2,5:])
    BAH = torch.acos( cosBAH )


    B0BAH = get_dih(B0_xs[:,hyb==HbHybType.SP2], B_xs[:,hyb==HbHybType.SP2], A_xs[:,hyb==HbHybType.SP2], H_xs)


    d,m,l = hb_sp2_BAH180_rise, hb_sp2_range_span, hb_sp2_outer_width
    Echi = torch.full_like( B0BAH, m-0.5 )

    mask1 = BAH>np.pi * 2.0 / 3.0
    H = 0.5 * (torch.cos(2 * B0BAH) + 1)
    F = d / 2 * torch.cos(3 * (np.pi - BAH[mask1])) + d / 2 - 0.5
    Echi[mask1] = H[mask1] * F + (1 - H[mask1]) * d - 0.5

    mask2 = BAH>np.pi * (2.0 / 3.0 - l)
    mask2 *= ~mask1
    outer_rise = torch.cos(np.pi - (np.pi * 2 / 3 - BAH[mask2]) / l)
    F = m / 2 * outer_rise + m / 2 - 0.5
    G = (m - d) / 2 * outer_rise + (m - d) / 2 + d - 0.5
    Echi[mask2] = H[mask2] * F + (1 - H[mask2]) * d - 0.5


    Es[:,hyb==HbHybType.SP2] += polys[:,hyb==HbHybType.SP2,2,0] * Echi

    tosquish = torch.logical_and(Es > -0.1, Es < 0.1)
    Es[tosquish] = -0.025 + 0.5 * Es[tosquish] - 2.5 * torch.square(Es[tosquish])
    Es[Es > 0.1] = 0.


    if (normalize):
        return (torch.sum( Es ) / torch.sum(aamask[seq]))
    else:
        return torch.sum( Es )

def calc_lddt(pred_ca, true_ca, mask_crds, mask_2d, same_chain, ignore_interchain=False, eps=1e-4):
    # TODO in the future... B!=1
    # Input
    # pred_ca: predicted CA coordinates (I, B, L, 3)
    # true_ca: true CA coordinates (B, L, 3)
    # pred_lddt: predicted lddt values (I-1, B, L)

    I, B, L = pred_ca.shape[:3]
    
    pred_dist = torch.cdist(pred_ca, pred_ca) # (I, B, L, L)
    true_dist = torch.cdist(true_ca, true_ca).unsqueeze(0) # (1, B, L, L)

    mask = torch.logical_and(true_dist > 0.0, true_dist < 15.0) # (1, B, L, L)
    # update mask information
    mask *= mask_2d[None]
    if ignore_interchain:
        mask *= same_chain.bool()[None]
    delta = torch.abs(pred_dist-true_dist) # (I, B, L, L)

    true_lddt = torch.zeros((I,B,L), device=pred_ca.device)
    for distbin in [0.5, 1.0, 2.0, 4.0]:
        true_lddt += 0.25*torch.sum((delta<=distbin)*mask, dim=-1) / (torch.sum(mask, dim=-1) + eps)
    
    true_lddt = mask_crds[None]*true_lddt
    true_lddt = true_lddt.sum(dim=(1,2)) / (mask_crds.sum() + eps)
    return true_lddt

#fd allatom lddt
def calc_allatom_lddt_w_loss(P, Q, atm_mask, pred_lddt, idx, same_chain, ignore_interchain=[], eps=1e-4):
    # TODO in the future... B!=1
    # Inputs
    #  - P: predicted coordinates (I, L, 14, 3)
    #  - Q: ground truth coordinates (1, L, 14, 3)
    #  - atm_mask: valid atoms (1, L, 14)
    #  - idx: residue index (1, L)
    #  - interaction type : interaction type
    #  - pred_lddt: predicted lddt values (1, n_bin, L)

    # distance matrix
    Pij = torch.square(P[:,:,None,:,None,:]-P[:,None,:,None,:,:]) # (I, L, L, 14, 14, 3)
    Pij = torch.sqrt( Pij.sum(dim=-1) + eps) # (I, L, L, 14, 14)
    Qij = torch.square(Q[:,:,None,:,None,:]-Q[:,None,:,None,:,:]) # (1, L, L, 14, 14, 3)
    Qij = torch.sqrt( Qij.sum(dim=-1) + eps) # (1, L, L, 14, 14)

    # get valid pairs
    pair_mask = torch.logical_and(Qij>0,Qij<15).float() # only consider atom pairs within 15A, (1, L, L, 14, 14)
    # ignore missing atoms
    pair_mask *= (atm_mask[:,:,None,:,None] * atm_mask[:,None,:,None,:]).float()
    # ignore atoms within same residue
    pair_mask *= (idx[:,:,None,None,None] != idx[:,None,:,None,None]).float() # (1, L, L, 14, 14)
    
    if ignore_interchain:
        # ignore atoms between different chains
        pair_mask *= same_chain.bool()[:,:,:,None,None]

    delta_PQ = torch.abs(Pij-Qij) # (I, L, L, 14, 14)

    true_lddt = torch.zeros( P.shape[:3], device=P.device ) # (I, L, 14)
    for distbin in (0.5,1.0,2.0,4.0):
        true_lddt += 0.25 * torch.sum( (delta_PQ<=distbin)*pair_mask, dim=(2,4)
            ) / ( torch.sum( pair_mask, dim=(2,4) ) + 1e-4)
    true_lddt = true_lddt.sum(dim=-1) / (atm_mask.sum(dim=-1)+1e-4) # (B, L)
    
    res_mask = atm_mask.any(dim=-1) # (B, L)
    # calculate lddt prediction loss
    nbin = pred_lddt.shape[1]
    bin_step = 1.0 / nbin
    lddt_bins = torch.linspace(bin_step, 1.0, nbin, dtype=pred_lddt.dtype, device=pred_lddt.device)
    true_lddt_label = torch.bucketize(true_lddt, lddt_bins).long()
    lddt_loss = torch.nn.CrossEntropyLoss(reduction='none')(pred_lddt, true_lddt_label)
    lddt_loss = (lddt_loss * res_mask[None]).sum() / (res_mask.sum() + eps)    

    true_lddt = (res_mask*true_lddt).sum() / (res_mask.sum() + 1e-4)

    return lddt_loss, true_lddt

def calc_allatom_lddt(P, Q, atm_mask, idx, same_chain, ignore_interchain=False, eps=1e-4):
    # Inputs
    #  - P: predicted coordinates (L, 14, 3)
    #  - Q: ground truth coordinates (L, 14, 3)
    #  - atm_mask: valid atoms (L, 14)
    #  - idx: residue index (L)

    # distance matrix
    Pij = torch.square(P[:,None,:,None,:]-P[None,:,None,:,:]) # (L, L, 14, 14)
    Pij = torch.sqrt( Pij.sum(dim=-1) + eps)
    Qij = torch.square(Q[:,None,:,None,:]-Q[None,:,None,:,:]) # (L, L, 14, 14)
    Qij = torch.sqrt( Qij.sum(dim=-1) + eps)

    # get valid pairs
    pair_mask = torch.logical_and(Qij>0,Qij<15).float() # only consider atom pairs within 15A
    # ignore missing atoms
    pair_mask *= (atm_mask[:,None,:,None] * atm_mask[None,:,None,:]).float()
    # ignore atoms within same residue
    pair_mask *= (idx[:,None,None,None] != idx[None,:,None,None]).float() # (L, L, 14, 14)
    if ignore_interchain:
        # ignore atoms between different chains
        pair_mask *= same_chain.bool()[:,:,None,None]

    delta_PQ = torch.abs(Pij-Qij) # (L, L, 14, 14)

    true_lddt = torch.zeros( P.shape[:2], device=P.device ) # (L, 14)
    for distbin in (0.5,1.0,2.0,4.0):
        true_lddt += 0.25 * torch.sum( (delta_PQ<=distbin)*pair_mask, dim=(1,3)
            ) / ( torch.sum( pair_mask, dim=(1,3) ) + 1e-4)
    true_lddt = true_lddt.sum(dim=-1) / (atm_mask.sum(dim=-1)+1e-4) # L
    
    res_mask = atm_mask.any(dim=-1) # L
    
    true_lddt = (res_mask*true_lddt).sum() / (res_mask.sum() + 1e-4)

    return true_lddt
