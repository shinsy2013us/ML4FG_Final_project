import sys

import numpy as np
import torch
import copy

import scipy.sparse
from scipy.spatial.transform import Rotation

from utils.chemical import *
from utils.scoring import *

NUM_CLASSES = 23

def get_train_valid_data_dir_dictionary(data_dir_dictionary):
    """
        data_dir_dictionary = {
        'PDB_hhr_dir' : '/home/psk6950/practice/MiniWorld/data/hhr_rerefactoring/',
        'pickle_data' : {
            'PDB_msa_dir' : '/home/psk6950/practice/MiniWorld/data/pickle_data/a3m/',
            'PDB_mmcif_dir' : '/home/psk6950/practice/MiniWorld/data/pickle_data/mmcif/'
        },
        'STRING_msa_dir' : '/home/psk6950/practice/MiniWorld/data/STRING/MSA',
        'STRING_template_dir' : '/home/psk6950/practice/MiniWorld/data/STRING/Template',
        'STRING_ID_Seq_path' : '/home/psk6950/practice/MiniWorld/data/STRING_ID_dict.txt',
        'ID_to_source_dir' : '/home/psk6950/practice/MiniWorld/data/new/filter_final_v00/new_ID_to_source_dict.txt',
        'PDB_Monomer_ID_to_info_dir' : '/home/psk6950/practice/MiniWorld/data/valid_PDB_Monomer_ID_list.txt', 
        'PDB_Complex_ID_to_info_dir' : '/home/psk6950/practice/MiniWorld/data/valid_PDB_Complex_ID_list.txt',
        'PDB_ID_to_info_dir' : '/home/psk6950/practice/MiniWorld/data/new/filter_final_v00/list_PSK_v04.csv', 
        'PDB_ID_full_sequence' : '/home/psk6950/practice/MiniWorld/data/new/filter_final_v00/new_PDB_ID_full_sequence.txt',
        'train_ID_list' : '/home/psk6950/practice/MiniWorld/data/train_ID_list.txt',
        'valid_PDB_ID_list' : '/home/psk6950/practice/MiniWorld/data/valid_PDB_ID_list.txt',
        'valid_STRING_ID_list' : '/home/psk6950/practice/MiniWorld/data/valid_STRING_ID_list.txt',
        'train_FB_csv_path' : '/public_data/psk6950/MiniWorld/data/train_FB_plddt80.csv',
        'valid_FB_csv_path' : '/public_data/psk6950/MiniWorld/data/valid_FB_plddt80.csv',
        'FB_a3m_dir_path' : '/public_data/ml/RF2_train/fb_af/a3m/',
        'FB_pdb_dir_path' : '/public_data/ml/RF2_train/fb_af/pdb/',   
    }
    """
    train_data_dir_dictionary = copy.deepcopy(data_dir_dictionary)
    valid_PDB_monomer_data_dir_dictionary = copy.deepcopy(data_dir_dictionary)
    valid_PDB_complex_data_dir_dictionary = copy.deepcopy(data_dir_dictionary)
    train_data_dir_dictionary['ID_list'] = train_data_dir_dictionary['train_ID_list']
    train_data_dir_dictionary['FB_csv_path'] = train_data_dir_dictionary['train_FB_csv_path']
    valid_PDB_monomer_data_dir_dictionary['ID_list'] = valid_PDB_monomer_data_dir_dictionary['valid_PDB_ID_list']
    valid_PDB_monomer_data_dir_dictionary['FB_csv_path'] = valid_PDB_monomer_data_dir_dictionary['valid_FB_csv_path']
    valid_PDB_complex_data_dir_dictionary['ID_list'] = valid_PDB_complex_data_dir_dictionary['valid_PDB_ID_list']
    valid_PDB_complex_data_dir_dictionary['FB_csv_path'] = valid_PDB_complex_data_dir_dictionary['valid_FB_csv_path']
    valid_PDB_monomer_data_dir_dictionary['PDB_ID_to_info_dir'] = valid_PDB_monomer_data_dir_dictionary['PDB_Monomer_ID_to_info_dir']
    valid_PDB_complex_data_dir_dictionary['PDB_ID_to_info_dir'] = valid_PDB_complex_data_dir_dictionary['PDB_Complex_ID_to_info_dir']
                                                                                                 
    return train_data_dir_dictionary, valid_PDB_monomer_data_dir_dictionary, valid_PDB_complex_data_dir_dictionary

def extract_tip_atom_xyz(query_sequence, xyz, extract_atom_number = 1):
    # query_sequence : (B, )
    # xyz : (B, L, 14, 3) or (I, B, L, 14, 3)
    # extract : "atom" or "atoms"
    # xyz_tip_atom : (B, L, 1, 3) or (B, L, 3, 3) or (I, B, L, 1, 3) or (I, B, L, 3, 3)
    if len(xyz.shape) == 4 :
        B, L, _, _ = xyz.shape
        gather_dim = 2
    elif len(xyz.shape) == 5 :
        I, B, L, _, _ = xyz.shape
        gather_dim = 3

    if extract_atom_number == 1 :
        tip_atom_idx = torch.zeros((B, L), device=xyz.device, dtype=torch.long)
        for bb in range(B):
            tip_atom_idx[bb] = torch.tensor([aa2tipidx[aa][1] for aa in query_sequence[bb]], device=xyz.device)
        tip_atom_idx = tip_atom_idx.unsqueeze(-1)
    elif extract_atom_number == 3 :
        tip_atom_idx = torch.zeros((B, L, 3), device=xyz.device, dtype=torch.long)
        for bb in range(B):
            tip_atom_idx[bb] = torch.tensor([aa2tipidx[aa] for aa in query_sequence[bb]], device=xyz.device)
    
    tip_atom_idx = tip_atom_idx[:,:,:,None].expand(-1,-1,-1,3) # (B, L, 1, 3) or (B, L, 3, 3)
    if gather_dim == 3 :
        tip_atom_idx = tip_atom_idx.unsqueeze(0).expand(I,-1,-1,-1,-1)

    xyz_tip_atom = xyz.gather(gather_dim, tip_atom_idx)        
    return xyz_tip_atom

# TODO Is it really uniform in the space?
def random_rot_trans(xyz, random_noise=20.0):
    # xyz: (N, L, 27, 3)
    N, L = xyz.shape[:2]

    # pick random rotation axis
    R_mat = torch.tensor(Rotation.random(N).as_matrix(), dtype=xyz.dtype).to(xyz.device)
    xyz = torch.einsum('nij,nlaj->nlai', R_mat, xyz) + torch.rand(N,1,1,3, device=xyz.device)*random_noise
    return xyz

def center_and_realign_missing(xyz, mask_t):
    # xyz: (L, 27, 3)
    # mask_t: (L, 27)
    L = xyz.shape[0]
    
    mask = mask_t[:,:3].all(dim=-1) # True for valid atom (L)
    
    # center c.o.m at the origin
    center_CA = (mask[...,None]*xyz[:,1]).sum(dim=0) / (mask[...,None].sum(dim=0) + 1e-5) # (3)
    xyz = torch.where(mask.view(L,1,1), xyz - center_CA.view(1, 1, 3), xyz)
    
    # move missing residues to the closest valid residues
    exist_in_xyz = torch.where(mask)[0] # L_sub
    seqmap = (torch.arange(L, device=xyz.device)[:,None] - exist_in_xyz[None,:]).abs() # (L, Lsub)
    seqmap = torch.argmin(seqmap, dim=-1) # L
    idx = torch.gather(exist_in_xyz, 0, seqmap)
    offset_CA = torch.gather(xyz[:,1], 0, idx.reshape(L,1).expand(-1,3))
    xyz = torch.where(mask.view(L,1,1), xyz, xyz + offset_CA.reshape(L,1,3))

    return xyz

def th_ang_v(ab,bc,eps:float=1e-8):
    def th_norm(x,eps:float=1e-8):
        return x.square().sum(-1,keepdim=True).add(eps).sqrt()
    def th_N(x,alpha:float=0):
        return x/th_norm(x).add(alpha)
    ab, bc = th_N(ab),th_N(bc)
    cos_angle = torch.clamp( (ab*bc).sum(-1), -1, 1)
    sin_angle = torch.sqrt(1-cos_angle.square() + eps)
    dih = torch.stack((cos_angle,sin_angle),-1)
    return dih

def th_dih_v(ab,bc,cd):
    def th_cross(a,b):
        a,b = torch.broadcast_tensors(a,b)
        return torch.cross(a,b, dim=-1)
    def th_norm(x,eps:float=1e-8):
        return x.square().sum(-1,keepdim=True).add(eps).sqrt()
    def th_N(x,alpha:float=0):
        return x/th_norm(x).add(alpha)

    ab, bc, cd = th_N(ab),th_N(bc),th_N(cd)
    n1 = th_N( th_cross(ab,bc) )
    n2 = th_N( th_cross(bc,cd) )
    sin_angle = (th_cross(n1,bc)*n2).sum(-1)
    cos_angle = (n1*n2).sum(-1)
    dih = torch.stack((cos_angle,sin_angle),-1)
    return dih

def th_dih(a,b,c,d):
    return th_dih_v(a-b,b-c,c-d)

# More complicated version splits error in CA-N and CA-C (giving more accurate CB position)
# It returns the rigid transformation from local frame to global frame
def rigid_from_3_points(N, Ca, C, non_ideal=False, eps=1e-8):
    #N, Ca, C - [B,L, 3]
    #R - [B,L, 3, 3], det(R)=1, inv(R) = R.T, R is a rotation matrix
    B,L = N.shape[:2]
    
    v1 = C-Ca
    v2 = N-Ca
    e1 = v1/(torch.norm(v1, dim=-1, keepdim=True)+eps)
    u2 = v2-(torch.einsum('bli, bli -> bl', e1, v2)[...,None]*e1)
    e2 = u2/(torch.norm(u2, dim=-1, keepdim=True)+eps)
    e3 = torch.cross(e1, e2, dim=-1)
    R = torch.cat([e1[...,None], e2[...,None], e3[...,None]], axis=-1) #[B,L,3,3] - rotation matrix
    
    if non_ideal:
        v2 = v2/(torch.norm(v2, dim=-1, keepdim=True)+eps)
        cosref = torch.clamp( torch.sum(e1*v2, dim=-1), min=-1.0, max=1.0) # cosine of current N-CA-C bond angle
        costgt = cos_ideal_NCAC.item()
        cos2del = torch.clamp( cosref*costgt + torch.sqrt((1-cosref*cosref)*(1-costgt*costgt)+eps), min=-1.0, max=1.0 )
        cosdel = torch.sqrt(0.5*(1+cos2del)+eps)
        sindel = torch.sign(costgt-cosref) * torch.sqrt(1-0.5*(1+cos2del)+eps)
        Rp = torch.eye(3, device=N.device).repeat(B,L,1,1)
        Rp[:,:,0,0] = cosdel
        Rp[:,:,0,1] = -sindel
        Rp[:,:,1,0] = sindel
        Rp[:,:,1,1] = cosdel
    
        R = torch.einsum('blij,bljk->blik', R,Rp)

    return R, Ca

# process ideal frames
def make_frame(X, Y):
    Xn = X / torch.linalg.norm(X)
    Y = Y - torch.dot(Y, Xn) * Xn
    Yn = Y / torch.linalg.norm(Y)
    Z = torch.cross(Xn,Yn)
    Zn =  Z / torch.linalg.norm(Z)

    return torch.stack((Xn,Yn,Zn), dim=-1)

def get_Cb(xyz):
    N = xyz[:,:,0]
    Ca = xyz[:,:,1]
    C = xyz[:,:,2]

    # recreate Cb given N,Ca,C
    b = Ca - N
    c = C - Ca
    a = torch.cross(b, c, dim=-1)
    Cb = -0.58273431*a + 0.56802827*b - 0.54067466*c + Ca

    return Cb

def cross_product_matrix(u):
    B, L = u.shape[:2]
    matrix = torch.zeros((B, L, 3, 3), device=u.device)
    matrix[:,:,0,1] = -u[...,2]
    matrix[:,:,0,2] = u[...,1]
    matrix[:,:,1,0] = u[...,2]
    matrix[:,:,1,2] = -u[...,0]
    matrix[:,:,2,0] = -u[...,1]
    matrix[:,:,2,1] = u[...,0]
    return matrix

# writepdb
def writepdb(filename, atoms, seq, Ls, idx_pdb=None, bfacts=None):
    f = open(filename,"w")
    ctr = 1
    scpu = seq.cpu().squeeze(0)
    atomscpu = atoms.cpu().squeeze(0)

    L = sum(Ls)
    O = seq.shape[0]//L
    Ls = Ls * O

    if bfacts is None:
        bfacts = torch.zeros(atomscpu.shape[0])
    if idx_pdb is None:
        idx_pdb = 1 + torch.arange(atomscpu.shape[0])

    Bfacts = torch.clamp( bfacts.cpu(), 0, 100)
    chn_idx, res_idx = 0, 0
    for i,s in enumerate(scpu):
        natoms = atomscpu.shape[-2]
        if (natoms!=14 and natoms!=27):
            print ('bad size!', atoms.shape)
            assert(False)

        atms = aa2long[s]

        # his protonation state hack
        if (s==8 and torch.linalg.norm( atomscpu[i,9,:]-atomscpu[i,5,:] ) < 1.7):
            atms = (
                " N  "," CA "," C  "," O  "," CB "," CG "," NE2"," CD2"," CE1"," ND1",
                  None,  None,  None,  None," H  "," HA ","1HB ","2HB "," HD2"," HE1",
                " HD1",  None,  None,  None,  None,  None,  None) # his_d

        for j,atm_j in enumerate(atms):
            if (j<natoms and atm_j is not None and not torch.isnan(atomscpu[i,j,:]).any()):
                f.write ("%-6s%5s %4s %3s %s%4d    %8.3f%8.3f%8.3f%6.2f%6.2f\n"%(
                    "ATOM", ctr, atm_j, num2aa[s], 
                    PDB_CHAIN_IDS[chn_idx], res_idx+1, atomscpu[i,j,0], atomscpu[i,j,1], atomscpu[i,j,2],
                    1.0, Bfacts[i] ) )
                ctr += 1

        res_idx += 1
        if (chn_idx < len(Ls) and res_idx == Ls[chn_idx]):
            chn_idx += 1
            res_idx = 0


# resolve tip atom indices
tip_indices = torch.full((NUM_CLASSES,3), -1)
for i in range(NUM_CLASSES):
    tip_atm = aa2tip[i]
    atm_long = aa2long[i]
    for j in range(3):
        if tip_atm[j] == None:
            continue
        tip_indices[i,j] = atm_long.index(tip_atm[j])

# resolve torsion indices
torsion_indices = torch.full((NUM_CLASSES,4,4),0)
torsion_can_flip = torch.full((NUM_CLASSES,10),False,dtype=torch.bool)
for i in range(NUM_CLASSES):
    i_l, i_a = aa2long[i], aa2longalt[i]
    for j in range(4):
        if torsions[i][j] is None:
            continue
        for k in range(4):
            a = torsions[i][j][k]
            torsion_indices[i,j,k] = i_l.index(a)
            if (i_l.index(a) != i_a.index(a)):
                torsion_can_flip[i,3+j] = True ##bb tors never flip

# HIS is a special case
torsion_can_flip[8,4]=False

# build the mapping from atoms in the full rep (Nx27) to the "alternate" rep
allatom_mask = torch.zeros((NUM_CLASSES,27), dtype=torch.bool)
long2alt = torch.zeros((NUM_CLASSES,27), dtype=torch.long)
for i in range(NUM_CLASSES):
    i_l, i_lalt = aa2long[i],  aa2longalt[i]
    for j,a in enumerate(i_l):
        if (a is None):
            long2alt[i,j] = j
        else:
            long2alt[i,j] = i_lalt.index(a)
            allatom_mask[i,j] = True

# bond graph traversal
num_bonds = torch.zeros((NUM_CLASSES,27,27), dtype=torch.long)
for i in range(NUM_CLASSES):
    num_bonds_i = np.zeros((27,27))
    for (bnamei,bnamej) in aabonds[i]:
        bi,bj = aa2long[i].index(bnamei),aa2long[i].index(bnamej)
        num_bonds_i[bi,bj] = 1
    num_bonds_i = scipy.sparse.csgraph.shortest_path (num_bonds_i,directed=False)
    num_bonds_i[num_bonds_i>=4] = 4
    num_bonds[i,...] = torch.tensor(num_bonds_i)


# LJ/LK scoring parameters
ljlk_parameters = torch.zeros((NUM_CLASSES,27,5), dtype=torch.float)
lj_correction_parameters = torch.zeros((NUM_CLASSES,27,4), dtype=bool) # donor/acceptor/hpol/disulf
for i in range(NUM_CLASSES):
    for j,a in enumerate(aa2type[i]):
        if (a is not None):
            ljlk_parameters[i,j,:] = torch.tensor( type2ljlk[a] )
            lj_correction_parameters[i,j,0] = (type2hb[a]==HbAtom.DO)+(type2hb[a]==HbAtom.DA)
            lj_correction_parameters[i,j,1] = (type2hb[a]==HbAtom.AC)+(type2hb[a]==HbAtom.DA)
            lj_correction_parameters[i,j,2] = (type2hb[a]==HbAtom.HP)
            lj_correction_parameters[i,j,3] = (a=="SH1" or a=="HS")

# hbond scoring parameters
def donorHs(D,bonds,atoms):
    dHs = []
    for (i,j) in bonds:
        if (i==D):
            idx_j = atoms.index(j)
            if (idx_j>=14):  # if atom j is a hydrogen
                dHs.append(idx_j)
        if (j==D):
            idx_i = atoms.index(i)
            if (idx_i>=14):  # if atom j is a hydrogen
                dHs.append(idx_i)
    assert (len(dHs)>0)
    return dHs

def acceptorBB0(A,hyb,bonds,atoms):
    if (hyb == HbHybType.SP2):
        for (i,j) in bonds:
            if (i==A):
                B = atoms.index(j)
                if (B<14):
                    break
            if (j==A):
                B = atoms.index(i)
                if (B<14):
                    break
        for (i,j) in bonds:
            if (i==atoms[B]):
                B0 = atoms.index(j)
                if (B0<14):
                    break
            if (j==atoms[B]):
                B0 = atoms.index(i)
                if (B0<14):
                    break
    elif (hyb == HbHybType.SP3 or hyb == HbHybType.RING):
        for (i,j) in bonds:
            if (i==A):
                B = atoms.index(j)
                if (B<14):
                    break
            if (j==A):
                B = atoms.index(i)
                if (B<14):
                    break
        for (i,j) in bonds:
            if (i==A and j!=atoms[B]):
                B0 = atoms.index(j)
                break
            if (j==A and i!=atoms[B]):
                B0 = atoms.index(i)
                break

    return B,B0

def generate_random_xyz(seq, random_noise = 20.0, use_all_model = False, use_random_model=True):
    # seq : (Model, L)
    # initialize random xyz from ideal_coords in chemical.py
    # and then apply random rotation and translation using random_rot_trans
    M, L = seq.shape
    if use_all_model :
        initial_xyz = torch.zeros((M, L, 27, 3))
        atom_mask = torch.zeros((M, L, 27), dtype=torch.bool)
        random_xyz = torch.zeros((M, L, 27, 3))
        for ii in range(M):
            for jj in range(L):
                for atom_xyz_list in ideal_coords[seq[ii,jj]]:
                    for kk in range(len(atom_xyz_list)):
                        x,y,z = atom_xyz_list[kk][-1]
                        initial_xyz[ii,jj,kk,:] = torch.tensor([x,y,z])
                        atom_mask[ii,jj,kk] = True
            random_xyz[ii,:,:,:] = random_rot_trans(initial_xyz[ii,:,:,:], random_noise)
    else :
        model_idx = torch.randint(M, (1,)) if use_random_model else 0
        initial_xyz = torch.zeros((1, L, 27, 3))
        atom_mask = torch.zeros((1, L, 27), dtype=torch.bool)
        random_xyz = torch.zeros((1, L, 27, 3))
        for jj in range(L):
            for kk, atom_xyz_list in enumerate(ideal_coords[seq[model_idx,jj].item()]):
                x,y,z = atom_xyz_list[-1]
                initial_xyz[0,jj,kk,:] = torch.tensor([x,y,z])
                atom_mask[0,jj,kk] = True
        random_xyz = random_rot_trans(initial_xyz, random_noise) # (1, L, 27, 3)
    return random_xyz, atom_mask # (M, L, 27, 3) or (1, L, 27, 3) | (M, L, 27) or (1, L, 27)

hbtypes = torch.full((NUM_CLASSES,27,3),-1, dtype=torch.long) # (donortype, acceptortype, acchybtype)
hbbaseatoms = torch.full((NUM_CLASSES,27,2),-1, dtype=torch.long) # (B,B0) for acc; (D,-1) for don
hbpolys = torch.zeros((HbDonType.NTYPES,HbAccType.NTYPES,3,15)) # weight,xmin,xmax,ymin,ymax,c9,...,c0

for i in range(NUM_CLASSES):
    for j,a in enumerate(aa2type[i]):
        if (a in type2dontype):
            j_hs = donorHs(aa2long[i][j],aabonds[i],aa2long[i])
            for j_h in j_hs:
                hbtypes[i,j_h,0] = type2dontype[a]
                hbbaseatoms[i,j_h,0] = j
        if (a in type2acctype):
            j_b, j_b0 = acceptorBB0(aa2long[i][j],type2hybtype[a],aabonds[i],aa2long[i])
            hbtypes[i,j,1] = type2acctype[a]
            hbtypes[i,j,2] = type2hybtype[a]
            hbbaseatoms[i,j,0] = j_b
            hbbaseatoms[i,j,1] = j_b0

for i in range(HbDonType.NTYPES):
    for j in range(HbAccType.NTYPES):
        weight = dontype2wt[i]*acctype2wt[j]

        pdist,pbah,pahd = hbtypepair2poly[(i,j)]
        xrange,yrange,coeffs = hbpolytype2coeffs[pdist]
        hbpolys[i,j,0,0] = weight
        hbpolys[i,j,0,1:3] = torch.tensor(xrange)
        hbpolys[i,j,0,3:5] = torch.tensor(yrange)
        hbpolys[i,j,0,5:] = torch.tensor(coeffs)
        xrange,yrange,coeffs = hbpolytype2coeffs[pahd]
        hbpolys[i,j,1,0] = weight
        hbpolys[i,j,1,1:3] = torch.tensor(xrange)
        hbpolys[i,j,1,3:5] = torch.tensor(yrange)
        hbpolys[i,j,1,5:] = torch.tensor(coeffs)
        xrange,yrange,coeffs = hbpolytype2coeffs[pbah]
        hbpolys[i,j,2,0] = weight
        hbpolys[i,j,2,1:3] = torch.tensor(xrange)
        hbpolys[i,j,2,3:5] = torch.tensor(yrange)
        hbpolys[i,j,2,5:] = torch.tensor(coeffs)

# kinematic parameters
base_indices = torch.full((NUM_CLASSES,27),0, dtype=torch.long)
xyzs_in_base_frame = torch.ones((NUM_CLASSES,27,4))
RTs_by_torsion = torch.eye(4).repeat(NUM_CLASSES,7,1,1)
reference_angles = torch.ones((NUM_CLASSES,3,2))

for i in range(NUM_CLASSES):
    i_l = aa2long[i]
    for name, base, coords in ideal_coords[i]:
        idx = i_l.index(name)
        base_indices[i,idx] = base
        xyzs_in_base_frame[i,idx,:3] = torch.tensor(coords)

    # omega frame
    RTs_by_torsion[i,0,:3,:3] = torch.eye(3)
    RTs_by_torsion[i,0,:3,3] = torch.zeros(3)

    # phi frame
    RTs_by_torsion[i,1,:3,:3] = make_frame(
        xyzs_in_base_frame[i,0,:3] - xyzs_in_base_frame[i,1,:3],
        torch.tensor([1.,0.,0.])
    )
    RTs_by_torsion[i,1,:3,3] = xyzs_in_base_frame[i,0,:3]

    # psi frame
    RTs_by_torsion[i,2,:3,:3] = make_frame(
        xyzs_in_base_frame[i,2,:3] - xyzs_in_base_frame[i,1,:3],
        xyzs_in_base_frame[i,1,:3] - xyzs_in_base_frame[i,0,:3]
    )
    RTs_by_torsion[i,2,:3,3] = xyzs_in_base_frame[i,2,:3]

    # chi1 frame
    if torsions[i][0] is not None:
        a0,a1,a2 = torsion_indices[i,0,0:3]
        RTs_by_torsion[i,3,:3,:3] = make_frame(
            xyzs_in_base_frame[i,a2,:3]-xyzs_in_base_frame[i,a1,:3],
            xyzs_in_base_frame[i,a0,:3]-xyzs_in_base_frame[i,a1,:3],
        )
        RTs_by_torsion[i,3,:3,3] = xyzs_in_base_frame[i,a2,:3]

    # chi2~4 frame
    for j in range(1,4):
        if torsions[i][j] is not None:
            a2 = torsion_indices[i,j,2]
            if ((i==18 and j==2) or (i==8 and j==2)):  # TYR CZ-OH & HIS CE1-HE1 a special case
                a0,a1 = torsion_indices[i,j,0:2]
                RTs_by_torsion[i,3+j,:3,:3] = make_frame(
                    xyzs_in_base_frame[i,a2,:3]-xyzs_in_base_frame[i,a1,:3],
                    xyzs_in_base_frame[i,a0,:3]-xyzs_in_base_frame[i,a1,:3] )
            else:
                RTs_by_torsion[i,3+j,:3,:3] = make_frame(
                    xyzs_in_base_frame[i,a2,:3],
                    torch.tensor([-1.,0.,0.]), )
            RTs_by_torsion[i,3+j,:3,3] = xyzs_in_base_frame[i,a2,:3]
            

    # CB/CG angles
    NCr = 0.5*(xyzs_in_base_frame[i,0,:3]+xyzs_in_base_frame[i,2,:3])
    CAr = xyzs_in_base_frame[i,1,:3]
    CBr = xyzs_in_base_frame[i,4,:3]
    CGr = xyzs_in_base_frame[i,5,:3]
    reference_angles[i,0,:]=th_ang_v(CBr-CAr,NCr-CAr)
    NCp = xyzs_in_base_frame[i,2,:3]-xyzs_in_base_frame[i,0,:3]
    NCpp = NCp - torch.dot(NCp,NCr)/ torch.dot(NCr,NCr) * NCr
    reference_angles[i,1,:]=th_ang_v(CBr-CAr,NCpp)
    reference_angles[i,2,:]=th_ang_v(CGr,torch.tensor([-1.,0.,0.]))

def count_filter_ID(full_csv, plddt_filtered_csv):
    with open(full_csv, 'r') as f:
        full_lines = f.readlines()
    with open(plddt_filtered_csv, 'r') as f:
        filtered_lines = f.readlines()

    # remove header
    full_lines = full_lines[1:]
    filtered_lines = filtered_lines[1:]

    full_cluster = set()
    filtered_cluster = set()

    for line in full_lines:
        full_cluster.add(line.strip().split(',')[3])
    for line in filtered_lines:
        filtered_cluster.add(line.strip().split(',')[3])

    print(f'Full cluster : {len(full_cluster)}')
    print(f'Filtered cluster : {len(filtered_cluster)}')

if __name__ == "__main__":
    # full_csv_path = "/public_data/ml/RF2_train/fb_af/list_b1-3.csv"
    # plddt_filtered_csv_path = "/public_data/psk6950/MiniWorld/data/list_b1-3_plddt80.csv"
    # count_filter_ID(full_csv_path, plddt_filtered_csv_path)
    breakpoint()
