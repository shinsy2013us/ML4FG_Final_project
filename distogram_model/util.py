import torch
from torch import nn
import numpy as np

def init_lecun_normal(module, scale=1.0):
    def truncated_normal(uniform, mu=0.0, sigma=1.0, a=-2, b=2):
        normal = torch.distributions.normal.Normal(0, 1)

        alpha = (a - mu) / sigma
        beta = (b - mu) / sigma

        alpha_normal_cdf = normal.cdf(torch.tensor(alpha))
        p = alpha_normal_cdf + (normal.cdf(torch.tensor(beta)) - alpha_normal_cdf) * uniform

        v = torch.clamp(2 * p - 1, -1 + 1e-8, 1 - 1e-8)
        x = mu + sigma * np.sqrt(2) * torch.erfinv(v)
        x = torch.clamp(x, a, b)

        return x

    def sample_truncated_normal(shape, scale=1.0):
        stddev = np.sqrt(scale/shape[-1])/.87962566103423978  # shape[-1] = fan_in
        return stddev * truncated_normal(torch.rand(shape))

    module.weight = torch.nn.Parameter( (sample_truncated_normal(module.weight.shape)) )
    return module

def rbf(D, D_min=0.0, D_count=64, D_sigma=0.5):
    # Distance radial basis function
    D_max = D_min + (D_count-1) * D_sigma
    D_mu = torch.linspace(D_min, D_max, D_count).to(D.device)
    D_mu = D_mu[None,:]
    D_expand = torch.unsqueeze(D, -1)
    RBF = torch.exp(-((D_expand - D_mu) / D_sigma)**2)
    return RBF

class Dropout(nn.Module):
    # Dropout entire row or column
    def __init__(self, broadcast_dim=None, p_drop=0.15):
        super(Dropout, self).__init__()
        # give ones with probability of 1-p_drop / zeros with p_drop
        self.sampler = torch.distributions.bernoulli.Bernoulli(torch.tensor([1-p_drop]))
        self.broadcast_dim=broadcast_dim
        self.p_drop=p_drop
    def forward(self, x):
        if not self.training: # no drophead during evaluation mode
            return x
        shape = list(x.shape)
        if not self.broadcast_dim == None:
            shape[self.broadcast_dim] = 1
        mask = self.sampler.sample(shape).to(x.device).view(shape)

        x = mask * x / (1.0 - self.p_drop)
        return x

def sigmoid_gate(gate, rep):
    return nn.Sigmoid()(gate) * rep

def swish(x, y):
    return x * torch.sigmoid(x) * y

@torch.no_grad()
def uniform_random_rotation(num_samples=1, device='cuda'):
    """
    Generate a random rotation matrix

    Inputs:
        - num_samples: Number of random rotation matrices to generate, default = 1
    Outputs:
        - random_rotation_matrix: Random rotation matrix, (num_samples,3,3)
    """

    # Generate a random unit quaternion
    u1 = torch.rand(num_samples)
    u2 = torch.rand(num_samples)
    u3 = torch.rand(num_samples)
    
    q0 = torch.sqrt(1 - u1) * torch.sin(2 * torch.pi * u2)
    q1 = torch.sqrt(1 - u1) * torch.cos(2 * torch.pi * u2)
    q2 = torch.sqrt(u1) * torch.sin(2 * torch.pi * u3)
    q3 = torch.sqrt(u1) * torch.cos(2 * torch.pi * u3)

    # Generate the rotation matrix from the quaternion
    R = torch.zeros(num_samples, 3, 3, device=device)
    R[:, 0, 0] = 1 - 2 * q2**2 - 2 * q3**2
    R[:, 0, 1] = 2 * q1 * q2 - 2 * q0 * q3
    R[:, 0, 2] = 2 * q0 * q2 + 2 * q1 * q3
    R[:, 1, 0] = 2 * q1 * q2 + 2 * q0 * q3
    R[:, 1, 1] = 1 - 2 * q1**2 - 2 * q3**2
    R[:, 1, 2] = 2 * q2 * q3 - 2 * q0 * q1
    R[:, 2, 0] = 2 * q1 * q3 - 2 * q0 * q2
    R[:, 2, 1] = 2 * q0 * q1 + 2 * q2 * q3
    R[:, 2, 2] = 1 - 2 * q1**2 - 2 * q2**2
    return R # (num_samples,3,3)

@torch.no_grad()
def CentreRandomAugmentation(atom_structure, atom_mask, s_trans=1, N_aug=48):
    """
    Algorithm 19, random rotation and translation of atom structure

    Inputs:
        - atom_structure: All atom structure in R3, (B,L_atom,3)
        - atom_mask: Mask for atom structure, (B,L_atom)
        - s_trans : translation scale, default = 1A
        - n_aug : number of augmentations, default = 48
    Outputs:
        - atom_structure : Randomly rotated and translated atom structure in R3, (A,B,L_atom,3)
    """
    B, L_atom = atom_structure.size(0), atom_structure.size(1)
    valid_atom = atom_structure[atom_mask] # (L_valid,3)
    valid_center = valid_atom.mean(dim=0) # (3,)
    valid_center = valid_center.unsqueeze(0).unsqueeze(0).expand(B, L_atom, 3) # (B,L_atom,3)
    centered_atom_structure = atom_structure - valid_center # (B,L_atom,3)
    random_rotation_matrix = uniform_random_rotation(N_aug, device=atom_structure.device) # (n_aug,3,3)
    random_translation_vector = s_trans * torch.randn(N_aug, B, 1, 3, device=atom_structure.device) # (n_aug,1,1,3)
    atom_structure = torch.einsum('nij,blj->nbli', random_rotation_matrix, centered_atom_structure) + random_translation_vector # (n_aug,B,L_atom,3)
    return atom_structure # (n_aug,B,L_atom,3)