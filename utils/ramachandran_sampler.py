import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RectBivariateSpline
from scipy.spatial.transform import Rotation as R
import time as time

class RamachandranPotential:
    def __init__(self, data_str=None, fit_config=None, energy_config=None, grid_config=None):
        """
        Initialize the RamachandranPotential class.

        Parameters:
        - data_str: Multiline string containing the Ramachandran potential data.
        - fit_config: Dictionary containing 'kappa_psi' and 'kappa_phi'.
        - energy_config: Dictionary mapping residue letters to energy values.
        """
        # Set default data if data_str is None
        if data_str is None:
            data_str = """A,C,C,C,C,C,C,C,C,C,C,A,A,A,G,G,N,N,N,N,N,G,G,G,G,G,N,N,N,N,N,G,G,G,G,A
A,C,C,C,C,C,C,C,C,C,C,C,A,A,A,G,G,N,N,N,N,N,N,N,N,N,N,N,N,N,N,G,G,G,A,A
A,C,C,C,C,C,C,C,C,C,C,C,A,A,A,G,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,G,G,A,A,A
A,A,C,C,C,C,C,C,C,C,C,C,C,A,A,A,A,G,G,N,N,N,N,N,N,N,N,N,N,N,N,G,G,G,A,A
A,A,C,C,C,C,C,C,C,C,C,C,C,C,A,A,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,G,G,G,G,A
A,A,C,C,C,C,C,C,C,C,C,C,C,A,A,A,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,N,G,G,G,A
A,A,A,C,C,C,C,C,C,C,C,C,A,A,A,A,G,G,G,N,N,N,G,G,G,G,G,G,N,N,N,N,N,G,G,A
A,A,A,A,C,C,C,C,C,C,C,A,A,A,A,A,A,G,G,G,G,G,G,G,G,G,G,G,N,N,N,N,N,G,G,A
A,A,A,A,A,C,A,A,C,A,A,A,A,A,A,A,A,G,G,G,G,G,G,G,A,A,G,G,N,N,N,N,N,G,G,A
A,A,A,A,A,A,A,A,A,A,A,A,A,A,G,G,G,G,G,G,G,A,A,A,A,G,G,G,N,N,N,N,N,G,G,G
A,A,A,A,A,A,A,A,A,A,A,A,G,G,G,G,G,G,G,G,G,A,A,A,A,G,G,G,N,N,N,N,N,G,G,G
G,A,A,A,A,A,A,A,A,A,A,A,A,G,G,N,N,N,N,G,G,G,A,A,A,G,G,G,G,N,N,N,N,G,G,G
G,G,A,A,A,A,A,A,A,A,A,A,A,G,G,N,N,N,N,G,G,A,A,A,A,A,A,G,G,N,N,N,N,G,G,G
G,G,A,A,A,A,A,A,A,A,A,A,G,G,G,N,N,N,N,G,G,A,A,C,A,A,G,G,G,N,N,N,N,G,G,G
G,A,A,A,A,A,A,A,A,A,A,A,G,G,G,N,N,N,N,G,G,G,A,C,C,A,G,G,G,N,N,N,N,G,G,G
G,A,A,A,A,A,A,C,A,A,A,A,A,G,G,G,N,N,N,G,G,G,A,A,A,A,A,G,G,N,N,N,N,G,G,G
G,A,A,A,A,A,C,C,C,C,A,A,A,G,G,G,G,N,N,N,G,G,G,A,A,A,G,G,G,N,N,N,N,G,G,G
G,A,A,A,A,A,C,C,C,C,C,A,A,A,G,G,G,N,N,N,G,G,G,G,A,A,A,G,G,N,N,N,N,G,G,G
G,A,A,A,A,C,C,C,C,C,C,C,A,A,A,G,G,G,N,N,G,G,G,A,G,A,A,G,G,N,N,N,N,G,G,G
G,A,A,A,A,A,C,C,C,C,C,C,C,A,A,G,G,G,G,N,G,G,G,G,G,G,G,G,G,N,N,N,N,G,G,G
G,G,A,A,A,A,C,C,C,C,C,C,C,C,A,A,G,G,G,N,G,G,G,G,G,G,G,G,G,N,N,N,N,G,G,G
G,G,A,A,A,A,A,C,C,C,C,C,C,C,A,A,A,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,N,G,G,G
G,G,G,A,A,A,A,A,C,C,C,C,C,C,C,A,A,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,N,G,G,G
G,A,A,A,A,A,A,A,A,C,C,C,C,C,C,A,A,A,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,G,G,G
A,A,G,A,A,A,A,A,A,A,A,C,C,C,C,A,A,A,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,G,G,G
G,G,G,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,A,G,G,N,N,N,N,N,N,N,N,N,N,N,N,G,G,G
G,G,G,G,G,A,A,A,A,A,A,A,A,A,A,A,A,A,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,G,G,G
N,G,G,G,G,A,A,A,A,A,A,A,A,A,A,G,G,G,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N
N,N,N,G,G,G,G,G,G,G,G,A,G,G,G,G,G,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N
N,N,N,G,G,G,G,A,A,G,G,G,G,G,G,G,G,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N,N
G,G,G,G,G,A,A,G,G,G,G,G,G,G,N,N,N,N,N,N,N,G,G,G,G,G,N,N,N,N,N,N,N,N,N,N
G,G,G,G,G,G,A,A,A,A,G,G,G,G,N,N,N,N,N,N,N,G,G,G,G,G,N,N,N,N,N,N,N,N,N,N
G,A,A,A,G,A,A,A,A,A,G,G,G,G,G,N,N,N,N,N,N,G,G,A,G,G,G,N,N,N,N,N,N,N,N,N
G,A,A,A,A,A,A,A,A,A,A,G,G,G,G,N,N,N,N,N,N,G,G,A,G,G,G,N,N,N,N,N,N,G,G,G
G,A,A,A,A,A,A,A,A,A,A,A,A,G,G,N,N,N,N,N,N,G,G,A,A,G,G,N,N,N,N,N,N,G,G,G
A,A,A,A,A,A,A,A,A,A,A,A,A,G,G,N,N,N,N,N,N,G,G,G,G,G,G,N,N,N,N,N,N,G,G,A
            """

        # Set default configurations if None
        if fit_config is None:
            fit_config = {'kappa_psi': 8.0, 'kappa_phi': 8.0}
        if energy_config is None:
            energy_config = {'G': -1, 'A': -2, 'C': -3, 'N': 3}
        if grid_config is None:
            grid_config = {'grid_size': 36, 'fine_grid_size': 360}

        self.data_str = data_str
        self.fit_config = fit_config
        self.energy_config = energy_config
        self.grid_config = grid_config

        # Perform the fitting procedure
        self.fit()

    def fit(self):
        """
        Fit the data using a Bivariate Von Mises Kernel and precompute the smoothed potential.
        """
        # Parse the data and create a 36x36 numpy array
        data_lines = self.data_str.strip().split('\n')
        grid_size = self.grid_config.get('grid_size', 36)
        fine_grid_size = self.grid_config.get('fine_grid_size', 360)
        data_array = np.full((grid_size, grid_size), self.energy_config.get('N', 3), dtype=float)  # Initialize with Null potential

        for i in range(grid_size):
            line = data_lines[-i]
            # Remove spaces and split by commas
            line = line.replace(' ', '')
            entries = line.split(',')
            for j, entry in enumerate(entries):
                # Map empty entries to 'N'
                if entry == '':
                    entry = 'N'
                # Map letters to potential values
                potential = self.energy_config.get(entry, self.energy_config.get('N', 3))
                data_array[i, j] = potential


        # Define the angles phi and psi (from -180 to 180 degrees)
        phi = np.linspace(-180, 180, grid_size, endpoint=False)
        psi = np.linspace(-180, 180, grid_size, endpoint=False)

        # Convert angles to radians
        phi_rad = np.deg2rad(phi)
        psi_rad = np.deg2rad(psi)

        # Create grids
        PHI_grid, PSI_grid = np.meshgrid(phi_rad, psi_rad)

        # Extract kappa values from fit_config
        kappa_psi = self.fit_config.get('kappa_psi', 8.0)
        kappa_phi = self.fit_config.get('kappa_phi', 8.0)

        # Precompute the smoothed potential over a finer grid
        phi_fine = np.linspace(-np.pi, np.pi, fine_grid_size, endpoint=False)
        psi_fine = np.linspace(-np.pi, np.pi, fine_grid_size, endpoint=False)
        PHI_fine_grid, PSI_fine_grid = np.meshgrid(phi_fine, psi_fine)

        # Initialize the smoothed potential grid
        V_smooth = np.zeros_like(PHI_fine_grid)

        # Flatten the coarse grid for vectorized computation
        psi_coarse_flat = PSI_grid.flatten()
        phi_coarse_flat = PHI_grid.flatten()
        V_values_flat = data_array.flatten()

        # Compute the kernel between coarse and fine grid points
        for i in range(fine_grid_size):
            for j in range(fine_grid_size):
                # Differences between fine grid point and all coarse grid points
                delta_psi = PSI_fine_grid[i, j] - psi_coarse_flat
                delta_phi = PHI_fine_grid[i, j] - phi_coarse_flat

                # Apply periodic boundary conditions
                delta_psi = (delta_psi + np.pi) % (2 * np.pi) - np.pi
                delta_phi = (delta_phi + np.pi) % (2 * np.pi) - np.pi

                # Compute the kernel values
                K_values = np.exp(kappa_psi * np.cos(delta_psi)) * np.exp(kappa_phi * np.cos(delta_phi))

                # Compute the weighted average potential
                V_numerator = np.sum(V_values_flat * K_values)
                V_denominator = np.sum(K_values)
                V_smooth[i, j] = V_numerator / V_denominator

        # Create an interpolator for fast energy calculation
        self.energy_interpolator = RectBivariateSpline(psi_fine, phi_fine, V_smooth, kx=3, ky=3, s=0)

    def calc_energy(self, psi, phi):
        """
        Compute the potential at any arbitrary angles psi and phi using interpolation.

        Parameters:
        - psi: Angle psi in degrees (can be a scalar or array).
        - phi: Angle phi in degrees (can be a scalar or array).

        Returns:
        - V_val: The potential at the given angles.
        """
        # Convert angles to radians and wrap to [-pi, pi]
        psi_rad = np.deg2rad(psi)
        phi_rad = np.deg2rad(phi)
        psi_rad = (psi_rad + np.pi) % (2 * np.pi) - np.pi
        phi_rad = (phi_rad + np.pi) % (2 * np.pi) - np.pi

        # Interpolate the energy values
        V_val = self.energy_interpolator.ev(psi_rad, phi_rad)
        return V_val

    def plot(self, fig_path):
        """
        Plot the potential and save it to the specified file path.

        Parameters:
        - fig_path: Path to save the figure.
        """
        # Create a grid of angles for plotting
        fine_grid_size = self.grid_config.get('fine_grid_size', 360)
        phi_plot = np.linspace(-180, 180, fine_grid_size)
        psi_plot = np.linspace(-180, 180, fine_grid_size)
        PHI_PLOT, PSI_PLOT = np.meshgrid(phi_plot, psi_plot)

        # Compute the potential over the grid
        V_PLOT = self.calc_energy(PSI_PLOT, PHI_PLOT)

        # Plot the potential
        plt.figure(figsize=(8, 6))
        contour = plt.contourf(PHI_PLOT, PSI_PLOT, V_PLOT, levels=50, cmap='viridis')
        plt.colorbar(contour, label='Potential V')
        plt.xlabel('Phi (degrees)')
        plt.ylabel('Psi (degrees)')
        plt.title('Continuous Ramachandran Potential')
        plt.savefig(fig_path)
        plt.close()

class Sampler:
    def __init__(self, sample_config):
        """
        Initialize the Sampler class.

        Parameters:
        - sample_config: Dictionary containing 'temperature' and optional 'grid_size'.
        """
        self.temperature = sample_config.get('temperature', 1.0)
        self.grid_size = sample_config.get('grid_size', 100)  # Default grid size for sampling

    def sample(self, potential, sample_n):
        """
        Sample points from the potential energy surface.

        Parameters:
        - potential: An instance of RamachandranPotential.
        - sample_n: Number of independent samples to generate.

        Returns:
        - samples: A numpy array of shape (sample_n, 2) containing sampled (psi, phi) values.
        """
        T = self.temperature

        # Create a grid of angles
        phi_grid = np.linspace(-180, 180, self.grid_size, endpoint=False)
        psi_grid = np.linspace(-180, 180, self.grid_size, endpoint=False)
        PHI_GRID, PSI_GRID = np.meshgrid(phi_grid, psi_grid)
        phi_flat = PHI_GRID.flatten()
        psi_flat = PSI_GRID.flatten()

        # Compute the potential energy at each grid point
        E_flat = potential.calc_energy(psi_flat, phi_flat)

        # Compute the unnormalized probabilities using Boltzmann factor
        probabilities = np.exp(-E_flat / T)

        # Normalize probabilities to sum to 1
        probabilities /= probabilities.sum()

        # Sample indices according to the computed probabilities
        indices = np.random.choice(probabilities.size, size=sample_n, p=probabilities)

        # Get the corresponding (psi, phi) values
        psi_samples = psi_flat[indices]
        phi_samples = phi_flat[indices]

        # Optionally, add small random perturbations to get continuous values
        psi_samples += np.random.uniform(0, 360 / self.grid_size, size=sample_n)
        phi_samples += np.random.uniform(0, 360 / self.grid_size, size=sample_n)

        # Wrap angles to [-180, 180]
        psi_samples = (psi_samples + 180) % 360 - 180
        phi_samples = (phi_samples + 180) % 360 - 180

        return psi_samples, phi_samples

class ProteinBackboneGenerator:
    def __init__(self, potential, sample_config = None, bond_lengths=None, bond_angles=None):
        # Initialization code remains the same
        if sample_config is None:
            sample_config = {'temperature': 1.0}
        self.sampler = Sampler(sample_config)
        self.potential = potential

        # Set standard bond lengths if not provided (in angstroms)
        if bond_lengths is None:
            self.bond_lengths = {
                'N-CA': 1.458,
                'CA-C': 1.525,
                'C-N': 1.329,  # Peptide bond length
                'C=O': 1.231,  # Carbonyl bond length
            }
        else:
            self.bond_lengths = bond_lengths

        # Set standard bond angles if not provided (in degrees)
        if bond_angles is None:
            self.bond_angles = {
                'C-N-CA': 121.7,
                'N-CA-C': 110.4,
                'CA-C-N': 116.2,
                'CA-C-O': 120.8,
                'O-C-N': 122.6,
                'omega': 180.0,  # Peptide bond dihedral angle (omega), usually 180 degrees (trans)
            }
        else:
            self.bond_angles = bond_angles

        # Convert bond angles to radians
        for angle in self.bond_angles:
            self.bond_angles[angle] = np.deg2rad(self.bond_angles[angle])


    def generate_psi_phi(self, chain_break):
        '''
        chain_break : Dictionary, {chain_id : (start, end)}
        '''
        total_length = 0
        for chain_id in chain_break:
            total_length += chain_break[chain_id][1] - chain_break[chain_id][0] + 1
        psi, phi = self.sampler.sample(self.potential, total_length)
        return psi, phi

    def generate_monomer_backbone(self, psi_angles, phi_angles):
        """
        Generate the backbone coordinates using the provided psi and phi angles.

        Parameters:
        - psi_angles: Array of psi dihedral angles (degrees), length = sequence_length
        - phi_angles: Array of phi dihedral angles (degrees), length = sequence_length

        """
        backbone_coords = []
        sequence_length = len(psi_angles)

        # Starting coordinates (arbitrary starting point)
        N_i = np.array([-0.5272, 1.3593, 0.000])
        CA_i = np.array([0.0, 0.0, 0.0])
        C_i = np.array([1.5233, 0.0, 0.0])
        
        backbone_coords.append(('N', 1, N_i))
        backbone_coords.append(('CA', 1, CA_i))
        backbone_coords.append(('C', 1, C_i))

        residue_number = 1  # Start residue numbering from 1
        atom_serial = 4      # Start atom serial numbering from 4
        # Get bond lengths
        L_N_CA = self.bond_lengths['N-CA']
        L_CA_C = self.bond_lengths['CA-C']
        L_C_N = self.bond_lengths['C-N']
        L_C_O = self.bond_lengths['C=O']

        # Get bond angles
        angle_N_CA_C = self.bond_angles['N-CA-C']
        angle_CA_C_N = self.bond_angles['CA-C-N']
        angle_C_N_CA = self.bond_angles['C-N-CA']
        angle_CA_C_O = self.bond_angles['CA-C-O']
        angle_O_C_N = self.bond_angles['O-C-N']
        omega = self.bond_angles['omega']

        for i in range(sequence_length - 1):

            # Convert dihedral angles to radians
            psi = np.deg2rad(psi_angles[i])
            phi_next = np.deg2rad(phi_angles[i+1])

            # Step 2.1: Calculate O_i and N_{i+1} using psi_i
            O_i = self._calculate_next_atom(N_i, CA_i, C_i, L_C_O, angle_CA_C_O, np.pi+ psi)
            backbone_coords.append(('O', residue_number, O_i))
            atom_serial += 1

            N_i_plus1 = self._calculate_next_atom(N_i, CA_i, C_i, L_C_N, angle_CA_C_N, psi)
            residue_number += 1
            backbone_coords.append(('N', residue_number, N_i_plus1))
            atom_serial += 1

            # Step 2.2: Calculate CA_{i+1}
            CA_i_plus1 = self._calculate_next_atom(C_i, O_i, N_i_plus1, L_N_CA, angle_C_N_CA, omega)
            backbone_coords.append(('CA', residue_number, CA_i_plus1))
            atom_serial += 1

            # Step 2.3: Calculate C_{i+1}
            C_i_plus1 = self._calculate_next_atom(C_i, N_i_plus1, CA_i_plus1, L_CA_C, angle_N_CA_C, phi_next)
            backbone_coords.append(('C', residue_number, C_i_plus1))
            atom_serial += 1

            # Update for next iteration
            N_i = N_i_plus1
            CA_i = CA_i_plus1
            C_i = C_i_plus1

        psi_last = np.deg2rad(psi_angles[-1])
        O_last = self._calculate_next_atom(N_i, CA_i, C_i, L_C_O, angle_CA_C_O, psi_last)
        backbone_coords.append(('O', residue_number, O_last))
        atom_serial += 1
        return backbone_coords
    
    def centering_and_rotation(self, backbone_coords):
        # Centering
        center = np.mean(backbone_coords, axis=0)
        backbone_coords -= center

        # Rotation
        # Generate a random rotation matrix
        r = R.random()
        # Apply the rotation to the backbone coordinates
        backbone_coords = r.apply(backbone_coords)
        return backbone_coords

    def generate_backbone_augmented(self, N_augment, chain_break):
        '''
        (PSK) it is quite slow, need to optimize (TODO)
        '''
        backbone_coords = []
            
        for nn in range(N_augment):
            temp = []
            psi, phi = self.generate_psi_phi(chain_break)

            for chain_id in chain_break:
                start, end = chain_break[chain_id]
                psi_angles = psi[start:(end+1)]
                phi_angles = phi[start:(end+1)]
                monomer_coords = self.generate_monomer_backbone(psi_angles, phi_angles)
                monomer_coords = np.array([x[2] for x in monomer_coords])
                monomer_coords = self.centering_and_rotation(monomer_coords)
                temp.extend(monomer_coords)
            
            temp = np.array(temp) # (N, 3)
            backbone_coords.append(temp)

        backbone_coords = np.array(backbone_coords)
        backbone_coords = backbone_coords.reshape(N_augment,-1, 4, 3)

        return backbone_coords
    
    def generate_backbone(self, chain_break):
        backbone_coords = []
        psi, phi = self.generate_psi_phi(chain_break)

        for chain_id in chain_break:
            start, end = chain_break[chain_id]
            psi_angles = psi[start:(end+1)]
            phi_angles = phi[start:(end+1)]
            monomer_coords = self.generate_monomer_backbone(psi_angles, phi_angles)
            monomer_coords = np.array([x[2] for x in monomer_coords])
            monomer_coords = self.centering_and_rotation(monomer_coords)
            backbone_coords.extend(monomer_coords)

        backbone_coords = np.array(backbone_coords)
        backbone_coords = backbone_coords.reshape(-1, 4, 3)

        return backbone_coords
                


    def _calculate_next_atom(self, atom_i_minus_3, atom_i_minus_2, atom_i_minus_1, bond_length, bond_angle, dihedral_angle):
        """
        Calculate the position of the next atom in the chain.

        Parameters:
        - atom_i_minus_3: Coordinates of atom i-3
        - atom_i_minus_2: Coordinates of atom i-2
        - atom_i_minus_1: Coordinates of atom i-1
        - bond_length: Length of the bond between atom i-1 and atom i
        - bond_angle: Bond angle at atom i-1
        - dihedral_angle: Dihedral angle between atoms i-3, i-2, i-1, and i

        Returns:
        - atom_i: Coordinates of atom i
        """
        # Calculate bond vectors
        v1 = atom_i_minus_1 - atom_i_minus_2
        v2 = atom_i_minus_2 - atom_i_minus_3

        # Normalize bond vectors
        v1 /= np.linalg.norm(v1)
        v2 /= np.linalg.norm(v2)

        # Calculate the normal vector to the plane defined by v1 and v2
        n = np.cross(v2, v1)
        n /= np.linalg.norm(n)

        # Calculate the binormal vector
        b = np.cross(v1, n)
        b /= np.linalg.norm(b)

        # Build the rotation matrix
        M = np.column_stack((v1, b, n))

        # Bond angle
        theta = bond_angle

        # Dihedral angle
        tau = dihedral_angle

        # Position in local coordinates
        d = bond_length * np.array([
            -np.cos(theta),
            np.sin(theta) * np.cos(tau),
            np.sin(theta) * np.sin(tau)
        ])

        # Transform to global coordinates
        atom_i = atom_i_minus_1 + M @ d

        return atom_i

    def write_pdb(self,backbone_coords,  pdb_path):
        """
        Write the backbone coordinates to a PDB file.

        Parameters:
        - pdb_path: Path to the output PDB file.
        """
        with open(pdb_path, 'w') as pdb_file:
            atom_serial = 1
            chain_id = 'A'
            occupancy = 1.00
            temp_factor = 0.00
            element_symbols = {'N': 'N', 'CA': 'C', 'C': 'C', 'O': 'O'}
            residue_name = 'ALA'  # Using 'ALA' as a placeholder for all residues

            for atom_name, residue_number, coords in backbone_coords:
                x, y, z = coords
                atom_line = (
                    f"ATOM  {atom_serial:5d} {atom_name:<4s}{residue_name:>3s} {chain_id}"
                    f"{residue_number:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
                    f"{occupancy:6.2f}{temp_factor:6.2f}           {element_symbols[atom_name]:>2s}\n"
                )
                pdb_file.write(atom_line)
                atom_serial += 1

            # Write the END record
            pdb_file.write("END\n")




if __name__ == '__main__':
    # Example usage:

    # Assume we have sampled psi and phi angles for a protein of length 10
    chain_break = {1:(0,127), 2:(128,255)}

    # Create an instance of the RamachandranPotential class
    ramachandran_potential = RamachandranPotential()
    ramachandran_potential.plot('ramachandran_potential.png')

    # Create an instance of the Sampler class
    sample_config = {'temperature': 1.0}

    # Create an instance of the ProteinBackboneGenerator class
    backbone_generator = ProteinBackboneGenerator(ramachandran_potential, sample_config)

    # Generate the backbone coordinates
    start = time.time()
    backbone_generator.generate_backbone(48, chain_break)

    print(f"Time taken: {time.time() - start:.2f} seconds")