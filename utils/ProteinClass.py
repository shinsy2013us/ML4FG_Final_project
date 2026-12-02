import numpy as np
import torch
import os
from utils.chemical import *
from collections import OrderedDict
import pickle
import string
import gzip

class ProteinStructure():
    """
    This class is used to store the protein structure information
    M : Number of model
    N : Number of residue
    xyz : (M, L, 14, 3) np.array or list or tensor. 14 is the number of heavy atom and
    chain_break : (M, ) list of dictionary or OrderDict. Ex) M=1, chain_break[0] = {A: (0,197), B:(198,356), ... } 
                 I strongly recommend to use M = 1
    atom_mask : (M, L, 14) np.array or list or tensor, 1 for heavy atom and 0 for missing atom.
    position_mask : (M, L) np.array or list or tensor, 1 for confident position and 0 for missing position.
    """
    def __init__(self,
                 xyz,
                 chain_break,
                 atom_mask,
                 chain_species = None,
                 position_mask = None,
                 has_multiple_chains=False,
                 has_multiple_models=False,
                 ):
        assert isinstance(xyz, (np.ndarray, list, torch.Tensor)), "xyz must be np.ndarray, list or torch.Tensor"
        assert isinstance(atom_mask, (np.ndarray, list, torch.Tensor)), "atom_mask must be np.ndarray, list or torch.Tensor"
        assert isinstance(position_mask, (np.ndarray, list, torch.Tensor)) or position_mask is None, "position_mask must be np.ndarray, list or torch.Tensor"
        if isinstance(xyz, (np.ndarray, list)):
            xyz = torch.tensor(xyz)
        if isinstance(atom_mask, (np.ndarray, list)):
            atom_mask = torch.tensor(atom_mask)
        if len(xyz.shape) == 3:
            xyz = torch.unsqueeze(xyz, 0) # (1, L, 14, 3) torch.Tensor
        if len(atom_mask.shape) == 2:
            atom_mask = torch.unsqueeze(atom_mask, 0) # (1, L, 14) torch.Tensor
        if position_mask is None:
            position_mask = torch.ones((xyz.shape[0], xyz.shape[1])) # (M, L) torch.Tensor
        if chain_species is not None:
            self.chain_species = chain_species
        else:
            self.chain_species = OrderedDict()
            self.chain_species["A"] = (None, None)
        self.xyz = xyz # (M, L, 14, 3) torch.Tensor
        self.atom_mask = atom_mask # (M, L, 14) torch.Tensor
        self.position_mask = position_mask # (M, L) torch.Tensor
        self.chain_break = chain_break # dict or OrderdDict with  Ex) chain_break = {A: (0,197), B:(198,356), ... }
        self.has_multiple_chains = has_multiple_chains # True if this protein has multiple chains
        self.has_multiple_models = has_multiple_models # True if this protein has multiple models

    def __repr__(self):
        return f'xyz shape : {self.xyz.shape}, mask shape : {self.atom_mask.shape}, chain_break : {self.chain_break}'
    
    def get_chain_length_by_ID(self,chain_id):
        if chain_id not in self.chain_break.keys():
            raise KeyError("Chain ID {} is not in this structure".format(chain_id))
        return self.chain_break[chain_id][1] - self.chain_break[chain_id][0]
    
    def get_structure_by_model(self, model_id):
        assert self.has_multiple_models or model_id == 0, "This protein has only one model"
        model_xyz = self.xyz[model_id]
        model_atom_mask = self.atom_mask[model_id]
        model_position_mask = self.position_mask[model_id]
        chain_break = self.chain_break[model_id]
        return model_xyz, model_atom_mask, model_position_mask, chain_break
    
    def get_chain_structure_by_ID(self, chain_id):
        assert self.has_multiple_chains or chain_id != "A", "This protein has only one chain"
        chain_start = self.chain_break[chain_id][0]
        chain_end = self.chain_break[chain_id][1]
        chain_xyz = self.xyz[:, chain_start:chain_end]
        chain_mask = self.atom_mask[:, chain_start:chain_end]
        return chain_xyz, chain_mask

    
class ProteinSequence():
    """
    This class is used to store the protein sequence information
    M : Number of model
    L : Number of residue
    sequence : (M, L) torch.Tensor or str. I strongly recommend to use torch.Tensor
    masked_sequence : (M, L) torch.Tensor.
    chain_break : (M, ) list of dictionary or OrderDict. Ex) M=1, chain_break[0] = {A: (0,197), B:(198,356), ... }
    sequence = Full sequence without None
    masked_sequence = Masked sequence with None
    """
    def __init__(self, 
                 sequence,
                 masked_sequence = None, 
                 chain_break = None,
                 chain_species = None,
                 ):
        assert isinstance(sequence, (str, torch.Tensor)), "sequence must be string or torch.Tensor"
        assert isinstance(masked_sequence, (str, torch.Tensor)) or masked_sequence is None, "maksed_sequence must be string or torch.Tensor"
        if isinstance(sequence, str):
            sequence = torch.tensor([AA2num[aa] for aa in sequence]) # (L, ) torch.Tensor
            sequence = torch.unsqueeze(sequence, 0) # (1, L) torch.Tensor

        self.sequence = sequence # str or torch.Tensor with (M, L) shape; M is num of Model and L is sequence length.
        if masked_sequence is None :
            masked_sequence = sequence
        self.masked_sequence = masked_sequence # str or torch.Tensor with (M, L) shape; M is num of Model and L is sequence length.
        if chain_break is not None :
            self.chain_break = chain_break # list of dictionary. Ex) chain_break[0] = {A: (0,197), B:(198,356), ... }
        else :
            self.chain_break = OrderedDict()
            self.chain_break["A"] = (0, self.get_sequence_length()-1)
        if chain_species is not None:
            self.chain_species = chain_species
        else:
            self.chain_species = OrderedDict()
            self.chain_species["A"] = (None, None)
        
    def get_sequence_length(self):
        if isinstance(self.sequence, str):
            return len(self.sequence)
        elif isinstance(self.sequence, torch.Tensor):
            return self.sequence.shape[1]
        
    def __repr__(self):
        if isinstance(self.sequence, str):
            return str(f'{self.sequence}')
        elif isinstance(self.sequence, torch.Tensor):
            return str(f'shape : {self.sequence.shape}')
        else :
            raise TypeError("sequence must be string or torch.Tensor")
    
    def get_sequence_by_chain_ID(self, chain_id):
        if chain_id not in self.chain_list:
            raise KeyError("Chain ID {} is not in this sequence".format(chain_id))
        chain_start = self.chain_break[chain_id][0]
        chain_end = self.chain_break[chain_id][1]
        return self.sequence[chain_start:chain_end+1]


class Protein():
    def __init__(self,
                 sequence,
                 structure,
                 occupancy = None,
                 symmetry_related_info = None,
                 ID="----",
                 IS_LABEL=False, # If this protein from PDB, IS_LABEL is True
                 source = "",
                 ):
        assert isinstance(sequence, ProteinSequence) or isinstance(sequence, str) or sequence is None, "sequence must be torch.tensor or string or None"
        assert isinstance(structure, ProteinStructure) or structure is None, "structure must be ProteinStructure or None"
        self.ID = ID
        self.sequence = sequence
        self.structure = structure
        self.occupancy = occupancy
        self.symmetry_related_info = self.get_symmetry_related_info(symmetry_related_info) # dictionary
        self.chain_break = structure.chain_break
        self.chain_species = structure.chain_species
        self.chain_list = list(self.chain_break.keys())
        self.IS_LABEL = IS_LABEL
        self.source = source

    def __extract__(residue_idx_list):
        pass

    def __repr__(self):
        output = '\n'
        output += '-'*15 + ' Protein Class ' + '-'*15+'\n'
        output += f'ID : {self.ID}\nSource : {self.source}\nIS_LABEL : {self.IS_LABEL}\nSequence\t| {self.sequence.__repr__()}\nStructure\t| {self.structure.__repr__()}\n'
        if self.symmetry_related_info is not None :
            output += 'Symmetry Related Info\n'
            for key, value in self.symmetry_related_info.items():
                for value_ in value:
                    for key_in_value, value_in_value in value_.items():
                        if len(str(value_in_value)) < 8 :
                            output += f'{key}.{key_in_value} : {value_in_value}\n'
                        else :
                            output += f'{key}.{key_in_value} : \n {value_in_value}\n'
        output += '-'*45
        return output
    
    def get_symmetry_related_info(self, symmetry_related_info):
        if symmetry_related_info is None :
            return None
        """
        Example
        key.key_in_key                             value
        _pdbx_struct_assembly.id                   1
        _pdbx_struct_assembly.details              author_defined_assembly
        _pdbx_struct_assembly.method_details       ?
        _pdbx_struct_assembly.oligomeric_details   dimeric
        _pdbx_struct_assembly.oligomeric_count     2

        _pdbx_struct_assembly_gen.assembly_id       1
        _pdbx_struct_assembly_gen.oper_expression   1
        _pdbx_struct_assembly_gen.asym_id_list      A,B,C,D,E

        _pdbx_struct_oper_list.id                   1
        _pdbx_struct_oper_list.type                 'identity operation'
        _pdbx_struct_oper_list.name                 1_555
        _pdbx_struct_oper_list.symmetry_operation   x,y,z
        _pdbx_struct_oper_list.matrix[1][1]         1.0000000000
        _pdbx_struct_oper_list.matrix[1][2]         0.0000000000
        _pdbx_struct_oper_list.matrix[1][3]         0.0000000000
        _pdbx_struct_oper_list.vector[1]            0.0000000000
        _pdbx_struct_oper_list.matrix[2][1]         0.0000000000
        _pdbx_struct_oper_list.matrix[2][2]         1.0000000000
        _pdbx_struct_oper_list.matrix[2][3]         0.0000000000
        _pdbx_struct_oper_list.vector[2]            0.0000000000
        _pdbx_struct_oper_list.matrix[3][1]         0.0000000000
        _pdbx_struct_oper_list.matrix[3][2]         0.0000000000
        _pdbx_struct_oper_list.matrix[3][3]         1.0000000000
        _pdbx_struct_oper_list.vector[3]            0.0000000000

        This function do:
        Translate _pdbx_struct_oper_list.vector    [0.0, 0.0, 0.0] torch.tensor
        Translate _pdbx_struct_oper_list.matrix    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] torch.tensor
        """

        if isinstance(symmetry_related_info, dict):
            new_symmetry_related_info = {}
            for key, value_list in symmetry_related_info.items():
                # value is also dict
                if key == '_pdbx_struct_oper_list':
                    new_value_list = []
                    for value in value_list:
                        new_value = {}
                        new_value['id'] = value['id']
                        new_value['type'] = value['type']
                        new_value['name'] = value['name']
                        new_value['symmetry_operation'] = value['symmetry_operation']

                        #make empty tensor
                        new_value['matrix'] = torch.zeros((3,3))
                        new_value['vector'] = torch.zeros((3,))
                        for i in range(3):
                            for j in range(3):
                                new_value['matrix'][i][j] = float(value['matrix[{}][{}]'.format(i+1, j+1)])
                            new_value['vector'][i] = float(value['vector[{}]'.format(i+1)])
                        new_value_list.append(new_value)

                    new_symmetry_related_info[key] = new_value_list
                elif key == '_pdbx_struct_assembly_gen' :
                    new_value_list = []
                    for value in value_list:
                        new_value = {}
                        new_value['assembly_id'] = value['assembly_id']
                        new_value['oper_expression'] = value['oper_expression']
                        new_value['asym_id_list'] = value['asym_id_list'].split(',')
                        new_value_list.append(new_value)
                    new_symmetry_related_info[key] = new_value_list
                elif key == '_pdbx_struct_assembly':
                    new_value_list = []
                    for value in value_list:
                        new_value = {}
                        new_value['id'] = value['id']
                        new_value['details'] = value['details']
                        new_value['method_details'] = value['method_details']
                        new_value['oligomeric_details'] = value['oligomeric_details']
                        new_value['oligomeric_count'] = value['oligomeric_count']
                        new_value_list.append(new_value)
                    new_symmetry_related_info[key] = new_value_list
            return new_symmetry_related_info
        assert isinstance(symmetry_related_info, dict), "symmetry_related_info must be dictionary"
            
    def get_sequence_by_chain_ID(self, chain_id):
        if chain_id not in self.chain_list:
            raise KeyError("Chain ID {} is not in this protein".format(chain_id))
        chain_start = self.chain_break[chain_id][0]
        chain_end = self.chain_break[chain_id][1]
        return self.sequence[chain_start:chain_end]
    
    def get_structure_by_chain_ID(self, chain_id):
        if chain_id not in self.chain_list:
            raise KeyError("Chain ID {} is not in this protein".format(chain_id))
        chain_start = self.chain_break[chain_id][0]
        chain_end = self.chain_break[chain_id][1]
        return self.structure[chain_start:chain_end]
    
    def save(self,saving_directory):
        """
        Save file using pickle
        """
        if not os.path.exists(saving_directory):
            os.makedirs(saving_directory)
        if self.ID == "----":
            raise ValueError("ID must be changed")
        with open(os.path.join(saving_directory, self.ID+".pkl"), 'wb') as f:
            pickle.dump(self, f)



class ProteinTemplate(Protein):
    """
    position : (M, L_template) np.array or list or tensor. L is the number of model and N_template is the number of residue in template. It have to be less than L.
    """
    def __init__(self,
                 sequence,
                 structure,
                 position = None,
                 template_ID = None,
                 f0d=None,
                 f1d=None,
                 ):
        super().__init__(sequence, structure)
        assert isinstance(position, torch.Tensor) or position is None, "position must be torch.Tensor"
        assert isinstance(f0d, torch.Tensor) or f0d is None, "f0d must be torch.Tensor or None"
        assert isinstance(f1d, torch.Tensor) or f1d is None, "f1d must be torch.Tensor or None"
        if position is None : # It means that all residue position is confident
            protein_length = sequence.get_sequence_length()
            position = torch.arange(protein_length)
        else:
            self.position = position
        self.template_ID = template_ID
        self.f0d = f0d
        self.f1d = f1d

    @classmethod
    def from_dict(cls, dictionary):
        sequence = ProteinSequence(dictionary["sequence"])
        dict_for_structure = {}
        dict_for_structure["xyz"] = dictionary["xyz"]
        dict_for_structure["mask"] = dictionary["mask"]
        dict_for_structure["chain_break"] = sequence.chain_break
        structure = ProteinStructure(**dict_for_structure)
        new_dict = {}
        new_dict["sequence"] = sequence
        new_dict["structure"] = structure
        new_dict["position"] = dictionary["position"]
        new_dict["template_ID"] = dictionary["template_ID"]
        new_dict["f0d"] = dictionary["f0d"]
        new_dict["f1d"] = dictionary["f1d"]
        return cls(**new_dict)
    
    def __repr__(self):
        fod_output = "None" if self.f0d is None else self.f0d.shape
        f1d_output = "None" if self.f1d is None else self.f1d.shape
        return f'Sequence : {self.sequence.__repr__()}, Structure : {self.structure.__repr__()}, Position : {self.position.shape}, f0d : {fod_output}, f1d : {f1d_output}'

    
class ProteinTemplates():
    """
    ProteinTemplates : list of ProteinTemplate
    """
    def __init__(self,
                 templates = [],
                 hhr_file = None,
                 hhr_file_path = None,
                 templates_ID = None,
                 ):
        assert isinstance(hhr_file, torch.Tensor) or hhr_file is None, "hhr_file must be torch.Tensor or None"
        assert isinstance(templates, list) or templates is None, "templates must be list"
        self.templates = templates
        self.templates_ID = templates_ID
        if len(self.templates) != 0:
            self.template_ID_list = [template.template_ID for template in templates]
        if hhr_file is not None:
            hhr_hash = hhr_file.split("/")[-1].split(".")[:-1]
            hhr_hash = ".".join(hhr_hash)
            self.from_hhr_file(hhr_file, hhr_hash)
        elif hhr_file_path is not None:
            hhr_hash = hhr_file_path.split("/")[-1].split(".")[:-1]
            hhr_hash = ".".join(hhr_hash)
            hhr_file = torch.load(hhr_file_path)
            self.from_hhr_file(hhr_file, hhr_hash)
    
    def __repr__(self) -> str:
        output_str = ""
        for ii, template in enumerate(self.templates):
            if ii>3:
                output_str += "...\n"
                break
            output_str += template.__repr__() + "\n"
        return output_str
    

    def from_hhr_file(self, hhr_file, hhr_hash):
        if len(self.templates) != 0:
            raise ValueError("templates must be empty")
        
        self.templates_ID = hhr_hash

        # hhr file is list of dictionary 
        # [template 1 dict, template 2 dict, ...]

        templates = []
        for template_dict in hhr_file:
            templates.append(ProteinTemplate.from_dict(template_dict))

        self.templates = templates

    # def get_template_by_ID(self, template_ID):
    #     if template_ID not in self.template_list:
    #         raise KeyError("Template ID {} is not in this protein".format(template_ID))
    #     return self.templates[template_ID]
    
    def filter_template_by_sequence_identity(self, sequence_identity):
        pass
        # filtered_templates = []
        # for template in self.templates:
        #     if template.sequence_identity >= sequence_identity:
        #         filtered_templates.append(template)
        # self.templates = filtered_templates
        # self.template_ID_list = [template.template_ID for template in filtered_templates]
    
    def save(self, saving_directory):
        if not os.path.exists(saving_directory):
            os.makedirs(saving_directory)
        with open(os.path.join(saving_directory, self.templates_ID+".pkl"), 'wb') as f:
            pickle.dump(self, f)

class ProteinMSA():
    """
    ProteinMSA : MSA of Protein
    msa_ID : str
    query_sequence : str or torch.tensor(1, L) or (L,)
    msa(_tensor) : torch.tensor(N, L); N is MSA depth
    insertion(_tensor) : torch.tensor(N, L)
    a3m_file_path : str for load this object from a3m file
    """
    def __init__(self,
                 msa_ID = None,
                 query_sequence = None,
                 msa_tensor = None,
                 insertion_tensor = None,
                 a3m_file_path = None # it is None there is no MSA.
                 ):
        assert isinstance(msa_tensor, torch.Tensor) or msa_tensor is None, "msa_tensor must be torch.Tensor or None"
        assert isinstance(insertion_tensor, torch.Tensor) or insertion_tensor is None, "insertion_tensor must be torch.Tensor or None"
        if msa_ID is None :
            if msa_tensor is not None:
                msa_ID = msa_tensor.split("/")[-1].split(".")[:-1]
                msa_ID = ".".join(msa_ID)
            elif a3m_file_path is not None:
                msa_ID = a3m_file_path.split("/")[-1].split(".")[:-1]
                msa_ID = ".".join(msa_ID)
        if isinstance(query_sequence, str):
            query_sequence = torch.tensor([AA2num[aa] for aa in query_sequence])
        self.msa_ID = msa_ID
        self.query_sequence = query_sequence
        if msa_tensor is not None:
            self.msa = msa_tensor
        if insertion_tensor is not None:
            self.insertion = insertion_tensor
        if a3m_file_path is not None:
            self.from_a3m_file_path(a3m_file_path)
        
    def __repr__(self):
        return f'MSA ID : {self.msa_ID}, Query Sequence : {self.query_sequence.shape}, MSA : {self.msa.shape}, Insertion : {self.insertion.shape}'
    
    def from_msa_tensor(self, msa_tensor):
        self.msa = msa_tensor
        query_sequence = msa_tensor[0]
        self.query_sequence = query_sequence

    def from_a3m_file_path(self, a3m_file_path, max_seq = 5000):
        # Code from RF2 parsers.py
        """
        Input : a3m_file_path (.a3m or .a3m.gz)
        """
        msa = []
        insertion_list = []

        table = str.maketrans(dict.fromkeys(string.ascii_lowercase))

        #print(filename)
        
        if a3m_file_path.split('.')[-1] == 'gz':
            f = gzip.open(a3m_file_path, 'rt')
        else:
            f = open(a3m_file_path, 'r')

        # read file line by line
        for line in f:
            if line[0] == '#': # skip # line
                continue

            # skip labels
            if line[0] == '>':
                continue
                
            # remove right whitespaces
            line = line.rstrip()

            if len(line) == 0:
                continue

            # remove lowercase letters and append to MSA
            msa_i = line.translate(table)
            msas_i = msa_i.split('/')

            if (len(msa)==0):
                # first seq
                Ls = [len(x) for x in msas_i]
                msa = [[s] for s in msas_i]
            else:
                nchains = len(msas_i)
                isgood = all([ len(msa[i][0]) == len(msas_i[i]) for i in range(nchains) ])
                if isgood:
                    for i in range(nchains):
                        msa[i].append(msas_i[i])
                else:
                    raise ValueError("Len error", a3m_file_path, len(msa[0]) )

            # sequence length
            L = sum(Ls)

            # 0 - match or gap; 1 - insertion
            lower_case = np.array([0 if c.isupper() or c=='-' else 1 for c in line])
            insertion = np.zeros((L))

            if np.sum(lower_case) > 0:
                # positions of insertions
                pos = np.where(lower_case==1)[0]

                # shift by occurrence
                lower_case = pos - np.arange(pos.shape[0])

                # position of insertions in cleaned sequence
                # and their length
                pos,num = np.unique(lower_case, return_counts=True)

                # append to the matrix of insetions
                insertion[pos] = num

            insertion_list.append(insertion)

            if (len(msa[0]) >= max_seq):
                break


        # concatenate
        msa = [np.array([list(s) for s in t], dtype='|S1').view(np.uint8) for t in msa]
        msa = np.concatenate(msa,axis=-1)
        query_sequence = msa[0]

        # convert letters into numbers
        alphabet = np.array(list("ARNDCQEGHILKMFPSTWYV-"), dtype='|S1').view(np.uint8)
        for i in range(alphabet.shape[0]):
            msa[msa == alphabet[i]] = i

        # treat all unknown characters as gaps
        msa[msa > 20] = 20

        insertion_list = np.array(insertion_list, dtype=np.uint8)

        query_sequence = torch.tensor(query_sequence) # (L, ) torch.Tensor
        msa = torch.tensor(msa) # (N, L) torch.Tensor
        insertion = torch.tensor(insertion_list) # (N, L) torch.Tensor

        self.msa = msa
        self.insertion = insertion
        self.query_sequence = query_sequence
        
    def save(self, saving_directory):
        if not os.path.exists(saving_directory):
            os.makedirs(saving_directory)
        with open(os.path.join(saving_directory, self.msa_ID+"_msas.pkl"), 'wb') as f:
            pickle.dump(self, f)

    def print_query(self):
        print("".join([num2AA[aa] for aa in self.query_sequence]))

