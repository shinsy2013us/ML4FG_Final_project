import numpy as np
import os
import torch
from collections import OrderedDict
from torch.utils.data import Dataset, DataLoader
from utils.ProteinClass import *
from utils.chemical import *
from utils.util import *
import copy
import time
import json
import traceback
from dataloader.MiniWorld_feature import *
# from Training.utils.output_visualize import *
from utils.My_mistake import *
import torch.nn.functional as F
import torch.distributed as dist
import random
import ast
import psutil

NUM_CLASSES = 23
UNK_IDX = 20
GAP_IDX = 21
MASK_IDX = 22\

"""
This version of data_loader is for using no template.
"""

def load_pickle(path):
    """Helper function to load a pickle file."""
    with open(path, "rb") as f:
        return path, pickle.load(f)

class MiniWorld_Dataset(Dataset):
    def __init__(self, data_dir_dictionary, params):
        """
        data_dir_dictionary = {
            'PDB_hhr_dir' : '/home/psk6950/practice/MiniWorld/data/hhr_refactoring/',
            'pickle_data' : {
                'PDB_msa_dir' : '/home/psk6950/practice/MiniWorld/data/pickle_data/a3m/',
                'PDB_mmcif_dir' : '/home/psk6950/practice/MiniWorld/data/pickle_data/mmcif/'
            },
            'ID_to_source_dir' : '/home/psk6950/practice/MiniWorld/data/ID_to_source_dict.txt',
            'PDB_ID_to_info_dir' : '/public_data/ml/RF2_train/PDB-2021AUG02/list_v00.csv',
            'PDB_ID_full_sequence' : '/home/psk6950/practice/MiniWorld/data/PDB_ID_full_sequence.txt'
        }
        data_dir_dictionary: a dictionary of data directories
        - PDB_hhr_dir: directory of hhr files (.pt)
        - pickle_data
            - PDB_msa_dir: directory of msa files (.pkl)
            - PDB_mmcif_dir: directory of mmcif files (.pkl)
        - ID_to_source_dir : ID -> source [source : PDB]
        - PDB_ID_to_info_dir : ID -> {chain_idx : {Deposition, Resolution, Hash, Cluster, Sequence, Len_exist}}}
        - PDB_ID_full_sequence : ID -> query

        CAUTION !! 
        In PDB_ID_full_sequence, there is replaced residue 'X' but in PDB_ID_to_info_dict, there is not replaced residue 'X'
        Therefore, query sequence must be extracted from PDB_ID_full_sequence, not PDB_ID_to_info_dict

        Note that STRING ID has '.' in it, while PDB ID does not.
        get item Flow :
        idx -> (ID, source) -> 
        if source is PDB:
            load hhr(.pt),msa(.pkl) (input, x)
            load mmcif(.pkl) (label, y)
        """
        class_loading_start_time = time.time()
        self.data_dir_dictionary = data_dir_dictionary
        self.use_FB = params.get("use_FB", False)

        self.ID_to_info_dict = self.get_ID_to_info_dict(data_dir_dictionary['PDB_ID_to_info_dir'])
        self.ID_to_source_dict = self.get_ID_dict(data_dir_dictionary['ID_to_source_dir'])
        self.ID_list = self.get_ID_list(data_dir_dictionary['ID_list']) # train | valid
        # self.ID_dict_list = list(self.ID_to_source_dict.items())
        self.items_list, self.num_PDB_cluster, self.num_FB = self.get_items_list()
        # self.PDB_ID_to_seq_dict = self.get_PDB_ID_seq_dict(data_dir_dictionary['PDB_ID_full_sequence'])
        self.ID_to_same_chain_dict = torch.load(data_dir_dictionary['ID_to_same_chain_dict'], weights_only=True)
        self.FB_pdb_dir_path = data_dir_dictionary['FB_pdb_dir_path']
        self.params = params

        # print("Class loading time : ", time.time() - class_loading_start_time)
        self.remove_ID = set()
        # self.__first_filter__()
        self.len = len(self.items_list)
        self.__set_seed__(seed = params["seed"])
        # self.load_all_data(thread_num = params["THREAD_NUM"])
        self.path_to_msa = {}
        self.path_to_mmcif = {}

        self.update_Clamping_Mode(unclamp = True)

    def get_ID_to_info_dict(self, ID_to_info_dict_path):
        """
        ID_to_info_dict_path : directory of ID_to_info_dict
        """
        output_dict = OrderedDict()
        list_key = ["CHAINID", "DEPOSITION", "RESOLUTION", "HASH", "CLUSTER", "SEQUENCE", "LEN_EXIST"]
        # list_key = ["CHAINID", "DEPOSITION", "RESOLUTION", "HASH", "CLUSTER", "SEQUENCE"]
        with open(ID_to_info_dict_path, 'r') as f:
            for ii, line in enumerate(f):
                line = line.strip()
                splitted = line.split(',')
                for jj, key in enumerate(list_key):
                    if key == "CHAINID":
                        protein_ID, chain_idx = splitted[jj].split("_")
                        if protein_ID not in output_dict.keys():
                            output_dict[protein_ID] = OrderedDict()
                        output_dict[protein_ID][chain_idx] = OrderedDict()
                    else:
                        output_dict[protein_ID][chain_idx][key] = splitted[jj]
        
        # # TODO Github Issue #1
        # output_dict.pop("1ozb")
        return output_dict

    def get_ID_dict(self, ID_dict_dir):
        """
        ID_dict_dir: directory of ID_dict
        """
        ID_dict = OrderedDict()
        with open(ID_dict_dir, 'r') as f:
            for line in f:
                line = line.strip()
                ID, source = line.split(',')
                ID_dict[ID] = source
        # # TODO Github Issue #1
        # ID_dict.pop("1ozb")
        return ID_dict
    
    def get_ID_list(self, ID_list_dir):
        """
        ID_list_dir : directory of ID_list
        """
        ID_list = []
        with open(ID_list_dir, 'r') as f:
            for line in f:
                line = line.strip().split(',')[0]
                ID_list.append(line)
        return ID_list
    
    def get_PDB_ID_seq_dict(self, PDB_ID_full_sequence):
        """
        PDB_ID_full_sequence : directory of PDB_ID_full_sequence
        """
        PDB_ID_to_seq_dict = OrderedDict()
        with open(PDB_ID_full_sequence, 'r') as f:
            for line in f:
                line = line.strip()
                splitted = line.split(',')
                ID = splitted[0]
                seq_dict = ",".join(splitted[1:])
                seq_dict = seq_dict.replace("'", '"')
                seq_dict = json.loads(seq_dict)
                PDB_ID_to_seq_dict[ID] = seq_dict
        # # TODO Github Issue #1
        # PDB_ID_to_seq_dict.pop("1ozb")
        return PDB_ID_to_seq_dict
    
    def get_items_list(self):
        items_dict = {} # {ID: source, list} if source == PDB, ID = cluster ID, list = [PDB ID List] else ID = STRING interaction ID, list = []
        
        ID_to_source_dict_copy = copy.deepcopy(self.ID_to_source_dict)
        for ID, source in ID_to_source_dict_copy.items():
            # if ID == "1ozb" : 
            #     continue
            try :
                if source == 'PDB':
                    chain_idxs = self.ID_to_info_dict[ID].keys()
                    for chain_idx in chain_idxs :
                        cluster_ID = self.ID_to_info_dict[ID][chain_idx]['CLUSTER']
                        if cluster_ID not in self.ID_list : continue
                        if cluster_ID not in items_dict.keys():
                            items_dict[cluster_ID] = {"source" : "PDB", "ID_list" : []}
                        chain_ID = ID + "_" + chain_idx
                        items_dict[cluster_ID]["ID_list"].append(chain_ID)
                else :
                    if ID not in self.ID_list : continue
            except Exception as e:
                self.ID_to_source_dict.pop(ID)
        
        # 20240331 Add FB data
        
        if self.use_FB :
            FB_csv_path = self.data_dir_dictionary['FB_csv_path']
            with open(FB_csv_path, 'r') as f:
                lines = f.readlines()
            header = lines[0].strip().split(",")
            lines = lines[1:]

            for line in lines:
                ID, plddt, protein_hash, cluster, seq = line.strip().split(",")
                cluster = "FB_"+cluster
                if cluster not in items_dict:
                    items_dict[cluster] = {"source" : "FB", "ID_list" : []}
                items_dict[cluster]["ID_list"].append((protein_hash, ID))

        items_list = list(items_dict.items())
        num_PDB_cluster = len([items for items in items_list if items[1]['source'] == 'PDB'])
        num_FB = len([items for items in items_list if items[1]['source'] == 'FB'])
        # # write items_list to "test_items_list.txt"
        # with open("test_items_list.txt", 'w') as f:
        #     for items in items_list:
        #         f.write(f"{items[0]}, {items[1]['source']}")
        #         for ID in items[1]['ID_list']:
        #             f.write(f", {ID}")
        #         f.write("\n")


        # sort items_list by source
        order = {'PDB' : 0, 'FB' : 1}
        items_list = sorted(items_list, key = lambda x : order[x[1]['source']])
        return items_list, num_PDB_cluster, num_FB


    def __first_filter__(self):
        """
        This function is for filtering the data which has no msa. + too long proteins
        Of course this way of filetring is inefficient but It takes only one time so I just use this way.
        And I also filter out the protein which has more than 62 chains or more than 8000 residues.
        """
        print("First filtering start")
        print(f"Before filtering, legnth = {len(self.items_list)}")
        for index, items in enumerate(self.items_list):
            cluster_ID, source, ID_list = items[0], items[1]['source'], items[1]['ID_list']
            if source == "PDB":
                for PDB_ID in ID_list :
                    self.__get_dict__(PDB_ID, source, index)
        print(f"After filtering, length = {len(self.items_list)}")

    def get_msa(self, chain_idx_list, msa_dir, source = 'PDB', ID = None):
        """
        query_sequence : torch.Tensor (M, L) or (1, L)
        chain_break : {chain_idx : (start_idx, end_idx)}
        msa_dir : directory of msa files (If you don't want to use MSA, just use single query file as MSA)
        source : 'PDB'
        ID : mmcif ID

        The data from PDB, hhr and msa files are saved in hash ID. 
        Ex) 000100.hhr / ID1.pkl, ID2.pkl

        Therefore, if the source is PDB, I get the hash ID from self.Seq_to_hash
        """
        hash_dict = {}
        chain_break_dict = {}
        
        new_chain_idx_list = copy.deepcopy(chain_idx_list)
        for ii, chain_idx in enumerate(chain_idx_list):
            if source == 'PDB':
                if chain_idx in self.ID_to_info_dict[ID].keys():
                    hash_dict[chain_idx] = self.ID_to_info_dict[ID][chain_idx]['HASH']
                else :
                    new_chain_idx_list.remove(chain_idx)
        if len(new_chain_idx_list) == 0:
            raise ValueError("Not saved in training data")
        chain_idx_list = new_chain_idx_list
        # if source == 'PDB':
        #     print(hash_dict)
        
        msa_dict = OrderedDict() # {chain_idx : msa}
        
        for chain_idx in chain_idx_list:
            file_name = hash_dict[chain_idx] if source == 'PDB' else chain_break_dict[chain_idx]
            msa_single_file_path = os.path.join(msa_dir, file_name + '_msas.pkl')   
            if msa_single_file_path not in self.path_to_msa.keys():
                with open(msa_single_file_path, 'rb') as f:
                    msa_single_file = pickle.load(f)
                self.path_to_msa[msa_single_file_path] = msa_single_file
            msa_single_file = copy.deepcopy(self.path_to_msa[msa_single_file_path])
            msa_single_file = MSA_change_idx(msa_single_file, UNK_IDX = UNK_IDX, GAP_IDX = GAP_IDX)
            msa_dict[chain_idx] = msa_single_file

        return chain_idx_list, msa_dict
    
    def __pop_item__(self, ID, index):
        self.remove_ID.add(ID)
        self.ID_to_source_dict.pop(ID)
        self.items_list.pop(index)
    
    def remove_unknown_chain(self, Protein_Object):
        Protein_copy = copy.deepcopy(Protein_Object)
        protein_length = Protein_Object.sequence.sequence.shape[1]
        residue_mask = torch.ones((protein_length))

        for key, value in Protein_copy.chain_break.items():
            chain_start, chain_end = value
            chain_sequence = Protein_Object.sequence.sequence[0,chain_start:(chain_end+1)]
            chain_sequence = chain_sequence.tolist()
            chain_sequence = [num2AA[AA] for AA in chain_sequence]
            all_unknown = True
            for residue in chain_sequence:
                if residue != 'X':
                    all_unknown = False
                    break
            if all_unknown:
                Protein_Object.chain_break.pop(key)
                residue_mask[chain_start:(chain_end+1)] = 0

        structure_atom_mask = Protein_Object.structure.atom_mask
        structure_position_mask = Protein_Object.structure.position_mask

        structure_atom_mask[:, residue_mask == 0, :] = 0
        structure_position_mask[:, residue_mask == 0] = 0
        
        # Protein_Object.sequence.sequence = Protein_Object.sequence.sequence[:, residue_mask == 1]
        Protein_Object.sequence.chain_break = Protein_Object.chain_break
        # Protein_Object.structure.xyz = Protein_Object.structure.xyz[:, residue_mask == 1]
        Protein_Object.structure.atom_mask = structure_atom_mask
        Protein_Object.structure.position_mask = structure_position_mask
        Protein_Object.structure.chain_break = Protein_Object.chain_break

    def update_label(self, label, sequence_in_csv_dict, model_idx):
        # update sequence, atom_mask, position_mask
        chain_break = label.chain_break
        full_sequence_in_pdb = label.sequence.sequence
        full_sequence_in_pdb_string = ''.join([num2AA[AA] for AA in full_sequence_in_pdb[0,:].tolist()])

        for chain_idx, sequence_in_csv in sequence_in_csv_dict.items():
            chain_start, chain_end = chain_break[chain_idx]
            sequence_in_pdb_string = full_sequence_in_pdb_string[chain_start:(chain_end+1)]
            assert len(sequence_in_pdb_string) == len(sequence_in_csv), f'sequence length is different at ID : {label.ID}, chain_idx : {chain_idx}'
            if sequence_in_pdb_string != sequence_in_csv:
                same_sequence = False
                for ii in range(len(sequence_in_csv)):
                    if sequence_in_csv[ii] != sequence_in_pdb_string[ii]:
                        label.sequence.sequence[0, chain_start + ii] = AA2num[sequence_in_csv[ii]]
                        if sequence_in_csv[ii] == 'X':
                            label.structure.atom_mask[:, chain_start + ii, 3:] = 0
                        else :
                            atom_list = aa2long[AA2num[sequence_in_csv[ii]]][:14]
                            # remove None
                            atom_list = [atom for atom in atom_list if atom is not None]
                            valid_atom_num = len(atom_list)
                            label.structure.atom_mask[:, chain_start + ii, :valid_atom_num] = 1

        # update model
        label.sequence.sequence = label.sequence.sequence[model_idx:model_idx+1]
        label.structure.xyz = label.structure.xyz[model_idx:model_idx+1]
        label.structure.atom_mask = label.structure.atom_mask[model_idx:model_idx+1]
        label.structure.position_mask = label.structure.position_mask[model_idx:model_idx+1]
                
        return label

    def update_Clamping_Mode(self, unclamp):
        self.unclamp = unclamp

    # 20230803
    def structure_symmetry_operation(self, xyz_default, mask_default, _pdbx_struct_oper_list):
        # xyz_default : (N, L, 14, 3)
        # mask_default : (N, L, 14)
        if _pdbx_struct_oper_list is None or len(_pdbx_struct_oper_list) == 0:
            return xyz_default, mask_default

        xyz_list = []
        for oper_list in _pdbx_struct_oper_list:
            matrix = oper_list['matrix'] # (3,3)
            vector = oper_list['vector'] # (3)
            
            xyz = copy.deepcopy(xyz_default)
            xyz_rotated = torch.einsum('ij,nlmj->nlmi', matrix, xyz).reshape(xyz.shape)
            xyz_i = xyz_rotated + vector
            xyz_list.append(xyz_i)
        output_xyz = torch.cat(xyz_list, dim = 1) # (N, Sym * L_single, 14, 3)
        output_mask = mask_default.repeat(1, len(_pdbx_struct_oper_list), 1)

        return output_xyz, output_mask

    def symmetry_operation(self, xyz_default, oper_list):
        # xyz_default : (N, L, 14, 3)
        # mask_default : (N, L, 14)
        if oper_list is None :
            return xyz_default

        matrix = oper_list['matrix'] # (3,3)
        vector = oper_list['vector'] # (3)
        
        xyz = copy.deepcopy(xyz_default)
        xyz_rotated = torch.einsum('ij,nlmj->nlmi', matrix, xyz).reshape(xyz.shape)
        output_xyz = xyz_rotated + vector

        return output_xyz
    
    def get_biological_assembly(self, label, symmetry_related_info, 
                                pivot_chain_idx, metadata_chain_list, metadata_same_chain,
                                msa_dir, ID):
        if symmetry_related_info is None: 
            return label, None
        
        label_chain_break = label.chain_break
        valid_chain_idx_list = list(label_chain_break.keys())
        valid_chain_idx_list, msa_dict = self.get_msa(valid_chain_idx_list, msa_dir, source='PDB', ID = ID)

        chain_start_dict = {ID : label_chain_break[ID][0] for ID in valid_chain_idx_list}
        occupied_chain_length_dict = {}
        total_length = label.sequence.sequence.shape[1]
        for ii, chain_ID in enumerate(valid_chain_idx_list):
            if ii == len(valid_chain_idx_list) - 1:
                chain_end = total_length - 1
            else:
                chain_end = chain_start_dict[valid_chain_idx_list[ii+1]] - 1
            occupied_chain_length_dict[chain_ID] = chain_end - chain_start_dict[chain_ID] + 1

        _pdbx_struct_oper_list = symmetry_related_info['_pdbx_struct_oper_list']
        _pdbx_struct_assembly_gen = symmetry_related_info['_pdbx_struct_assembly_gen']

        # TODO & Question 20230802. I randomly choose biological assembly by chain_idx => Treat as multi-model. 

        def oper_expression_parse(oper_expression):
            number_sequences = []

            # Split text on '('
            for chunk in oper_expression.split('('):
                chunk = chunk.replace(')', '')  # Remove the closing parentheses.

                if not chunk:  # Skip empty chunks.
                    continue

                # Split chunk on ',' for possible multiple entries
                entries = chunk.split(',')
                for entry in entries:
                    if '-' in entry:  # If there is a '-', it's a range of numbers.
                        start, end = map(int, entry.split('-'))
                        number_sequences.extend(list(range(start, end + 1)))
                    elif entry.isdigit():  # If it's a single digit, append it.
                        number_sequences.append(int(entry))
                    else:  # If it's neither, append it as a string.
                        number_sequences.append(entry)

            return number_sequences

        
        biological_assembly_ID_dict = {}
        for assembly_idx in range(len(_pdbx_struct_assembly_gen)):
            assembly_ID = int(_pdbx_struct_assembly_gen[assembly_idx]['assembly_id'])
            oper_expression = oper_expression_parse(_pdbx_struct_assembly_gen[assembly_idx]['oper_expression'])
            if len(oper_expression) == 0:
                continue
            # To avoid memory peak issue for virus, I cut oper_expression length to 8.
            if len(oper_expression) > 8:
                print(f"Is it Virus? : {ID}")
                oper_expression = oper_expression[:8]
            asym_id_list = _pdbx_struct_assembly_gen[assembly_idx]['asym_id_list']
            asym_id_list = [asym_id for asym_id in asym_id_list if asym_id in valid_chain_idx_list]
            if len(asym_id_list) == 0 or pivot_chain_idx not in asym_id_list:
                continue
            if assembly_ID not in biological_assembly_ID_dict:
                biological_assembly_ID_dict[assembly_ID] = {}
            inner_ID = len(biological_assembly_ID_dict[assembly_ID])
            biological_assembly_ID_dict[assembly_ID][inner_ID] = {'oper_expression':oper_expression, 'asym_id_list':asym_id_list}
        
        biological_assembly_ID_list = list(biological_assembly_ID_dict.keys())

        # print(f"test biological_assembly_ID_list : {biological_assembly_ID_list}")c
        # print(f"biological_assembly_ID_list : {biological_assembly_ID_list}")

        biological_assembly_ID = np.random.choice(biological_assembly_ID_list)
        
        assembly_dict = biological_assembly_ID_dict[biological_assembly_ID]
        # inner ID : {'oper_expression':oper_expression, 'asym_id_list':asym_id_list}
        # TODO Symmetrize operation must be processed in this function using assembly_dict
        label_xyz_dict = {}
        label_atom_mask_dict = {}
        label_sequence_dict = {}
        for chain_ID in valid_chain_idx_list:
            chain_start = chain_start_dict[chain_ID]
            chain_length = occupied_chain_length_dict[chain_ID]
            chain_end = chain_start + chain_length - 1
            label_xyz_dict[chain_ID] = label.structure.xyz[:, chain_start:(chain_end+1)]
            label_atom_mask_dict[chain_ID] = label.structure.atom_mask[:, chain_start:(chain_end+1)]
            label_sequence_dict[chain_ID] = label.sequence.sequence[:, chain_start:(chain_end+1)]
        
        # for memory leak issue..........
        
        B = label.structure.xyz.shape[0]
        L = 0
        num_atom = label.structure.xyz.shape[2]

        for inner_ID in assembly_dict.keys():
            oper_expression = assembly_dict[inner_ID]['oper_expression']
            asym_id_list = assembly_dict[inner_ID]['asym_id_list']
            for oper_ID in oper_expression: 
                for oper_list in _pdbx_struct_oper_list:
                    # print(f"test : {oper_ID} {oper_list['id']}")
                    if str(oper_ID) == str(oper_list['id']):
                        for asym_id in asym_id_list:
                            symmetrized_label_atom_mask = label_atom_mask_dict[asym_id]
                            L += symmetrized_label_atom_mask.shape[1]


        symmetrized_label_xyz_concated = torch.zeros((B, L, num_atom, 3), dtype=torch.float32)
        symmetrized_label_atom_mask_concated = torch.zeros((B, L, num_atom), dtype=torch.bool)
        symmetrized_label_sequence_concated = torch.zeros((B, L), dtype=torch.long)

        chain_idx_list = []
        chain_break = {}

        before_chain_start = -1
        new_chain_idx = 0
        new_msa_dict = {}       # re-indexing chain_idx
        

        for inner_ID in assembly_dict.keys():
            oper_expression = assembly_dict[inner_ID]['oper_expression']
            asym_id_list = assembly_dict[inner_ID]['asym_id_list']
            for oper_ID in oper_expression: 
                for oper_list in _pdbx_struct_oper_list:
                    # print(f"test : {oper_ID} {oper_list['id']}")
                    if str(oper_ID) == str(oper_list['id']):
                        for asym_id in asym_id_list:
                            symmetrized_label_xyz = self.symmetry_operation(label_xyz_dict[asym_id], oper_list)
                            symmetrized_label_atom_mask = label_atom_mask_dict[asym_id]
                            # symmetrized_label_xyz_list.append(symmetrized_label_xyz)
                            # symmetrized_label_atom_mask_list.append(symmetrized_label_atom_mask)
                            # symmetrized_label_sequence_list.append(label_sequence_dict[asym_id])
                            symmetrized_label_xyz_concated[:, before_chain_start+1:before_chain_start+1+symmetrized_label_atom_mask.shape[1]] = symmetrized_label_xyz
                            symmetrized_label_atom_mask_concated[:, before_chain_start+1:before_chain_start+1+symmetrized_label_atom_mask.shape[1]] = symmetrized_label_atom_mask
                            symmetrized_label_sequence_concated[:, before_chain_start+1:before_chain_start+1+symmetrized_label_atom_mask.shape[1]] = label_sequence_dict[asym_id]
                            chain_idx = asym_id + "_" + str(oper_ID)
                            chain_idx_list.append(chain_idx)
                            chain_start = before_chain_start + 1
                            chain_end = chain_start + label_chain_break[asym_id][1] - label_chain_break[asym_id][0]
                            before_chain_start += occupied_chain_length_dict[asym_id] # - chain_start
                            chain_break[chain_idx] = [chain_start, chain_end]
                            new_msa_dict[chain_idx] = msa_dict[asym_id]
                        break
        msa_dict = new_msa_dict

        # update same chain info
        chain_num = len(chain_idx_list)
        new_same_chain = torch.zeros((chain_num, chain_num))
        for chain_idx1 in chain_idx_list:
            chain1, oper1 = chain_idx1.split('_')
            for chain_idx2 in chain_idx_list:
                chain2, oper2 = chain_idx2.split('_')
                idx1_in_metadata = metadata_chain_list.index(chain1)
                idx2_in_metadata = metadata_chain_list.index(chain2)
                if metadata_same_chain[idx1_in_metadata, idx2_in_metadata] == 1:
                    new_same_chain[chain_idx_list.index(chain_idx1), chain_idx_list.index(chain_idx2)] = 1

        same_chain_info = {"chains" : chain_idx_list, "same_chain" : new_same_chain}

        # update label
        label.structure.xyz = symmetrized_label_xyz_concated
        label.structure.atom_mask = symmetrized_label_atom_mask_concated
        label.structure.chain_break = chain_break
        label.sequence.sequence = symmetrized_label_sequence_concated
        # TODO Check this function.

        for chain_idx in chain_break.keys():
            if pivot_chain_idx in chain_idx:
                pivot_chain_idx = chain_idx
                break

        return label, msa_dict, assembly_dict, same_chain_info, chain_break, pivot_chain_idx

    def __get_dict__(self, ID, source, index, predict_monomer = False):
        if source == 'PDB':
            """
            Flow :
            X =
            Get Label Protein Object -> get symmetry_operation -> query_sequence, chain_break,  -> get hash -> get msa, hhr files -> get x
            Y = 
            Get Label Protein Object -> symmetry_operation -> whole structure -> get y
            """
            has_label_structure = True
            PDB_ID, pivot_chain_idx = ID.split('_')[0], ID.split('_')[1]
            metadata = self.ID_to_same_chain_dict[PDB_ID] # list of chain_idx & tensor (Chain num, Chain num)
            metadata_chain_list, metadata_same_chain = metadata['chains'], metadata['same_chain']

            msa_dir = self.data_dir_dictionary['pickle_data']['PDB_msa_dir']

            mmcif_path = os.path.join(self.data_dir_dictionary['pickle_data']['PDB_mmcif_dir'], PDB_ID + '.cif.pkl') # Protein Object
            try :
                if mmcif_path not in self.path_to_mmcif.keys():
                    with open(mmcif_path, 'rb') as f:
                        label = pickle.load(f)
                    self.path_to_mmcif[mmcif_path] = label
                label = copy.deepcopy(self.path_to_mmcif[mmcif_path])
                chain_break = label.chain_break
                mask = label.structure.atom_mask
                symmetry_related_info = label.symmetry_related_info # Dict. See ProteinClass.py
            except Exception as e:
                print("this?")
                print(e)
                self.__pop_item__(PDB_ID, index)
                return {}
            self.remove_unknown_chain(label)
            # symmetry_operation_list = symmetry_related_info["_pdbx_struct_oper_list"]["symmetry_operation"]
            # symmetry_operation_list_matrix = symmetry_related_info["_pdbx_struct_oper_list"]["matrix"]
            # symmetry_operation_list_vector = symmetry_related_info["_pdbx_struct_oper_list"]["vector"]
            
            sequence_in_csv_dict = {}
            for chain_idx in self.ID_to_info_dict[PDB_ID].keys():
                sequence_in_csv_dict[chain_idx] = self.ID_to_info_dict[PDB_ID][chain_idx]['SEQUENCE']


            # 20240314, In MiniWorld, model idx is randomly chosen.
            model_idx = np.random.randint(0, len(label.structure.xyz))

            label = self.update_label(label, sequence_in_csv_dict, model_idx)

            if predict_monomer == False:
                try:
                    label, msa_dict, assembly_dict, same_chain_info, chain_break, pivot_chain_idx = self.get_biological_assembly(label, symmetry_related_info, pivot_chain_idx, metadata_chain_list, metadata_same_chain,
                                                                                                                    msa_dir, ID = PDB_ID)
                    label_list = [label]

                except Exception as e:
                    # TODO There can be no msa because the chain is too short. We should think about this case.
                    print(traceback.format_exc())
                    print(e, end = " | ")
                    print(f"{PDB_ID}_{pivot_chain_idx} has some problem. so I just use monomer structure")
                    predict_monomer = True

            if predict_monomer: # PSK 20230731
                # extract only one chain
                # I assume that the chain has msa

                _, msa_dict = self.get_msa([pivot_chain_idx] , msa_dir, source='PDB', ID = PDB_ID)
                msa_dict = {pivot_chain_idx : msa_dict[pivot_chain_idx]}
                # chain_break = { : (0, chain_break[pivot_chain_idx][1] - chain_break[pivot_chain_idx][0])}
                chain_idx_list = [pivot_chain_idx]

                same_chain_idx = metadata_same_chain[metadata_chain_list.index(pivot_chain_idx)] # tensor (Chain num)
                same_chain_list = torch.where(same_chain_idx == 1)[0].tolist()
                same_chain_list = [metadata_chain_list[ii] for ii in same_chain_list]
                
                label_list = []
                protein = copy.deepcopy(label)
                chain_residue_idx = torch.arange(chain_break[pivot_chain_idx][0], chain_break[pivot_chain_idx][1] + 1)
                protein.sequence.sequence = protein.sequence.sequence[:, chain_residue_idx]
                protein.structure.xyz = protein.structure.xyz[:, chain_residue_idx, :, :]
                protein.structure.atom_mask = protein.structure.atom_mask[:, chain_residue_idx, :]
                protein.structure.position_mask = protein.structure.position_mask[:, chain_residue_idx]
                protein.structure.chain_break = {pivot_chain_idx : (0, chain_break[pivot_chain_idx][1] - chain_break[pivot_chain_idx][0])}
                protein.structure.has_multiple_chain = False
                protein.occupancy = protein.occupancy[:, chain_residue_idx]
                protein.symmetry_related_info = None
                protein.chain_break = {pivot_chain_idx : (0, chain_break[pivot_chain_idx][1] - chain_break[pivot_chain_idx][0])}
                
                label_list.append(protein)

                chain_break = {pivot_chain_idx : (0, chain_break[pivot_chain_idx][1] - chain_break[pivot_chain_idx][0])}

                same_chain_info = {"chains" : [pivot_chain_idx], "same_chain" : torch.ones((1,1))}

                symmetry_related_info = None
                assembly_dict = None

                # print(f"test chain_break : {chain_break}")

            label_dict = {"Type" : "PDB", "Protein" : label_list}

        elif source == "FB" :
            Uniref_item = ID
            item_hash, Uniref_ID = Uniref_item

            a3m_path = self.FB_a3m_dir_path + item_hash[:2] + "/" + item_hash[2:4] + "/" + Uniref_ID + ".a3m.gz" # raw a3m file
            pdb_path = self.FB_pdb_dir_path + item_hash[:2] + "/" + item_hash[2:4] + "/" + Uniref_ID + ".pt" # 'seq', 'xyz', 'mask', 'bfac', 'occ'

            proteinMSA = ProteinMSA(a3m_file_path=a3m_path)

            protein_dict = torch.load(pdb_path, weights_only=True)
            seq = protein_dict['seq']
            xyz = protein_dict['xyz']
            mask = protein_dict['mask']
            chain_break = {"A" : (0, len(seq) - 1)}

            protein_sequence = ProteinSequence(seq, mask, chain_break)
            protein_structure = ProteinStructure(xyz, chain_break, mask)
            protein = Protein(protein_sequence, protein_structure)

            pivot_chain_idx = "A"
            msa_dict= {"A" : proteinMSA}
            label_dict = {"Type" : "FB", "Protein" : [protein]}
            same_chain_info = {"chains" : ["A"], "same_chain" : torch.ones((1,1))}
            ID = Uniref_ID
            source = "FB"
            has_label_structure = True
            symmetry_related_info = None
            assembly_dict = None
        
        return {"pivot_chain_idx" : pivot_chain_idx, "chain_break" : chain_break, "msa" : msa_dict, "label" : label_dict, "same_chain_info" : same_chain_info,
                "ID" : ID, "source" : source, "has_label_structure" : has_label_structure, 
                "symmetry_related_info":symmetry_related_info, "assembly_dict" : assembly_dict}
    
    def make_tensor(self, item_dict):
        """
        item_dict : query, msa, label, ID, source, has_label_structure, symmetry_related_info
        pivot_chain_idx : str
        query_chain_break" : chain_break}
            query_seq_tensor_dict : {chain_idx : seq_tensor}
            chain_break : {chain_idx : (start_idx, end_idx)}
        msa : OrderedDict {chain_idx : ProteinMSA}
        label : Protein or list
        same_chain_info : {"chains" : chain_idx_list, "same_chain" : same_chain}
        ID : str
        source : str
        has_label_structure : bool
        symmetry_related_info : dict or None
        """

        start_time = time.time()

        msa_dict = item_dict["msa"]
        for key, value in msa_dict.items():
            msa_dict[key] = to_nested_dict(value)
        item_dict["msa"] = msa_dict

        pivot_chain_idx = item_dict["pivot_chain_idx"]

        chain_break = item_dict['chain_break']
        same_chain_info = item_dict['same_chain_info']
        ID = item_dict['ID'].split('_')[0]

        # 20230928 PSK MSA Unpairing
        chain_length_dict = {}
        
        for chain_idx, msa_dict in item_dict['msa'].items():
            if chain_idx in chain_break.keys():
                chain_length_dict[chain_idx] = len(msa_dict['query_sequence'])

        for chain_idx, chain_break_tuple in chain_break.items():
            chain_start, chain_end = chain_break_tuple
            chain_length = chain_end - chain_start
            chain_length_dict[chain_idx] = chain_length + 1
        chain_length_list = list(chain_length_dict.values())
        
        # Label xyz includes small peptide which has no MSA. So we should make sequence_idxs for label_xyz.
        if item_dict['has_label_structure']:
            query_length = item_dict['label']['Protein'][0].structure.xyz.shape[1]
            sequence_idxs = []
            for chain_idx, chain_break_tuple in chain_break.items():
                chain_start, chain_end = chain_break_tuple
                sequence_idxs += list(range(chain_start, chain_end + 1))
            sequence_idxs = torch.Tensor(sequence_idxs).long()
            # get rest
            out_of_sequence_idxs = torch.Tensor(list(set(range(query_length)) - set(sequence_idxs.tolist()))).long()
        else :
            query_length = sum(chain_length_list)
            out_of_sequence_idxs = torch.Tensor([]).long()

        
        # get crop idx 
        crop_time = time.time()
        device = 'cpu'
        has_label_structure = item_dict['has_label_structure']
        if has_label_structure:
            label_xyz = item_dict['label']['Protein'][0].structure.xyz
            label_mask = item_dict['label']['Protein'][0].structure.atom_mask

            if len(out_of_sequence_idxs) > 0 :
                label_mask[:,out_of_sequence_idxs,:] = 0
            # print(f"sequence_idxs : {sequence_idxs}")
            # print(f"out_of_sequence_idxs : {out_of_sequence_idxs}")

            # 20230803
            # label_xyz, label_mask = self.structure_symmetry_operation(label_xyz, label_mask, _pdbx_struct_oper_list) 
            if len(chain_length_list) == 1:
                chain_start, chain_end = chain_break[list(chain_break.keys())[0]]
                crop_idx = get_crop(chain_start, chain_end, label_mask, device, self.params, self.unclamp, item_dict['ID'])
                test_type = "1"
                source = "PDB_Monomer"
            else:
                crop_idx, source = get_spatial_crop(label_xyz, label_mask, pivot_chain_idx, chain_break, chain_length_list, self.params, item_dict['ID'])
                test_type = "2"
        else :
            label_mask = None
            # TODO Question. Monomer mask?. If there is no label structure, I think there is no meaning to use mask.
            if len(chain_length_list) == 1:
                chain_start, chain_end = chain_break[list(chain_break.keys())[0]]
                crop_idx = get_crop(chain_start, chain_end, label_mask, device, self.params, self.unclamp, item_dict['ID'])

        output_dict = {}

        # =================== After Cropping ===================

        # 20230928 PSK MSA Unpairing
        max_msa_depth = 1 # query_sequence
        cropped_chain_break, chain_to_crop_idx = chain_break_cropping(chain_break, crop_idx)
        # print(f"WTF cropped_chain_break : {cropped_chain_break}")
        # print(f"WTF chain_to_crop_idx : {chain_to_crop_idx}")

        featurize_start_time = time.time()

        # 20240309 Add chain_to_MSA_depth_dict
        chain_to_MSA_depth_dict = {}
        
        for chain_idx, msa_dict in item_dict['msa'].items():
            if chain_idx in cropped_chain_break.keys():
                max_msa_depth += msa_dict["msa"].shape[0] - 1 # -1 is for query_sequence
                chain_to_MSA_depth_dict[chain_idx] = msa_dict["msa"].shape[0] - 1

        for key, value in item_dict.items():
            if key == 'msa':
                msa_dict = value
                cropped_length = len(crop_idx)
                msa = {
                    "query_sequence" : torch.full((cropped_length,), UNK_IDX), # (query_length) 
                    "msa" : torch.full((max_msa_depth, cropped_length), UNK_IDX), # (msa_depth, query_length)
                    "insertion" : torch.full((max_msa_depth, cropped_length), 0), # (msa_depth, query_length)
                }
                # 20230803
                msa_dict = {key : msa_dict[key] for key in chain_break.keys()}
                before_msa_depth = 1
                chain_to_idx_dict = {}
                chain_to_N_idx_dict = {}
                chain_idx_list = list(msa_dict.keys())
                chain_num = len(chain_idx_list)
                sequence_same_chain_info = torch.zeros((chain_num, chain_num))
                if chain_num == 1 :
                    sequence_same_chain_info[0,0] = 1
                else :
                    for chain_ID1, inner_dict1 in msa_dict.items():
                        for chain_ID2, inner_dict2 in msa_dict.items():
                            chain_seq1 = inner_dict1["query_sequence"]
                            chain_seq2 = inner_dict2["query_sequence"]

                            if chain_seq1.shape != chain_seq2.shape:
                                continue

                            chain_idx1 = chain_ID1.split("_")[0]
                            chain_idx2 = chain_ID2.split("_")[0]

                            hash1 = self.ID_to_info_dict[ID][chain_idx1]["HASH"]
                            hash2 = self.ID_to_info_dict[ID][chain_idx2]["HASH"]
                        
                            if hash1 == hash2:
                                sequence_same_chain_info[chain_idx_list.index(chain_ID1), chain_idx_list.index(chain_ID2)] = 1

                for chain_idx, inner_dict in msa_dict.items():
                    before_chain_length = chain_break[chain_idx][0]
                    if chain_idx in cropped_chain_break.keys():
                        inchain_crop_idx = chain_to_crop_idx[chain_idx] - before_chain_length
                        query_sequence = inner_dict["query_sequence"][inchain_crop_idx]
                        query_insertion = inner_dict["insertion"][0,inchain_crop_idx] # Actually it's 0 at all
                        msa_sequence = inner_dict["msa"][1:,inchain_crop_idx] # without query_sequence
                        insertion = inner_dict["insertion"][1:,inchain_crop_idx] # without query_insertion

                        # remove sequences that have >80% gaps from the MSA
                        # mask = torch.sum(msa_sequence == GAP_IDX, dim = -1) < msa_sequence.shape[-1] * 0.8
                        # msa_sequence = msa_sequence[mask]
                        # insertion = insertion[mask]

                        msa_depth = msa_sequence.shape[0]
                        try :
                            chain_start, chain_end = cropped_chain_break[chain_idx]
                        except :
                            print(f"protein ID : {item_dict['ID']}")
                            # print(f"symmetry_number : {symmetry_number}")
                            # print(f"chain_idx_str_to_int : {chain_idx_str_to_int}")
                            # print(f"non_symmetrized_chain_break : {non_symmetrized_chain_break}")
                            print(f"chain_break : {chain_break}")
                            print(f"chain_idx : {chain_idx}")
                            print(f"chain_start : {chain_start}, chain_end : {chain_end}")
                            print(f"query_sequence.shape : {query_sequence.shape}")
                            print(f"msa['query_sequence'].shape : {msa['query_sequence'].shape}")
                            print(f"msa['query_sequence'][chain_start:(chain_end+1)].shape : {msa['query_sequence'][chain_start:(chain_end+1)].shape}")
                            raise ValueError
                        msa["query_sequence"][chain_start:(chain_end+1)] = query_sequence
                        msa["msa"][0, chain_start:(chain_end+1)] = query_sequence
                        msa["insertion"][0, chain_start:(chain_end+1)] = query_insertion
                        msa["msa"][before_msa_depth:before_msa_depth+msa_depth, chain_start:(chain_end+1)] = msa_sequence
                        msa["insertion"][before_msa_depth:before_msa_depth+msa_depth, chain_start:(chain_end+1)] = insertion
                        chain_to_idx_dict[chain_idx] = (chain_start, chain_end)
                        chain_to_N_idx_dict[chain_idx] = (before_msa_depth, before_msa_depth + msa_depth)
                        before_msa_depth += msa_depth
                    
                # concat same chain MSA & make new chain_to_idx_dict using same_chain_info
                
                concat_chain_to_idx_dict = {}
                concat_MSA = []
                concat_insertion = []

                target_MSA = msa["msa"][0].unsqueeze(0) # (1, L_crop)
                target_insertion = msa["insertion"][0].unsqueeze(0) # (1, L_crop)
                concat_MSA.append(target_MSA)
                concat_insertion.append(target_insertion)

                chain_idx_list_mutable = list(chain_to_idx_dict.keys())
                for chain_idx1 in chain_to_idx_dict:
                    if chain_idx1 not in chain_idx_list_mutable:
                        continue
                    concat_chain_to_idx_dict[chain_idx1] = [torch.arange(chain_to_idx_dict[chain_idx1][0], chain_to_idx_dict[chain_idx1][1] + 1)]
                    N_start, N_end = chain_to_N_idx_dict[chain_idx1]
                    msa_chain = msa["msa"][N_start:N_end]
                    insertion_chain = msa["insertion"][N_start:N_end]

                    for chain_idx2 in chain_idx_list_mutable:
                        if chain_idx1 == chain_idx2:
                            continue
                        if sequence_same_chain_info[chain_idx_list.index(chain_idx1), chain_idx_list.index(chain_idx2)] == 1:
                            concat_chain_to_idx_dict[chain_idx1].append(torch.arange(chain_to_idx_dict[chain_idx2][0], chain_to_idx_dict[chain_idx2][1] + 1))
                            chain2_N_start, chain2_N_end = chain_to_N_idx_dict[chain_idx2]
                            chain2_start, chain2_end = chain_to_idx_dict[chain_idx2]
                            msa_chain[:,chain2_start:(chain2_end+1)] = msa["msa"][chain2_N_start:chain2_N_end, chain2_start:(chain2_end+1)]
                            insertion_chain[:,chain2_start:(chain2_end+1)] = msa["insertion"][chain2_N_start:chain2_N_end, chain2_start:(chain2_end+1)]
                            chain_idx_list_mutable.remove(chain_idx2)
                    concat_MSA.append(msa_chain)
                    concat_insertion.append(insertion_chain)
                

                concat_MSA = torch.cat(concat_MSA, dim = 0)
                concat_insertion = torch.cat(concat_insertion, dim = 0)

                for chain_idx in concat_chain_to_idx_dict:
                    concat_chain_to_idx_dict[chain_idx] = torch.cat(concat_chain_to_idx_dict[chain_idx], dim = 0)

                msa_feature_dict = MSA_featurize_wo_statistics(concat_MSA, concat_insertion, concat_chain_to_idx_dict, self.params)

                sample_msa_clust = msa_feature_dict['sample_msa_clust'] # (MAXCYCLE, Nclust, L_crop)
                # visualize_2D_heatmap(sample_msa_clust[0], f"test_{item_dict['ID']}_{test_type}_msa_clust", heatmap_dir = "visualize/")


                """
                msa_feature_dict = {
                    'sample_seq': sample_seq,               # (MAXCYCLE, L_crop)
                    'sample_msa_species': sample_msa_species, # (MAXCYCLE, Nclust)
                    'sample_msa_clust': sample_msa_clust,   # (MAXCYCLE, Nclust, L_crop)
                    'sample_msa_seed': sample_msa_seed,     # (MAXCYCLE, Nclust, L_crop, 23 + 23 + 2 + 2)
                    'sample_mask_pos': sample_mask_pos      # (MAXCYCLE, Nclust, L_crop)
                    'chain_to_msa_depth': chain_to_msa_depth # {chain_idx : msa_depth}
                }
                """

                output_dict[key] = msa_feature_dict

            elif key == 'label': # data['label'] is Protein or None
                # output_dict[key] = []
                
                if value is None: continue

                # for debug permute_label
                # permute_label_input = {
                #     "protein_list" : value['Protein'],
                #     "crop_idx" : crop_idx,
                #     "out_of_sequence_idxs" : out_of_sequence_idxs,
                #     "chain_break" : chain_break,
                #     "same_chain_info" : same_chain_info
                # }

                # torch.save(permute_label_input, f"/home/psk6950/practice/MiniWorld/Azure/permute_label_input_{item_dict['ID']}.pt")
                
                # label = permute_label(value['Protein'], crop_idx, out_of_sequence_idxs, chain_break, same_chain_info)
                
                label, same_chain = permute_label2(value['Protein'], crop_idx, out_of_sequence_idxs, chain_break, same_chain_info)
                cropped_label_sequence = label.sequence.sequence[0:1]

                output_dict[key] = label
                
            elif key == "source":
                if has_label_structure : 
                    output_dict[key] = source
                else :
                    output_dict[key] = value
            else:
                output_dict[key] = value

        # crop_idx -> [0,1,2,6,7,8..., MAX, -1,-1,-1,] 0 for padding
        crop_idx = torch.sort(crop_idx)[0]     
        crop_idx = F.pad(crop_idx, (0,self.params['crop']-len(crop_idx)),value=-1) # (L_crop)        

        output_dict["crop_idx"] = crop_idx # (L_crop)
        output_dict["chain_break"] = cropped_chain_break # (N_chain : 2)
        # output_dict["same_chain_info"] = {
        #     'str' : same_chain_info,
        #     'seq' : sequence_same_chain_info,
        # }
        output_dict["same_chain_info"] = same_chain

        """
        output_dict :
        { # L_crop can be less than params['CROP']
            'msa' : {
                'sample_seq': torch.tensor,             (MAXCYCLE, L_crop)
                'sample_msa_species': torch.tensor,     (MAXCYCLE, Nclust)
                'sample_msa_clust': torch.tensor,       (MAXCYCLE, Nclust, L_crop)
                'sample_msa_seed': torch.tensor,        (MAXCYCLE, Nclust, L_crop, 23 + 23 + 2 + 2)
                'sample_mask_pos': torch.tensor,         (MAXCYCLE, Nclust, L_crop)
                'chain_to_msa_depth': dictionary        {chain_idx : msa_depth}
            },
            'label' : {
                'sequence' : {
                    'sequence' : torch.tensor  # (L_chain, NUM_CLASSES)
                },
                'structure' : {
                    'xyz' : torch.tensor,           # (L_chain, 27, 3)
                    'atom_mask' : torch.tensor,     # (L_chain, 27)
                    'position_mask' : torch.tensor, # (L_chain, 27)
                    'has_multiple_chains' : bool,
                    'has_multiple_models' : bool
                },
                'occupancy' : occupancy,
            },
            'symmetry_related_info' : symmetry_related_info,
            'crop_idx' : torch.tensor, # (L_crop)
            'chain_break' : dictionary, # (N_chain, 2)
            'ID' : ID,
            'has_label_structure' : has_label_structure (bool),
            'source' : source (str),
        }
        """
        # print(f"item_dict['ID'] : {item_dict['ID']}, available memory, {psutil.virtual_memory().available / 1024 ** 3} GB")
        return output_dict

    def __set_seed__(self, seed = 0):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
    
    def write_item_list(self, saving_path = "data/item_list.txt"):
        with open(saving_path, 'w') as f:
            for item in self.items_list:
                f.write(f"{item}\n")

    def __getitem__(self, index):
        item_load_start_time = time.time()
        with torch.no_grad():
            items = self.items_list[index]
            cluster_ID, source, ID_list = items[0], items[1]['source'], items[1]['ID_list']
            chain_ID = ""
            # print(f"\n cluster_ID : {cluster_ID}, source : {source}", end = " | ")
            if source == "PDB":
                # chain_ID = np.random.choice(ID_list)
                chain_ID = ID_list[0]

                predict_monomer = True if random.uniform(0,1) < self.params['pdb_predict_monomer_prob'] else False
                item_dict = self.__get_dict__(chain_ID, source, index, predict_monomer = predict_monomer)
            elif source == "FB":
                random_idx = np.random.randint(0, len(ID_list))
                Uniref_item = ID_list[random_idx]
                item_dict = self.__get_dict__(Uniref_item, source, index, predict_monomer = True) 
            output_dict = self.make_tensor(item_dict)
        return output_dict

    def __getitem_by_ID__(self, ID, source, predict_monomer = False):
        if ID not in self.ID_to_source_dict and ID.split("_")[0] not in self.ID_to_source_dict:
            PDB_ID = ID.split("_")[0]
            raise ValueError(f"Wrong ID : {ID}, {PDB_ID}")
        with torch.no_grad():
            item_dict = self.__get_dict__(ID, source, 0, predict_monomer = predict_monomer)
            for _ in range(1):
                output_dict = self.make_tensor(item_dict)
                p = psutil.Process()
                memory_usage = p.memory_info().rss / 1024 ** 3
                print(f"mem = {memory_usage} GB")
        breakpoint()

        return output_dict
    
    # def __getitem_by_cluster_ID__(self, cluster_ID, source, predict_monomer = False):
    #     item_dict = self.__get_dict__(ID, source, 0, predict_monomer = predict_monomer)
    #     return self.__make_tensor__(item_dict)
        
    def __len__(self):
        return self.len

    def split_dataset(self, length_list, use_test_dataset = False):
        """
        length_list : [train_length, valid_length, test_length]
        """
        train_length, valid_length, test_length = length_list
        assert train_length + valid_length + test_length == self.len
        train_prop, valid_prop, test_prop = train_length / self.len, valid_length / self.len, test_length / self.len

        PDB_idx = np.arange(self.num_PDB_cluster)

        shuffled_PDB_idx = np.random.permutation(PDB_idx)

        def split_n(prop_list, n):
            output_list = []
            for prop in prop_list:
                output_list.append(int(prop * n))
            if sum(output_list) != n:
                output_list[-1] += n - sum(output_list)
            return output_list

        prop_list = [train_prop, valid_prop, test_prop]
        n_PDB_train, n_PDB_valid, n_PDB_test = split_n(prop_list, self.num_PDB_cluster)

        PDB_train_idx, PDB_valid_idx, PDB_test_idx = shuffled_PDB_idx[:n_PDB_train], shuffled_PDB_idx[n_PDB_train:(n_PDB_train+n_PDB_valid)], shuffled_PDB_idx[(n_PDB_train+n_PDB_valid):]

        train_idx, valid_idx, test_idx = np.concatenate([PDB_train_idx, ]), np.concatenate([PDB_valid_idx]), np.concatenate([PDB_test_idx])

        train_item_list = [self.items_list[idx] for idx in train_idx]
        valid_item_list = [self.items_list[idx] for idx in valid_idx]
        test_item_list = [self.items_list[idx] for idx in test_idx]

        train_dataset = copy.deepcopy(self)
        train_dataset.items_list = train_item_list
        train_dataset.len = len(train_item_list)
        train_dataset.num_PDB_cluster = n_PDB_train

        valid_dataset = copy.deepcopy(self)
        valid_dataset.items_list = valid_item_list
        valid_dataset.len = len(valid_item_list)
        valid_dataset.num_PDB_cluster = n_PDB_valid

        if use_test_dataset:
            test_dataset = copy.deepcopy(self)
            test_dataset.items_list = test_item_list
            test_dataset.len = len(test_item_list)
            test_dataset.num_PDB_cluster = n_PDB_test
            return train_dataset, valid_dataset, test_dataset
        else :
            return train_dataset, valid_dataset, None

def to_nested_dict(obj):
    if isinstance(obj, dict):
        return {key: to_nested_dict(value) for key, value in obj.items()}
    elif isinstance(obj, torch.Tensor):
        return obj
    elif hasattr(obj, "__dict__"):
        return {key: to_nested_dict(value) for key, value in vars(obj).items()}
    elif isinstance(obj, list):
        return [to_nested_dict(element) for element in obj]
    else:
        return obj

def MiniWorld_collate(batch,saving_error_ID_path = "data/error_ID.txt"):
    """
    batch[0] :
        { # L_crop can be less than params['CROP']
            'msa' : {
                'sample_seq': torch.tensor,             (MAXCYCLE, L_crop)
                'sample_msa_species': torch.tensor,     (MAXCYCLE, Nclust)
                'sample_msa_clust': torch.tensor,       (MAXCYCLE, Nclust, L_crop)
                'sample_msa_seed': torch.tensor,        (MAXCYCLE, Nclust, L_crop, 23 + 23 + 2 + 2)
                'sample_mask_pos': torch.tensor,        (MAXCYCLE, Nclust, L_crop)
                'chain_to_msa_depth': dictionary        {chain_idx : msa_depth}
            },
            'label' : 
                if from PDB
                {
                    'sequence' : {
                        'sequence' : torch.tensor           (1, L_crop,)
                    },
                    'structure' : {
                        'xyz' : torch.tensor,               (1, L_crop, 27, 3)
                        'atom_mask' : torch.tensor,         (1, L_crop, 27)
                        'position_mask' : torch.tensor,     (1, L_crop, 27)
                        'has_multiple_chains' : bool,
                        'has_multiple_models' : bool
                    },
                    'occupancy' : occupancy,
                },
            else :
                string (Direct or Indirect)
            => Therefore, can't be batched or stacked. Be careful. This collated list have very different two types of data.
            'symmetry_related_info' : symmetry_related_info,
            'crop_idx' : torch.tensor, # (L_crop)
            'chain_break' : dictionary, # (N_chain, 2)
            'ID' : ID,
            'has_label_structure' : has_label_structure (bool),
            'source' : source (str),
        }

    We don't have to batch label because label is not passed to deep machine learning model. And it is difficuult and inefficient to batch Multi-model protein.
    Instead of it, I just use list.
    """
    try:
        # for test, there can be empty dict in batch (when error occurs), So remove it.
        with torch.no_grad():
            filtered_batch = []
            for batch_dict in batch:
                if "error" not in batch_dict.keys():
                    filtered_batch.append(batch_dict)
            if len(filtered_batch) != len(batch):
                print("WTFF")
                # print(batch[0])
                # print("WTFF", batch[0].keys(), batch[0]["ID"])
                with open(saving_error_ID_path, "a") as f:
                    for ii in range(len(batch)):
                        if "error" in batch[ii].keys():
                            print(batch[ii]["ID"] + "\n")
                # assert 1==0
                return None
            batch = filtered_batch

            collated_batch_dict = {}
            unbatched_key_list = ['ID', 'source', 'has_label_structure', 'symmetry_related_info', 'chain_break', 'label', 'same_chain_info']
            
            for unbatched_key in unbatched_key_list:
                collated_batch_dict[unbatched_key] = []
            
            msa_list = {
                'sample_seq': None,
                'sample_msa_species': None,
                'sample_msa_clust': None,
                'sample_msa_seed': None,
                'sample_mask_pos': None
            }

            chain_to_msa_depth_list = []



            crop_idx_list = None

            B = len(batch)

            for batch_idx, batch_dict in enumerate(batch):
                for unbatched_key in unbatched_key_list:
                    collated_batch_dict[unbatched_key].append(batch_dict[unbatched_key])
                for msa_key in msa_list.keys():
                    if msa_list[msa_key] is None:
                        item_shape = batch_dict['msa'][msa_key].shape
                        msa_list[msa_key] = torch.zeros((B,) + item_shape, dtype=batch_dict['msa'][msa_key].dtype, device=batch_dict['msa'][msa_key].device)
                    msa_list[msa_key][batch_idx] = batch_dict['msa'][msa_key]
                chain_to_msa_depth_list.append(batch_dict['msa']['chain_to_msa_depth'])
                
                if crop_idx_list is None:
                    crop_idx_list = torch.zeros((B,) + batch_dict['crop_idx'].shape, dtype=batch_dict['crop_idx'].dtype, device=batch_dict['crop_idx'].device)

                crop_idx_list[batch_idx] = batch_dict['crop_idx']

            # batch
            for msa_key in msa_list.keys():
                for tensor in msa_list[msa_key]:
                    assert torch.is_tensor(tensor), f"Non-tensor element in msa_list[{msa_key}]"
                # if len(msa_list[msa_key]) > 0:
                #     msa_list[msa_key] = torch.stack(msa_list[msa_key], dim=0)
                # else:
                #     empty_ID = batch[0]['ID']
                #     print(f"msa_list[{msa_key}] {empty_ID} is empty")
            # crop_idx_list = torch.stack(crop_idx_list, dim=0)

            collated_batch_dict['msa'] = msa_list
            collated_batch_dict['msa']['chain_to_msa_depth'] = chain_to_msa_depth_list
            collated_batch_dict['crop_idx'] = crop_idx_list     

            # for key in collated_batch_dict.keys():
            #     if isinstance(collated_batch_dict[key], dict):
            #         for inner_key in collated_batch_dict[key].keys():
            #             if isinstance(collated_batch_dict[key][inner_key], torch.Tensor):
            #                 print(f"key {key} inner_key {inner_key} has require_grad : {collated_batch_dict[key][inner_key].requires_grad}")
            #     if key == "label":
            #         inner_list = collated_batch_dict[key]
            #         inner_dict = inner_list[0]
            #         sequence = inner_dict["sequence"]
            #         structure = inner_dict["structure"]
            #         for strkey in structure.keys():
            #             if isinstance(structure[strkey], torch.Tensor):
            #                 print(f"key {key} strkey {strkey} has require_grad : {structure[strkey].requires_grad}")
            """
            collated_batch_dict = {
                'msa' : {
                    'sample_seq': torch.tensor,                     # (Batch, MAXCYCLE, params['CROP'])
                    'sample_msa_species': torch.tensor,             # (Batch, MAXCYCLE, params['CROP'])
                    'sample_msa_clust': torch.tensor,               # (Batch, MAXCYCLE, params['MAX_SEED_MSA'], params['CROP'])
                    'sample_msa_seed': torch.tensor,                # (Batch, MAXCYCLE, params['MAX_SEED_MSA'], params['CROP'], 23 + 1)
                    'sample_mask_pos': torch.tensor                 # (Batch, MAXCYCLE, params['MAX_SEED_MSA'], params['CROP'])
                },
                'crop_idx' : torch.tensor,                          # (Batch, params['CROP'])

                'label' : 
                list of
                    {
                        'sequence' : torch.tensor,                      # non-batched (Model, params['CROP']), This is query sequence
                        'structure' : {
                            'xyz' : list of torch.tensor,               # non-batched (Model, params['CROP'], 14, 3)
                            'atom_mask' : list of torch.tensor,         # non-batched (Model, params['CROP'], 14)
                            'position_mask' : list of torch.tensor,     # non-batched (Model, params['CROP'], 14)
                        },
                        'occupancy' : occupancy,                        # non-batched (Model, params['CROP'], 14)
                    },
                    or
                    String (Direct or Indirect)
                'symmetry_related_info' : list,                     # non-batched
                'chain_break' : list of dictionary,                 # non-batched, (N_chain, 2)
                'ID' : list of string,                              # non-batched
                'has_label_structure' : list of bool,               # non-batched
                'source' : list of string,                          # non-batched
            }       
            """

        return collated_batch_dict
    except Exception as e:
        print(f"Error occured while collating batch : {e}")
        print("WTFF", batch[0].keys(), batch[0]["ID"])
        raise ValueError(e)


def filter_ID(data_dir_dictionary,saving_dir, chain_cutoff = 62, length_cutoff = 5000):
    # filter out too long protein and no MSA
    # list_v00.csv or list_v02.csv
    if not os.path.exists(saving_dir):
        os.makedirs(saving_dir)

    PDB_ID_to_info_dir = data_dir_dictionary['PDB_ID_to_info_dir'] # key : CHAINID,DEPOSITION,RESOLUTION,HASH,CLUSTER,SEQUENCE,LEN_EXIST
    ID_to_source_dir = data_dir_dictionary['ID_to_source_dir']
    PDB_ID_full_sequence = data_dir_dictionary['PDB_ID_full_sequence']
    PDB_ID_to_info_dict = {}
    PDB_ID_to_source_dict = {}
    PDB_ID_full_sequence_dict = {}

    with open(PDB_ID_to_info_dir, 'r') as f:
        # first_line -> key
        first_line = f.readline().strip()
        first_line = first_line.split(',')
        for line in f:
            line = line.strip()
            line = line.split(',')
            PDB_ID, chain_idx = line[0].split('_')
            if PDB_ID not in PDB_ID_to_info_dict.keys():
                PDB_ID_to_info_dict[PDB_ID] = {}
            PDB_ID_to_info_dict[PDB_ID][chain_idx] = {}
            for ii, element in enumerate(line):
                PDB_ID_to_info_dict[PDB_ID][chain_idx][first_line[ii]] = element

    with open(ID_to_source_dir, 'r') as f:
        for line in f:
            line = line.strip()
            line = line.split(',')
            if line[1] == 'PDB':
                PDB_ID_to_source_dict[line[0]] = line[1]

    with open(PDB_ID_full_sequence, 'r') as f:
        for line in f:
            line = line.strip()
            line = line.split(',')
            chain_seq_dict = ','.join(line[1:])
            chain_seq_dict = ast.literal_eval(chain_seq_dict)
            PDB_ID_full_sequence_dict[line[0]] = chain_seq_dict

    # filter out too long protein
    filter_PDB_ID_to_info_dict = {}
    filter_PDB_ID_full_sequence_dict = {}
    
    for PDB_ID, chain_dict in PDB_ID_to_info_dict.items():
        total_length = 0
        for chain_idx, info_dict in chain_dict.items():
            total_length += len(info_dict['SEQUENCE'])
        if total_length < length_cutoff and len(chain_dict) < chain_cutoff:
            filter_PDB_ID_to_info_dict[PDB_ID] = chain_dict
    
    PDB_ID_intersection = set(filter_PDB_ID_to_info_dict.keys()).intersection(set(PDB_ID_to_source_dict.keys()))
    PDB_ID_intersection = set(PDB_ID_intersection).intersection(set(PDB_ID_full_sequence_dict.keys()))
    PDB_ID_intersection = list(PDB_ID_intersection)

    # filter too many unknown residue (cutoff = 0.8)
    filter_unknown_PDB_ID_to_info_dict = {}

    for PDB_ID in PDB_ID_intersection:
        chain_seq_dict = PDB_ID_full_sequence_dict[PDB_ID]
        unknown_freq = 0
        total_length = 0
        for chain_idx, seqeunce in chain_seq_dict.items():
            unknown_freq += seqeunce.count('X')
            total_length += len(seqeunce)
        if unknown_freq / total_length < 0.8:
            filter_unknown_PDB_ID_to_info_dict[PDB_ID] = PDB_ID_to_info_dict[PDB_ID]
        

    PDB_ID_intersection = set(filter_unknown_PDB_ID_to_info_dict.keys()).intersection(set(PDB_ID_to_source_dict.keys()))
    test = 20
    iii = 0

    filter_ID_to_source_dict = {}

    for PDB_ID in PDB_ID_intersection:
        filter_ID_to_source_dict[PDB_ID] = PDB_ID_to_source_dict[PDB_ID]
        filter_PDB_ID_full_sequence_dict[PDB_ID] = PDB_ID_full_sequence_dict[PDB_ID]

    new_PDB_ID_to_info_dir = saving_dir + "new_PDB_ID_to_info_dict.txt"
    new_ID_to_source_dir = saving_dir + "new_ID_to_source_dict.txt"
    new_PDB_ID_full_sequence_dir = saving_dir + "new_PDB_ID_full_sequence.txt"
    with open(new_PDB_ID_to_info_dir, 'w') as f:
        for PDB_ID, chain_dict in filter_PDB_ID_to_info_dict.items():
            for chain_idx, info_dict in chain_dict.items():
                if 'LEN_EXIST' not in info_dict.keys():
                    info_dict['LEN_EXIST'] = len(info_dict['SEQUENCE'])
                f.write(f"{PDB_ID}_{chain_idx},{info_dict['DEPOSITION']},{info_dict['RESOLUTION']},{info_dict['HASH']},{info_dict['CLUSTER']},{info_dict['SEQUENCE']},{info_dict['LEN_EXIST']}\n")
    
    
    with open(new_ID_to_source_dir, 'w') as f:
        for PDB_ID, source in filter_ID_to_source_dict.items():
            f.write(f"{PDB_ID},{source}\n")

    with open(new_PDB_ID_full_sequence_dir, 'w') as f:
        for PDB_ID, sequence in filter_PDB_ID_full_sequence_dict.items():
            f.write(f"{PDB_ID},{sequence}\n")

class DistributedWeightedSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, pdb_weights, FB_weights,
                 use_FB = True, num_example_per_epoch=25600, \
                 fraction_FB = 0.3, num_replicas=None, rank=None, replacement=False):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        
        assert num_example_per_epoch % num_replicas == 0 or num_example_per_epoch == -1

        self.dataset = dataset
        self.use_FB = use_FB
        self.num_replicas = num_replicas

        if self.use_FB:
            if num_example_per_epoch == -1:
                self.num_pdb_per_epoch = self.dataset.num_PDB_cluster
                self.num_FB_per_epoch = self.dataset.num_FB
                self.num_example_per_epoch = self.num_pdb_per_epoch + self.num_FB_per_epoch
            else : 
                self.num_FB_per_epoch = int(round(num_example_per_epoch*fraction_FB))
                self.num_pdb_per_epoch = num_example_per_epoch - self.num_FB_per_epoch
        else :
            self.num_FB_per_epoch = 0
            if num_example_per_epoch == -1:
                num_example_per_epoch = self.dataset.num_PDB_cluster
                self.num_pdb_per_epoch = self.dataset.num_PDB_cluster
            else : 
                self.num_pdb_per_epoch = min(num_example_per_epoch, self.dataset.num_PDB_cluster)

        self.total_size = self.num_pdb_per_epoch + self.num_FB_per_epoch
        if self.total_size % self.num_replicas != 0 :
            self.num_pdb_per_epoch += self.num_replicas - self.total_size % self.num_replicas
            self.total_size = self.num_pdb_per_epoch + self.num_FB_per_epoch
        self.num_samples = self.total_size // self.num_replicas
        self.rank = rank
        self.epoch = 0
        self.replacement = replacement
        self.pdb_weights = pdb_weights
        self.FB_weights = FB_weights

    def __iter__(self):
        # deterministically shuffle based on epoch
        g = torch.Generator()
        g.manual_seed(self.epoch)
        np.random.seed(self.epoch)
        

        # get indices (fb + pdb models)
        indices = torch.arange(len(self.dataset))

        # weighted subsampling
        # 1. subsample fb and pdb based on length
        sel_indices = torch.tensor((),dtype=int)
        
        if (self.num_pdb_per_epoch>0):
            if self.pdb_weights is None :
                self.pdb_weights = torch.ones(self.dataset.num_PDB_cluster)
            pdb_sampled = torch.multinomial(self.pdb_weights, self.num_pdb_per_epoch, self.replacement, generator=g)
            sel_indices = torch.cat((sel_indices, indices[pdb_sampled]))

        if (self.num_FB_per_epoch>0):
            if self.FB_weights is None :
                self.FB_weights = torch.ones(self.dataset.num_FB)
            FB_sampled = torch.multinomial(self.FB_weights, self.num_FB_per_epoch, self.replacement, generator=g)
            sel_indices = torch.cat((sel_indices, indices[FB_sampled + self.dataset.num_PDB_cluster]))

        # shuffle indices
        indices = sel_indices[torch.randperm(len(sel_indices), generator=g)]

        # per each gpu
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples, f"{len(indices)} != {self.num_samples}"

        return iter(indices.tolist())

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch

def deep_clear(nested_dict):
    for key in nested_dict.keys():
        if isinstance(nested_dict[key], dict):  # If value is a dictionary, clear it
            deep_clear(nested_dict[key])  # Recurse into the nested dictionary
        nested_dict[key] = None  # Clear the value
    nested_dict.clear()  # Clear the dictionary itself

if __name__ == "__main__":
    
    data_dir_dictionary = {
        'pickle_data' : {
            'PDB_mmcif_dir' : '/home/psk6950/data/mmcif/',
            'PDB_msa_dir' : '/home/psk6950/data/a3m/'
        },
        'ID_to_source_dir' : '/home/psk6950/data/new_ID_to_source_dict.txt',
        'PDB_ID_to_info_dir' : '/home/psk6950/data/list_PSK_v04.csv', 
        'PDB_Monomer_ID_to_info_dir' : '/home/psk6950/data/valid_PDB_Monomer_ID_list.txt', 
        'PDB_Complex_ID_to_info_dir' : '/home/psk6950/data/valid_PDB_Complex_ID_list.txt',
        'PDB_ID_full_sequence' : '/home/psk6950/data/new_PDB_ID_full_sequence.txt',        
        'ID_list' : '/home/psk6950/data/train_ID_list.txt',
        'ID_to_same_chain_dict' : '/home/psk6950/data/ID_to_same_chain_dict.pt',
        'train_FB_csv_path' : '/home/psk6950/data/train_FB_plddt80.csv',
        'valid_FB_csv_path' : '/home/psk6950/data/valid_FB_plddt80.csv',
        'FB_pdb_dir_path' : '/home/psk6950/data/fb_af/pdb/',   
    }

    params = {
        "N_PICK" : 5,
        "N_PICK_GLOBAL" : 5,
        "PICK_TOP" : True,
        "RANDOM_NOISE" : 0.0,
        "SEQUENCE_IDENTITY_CUTOFF" : 100.0,
        "CROP" : 256,
        "PROB_MASK" : 0.0,
        "EPS" : 1e-4,
        "MIN_SEED_MSA_PER_CHAIN" : 32,
        "MAX_SEED_MSA" : 256,
        "USE_MASK" : True,
        "MAX_MSA_CYCLE" : 4,
        "MAX_SEQ" : 1024,
        "RANDOM_CHAIN_MIN" : 2,
        "RANDOM_CHAIN_MAX" : 8,
        "MAX_CHAIN" : 4,
        "CHAIN_LENGTH_CUTOFF" : 5,
        "CROP_MIN" : 10,
        "SEED" : 155,
        "BLOCKCUT" : 3000,
        "UNCLAMP_CUT" : 0.9,
        "LOADER_WEIGHTS" : [None, None],
        'SPLIT_DATASET' : [0.8, 0.01, 0.19], # for test
        # 'SPLIT_DATASET' : [1.0,0.0,0.0],
        'PDB_PREDICT_MONOMER_PROB' : 0.5,
        'USE_MULTIPLE_MODELS' : False, 
        'USE_FB' : False,
    }
    
    # filter_ID(data_dir_dictionary, saving_dir = "data/new/filter_final2/", chain_cutoff = 62, length_cutoff = 5000)
    # assert 1==0
    import tracemalloc
    tracemalloc.start()

    start_time = time.time()
    import multiprocessing
    cpu_count = multiprocessing.cpu_count()
    print(f"Number of available CPUs: {cpu_count}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_STRING = False

    seed = 2
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

    start_time = time.time()
    proteinDataset = MiniWorld_Dataset(data_dir_dictionary=data_dir_dictionary, params=params)
    # proteinDataset.load_all_data(thread_num=96)
    print(f"Time : {time.time() - start_time}")

    LOAD_PARAM = {'shuffle': False,
                'num_workers': 0,
                'pin_memory': True}
    data_loader = DataLoader(proteinDataset, batch_size=1, collate_fn=MiniWorld_collate, **LOAD_PARAM)
    # data_loader = DataLoader(proteinDataset, batch_size=params['BATCH_SIZE'], shuffle=False, num_workers=2)
    # print(f"batch_size : {params['BATCH_SIZE']}")
    # already_saved = os.listdir("data/torch/PDB/")


    # test dataset and dataloader
    data_load_start_time = time.time()
    for ii, data in enumerate(data_loader):
        print(f"ii : {ii}, time : {time.time() - data_load_start_time}")
        data_load_start_time = time.time()

    ID = "1sxj_A"
    proteinDataset.__getitem_by_ID__(ID, "PDB")