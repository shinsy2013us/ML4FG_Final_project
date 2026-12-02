import os
import random
import pickle
from torch.utils.data import Dataset

class RandomClusterFlowDataset(Dataset):
    def __init__(self, pickle_path: str, num_samples: int=50000):
        super().__init__()
        if not os.path.isfile(pickle_path):
            raise FileNotFoundError(f"Cannot find pickle file: {pickle_path}")

        with open(pickle_path, "rb") as f:
            self.data = pickle.load(f)

        self.cluster_ids = list(self.data.keys())
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        c_id = random.choice(self.cluster_ids)
        prot_dict = self.data[c_id]
        p_id = random.choice(list(prot_dict.keys()))

        item = prot_dict[p_id]

        if not isinstance(item, dict) or \
           any(k not in item for k in ["coordinates","label_seq_ids","distogram"]):
            return {"error": True, "ID": f"{c_id}:{p_id}"}

        out_dict = {
            "coordinates": item["coordinates"],
            "label_seq_ids": item["label_seq_ids"],
            "distogram": item["distogram"],
            "ID": p_id,
            "cluster_id": c_id
        }
        return out_dict

def RandomClusterFlow_collate(batch_list):
    coords_batch = []
    disto_batch = []
    label_seq_ids_batch = []
    meta_batch = []

    for sample in batch_list:
        if "error" in sample:
            continue
        coords_batch.append(sample["coordinates"])
        disto_batch.append(sample["distogram"])
        label_seq_ids_batch.append(sample["label_seq_ids"])
        meta_batch.append( (sample["cluster_id"], sample["ID"]) )

    out = {
        "coordinates": coords_batch,
        "distogram": disto_batch,
        "label_seq_ids": label_seq_ids_batch,
        "meta": meta_batch
    }
    return out
