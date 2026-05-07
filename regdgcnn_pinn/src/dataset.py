import os
import torch
import numpy as np
import h5py
from torch.utils.data import Dataset

class AirfRANSDataset(Dataset):
    """
    Dataset for AirfRANS airfoil simulations.
    Expected features per node: (x, y, vx_in, vy_in, SDF)
    Expected targets per node: (Ux, Uy, P)
    """
    def __init__(self, data_path, split='train', transform=None):
        self.data_path = data_path
        self.split = split
        self.transform = transform

        if not os.path.exists(data_path):
            # For demonstration/testing if file doesn't exist
            self.data = []
            print(f"Warning: Data path {data_path} not found. Dataset will be empty.")
        else:
            self.data = self._load_data()

    def _load_data(self):
        # Implementation depends on the actual file format (e.g., HDF5 or .pt)
        # Here we assume an HDF5 structure similar to the previous project
        processed_file = self.data_path.replace('.h5', f'_airfrans_{self.split}.pt')
        if os.path.exists(processed_file):
            return torch.load(processed_file)

        # If not processed, would normally process here.
        # Since I don't have the real AirfRANS H5 file, I'll provide the logic.
        return []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample

def compute_normalization_stats(dataset):
    """Computes mean and std for features and targets."""
    all_features = []
    all_targets = []
    for i in range(len(dataset)):
        all_features.append(dataset[i]['features'])
        all_targets.append(dataset[i]['targets'])

    all_features = torch.cat(all_features, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    stats = {
        'feat_mean': all_features.mean(dim=0),
        'feat_std': all_features.std(dim=0).clamp(min=1e-8),
        'target_mean': all_targets.mean(dim=0),
        'target_std': all_targets.std(dim=0).clamp(min=1e-8)
    }
    return stats

def normalize_sample(sample, stats):
    sample['features'] = (sample['features'] - stats['feat_mean']) / stats['feat_std']
    sample['targets'] = (sample['targets'] - stats['target_mean']) / stats['target_std']
    return sample
