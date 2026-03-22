# ============================================================
# dataset.py
# AirfoilAoADataset — loads HDF5 CFD data, splits into
# train/val/test, and applies normalization.
#
# Each sample in the HDF5 file is one AoA case containing:
#   mesh_pos (N, 2)  — x,y coordinates of ~9119 nodes
#   cp       (N, 1)  — pressure coefficient at each node
#   aoa      scalar  — angle of attack in degrees
# ============================================================

import os
import random
import torch
import numpy as np
import h5py
from torch.utils.data import Dataset


class AirfoilAoADataset(Dataset):
    """
    Dataset for airfoil angle-of-attack regression.

    Reads from an HDF5 file where each group corresponds to one AoA case.
    Automatically splits into train / val / test on first run and saves
    processed .pt files so subsequent runs load instantly.

    Args:
        data_path (str): Path to the .h5 file.
        split (str):     One of 'train', 'val', 'test'.
    """

    def __init__(self, data_path, split='train'):
        self.data_path = data_path
        self.split = split
        self.processed_file = data_path.replace('.h5', f'_{split}.pt')

        if not os.path.exists(self.processed_file):
            self.process_data()

        self.data = torch.load(self.processed_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    def process_data(self):
        print(f"Processing dataset for split: {self.split} ...")
        final_data = []

        with h5py.File(self.data_path, 'r') as h5_file:
            group_names = list(h5_file.keys())
            group_names.sort()

            # Reproducible shuffle — same split every run
            random.seed(42)
            random.shuffle(group_names)

            total     = len(group_names)
            train_end = round(total * 0.70)   # 70% train
            val_end   = round(total * 0.85)   # 15% val, 15% test

            splits = {
                'train': group_names[:train_end],
                'val':   group_names[train_end:val_end],
                'test':  group_names[val_end:]
            }
            selected = splits[self.split]
            print(f"Selected AoA samples: {selected}")

            for group_name in selected:
                group    = h5_file[group_name]
                mesh_pos = torch.tensor(group['mesh_pos'][:],              dtype=torch.float32)
                cp       = torch.tensor(group['pressure_coefficient'][:],  dtype=torch.float32)

                # Parse AoA from group name, e.g. "aoa_8" → 8.0
                try:
                    aoa_value = float(group_name.split('_')[-1])
                except Exception:
                    aoa_value = 0.0

                sample = {
                    'mesh_pos': mesh_pos,
                    'cp':       cp.unsqueeze(1),
                    'aoa':      torch.tensor(aoa_value, dtype=torch.float32)
                }
                final_data.append(sample)

        torch.save(final_data, self.processed_file)
        print(f"Saved processed dataset: {self.processed_file}")

    def load_data(self):
        return torch.load(self.processed_file)


# ============================================================
# Normalization utilities
# ============================================================

def compute_norm_stats(train_data):
    """
    Computes global mean and std from training data only.
    Always compute from train split — never from val or test.

    Returns a dict with keys:
        mesh_mean, mesh_std, cp_mean, cp_std
    """
    all_mesh = torch.cat([d['mesh_pos'] for d in train_data], dim=0)
    all_cp   = torch.cat([d['cp']       for d in train_data], dim=0)

    return {
        "mesh_mean": all_mesh.mean(dim=0),
        "mesh_std":  all_mesh.std(dim=0).clamp(min=1e-8),
        "cp_mean":   all_cp.mean(dim=0),
        "cp_std":    all_cp.std(dim=0).clamp(min=1e-8),
    }


def apply_normalization(data, norm_stats):
    """
    Normalizes mesh_pos and cp in-place using precomputed stats.
    AoA is intentionally left unnormalized (raw degrees).
    """
    mean_m, std_m   = norm_stats["mesh_mean"], norm_stats["mesh_std"]
    mean_cp, std_cp = norm_stats["cp_mean"],   norm_stats["cp_std"]

    for i in range(len(data)):
        data[i]["mesh_pos"] = (data[i]["mesh_pos"] - mean_m)  / std_m
        data[i]["cp"]       = (data[i]["cp"]       - mean_cp) / std_cp

    return data


def inverse_cp(cp_norm, stats):
    """Denormalize Cp back to physical values."""
    return cp_norm * stats["cp_std"] + stats["cp_mean"]


def inverse_mesh_pos(pos_norm, stats):
    """Denormalize mesh positions back to physical coordinates (meters)."""
    return pos_norm * stats["mesh_std"] + stats["mesh_mean"]


# ============================================================
# Quick test — run this file directly to verify data loading
# ============================================================

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import matplotlib.tri as tri

    path = "data/NEWFILE_9K.h5"   # adjust path to your HDF5 file

    train_set = AirfoilAoADataset(path, split='train')
    val_set   = AirfoilAoADataset(path, split='val')
    test_set  = AirfoilAoADataset(path, split='test')

    print(f"Train: {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)}")

    # Inspect one sample
    sample = val_set[0]
    print(f"mesh_pos shape : {sample['mesh_pos'].shape}")
    print(f"cp shape       : {sample['cp'].shape}")
    print(f"aoa value      : {sample['aoa'].item()}°")

    # Quick contour plot
    mesh_pos = sample['mesh_pos'].numpy()
    cp       = sample['cp'].numpy().flatten()
    triang   = tri.Triangulation(mesh_pos[:, 0], mesh_pos[:, 1])

    plt.figure(figsize=(8, 6))
    plt.tricontourf(triang, cp, cmap='coolwarm', levels=100)
    plt.colorbar(label='Cp')
    plt.gca().set_aspect('equal')
    plt.title(f"Cp Distribution — AoA = {sample['aoa'].item()}°")
    plt.tight_layout()
    plt.show()