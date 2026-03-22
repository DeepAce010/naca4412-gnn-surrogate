# ============================================================
# train.py
# Training pipeline for RegDGCNN surrogate model.
#
# Usage:
#   python train.py
#
# Outputs saved to: results/training/
#   best_model.pth       — best checkpoint by validation loss
#   rollout_epoch_N.pkl  — predictions saved every 50 epochs
# ============================================================

import os
import time
import pickle
import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import wandb

from dataset import (AirfoilAoADataset, compute_norm_stats,
                     apply_normalization, inverse_cp, inverse_mesh_pos)
from model import regDGCNN_airfoil

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================
# Loss function
# ============================================================

def loss_fn(frame, network_output):
    """
    MSE loss between predicted and ground-truth Cp.

    Args:
        frame:          sample dict (must contain 'cp' key)
        network_output: model predictions (N,1) or (N,)
    Returns:
        scalar MSE loss
    """
    true_cp = frame['cp'].to(device).view(-1)
    pred    = network_output[0] if isinstance(network_output, (tuple, list)) \
              else network_output
    return nn.functional.mse_loss(pred.view(-1), true_cp)


# ============================================================
# Utilities
# ============================================================

def pickle_save(path, data):
    with open(path, 'wb') as f:
        pickle.dump(data, f)


def make_rollout_dir(base_dir):
    """Creates a timestamped rollout directory."""
    ts  = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    out = os.path.join(base_dir, ts)
    Path(out).mkdir(parents=True, exist_ok=True)
    return out


# ============================================================
# Main training loop
# ============================================================

def main():

    # --- Paths ---
    DATA_PATH   = "data/NEWFILE_9K.h5"          # adjust to your HDF5 file
    OUTPUT_DIR  = "results/training"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    rollout_dir = os.path.join(OUTPUT_DIR, "rollouts")
    os.makedirs(rollout_dir, exist_ok=True)

    # --- Hyperparameters ---
    EPOCHS      = 5000
    BATCH_SIZE  = 1
    LR          = 1e-4
    K           = 22
    T0          = 100
    PATIENCE    = 5000
    DELTA       = 1e-5

    # --- WandB logging ---
    wandb.init(project="Airfoil_Cp_Regression", config={
        "learning_rate": LR,
        "epochs":        EPOCHS,
        "batch_size":    BATCH_SIZE,
        "k":             K,
        "model":         "regDGCNN_airfoil",
        "scheduler":     "CosineAnnealingWarmRestarts",
        "T_0":           T0,
        "eta_min":       1e-6,
    })

    # --- Dataset ---
    # First run: processes HDF5 and saves .pt splits
    # Subsequent runs: loads from saved .pt files directly
    print("Loading dataset...")
    train_raw = AirfoilAoADataset(DATA_PATH, split='train').data
    val_raw   = AirfoilAoADataset(DATA_PATH, split='val').data
    test_raw  = AirfoilAoADataset(DATA_PATH, split='test').data

    # Compute normalization stats from training data only
    norm_stats = compute_norm_stats(train_raw)
    torch.save(norm_stats, DATA_PATH.replace('.h5', '_norm_stats.pt'))
    print("Saved normalization stats.")

    # Apply normalization to all splits
    train_data = apply_normalization(train_raw,  norm_stats)
    val_data   = apply_normalization(val_raw,    norm_stats)
    test_data  = apply_normalization(test_raw,   norm_stats)

    # Save normalized splits
    torch.save(train_data, DATA_PATH.replace('.h5', '_train_norm.pt'))
    torch.save(val_data,   DATA_PATH.replace('.h5', '_val_norm.pt'))
    torch.save(test_data,  DATA_PATH.replace('.h5', '_test_norm.pt'))

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=BATCH_SIZE, shuffle=False)

    print(f"Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

    # --- Model, optimizer, scheduler ---
    model     = regDGCNN_airfoil(output_size=1, k=K).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=T0, T_mult=1, eta_min=1e-6)

    # --- Training state ---
    best_val_loss    = float('inf')
    patience_counter = 0
    early_stop       = False
    start_time       = time.time()

    print(f"\nStarting training for {EPOCHS} epochs on {device}...")

    for epoch in range(EPOCHS):

        if early_stop:
            print(f"Early stopping at epoch {epoch + 1}")
            break

        # ---- Training ----
        model.train()
        epoch_loss = 0.0

        for sample in train_loader:
            preds = model(sample)
            loss  = loss_fn(sample, preds)

            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping — prevents exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            epoch_loss += loss.item()
            wandb.log({"step_train_loss": loss.item()})

        epoch_loss /= len(train_loader)
        wandb.log({"epoch_train_loss": epoch_loss, "epoch": epoch + 1})

        # ---- Validation ----
        model.eval()
        val_losses    = []
        trajectories  = []

        with torch.no_grad():
            for sample in val_loader:
                preds = model(sample).squeeze(0)
                val_losses.append(loss_fn(sample, preds).item())

                # Save rollout for evaluation
                trajectories.append({
                    'mesh_pos': inverse_mesh_pos(sample['mesh_pos'].cpu(), norm_stats),
                    'gt_cp':    inverse_cp(sample['cp'].cpu(),             norm_stats),
                    'pred_cp':  inverse_cp(preds.cpu(),                    norm_stats),
                    'aoa':      sample['aoa'].item()
                })

        mean_val_loss = sum(val_losses) / len(val_losses)
        wandb.log({"eval_mean_mse_loss": mean_val_loss, "epoch": epoch + 1})

        # ---- Scheduler step ----
        scheduler.step()

        # ---- Checkpoint ----
        if mean_val_loss < best_val_loss - DELTA:
            best_val_loss    = mean_val_loss
            patience_counter = 0
            ckpt_path        = os.path.join(OUTPUT_DIR, "best_model.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"Epoch {epoch+1:4d} | train: {epoch_loss:.6f} | "
                  f"val: {mean_val_loss:.6f} | ✓ saved best model")
        else:
            patience_counter += 1
            if (epoch + 1) % 100 == 0:
                elapsed = (time.time() - start_time) / 60
                print(f"Epoch {epoch+1:4d} | train: {epoch_loss:.6f} | "
                      f"val: {mean_val_loss:.6f} | patience: "
                      f"{patience_counter}/{PATIENCE} | {elapsed:.1f}min")

        # ---- Early stopping ----
        if patience_counter >= PATIENCE:
            print(f"No improvement for {PATIENCE} epochs. Stopping.")
            early_stop = True

        # ---- Save rollout every 50 epochs ----
        if (epoch + 1) % 50 == 0:
            rollout_path = os.path.join(rollout_dir, f"rollout_epoch_{epoch+1}.pkl")
            pickle_save(rollout_path, trajectories)

    total_time = (time.time() - start_time) / 60
    print(f"\nTraining complete in {total_time:.1f} minutes.")
    print(f"Best validation loss: {best_val_loss:.6f}")
    wandb.finish()


if __name__ == "__main__":
    main()