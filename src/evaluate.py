# ============================================================
# evaluate.py
# Evaluation utilities for trained RegDGCNN surrogate.
#
# Usage:
#   python evaluate.py
#
# Reads rollout .pkl files saved during training and computes:
#   MSE, RMSE, R²  per AoA case
#   Saves per-node error CSVs to results/evaluation/
# ============================================================

import os
import pickle
import numpy as np
import pandas as pd
import torch


# ============================================================
# Metric computation
# ============================================================

def compute_metrics(gt, pred):
    """
    Computes MSE, RMSE, and R² between ground truth and prediction.

    Args:
        gt:   torch tensor — ground truth Cp, any shape (will be flattened)
        pred: torch tensor — predicted Cp, same shape as gt
    Returns:
        dict with keys 'mse', 'rmse', 'r2'
    """
    gt   = gt.view(-1).float()
    pred = pred.view(-1).float()

    mse    = torch.mean((pred - gt) ** 2).item()
    rmse   = np.sqrt(mse)

    ss_res = torch.sum((gt - pred) ** 2).item()
    ss_tot = torch.sum((gt - torch.mean(gt)) ** 2).item()
    r2     = 1.0 - ss_res / ss_tot if ss_tot != 0 else 0.0

    return {'mse': mse, 'rmse': rmse, 'r2': r2}


def compute_pointwise_errors(gt, pred):
    """
    Computes per-node absolute and percentage errors.

    Args:
        gt:   numpy array (N,)
        pred: numpy array (N,)
    Returns:
        DataFrame with columns: index, true_value, predicted_value,
                                absolute_error, percentage_error
    """
    abs_error     = np.abs(gt - pred)
    percent_error = (abs_error / (np.abs(gt) + 1e-9)) * 100

    return pd.DataFrame({
        'index':            np.arange(len(gt)),
        'true_value':       gt,
        'predicted_value':  pred,
        'absolute_error':   abs_error,
        'percentage_error': percent_error,
    })


# ============================================================
# Rollout evaluation
# ============================================================

def evaluate_rollout(rollout_path, output_dir):
    """
    Loads a rollout .pkl file and computes metrics for each AoA case.

    Args:
        rollout_path: path to .pkl rollout file
        output_dir:   directory to save CSV results
    """
    print(f"\nEvaluating: {rollout_path}")
    os.makedirs(output_dir, exist_ok=True)

    with open(rollout_path, 'rb') as f:
        trajectories = pickle.load(f)

    print(f"Loaded {len(trajectories)} trajectories\n")

    summary_rows = []

    for i, traj in enumerate(trajectories):
        gt   = traj['gt_cp'].cpu().view(-1)
        pred = traj['pred_cp'].cpu().view(-1)
        aoa  = traj.get('aoa', f'sample_{i}')

        # Compute metrics
        metrics = compute_metrics(gt, pred)
        print(f"AoA = {aoa}° | MSE: {metrics['mse']:.6f} | "
              f"RMSE: {metrics['rmse']:.6f} | R²: {metrics['r2']:.6f}")

        # Save per-node error CSV
        df = compute_pointwise_errors(gt.numpy(), pred.numpy())
        csv_path = os.path.join(output_dir, f"eval_aoa_{aoa}.csv")
        df.to_csv(csv_path, index=False)

        summary_rows.append({
            'aoa':  aoa,
            'mse':  metrics['mse'],
            'rmse': metrics['rmse'],
            'r2':   metrics['r2'],
        })

    # Save summary CSV
    summary_df   = pd.DataFrame(summary_rows)
    summary_path = os.path.join(output_dir, "summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print(f"\nSummary saved to: {summary_path}")
    print(summary_df.to_string(index=False))

    return summary_df


# ============================================================
# Error distribution analysis
# ============================================================

def error_distribution_report(eval_dir):
    """
    Reads all per-node CSV files in eval_dir and prints
    a summary of how errors are distributed across nodes.

    Useful for reporting the '85% of nodes under 10% error' style metrics.
    """
    csv_files = [f for f in os.listdir(eval_dir)
                 if f.startswith('eval_') and f.endswith('.csv')]

    all_pct_errors = []

    for csv_file in csv_files:
        df = pd.read_csv(os.path.join(eval_dir, csv_file))
        all_pct_errors.append(df['percentage_error'].values)

    all_pct_errors = np.concatenate(all_pct_errors)

    under_5   = np.mean(all_pct_errors < 5)   * 100
    under_10  = np.mean(all_pct_errors < 10)  * 100
    under_20  = np.mean(all_pct_errors < 20)  * 100
    over_40   = np.mean(all_pct_errors > 40)  * 100

    print("\n--- Error Distribution Report ---")
    print(f"  Nodes with error < 5%  : {under_5:.1f}%")
    print(f"  Nodes with error < 10% : {under_10:.1f}%")
    print(f"  Nodes with error < 20% : {under_20:.1f}%")
    print(f"  Nodes with error > 40% : {over_40:.1f}%")

    return {
        'under_5':  under_5,
        'under_10': under_10,
        'under_20': under_20,
        'over_40':  over_40,
    }


# ============================================================
# Predict on test set and save CSVs
# ============================================================

def predict_and_save(model, test_data, norm_stats, output_dir, device,
                     inverse_cp_fn, inverse_mesh_pos_fn):
    """
    Runs model inference on test set and saves prediction CSVs.

    Args:
        model:               trained regDGCNN_airfoil
        test_data:           list of normalized test samples
        norm_stats:          normalization statistics dict
        output_dir:          where to save CSVs
        device:              torch device
        inverse_cp_fn:       function to denormalize Cp
        inverse_mesh_pos_fn: function to denormalize mesh_pos
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    for idx, sample in enumerate(test_data):
        aoa_value = sample['aoa'].item()

        with torch.no_grad():
            preds_norm = model(sample)
            preds      = inverse_cp_fn(preds_norm.cpu(), norm_stats).view(-1)

        mesh_pos = inverse_mesh_pos_fn(
            sample['mesh_pos'].cpu(), norm_stats).numpy()

        df = pd.DataFrame({
            'x':       mesh_pos[:, 0],
            'y':       mesh_pos[:, 1],
            'aoa':     aoa_value,
            'cp_pred': preds.numpy(),
        })

        csv_path = os.path.join(output_dir, f"predictions_aoa_{aoa_value}.csv")
        df.to_csv(csv_path, index=False)
        print(f"Saved: {csv_path}")


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    ROLLOUT_PATH = "results/training/rollouts/rollout_epoch_5000.pkl"
    OUTPUT_DIR   = "results/evaluation/epoch_5000"

    summary = evaluate_rollout(ROLLOUT_PATH, OUTPUT_DIR)
    error_distribution_report(OUTPUT_DIR)