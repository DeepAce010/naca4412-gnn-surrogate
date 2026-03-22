# ============================================================
# model.py
# RegDGCNN — Regularized Dynamic Graph Convolutional Neural
# Network for node-wise Cp prediction on airfoil meshes.
#
# Input per node : (x, y, 0, AoA) → 4 features
# Output per node: Cp              → 1 value
#
# Architecture:
#   3 × EdgeConv blocks (k-NN graph, k=22 by default)
#   Global max pooling → broadcast back to all nodes
#   3 × Conv1d regression head → per-node Cp
# ============================================================

import torch
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================
# Graph construction utilities
# ============================================================

def _intermediate(x, xx):
    """Helper for pairwise distance computation."""
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    torch.cuda.empty_cache()
    return -xx - inner


def knn(x, k):
    """
    k-Nearest Neighbor graph construction.
    Args:
        x: (B, D, N) — batch of point clouds
        k: number of neighbors
    Returns:
        idx: (B, N, k) — neighbor indices
    """
    x  = x.to(torch.float16)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = _intermediate(x, xx) - xx.transpose(2, 1)
    torch.cuda.empty_cache()
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx


def get_graph_feature(x, k=22, idx=None):
    """
    Constructs edge features for each node from its k nearest neighbors.
    For each node i and neighbor j: feature = [x_j - x_i, x_i]
    This gives the model both relative (local geometry) and
    absolute (global position) information.

    Args:
        x:   (B, D, N)
        k:   number of neighbors
        idx: precomputed neighbor indices (optional)
    Returns:
        feature: (B, 2D, N, k)
    """
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)

    if idx is None:
        idx = knn(x, k=k)

    torch.cuda.empty_cache()
    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    idx_base = torch.arange(0, batch_size, device=_device).view(-1, 1, 1) * num_points
    idx = (idx + idx_base).view(-1)

    _, num_dims, _ = x.size()
    x       = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x       = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()

    torch.cuda.empty_cache()
    return feature


# ============================================================
# Input preparation
# ============================================================

def process_airfoil_inputs(sample, device):
    """
    Prepares model input tensor from a data sample.

    Takes mesh_pos (x, y) and appends:
        - a zero z-coordinate (problem is 2D)
        - AoA broadcast to every node

    Final input per node: (x, y, 0, AoA) — 4 features

    Args:
        sample: dict with keys 'mesh_pos' (N,2) and 'aoa' (scalar)
        device: torch device
    Returns:
        x: (1, 4, N) or (B, 4, N) — ready for graph convolution
    """
    mesh_pos = sample['mesh_pos'].to(device)
    aoa      = sample['aoa'].to(device)

    if mesh_pos.dim() == 2:                              # single sample (N, 2)
        N, _ = mesh_pos.shape
        zeros    = torch.zeros(N, 1, device=device)
        curr_pos = torch.cat([mesh_pos, zeros], dim=1)  # (N, 3)
        curr_pos = curr_pos.unsqueeze(0)                 # (1, N, 3)
        aoa_feat = aoa.view(1, 1).repeat(1, N, 1)        # (1, N, 1)
        curr_pos = torch.cat([curr_pos, aoa_feat], dim=2)  # (1, N, 4)

    elif mesh_pos.dim() == 3:                            # batched (B, N, 2)
        B, N, _ = mesh_pos.shape
        zeros    = torch.zeros(B, N, 1, device=device)
        curr_pos = torch.cat([mesh_pos, zeros], dim=2)   # (B, N, 3)
        aoa_feat = aoa.view(B, 1).repeat(1, N).unsqueeze(-1)  # (B, N, 1)
        curr_pos = torch.cat([curr_pos, aoa_feat], dim=2)     # (B, N, 4)

    else:
        raise ValueError(f"Unexpected mesh_pos shape: {mesh_pos.shape}")

    x = curr_pos.permute(0, 2, 1).contiguous()  # (B, 4, N)
    return x


# ============================================================
# Model
# ============================================================

class regDGCNN_airfoil(nn.Module):
    """
    Regularized Dynamic Graph CNN for per-node Cp regression.

    Key design choices:
    - GroupNorm instead of BatchNorm (stable with batch_size=1)
    - Gradient clipping applied during training
    - k=22 found optimal via hyperparameter sweep
    - Dropout=0.5 for regularization

    Args:
        output_size (int): number of output values per node (1 for Cp)
        input_dims  (int): input features per node (4: x, y, 0, AoA)
        k           (int): number of nearest neighbors for graph
        emb_dims    (int): global embedding dimension
        dropout   (float): dropout probability
    """

    def __init__(self, output_size=1, input_dims=4, k=22,
                 emb_dims=1024, dropout=0.5):
        super(regDGCNN_airfoil, self).__init__()
        self.k        = k
        self.input_dims = input_dims
        self.emb_dims = emb_dims
        self.dropout  = dropout

        # GroupNorm layers (num_groups=8 works well for channel sizes 64, 512, 256)
        self.gn1 = nn.GroupNorm(8, 64)
        self.gn2 = nn.GroupNorm(8, 64)
        self.gn3 = nn.GroupNorm(8, 64)
        self.gn4 = nn.GroupNorm(8, 64)
        self.gn5 = nn.GroupNorm(8, 64)
        self.gn6 = nn.GroupNorm(8, emb_dims)
        self.gn7 = nn.GroupNorm(8, 512)
        self.gn8 = nn.GroupNorm(8, 256)

        # EdgeConv block 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_dims * 2, 64, kernel_size=1, bias=False),
            self.gn1, nn.LeakyReLU(0.2))
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            self.gn2, nn.LeakyReLU(0.2))

        # EdgeConv block 2
        self.conv3 = nn.Sequential(
            nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
            self.gn3, nn.LeakyReLU(0.2))
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            self.gn4, nn.LeakyReLU(0.2))

        # EdgeConv block 3
        self.conv5 = nn.Sequential(
            nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
            self.gn5, nn.LeakyReLU(0.2))

        # Global embedding
        self.conv6 = nn.Sequential(
            nn.Conv1d(192, emb_dims, kernel_size=1, bias=False),
            self.gn6, nn.LeakyReLU(0.2))

        # Regression head — per-node Cp prediction
        # Input: global (1024) + local from 3 blocks (64×3 = 192) = 1216
        self.conv7 = nn.Sequential(
            nn.Conv1d(1216, 512, kernel_size=1, bias=False),
            self.gn7, nn.LeakyReLU(0.2))
        self.conv8 = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=1, bias=False),
            self.gn8, nn.LeakyReLU(0.2))
        self.dp1   = nn.Dropout(p=dropout)
        self.conv9 = nn.Conv1d(256, output_size, kernel_size=1, bias=False)

    def forward(self, sample):
        """
        Args:
            sample: dict with 'mesh_pos', 'cp', 'aoa'
        Returns:
            x: (N, 1) — predicted Cp at each node
        """
        return self._forward_from_prepared(
            process_airfoil_inputs(sample, device)
        )

    def forward_from_x(self, x):
        """
        Alternative entry point — accepts pre-built input tensor.
        Used during PINN training where x has requires_grad=True.

        Args:
            x: (1, 4, N) tensor with requires_grad=True
        Returns:
            Cp predictions (N, 1)
        """
        return self._forward_from_prepared(x)

    def _forward_from_prepared(self, x):
        """Shared forward logic used by both forward() and forward_from_x()."""
        batch_size, _, num_points = x.size()

        # EdgeConv block 1
        x  = get_graph_feature(x, k=self.k)
        x  = self.conv1(x)
        x  = self.conv2(x)
        x1 = x.max(dim=-1)[0]   # (B, 64, N)

        # EdgeConv block 2
        x  = get_graph_feature(x1, k=self.k)
        x  = self.conv3(x)
        x  = self.conv4(x)
        x2 = x.max(dim=-1)[0]   # (B, 64, N)

        # EdgeConv block 3
        x  = get_graph_feature(x2, k=self.k)
        x  = self.conv5(x)
        x3 = x.max(dim=-1)[0]   # (B, 64, N)

        # Global embedding: cat local features → embed → global max pool
        x        = torch.cat((x1, x2, x3), dim=1)   # (B, 192, N)
        x        = self.conv6(x)                      # (B, 1024, N)
        x_global = x.max(dim=-1, keepdim=True)[0]    # (B, 1024, 1)
        x_global = x_global.repeat(1, 1, num_points) # (B, 1024, N)

        # Concatenate global + all local features
        x = torch.cat((x_global, x1, x2, x3), dim=1)  # (B, 1216, N)

        # Per-node regression head
        x = self.conv7(x)   # (B, 512, N)
        x = self.conv8(x)   # (B, 256, N)
        x = self.dp1(x)
        x = self.conv9(x)   # (B, 1, N)

        # Squeeze batch dim for single-sample inference
        if x.size(0) == 1:
            x = x.squeeze(0).permute(1, 0)  # (N, 1)

        return x


# ============================================================
# Quick test — run this file directly to verify model builds
# ============================================================

if __name__ == "__main__":
    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model   = regDGCNN_airfoil(output_size=1).to(_device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # Dummy forward pass
    dummy_sample = {
        'mesh_pos': torch.randn(9119, 2),
        'aoa':      torch.tensor(5.0)
    }
    with torch.no_grad():
        out = model(dummy_sample)
    print(f"Output shape: {out.shape}")   # expected: (9119, 1)