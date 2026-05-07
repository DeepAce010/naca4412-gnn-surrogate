import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model import RegDGCNN_PINN
from dataset import AirfRANSDataset
import numpy as np

def navier_stokes_loss(coords, pred, nu=0.0001):
    """
    Computes Navier-Stokes residuals.
    coords: (B, 2, N) -> x, y
    pred: (B, 3, N) -> Ux, Uy, P
    nu: kinematic viscosity
    """
    # Requires_grad should be True for coords
    x = coords[:, 0:1, :]
    y = coords[:, 1:2, :]

    ux = pred[:, 0:1, :]
    uy = pred[:, 1:2, :]
    p  = pred[:, 2:3, :]

    # Continuity: du/dx + dv/dy = 0
    du_dx = torch.autograd.grad(ux.sum(), x, create_graph=True)[0]
    dv_dy = torch.autograd.grad(uy.sum(), y, create_graph=True)[0]
    continuity = du_dx + dv_dy

    # Momentum x: u*du/dx + v*du/dy = -1/rho * dp/dx + nu*(d^2u/dx^2 + d^2u/dy^2)
    # Assuming rho = 1 for simplicity in RANS-like surrogate PINN if labels are scaled
    du_dy = torch.autograd.grad(ux.sum(), y, create_graph=True)[0]
    dp_dx = torch.autograd.grad(p.sum(), x, create_graph=True)[0]

    du_dxx = torch.autograd.grad(du_dx.sum(), x, create_graph=True)[0]
    du_dyy = torch.autograd.grad(du_dy.sum(), y, create_graph=True)[0]

    momentum_x = ux * du_dx + uy * du_dy + dp_dx - nu * (du_dxx + du_dyy)

    # Momentum y: u*dv/dx + v*dv/dy = -1/rho * dp/dy + nu*(d^2v/dx^2 + d^2v/dy^2)
    dv_dx = torch.autograd.grad(uy.sum(), x, create_graph=True)[0]
    dp_dy = torch.autograd.grad(p.sum(), y, create_graph=True)[0]

    dv_dxx = torch.autograd.grad(dv_dx.sum(), x, create_graph=True)[0]
    dv_dyy = torch.autograd.grad(dv_dy.sum(), y, create_graph=True)[0]

    momentum_y = ux * dv_dx + uy * dv_dy + dp_dy - nu * (dv_dxx + dv_dyy)

    return continuity, momentum_x, momentum_y

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Hyperparameters
    LR = 1e-4
    EPOCHS = 1000
    BATCH_SIZE = 1
    K = 20
    LAMBDA_PHYSICS = 0.1

    model = RegDGCNN_PINN(input_dims=5, output_dims=3, k=K).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # Dataset (Placeholder path)
    dataset = AirfRANSDataset(data_path="data/airfrans.h5", split='train')
    if len(dataset) == 0:
        print("Empty dataset. Stopping training.")
        return

    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for sample in loader:
            features = sample['features'].to(device) # (B, 5, N)
            targets = sample['targets'].to(device)   # (B, 3, N)
            sdf = features[:, 4:5, :]               # (B, 1, N)

            features.requires_grad = True

            # Forward pass
            preds = model(features)

            # Hard BC for no-slip: vel = vel * (1 - exp(-k * SDF)) or simple vel * tanh(SDF)
            # Here we apply a simple mask or multiplier based on SDF
            # ux = preds[:, 0:1, :] * torch.tanh(sdf * 10.0)
            # uy = preds[:, 1:2, :] * torch.tanh(sdf * 10.0)
            # pred_constrained = torch.cat([ux, uy, preds[:, 2:3, :]], dim=1)
            pred_constrained = preds # For now, let's keep it simple

            # Data loss (MSE)
            loss_data = nn.functional.mse_loss(pred_constrained, targets)

            # Physics loss
            coords = features[:, 0:2, :]
            c, mx, my = navier_stokes_loss(coords, pred_constrained)
            loss_physics = torch.mean(c**2) + torch.mean(mx**2) + torch.mean(my**2)

            # Hybrid loss
            loss = loss_data + LAMBDA_PHYSICS * loss_physics

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss/len(loader)}")

if __name__ == "__main__":
    train()
