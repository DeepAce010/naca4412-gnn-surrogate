import matplotlib.pyplot as plt
import torch
import numpy as np

def plot_field(coords, values, title="Field", filename="field.png"):
    """
    coords: (N, 2)
    values: (N,)
    """
    plt.figure(figsize=(10, 6))
    plt.scatter(coords[:, 0], coords[:, 1], c=values, cmap='jet', s=1)
    plt.colorbar()
    plt.title(title)
    plt.axis('equal')
    plt.savefig(filename)
    plt.close()

def visualize_prediction(model, sample, device, save_prefix="pred"):
    model.eval()
    features = sample['features'].to(device).unsqueeze(0)
    coords = features[0, 0:2, :].cpu().detach().transpose(0, 1).numpy()

    with torch.no_grad():
        preds = model(features).squeeze(0).cpu().numpy()

    ux, uy, p = preds[0], preds[1], preds[2]

    plot_field(coords, ux, "Predicted Ux", f"{save_prefix}_ux.png")
    plot_field(coords, uy, "Predicted Uy", f"{save_prefix}_uy.png")
    plot_field(coords, p, "Predicted P", f"{save_prefix}_p.png")
