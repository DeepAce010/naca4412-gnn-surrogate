import torch
from model import RegDGCNN_PINN
from dataset import AirfRANSDataset
from torch.utils.data import DataLoader

def evaluate(model_path, data_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RegDGCNN_PINN(input_dims=5, output_dims=3, k=20).to(device)
    model.load_state_dict(torch.load(model_path))
    model.eval()

    dataset = AirfRANSDataset(data_path=data_path, split='test')
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    mses = []
    with torch.no_grad():
        for sample in loader:
            features = sample['features'].to(device)
            targets = sample['targets'].to(device)
            preds = model(features)
            mse = torch.mean((preds - targets)**2).item()
            mses.append(mse)

    print(f"Mean Test MSE: {sum(mses)/len(mses)}")

if __name__ == "__main__":
    # Placeholder for actual usage
    # evaluate("best_model.pth", "data/airfrans.h5")
    pass
