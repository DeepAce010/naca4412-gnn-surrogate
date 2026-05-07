import torch
from model import RegDGCNN_PINN

def test_gradient_flow():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RegDGCNN_PINN(input_dims=5, output_dims=3, k=5).to(device)

    # Batch size 1, 5 features, 100 points
    x = torch.randn(1, 5, 100, device=device, requires_grad=True)

    out = model(x)
    print(f"Output shape: {out.shape}")

    # Try to compute gradient of Ux (index 0) w.r.t x (index 0 and 1 are coordinates)
    ux = out[0, 0, :]
    grad_ux_x = torch.autograd.grad(ux.sum(), x, create_graph=True)[0]

    print(f"Gradient shape: {grad_ux_x.shape}")
    if grad_ux_x is not None:
        print("Gradient computation successful.")
    else:
        print("Gradient computation failed.")

if __name__ == "__main__":
    test_gradient_flow()
