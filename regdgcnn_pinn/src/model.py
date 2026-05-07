import torch
import torch.nn as nn
import torch.nn.functional as F

def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx

def get_graph_feature(x, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx = knn(x, k=k)
    device = x.device

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)

    _, num_dims, _ = x.size()
    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()

    return feature

class RegDGCNN_PINN(nn.Module):
    """
    RegDGCNN backbone for PINN.
    Input: (B, 5, N) -> (x, y, vx_in, vy_in, SDF)
    Output: (B, 3, N) -> (Ux, Uy, P)
    """
    def __init__(self, input_dims=5, output_dims=3, k=20, emb_dims=1024, dropout=0.5):
        super(RegDGCNN_PINN, self).__init__()
        self.k = k

        self.gn1 = nn.GroupNorm(8, 64)
        self.gn2 = nn.GroupNorm(8, 64)
        self.gn3 = nn.GroupNorm(8, 64)
        self.gn4 = nn.GroupNorm(8, 64)
        self.gn5 = nn.GroupNorm(8, 64)
        self.gn6 = nn.GroupNorm(8, emb_dims)
        self.gn7 = nn.GroupNorm(8, 512)
        self.gn8 = nn.GroupNorm(8, 256)

        self.conv1 = nn.Sequential(nn.Conv2d(input_dims * 2, 64, kernel_size=1, bias=False),
                                   self.gn1, nn.LeakyReLU(0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=1, bias=False),
                                   self.gn2, nn.LeakyReLU(0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.gn3, nn.LeakyReLU(0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=1, bias=False),
                                   self.gn4, nn.LeakyReLU(0.2))
        self.conv5 = nn.Sequential(nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
                                   self.gn5, nn.LeakyReLU(0.2))
        self.conv6 = nn.Sequential(nn.Conv1d(192, emb_dims, kernel_size=1, bias=False),
                                   self.gn6, nn.LeakyReLU(0.2))

        self.conv7 = nn.Sequential(nn.Conv1d(1216, 512, kernel_size=1, bias=False),
                                   self.gn7, nn.LeakyReLU(0.2))
        self.conv8 = nn.Sequential(nn.Conv1d(512, 256, kernel_size=1, bias=False),
                                   self.gn8, nn.LeakyReLU(0.2))
        self.dp1 = nn.Dropout(p=dropout)
        self.conv9 = nn.Conv1d(256, output_dims, kernel_size=1, bias=False)

    def forward(self, x):
        batch_size, _, num_points = x.size()

        # EdgeConv block 1
        x1 = get_graph_feature(x, k=self.k)
        x1 = self.conv1(x1)
        x1 = self.conv2(x1)
        x1 = x1.max(dim=-1)[0]

        # EdgeConv block 2
        x2 = get_graph_feature(x1, k=self.k)
        x2 = self.conv3(x2)
        x2 = self.conv4(x2)
        x2 = x2.max(dim=-1)[0]

        # EdgeConv block 3
        x3 = get_graph_feature(x2, k=self.k)
        x3 = self.conv5(x3)
        x3 = x3.max(dim=-1)[0]

        x_cat = torch.cat((x1, x2, x3), dim=1)
        x_glob = self.conv6(x_cat)
        x_glob = x_glob.max(dim=-1, keepdim=True)[0]
        x_glob = x_glob.repeat(1, 1, num_points)

        x_out = torch.cat((x_glob, x1, x2, x3), dim=1)
        x_out = self.conv7(x_out)
        x_out = self.conv8(x_out)
        x_out = self.dp1(x_out)
        x_out = self.conv9(x_out)

        return x_out
