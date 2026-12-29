"""A frozen pose manifold and a subject-local input/latent adapter."""
import torch
from torch import nn

PARENTS = (0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15)


class ResidualConv(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(width, width, 5, padding=2), nn.GroupNorm(8, width), nn.GELU())

    def forward(self, x):
        return x + self.conv(x)


class TemporalMap(nn.Module):
    def __init__(self, dim, width, out, input_layers=None):
        super().__init__()
        self.input = nn.Sequential(*input_layers) if input_layers else nn.Linear(dim, width)
        self.temporal = nn.Sequential(ResidualConv(width), ResidualConv(width))
        self.output = nn.Linear(width, out)

    def forward(self, x):
        return self.output(self.temporal(self.input(x).transpose(1, 2)).transpose(1, 2))


class PoseAE(nn.Module):
    def __init__(self, anchor):
        super().__init__()
        self.register_buffer('anchor', torch.as_tensor(anchor, dtype=torch.float32).reshape(48))
        self.encoder = TemporalMap(48, 64, 16)
        self.decoder = TemporalMap(16, 64, 48)

    def encode(self, y):
        return self.encoder(y - self.anchor)

    def decode(self, z):
        return self.decoder(z) + self.anchor

    def forward(self, y):
        z = self.encode(y)
        return self.decode(z), z


class CSIEncoder(TemporalMap):
    def __init__(self):
        super().__init__(171, 96, 16, (nn.LayerNorm(171), nn.Linear(171, 96), nn.GELU(), nn.Dropout(.2)))


class BasisAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.U = nn.Parameter(torch.randn(171, 12) * .02)
        self.V = nn.Parameter(torch.zeros(171, 12))
        self.b_x = nn.Parameter(torch.zeros(171))
        self.W_z = nn.Parameter(torch.zeros(16, 16))
        self.b_z = nn.Parameter(torch.zeros(16))

    def adapt_input(self, x):
        return x + (x @ self.U) @ self.V.T + self.b_x

    def adapt_latent(self, z):
        return z + z @ self.W_z + self.b_z

    def penalty(self):
        return sum(x.square().sum() for x in (self.V, self.b_x, self.W_z, self.b_z))


class PoseSystem(nn.Module):
    def __init__(self, ae, csi, adapter):
        super().__init__()
        self.ae, self.csi, self.adapter = ae, csi, adapter

    def forward(self, x):
        z = self.adapter.adapt_latent(self.csi(self.adapter.adapt_input(x)))
        return self.ae.decode(z), z


def pose_loss(pred, gt):
    return (pred-gt).unflatten(-1, (16, 3)).norm(dim=-1).mean() * (16/17)


def bone_variance(pred):
    p = pred.unflatten(-1, (16, 3))
    p = torch.cat((torch.zeros_like(p[..., :1, :]), p), dim=-2)
    lengths = (p[..., 1:, :] - p[..., PARENTS, :]).norm(dim=-1)
    return lengths.var(dim=1, correction=0).mean()


def safe_cosine_ssm(y):
    yc = y - y.mean(dim=-2, keepdim=True)
    norm = yc.norm(dim=-1, keepdim=True)
    unit = torch.where(norm > 1e-8, yc / norm.clamp_min(1e-8), 0.)
    return unit @ unit.transpose(-2, -1)


def ssm_pearson_loss(pred, target):
    i, j = torch.triu_indices(pred.shape[-2], pred.shape[-2], 1, device=pred.device)
    a, b = safe_cosine_ssm(pred)[..., i, j], target[..., i, j]
    a, b = a-a.mean(-1, keepdim=True), b-b.mean(-1, keepdim=True)
    corr = (a*b).sum(-1) / (a.norm(dim=-1)*b.norm(dim=-1) + 1e-6)
    return (1-corr).mean()
