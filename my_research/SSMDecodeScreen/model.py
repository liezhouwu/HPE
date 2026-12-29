"""SSM-conditioned pairwise attention plus framewise structural readout."""
import math

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention


class BiasedLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(64)
        self.norm2 = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.out = nn.Linear(64, 64)
        self.ff = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Dropout(.2), nn.Linear(128, 64))
        self.drop = nn.Dropout(.2)
        self.gamma = nn.Parameter(torch.ones(()))

    def forward(self, x, bias):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind()
        a = scaled_dot_product_attention(q, k, v, attn_mask=self.gamma * bias,
                                         dropout_p=.2 if self.training else 0.)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, t, 64)))
        return x + self.drop(self.ff(self.norm2(x)))


class SSMDecodePose(nn.Module):
    def __init__(self, median):
        super().__init__()
        median = torch.as_tensor(median, dtype=torch.float32).reshape(48)
        self.register_buffer('anchor', torch.cat((median, median.new_zeros(3))))
        time = torch.arange(50, dtype=torch.float32)
        phase = time[:, None] * torch.exp(torch.arange(0, 64, 2) * (-math.log(10000.) / 64))
        self.register_buffer('pe', torch.stack((phase.sin(), phase.cos()), -1).flatten(1))
        self.register_buffer('distance', (time[:, None] - time).abs().div(50)[None, None])
        self.env = nn.Linear(10, 64)
        self.ssm = nn.Sequential(nn.Conv2d(5, 16, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(16, 16, 3, padding=1), nn.GELU())
        self.bias = nn.Conv2d(16, 4, 1)
        self.summary = nn.Linear(32, 64)
        self.norm = nn.LayerNorm(64)
        self.layers = nn.ModuleList(BiasedLayer() for _ in range(2))
        self.head = nn.Linear(64, 51)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, env, ssm):
        h = self.ssm(torch.cat((ssm, self.distance.expand(len(ssm), -1, -1, -1)), dim=1))
        bias = self.bias(h)
        structure = self.summary(torch.cat((h.mean(-1), h.amax(-1)), 1).transpose(1, 2))
        x = self.norm(self.env(env) + self.pe + structure)
        for layer in self.layers:
            x = layer(x, bias)
        return self.head(x) + self.anchor
