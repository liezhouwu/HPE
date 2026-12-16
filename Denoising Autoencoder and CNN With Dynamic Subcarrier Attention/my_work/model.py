"""Nguyen et al., IEEE IoT Journal (2025), Figs. 4–6 and Tables IV–V."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

CSI_SHAPE = (3, 114, 10)
ENCODED_SHAPE = (151, 29, 3)
PROFILES = ("denoised", "original", "noisy30")


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU())


def make_encoder():
    return nn.Sequential(
        conv_block(3, 22), nn.MaxPool2d(2, ceil_mode=True),
        conv_block(22, 151), nn.MaxPool2d(2, ceil_mode=True),
    )


class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = make_encoder()
        self.decoder = nn.Sequential(
            conv_block(151, 151), nn.Upsample(size=(57, 5), mode="nearest"),
            conv_block(151, 22), nn.Upsample(size=(114, 10), mode="nearest"),
            conv_block(22, 3),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class SDyCNN(nn.Module):
    def __init__(self, cin, cout, subcarriers, kernel, pool, bases, temperature):
        super().__init__()
        self.cin, self.cout, self.kernel = cin, cout, kernel
        self.temperature = temperature
        hidden = max(4, cin // 4)
        # Eq. (9) needs one logit per basis. The second Conv1d projects the
        # subcarrier axis to K logits while retaining frequency position.
        self.attention = nn.Sequential(
            nn.Conv1d(cin, hidden, 3, padding=1), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, bases, subcarriers),
        )
        self.basis = nn.Parameter(torch.empty(bases, cout, cin, kernel, kernel))
        nn.init.kaiming_uniform_(self.basis.flatten(0, 1), a=5 ** 0.5)
        self.output = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(),
                                    nn.MaxPool2d(pool, ceil_mode=True))

    def kernel_attention(self, x):
        return (self.attention(x.mean(dim=-1)).squeeze(-1) / self.temperature).softmax(dim=-1)

    def forward(self, x):
        batch, _, height, width = x.shape
        weights = self.kernel_attention(x) @ self.basis.flatten(1)
        weights = weights.reshape(batch * self.cout, self.cin, self.kernel, self.kernel)
        left = (self.kernel - 1) // 2
        right = self.kernel // 2
        grouped = F.pad(x.reshape(1, batch * self.cin, height, width), (left, right, left, right))
        features = F.conv2d(grouped, weights, groups=batch)
        return self.output(features.reshape(batch, self.cout, height, width))


class PoseModel(nn.Module):
    def __init__(self, profile):
        super().__init__()
        if profile not in PROFILES:
            raise ValueError(f"unknown P3 profile: {profile}")
        self.encoder = None if profile == "original" else make_encoder().requires_grad_(False).eval()
        channels, height, width = CSI_SHAPE if self.encoder is None else ENCODED_SHAPE
        if profile == "noisy30":
            stacks = [(16, 3, 2), (19, 2, 2), (101, 3, 2)]
            bases, temp, hidden, dropout = 223, 30, 64, 0.1346
        else:
            stacks = [(12, 3, 3)]
            bases, temp, hidden, dropout = 44, 33, 128, 0.1109
        layers = []
        for out_channels, kernel, pool in stacks:
            layers.append(SDyCNN(channels, out_channels, height, kernel, pool, bases, temp))
            channels = out_channels
            height, width = (height + pool - 1) // pool, (width + pool - 1) // pool
        self.dynamic = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(channels * height * width, hidden),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 51))

    def train(self, mode=True):
        super().train(mode)
        if self.encoder is not None:
            self.encoder.eval()
        return self

    def forward(self, x):
        if self.encoder is not None:
            with torch.no_grad():
                x = self.encoder(x)
        return self.head(self.dynamic(x)).reshape(-1, 17, 3)


def add_noise(x, std, generator=None):
    """Input CSI already uses the project's [0,1] scale."""
    if std == 0:
        return x
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return x + std * noise
