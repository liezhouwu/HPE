"""Lightweight single-frame pose model with configurable CSI channel count."""

import torch
from torch import nn


def readout_features(values, weights, mode):
    reference = weights[:, :1] @ values
    joints = weights[:, 1:] @ values
    if mode == "shared":
        joints = joints - reference
    elif mode == "uniform":
        joints = joints - values.mean(1, keepdim=True)
    return reference, joints


def decoder(width):
    return nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 3))


class ConjugateCSIPose(nn.Module):
    """The existing lightweight backbone; only the input channel count is configurable."""

    def __init__(self, in_channels=3, mode="shared"):
        super().__init__()
        if mode not in ("direct", "plain", "uniform", "shared"):
            raise ValueError(f"unknown reference mode: {mode}")
        self.mode = mode
        width = 48
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 24, (7, 3), stride=(3, 2), padding=(3, 1)),
            nn.GroupNorm(4, 24), nn.GELU(),
            nn.Conv2d(24, width, (5, 3), stride=(2, 2), padding=(2, 1)),
            nn.GroupNorm(4, width), nn.GELU(),
        )
        self.positions = nn.Parameter(torch.randn(57, width) * 0.02)
        self.keys = nn.Linear(width, width, bias=False)
        self.values = nn.Linear(width, width, bias=False)
        self.queries = nn.Parameter(torch.randn(18, width) * 0.5)
        self.joint_id = nn.Parameter(torch.randn(17, width) * 0.05)
        self.centroid = decoder(width)
        self.configuration = decoder(width)
        self.register_buffer("mean_pose", torch.zeros(17, 3))

    def forward(self, csi):
        tokens = self.encoder(csi).flatten(2).transpose(1, 2)
        keys = self.keys(tokens + self.positions)
        weights = (self.queries @ keys.transpose(1, 2) * keys.shape[-1] ** -0.5).softmax(-1)
        reference, joints = readout_features(self.values(tokens), weights, self.mode)
        shape = self.configuration(joints + self.joint_id)
        if self.mode != "direct":
            shape = shape - shape.mean(1, keepdim=True)
        output = self.mean_pose + self.centroid(reference) + shape
        # The training target is root-relative, so the pelvis/root joint is exactly zero.
        # Keep this constraint explicit at inference instead of asking the network to relearn it.
        return torch.cat((torch.zeros_like(output[:, :1]), output[:, 1:]), dim=1)
