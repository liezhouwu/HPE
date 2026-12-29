"""Step 3 backbone with a 64-packet Doppler spectrum input."""
from __future__ import annotations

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


class TemporalDetrendPose(nn.Module):
    """TemporalDetrendPose adapted to a 32-bin Doppler spectrum."""

    def __init__(self, in_channels: int = 3, mode: str = "shared"):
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
        # Derive the token grid from the two convolutions: [38,16] then [19,8].
        grid = (114, 32)
        for conv in (self.encoder[0], self.encoder[3]):
            grid = tuple((n + 2 * p - k) // stride + 1
                         for n, p, k, stride in zip(grid, conv.padding, conv.kernel_size, conv.stride))
        self.positions = nn.Parameter(torch.randn(grid[0] * grid[1], width) * 0.02)
        self.keys = nn.Linear(width, width, bias=False)
        self.values = nn.Linear(width, width, bias=False)
        self.queries = nn.Parameter(torch.randn(18, width) * 0.5)
        self.joint_id = nn.Parameter(torch.randn(17, width) * 0.05)
        self.centroid = decoder(width)
        self.configuration = decoder(width)
        self.register_buffer("mean_pose", torch.zeros(17, 3))

    def forward(self, csi):
        if csi.ndim != 4 or csi.shape[1:] != (self.encoder[0].in_channels, 114, 32):
            raise ValueError(f"unexpected spectrum shape {tuple(csi.shape)}")
        tokens = self.encoder(csi).flatten(2).transpose(1, 2)
        if tokens.shape[1] != self.positions.shape[0]:
            raise ValueError(f"unexpected token count {tokens.shape[1]}, expected {self.positions.shape[0]}")
        keys = self.keys(tokens + self.positions[:tokens.shape[1]])
        weights = (self.queries @ keys.transpose(1, 2) * keys.shape[-1] ** -0.5).softmax(-1)
        reference, joints = readout_features(self.values(tokens), weights, self.mode)
        shape = self.configuration(joints + self.joint_id)
        if self.mode != "direct":
            shape = shape - shape.mean(1, keepdim=True)
        output = self.mean_pose + self.centroid(reference) + shape
        return torch.cat((torch.zeros_like(output[:, :1]), output[:, 1:]), dim=1)
