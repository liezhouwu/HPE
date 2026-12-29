"""Step 6 spatial readout with one shared temporal residual for all 18 slots."""
from __future__ import annotations

import torch
from torch import nn

from my_method.AlignedDopplerScreen.model import TemporalDetrendPose, readout_features


class AlignedDopplerSeqPose(TemporalDetrendPose):
    def __init__(self):
        super().__init__(in_channels=3, mode='shared')
        width = 48
        self.temporal = nn.GRU(width, width, num_layers=2, bidirectional=True, batch_first=True)
        self.project = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, csi):
        if csi.ndim != 5 or tuple(csi.shape[1:]) != (50, 3, 114, 32):
            raise ValueError(f'Expected [B,50,3,114,32], got {tuple(csi.shape)}')
        batch, time = csi.shape[:2]
        tokens = self.encoder(csi.flatten(0, 1)).flatten(2).transpose(1, 2)
        keys = self.keys(tokens + self.positions)
        weights = (self.queries @ keys.transpose(1, 2) * keys.shape[-1] ** -0.5).softmax(-1)
        reference, joints = readout_features(self.values(tokens), weights, self.mode)
        slots = torch.cat((reference, joints), dim=1).reshape(batch, time, 18, 48)
        slots = slots.transpose(1, 2).reshape(batch * 18, time, 48)
        # Keep the recurrent state in FP32 even when the spatial encoder uses AMP.
        with torch.autocast(device_type=csi.device.type, enabled=False):
            slots = slots.float() if slots.dtype in (torch.float16, torch.bfloat16) else slots
            context, _ = self.temporal(slots.contiguous())
            slots = self.norm(slots + self.project(context))
        slots = slots.reshape(batch, 18, time, 48).transpose(1, 2)
        shape = self.configuration(slots[:, :, 1:] + self.joint_id)
        shape = shape - shape.mean(dim=2, keepdim=True)
        output = self.mean_pose + self.centroid(slots[:, :, :1]) + shape
        return torch.cat((torch.zeros_like(output[:, :, :1]), output[:, :, 1:]), dim=2)
