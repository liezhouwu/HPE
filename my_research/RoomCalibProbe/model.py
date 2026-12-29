"""Step 13 pose manifold and adapter, with a joint root-displacement head."""
import copy
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from my_method.SSMTTAScreen.model import BasisAdapter, CSIEncoder, PoseAE, bone_variance, pose_loss

ROOT_WEIGHT = .25


class RootHead(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 3))

    def forward(self, z):
        root = super().forward(z)
        return root - root.mean(dim=1, keepdim=True)


class RoomModel(nn.Module):
    def __init__(self, ae, csi, root):
        super().__init__()
        self.ae, self.csi, self.root = ae, csi, root
        self.adapter = BasisAdapter()

    def forward(self, x):
        z = self.adapter.adapt_latent(self.csi(self.adapter.adapt_input(x)))
        return torch.cat((self.ae.decode(z), self.root(z)), dim=-1), z


def joint_loss(pred, truth):
    return pose_loss(pred[..., :48], truth[..., :48]) + ROOT_WEIGHT * (pred[..., 48:] - truth[..., 48:]).norm(dim=-1).mean()


def calibrate_room(model, x, y, config):
    work = copy.deepcopy(model).eval().requires_grad_(False)
    for param in work.parameters():
        param.grad = None
    work.adapter.requires_grad_(True)
    opt = torch.optim.AdamW(work.adapter.parameters(), lr=config['lr'], weight_decay=0.)
    for _ in range(config['steps']):
        opt.zero_grad(set_to_none=True)
        pred, _ = work(x)
        loss = joint_loss(pred, y) + config['reg'] * work.adapter.penalty()
        loss.backward()
        nn.utils.clip_grad_norm_(work.adapter.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    return work.requires_grad_(False)
