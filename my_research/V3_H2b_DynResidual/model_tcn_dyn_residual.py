"""Conditioned BN-free dynamic residual decoder."""
import torch
from torch import nn
from torch.nn import functional as F

RESIDUAL_UNIT_MM = 100.0
PARENTS = (0,1,2,0,4,5,0,7,8,9,8,11,12,8,14,15)


def project(raw):
    return raw-raw.mean(dim=1,keepdim=True)


def pad_pelvis(delta):
    return torch.cat((torch.zeros_like(delta[:,:,:1]),delta),dim=2)


class TemporalBlock(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.depthwise = nn.Conv1d(48,48,3,padding=dilation,dilation=dilation,groups=48)
        self.pointwise = nn.Sequential(nn.Conv1d(48,144,1),nn.SiLU(),nn.Conv1d(144,48,1))
        self.norm = nn.LayerNorm(48)
        self.film = nn.Sequential(nn.Linear(27,48),nn.SiLU(),nn.Linear(48,96))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self,x,probs):
        h = self.depthwise(self.norm(x.transpose(1,2)).transpose(1,2))
        h = self.pointwise(h)
        if probs is not None:
            scale,shift = self.film(probs).chunk(2,dim=1)
            h = h*(1+scale[:,:,None])+shift[:,:,None]
        return x+h


class DynTCN(nn.Module):
    def __init__(self,conditioned=True):
        super().__init__()
        self.conditioned = conditioned
        self.project = nn.Conv1d(120,48,1)
        self.norm = nn.LayerNorm(48)
        self.dropout = nn.Dropout(.2)
        self.blocks = nn.ModuleList(TemporalBlock(d) for d in (1,2,4))
        self.output = nn.Conv1d(48,48,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.alpha_gate = nn.Parameter(torch.zeros(()))

    def forward(self,x,probs):
        h = self.dropout(F.silu(self.norm(self.project(x).transpose(1,2)))).transpose(1,2)
        for block in self.blocks:
            h = block(h,probs if self.conditioned else None)
        raw = self.output(h).transpose(1,2).float().reshape(len(x),x.shape[-1],16,3)
        # The zero-initialized head gives exact identity. A unit initial gain
        # lets the head learn on the first step while alpha learns a gain offset.
        return project(RESIDUAL_UNIT_MM * (1.0 + self.alpha_gate) * raw)


def objective(delta,base,gt):
    pred = base + pad_pelvis(delta)
    mpjpe = torch.linalg.vector_norm(pred-gt,dim=-1).mean()
    lengths = torch.linalg.vector_norm(pred[:,:,1:]-pred[:,:,list(PARENTS)],dim=-1)
    bone_var = lengths.div(RESIDUAL_UNIT_MM).var(dim=1,unbiased=False).mean()
    acceleration = delta[:,2:]-2*delta[:,1:-1]+delta[:,:-2]
    smooth = torch.linalg.vector_norm(acceleration,dim=-1).mean()
    # Pose and smoothness use the same 100 mm scale. Bone variance is dimensionless.
    return (mpjpe + .05*smooth)/RESIDUAL_UNIT_MM + .1*bone_var
