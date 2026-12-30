"""TopoDynNet and the action-blind fitting interface."""
from dataclasses import dataclass
from time import perf_counter

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from core import OFFSET
from features import SHAPES
from frozen_math import geomed

ARMS = ('full_topo_dyn', 'amp_topo_dyn', 'spec_only_no_S', 'no_topo_loss',
        'lag0_misaligned', 'no_gate_coupled')
BONES = ((0,1),(1,2),(2,3),(0,4),(4,5),(5,6),(0,7),(7,8),(8,9),(9,10),
         (8,11),(11,12),(12,13),(8,14),(14,15),(15,16))
BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
            nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d, nn.SyncBatchNorm)


class Clips:
    """Dense tensors indexed by opaque integer positions, with no clip metadata."""
    def __init__(self, packs, device):
        self.data = {name: torch.as_tensor(np.stack([p[name] for p in packs]), device=device)
                     for name in SHAPES}
        self.device = device
        self.offset = torch.as_tensor(OFFSET, device=device)
        self.z_mask = torch.triu(self.offset >= 2)
        self.frame_mask = self.offset >= 5
        self.lag_index = torch.arange(49, device=device)[None, :].expand(35, -1)
        self.lags = torch.arange(1, 36, device=device)[:, None]

    def bytes(self):
        return sum(x.numel()*x.element_size() for x in self.data.values())

    def physical(self, index, arm, permutation=None):
        suff = '0' if arm == 'lag0_misaligned' else 'm4'
        signal = 'amp' if arm == 'amp_topo_dyn' else 'conj'
        spec = torch.cat([self.data[f'spec_{n}_{signal}_{suff}'][index] for n in (32, 128)], -1)
        ss = None
        if arm != 'spec_only_no_S':
            names = ('amp_db', 'amp_db') if signal == 'amp' else ('dyn_cir', 'unit_full')
            ss = torch.stack([self.data[f'S_{name}_{suff}'][index] for name in names], 1)
        if permutation is not None:
            spec = spec.index_select(1, permutation)
            if ss is not None:
                ss = ss.index_select(2, permutation).index_select(3, permutation)
        return spec, ss

    def prof(self, ss):
        # Safe indices for the masked tail, and no per-clip affine transform.
        j = self.lag_index + self.lags
        val = ss[..., self.lag_index, j.clamp_max(49)]
        return ((val*(j < 50)).sum(-1) / (50-self.lags[:, 0])).flatten(1)

    def inputs(self, index, arm, scaler, permutation=None):
        spec, ss = self.physical(index, arm, permutation)
        x = (spec - scaler.spec_mean)/scaler.spec_std
        distance = (self.offset.float()/49).expand(len(spec), -1, -1)[..., None]
        if ss is None:
            z = x.new_zeros(len(x), 50, 50, 4)
            return x, torch.cat((z, distance), -1), x.new_empty(len(x), 0)
        mean = (ss*self.frame_mask).sum(-1) / self.frame_mask.sum(-1)
        var = ((ss-mean[...,None]).square()*self.frame_mask).sum(-1) / self.frame_mask.sum(-1)
        stats = torch.stack((mean, var.sqrt()), -1).transpose(1, 2).flatten(2)
        upper = ss[..., self.z_mask]
        z = (ss - upper.mean(-1)[..., None, None]) / upper.std(-1, correction=0).clamp_min(1e-6)[..., None, None]
        z = z.masked_fill(self.offset==0, 0.)
        pair = torch.stack((ss[:,0], z[:,0], ss[:,1], z[:,1]), -1)
        g = (self.prof(ss) - scaler.prof_mean)/scaler.prof_std
        return torch.cat((x, stats), -1), torch.cat((pair, distance), -1), g


@dataclass
class Scaler:
    spec_mean: torch.Tensor
    spec_std: torch.Tensor
    prof_mean: torch.Tensor | None
    prof_std: torch.Tensor | None


@torch.no_grad()
def fit_scaler(clips, train_index, arm):
    spec, ss = clips.physical(train_index, arm)
    mean, std = spec.mean((0,1)), spec.std((0,1), correction=0).clamp_min(1e-6)
    if ss is None:
        return Scaler(mean, std, None, None)
    prof = clips.prof(ss)
    return Scaler(mean, std, prof.mean(0), prof.std(0, correction=0).clamp_min(1e-6))


def check_no_norm(model):
    if any(isinstance(m, BN_TYPES) for m in model.modules()):
        raise AssertionError('BatchNorm/InstanceNorm module detected')


class TopoBlock(nn.Module):
    def __init__(self, d=64, heads=4):
        super().__init__()
        self.heads, self.dim = heads, d//heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.bias = nn.Sequential(nn.Linear(5,16), nn.GELU(), nn.Linear(16,heads))
        self.out = nn.Linear(d,d)
        self.drop = nn.Dropout(.1)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,2*d), nn.GELU(), nn.Dropout(.1), nn.Linear(2*d,d))

    def forward(self, x, pairs):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b,t,3,self.heads,self.dim).permute(2,0,3,1,4).unbind(0)
        bias = self.bias(pairs).permute(0,3,1,2)
        logits = (q @ k.transpose(-2,-1)) * (self.dim**-.5) + bias
        z = (self.drop(logits.softmax(-1)) @ v).transpose(1,2).reshape(b,t,d)
        x = x + self.drop(self.out(z))
        return x + self.drop(self.ff(x))


class TopoDynNet(nn.Module):
    def __init__(self, arm='full_topo_dyn'):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.coupled = arm == 'no_gate_coupled'
        xdim, gdim, d = (36, 0, 64) if arm == 'spec_only_no_S' else (40, 70, 64)
        self.proj = nn.Sequential(nn.Linear(xdim,d), nn.GELU())
        self.conv = nn.Sequential(nn.Conv1d(d,d,5,padding=2,groups=d), nn.Conv1d(d,d,1))
        self.norm = nn.LayerNorm(d)
        k = torch.arange(50)[:,None] * torch.exp(torch.arange(0,d,2)*(-math.log(10000.)/d))
        self.register_buffer('pe', torch.stack((k.sin(),k.cos()),-1).flatten(1))
        self.register_buffer('pelvis_mask', torch.tensor([0.]+[1.]*16)[:,None])
        self.blocks = nn.ModuleList([TopoBlock(d) for _ in range(2)])
        self.dynamic = nn.Sequential(nn.Linear(d,d), nn.GELU(), nn.Linear(d,51))
        if not self.coupled:
            self.static = nn.Sequential(nn.Linear(2*d+gdim,d), nn.GELU(), nn.Linear(d,51))
            self.gate = nn.Sequential(nn.Linear(2*d+gdim,32), nn.GELU(), nn.Linear(32,1), nn.Sigmoid())
        check_no_norm(self)

    def forward(self, x, pairs, g, mu_train):
        h = self.norm(self.conv(self.proj(x).transpose(1,2)).transpose(1,2)) + self.pe
        for layer in self.blocks:
            h = layer(h, pairs)
        d = self.dynamic(h).reshape(-1,50,17,3) * self.pelvis_mask
        if self.coupled:
            return (mu_train + d)*self.pelvis_mask, d, None
        stats = torch.cat((h.mean(1),h.std(1,correction=0),g), -1)
        mu = (mu_train + self.static(stats).reshape(-1,17,3)) * self.pelvis_mask
        d = d - d.mean(1, keepdim=True)
        gate = self.gate(stats).flatten()
        return mu[:, None] + gate[:,None,None,None]*d, d, gate


class Objective(nn.Module):
    def __init__(self, arm):
        super().__init__()
        i, j = np.triu_indices(50,k=2)
        self.register_buffer('row', torch.as_tensor(i))
        self.register_buffer('col', torch.as_tensor(j))
        self.register_buffer('edges', torch.tensor(BONES))
        self.topo = arm not in ('no_topo_loss','spec_only_no_S')
        self.vel = arm != 'no_topo_loss'

    def lengths(self, x):
        return torch.linalg.vector_norm(x[..., self.edges[:,0], :] - x[..., self.edges[:,1], :], dim=-1)

    def graph(self, x):
        return -torch.linalg.vector_norm(x[:,self.row]-x[:,self.col],dim=-1).mean(-1)

    def speed(self, x):
        return torch.linalg.vector_norm(x.diff(dim=1).flatten(2), dim=-1) / math.sqrt(17)

    def parts(self, pred, gt):
        # Inputs are already meters in the training domain.
        pose = ((pred-gt).square().sum(-1)+1e-8).sqrt().mean()
        bone = F.smooth_l1_loss(self.lengths(pred), self.lengths(gt))
        topo = vel = pred.new_zeros(())
        if self.topo:
            u,v = self.graph(pred),self.graph(gt)
            u,v = u-u.mean(-1,keepdim=True),v-v.mean(-1,keepdim=True)
            valid = torch.linalg.vector_norm(v, dim=-1) > .01 * math.sqrt(v.size(1))
            denom = torch.linalg.vector_norm(u, dim=-1)*torch.linalg.vector_norm(v, dim=-1)
            residual = 1. - (u*v).sum(-1)/(denom+1e-6)
            topo = (residual*valid).sum()/valid.sum().clamp_min(1)
        if self.vel:
            vel = F.smooth_l1_loss(self.speed(pred),self.speed(gt))
        return pose,bone,topo,vel

    def forward(self, pred, gt):
        pose,bone,topo,vel = self.parts(pred, gt)
        return pose + .25*bone + .15*topo + .15*vel


def train_median(clips, train_index):
    gt_mm = clips.data['gt_rel_50'][train_index].detach().cpu().numpy().reshape(-1,17,3)
    center_mm = geomed(gt_mm)
    center_mm[0] = 0.
    return torch.as_tensor(center_mm/1000., dtype=torch.float32, device=clips.device)


def fit(clips, train_index, arm, seed, epochs, average, mu_train, scaler, check):
    """Fixed epoch count, trained on poses only; no test indices or metadata accepted."""
    torch.manual_seed(seed)
    order = torch.Generator(device='cpu').manual_seed(seed)
    model = TopoDynNet(arm).to(clips.device)
    objective = Objective(arm).to(clips.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2,
                            fused=(clips.device.type=='cuda'))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    snapshot = None
    times = []
    for ep in range(epochs):
        t = perf_counter()
        for ids in train_index[torch.randperm(len(train_index), generator=order).to(clips.device)].split(32):
            check()
            x, pairs, g = clips.inputs(ids, arm, scaler)
            pred,_,_ = model(x, pairs, g, mu_train)
            loss = objective(pred, clips.data['gt_rel_50'][ids]/1000.)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        schedule.step()
        if ep >= epochs-average:
            vals = dict(model.named_parameters())
            with torch.no_grad():
                if snapshot is None:
                    snapshot = {n: p.detach().clone() for n,p in vals.items()}
                else:
                    for n,p in vals.items():
                        snapshot[n].add_(p.detach())
        if clips.device.type=='cuda':
            torch.cuda.synchronize(clips.device)
        times.append(perf_counter()-t)
    with torch.no_grad():
        for n,p in model.named_parameters():
            p.copy_(snapshot[n]/average)
    return model.eval(), times


@torch.inference_mode()
def predict(model, clips, index, arm, mu, scaler, permutation, check):
    poses, gates = [], []
    for ids in index.split(32):
        check()
        out,_,gate = model(*clips.inputs(ids,arm,scaler,permutation),mu)
        poses.append(out.cpu().numpy()*1000.)
        if gate is not None:
            gates.append(gate.cpu().numpy())
    preds = np.concatenate(poses)
    gate_values = np.concatenate(gates) if gates else None
    if not np.isfinite(preds).all() or (gate_values is not None and not np.isfinite(gate_values).all()):
        raise FloatingPointError(f'Nonfinite predictions: {arm}')
    return preds, gate_values
