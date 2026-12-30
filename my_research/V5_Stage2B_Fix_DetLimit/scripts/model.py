"""Action-blind Stage 2B Fix encoder, fold fits and losses."""
from dataclasses import dataclass
from time import perf_counter
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from core import OFFSET, REQUIRED
from primitives import BONES, TopoBlock, check_no_norm, geomed

MAIN, DIST, PROTO, SPEC, AMP = ARMS = ('coupled_notopo','coupled_dist_l1','coupled_proto_convex',
                                       'coupled_spec_only','coupled_amp_only')


@dataclass
class Scale:
    mean: torch.Tensor
    std: torch.Tensor


class Clips:
    def __init__(self,packs,device):
        self.data = {k:torch.as_tensor(np.stack([p[k] for p in packs]),device=device) for k in REQUIRED}
        self.device = device
        self.offset = torch.as_tensor(OFFSET,device=device)
        self.z_mask = torch.triu(self.offset >= 2)
        self.frame_mask = self.offset >= 5
        self.frame_count = self.frame_mask.sum(-1)
        self.distance = self.offset.float()/49.

    def physical(self,index,arm,permutation=None):
        signal = 'amp' if arm==AMP else 'conj'
        spec = torch.cat(tuple(self.data[f'spec_{width}_{signal}_m4'][index] for width in (32,128)),-1)
        if arm==SPEC:
            ss = None
        elif arm==AMP:
            amp = self.data['S_amp_db_m4'][index]
            ss = amp[:,None].expand(-1,2,-1,-1)
        else:
            ss = torch.stack(tuple(self.data[k][index] for k in ('S_dyn_cir_m4','S_unit_full_m4')),1)
        if permutation is not None:
            spec = spec.index_select(1,permutation)
            if ss is not None:
                ss = ss.index_select(2,permutation).index_select(3,permutation)
        return spec,ss

    def inputs(self,index,arm,scale,permutation=None):
        spec,ss = self.physical(index,arm,permutation)
        x = (spec-scale.mean)/scale.std
        distance = self.distance.expand(len(spec),-1,-1)[...,None]
        if ss is None:
            return x,distance
        mean = (ss*self.frame_mask).sum(-1)/self.frame_count
        var = ((ss-mean[...,None]).square()*self.frame_mask).sum(-1)/self.frame_count
        stats = torch.stack((mean,var.sqrt()),-1).transpose(1,2).flatten(2)
        tri = ss[...,self.z_mask]
        z = (ss-tri.mean(-1)[...,None,None])/tri.std(-1,correction=0).clamp_min(1e-6)[...,None,None]
        z = z.masked_fill(self.offset==0,0.)
        pair = torch.stack((ss[:,0],z[:,0],ss[:,1],z[:,1]),-1)
        return torch.cat((x,stats),-1),torch.cat((pair,distance),-1)


@torch.no_grad()
def fit_scale(clips,train_index,arm):
    signal = 'amp' if arm==AMP else 'conj'
    spec = torch.cat(tuple(clips.data[f'spec_{w}_{signal}_m4'][train_index] for w in (32,128)),-1)
    return Scale(spec.mean((0,1)),spec.std((0,1),correction=0).clamp_min(1e-6))


def centers(poses):
    """Clipwise, jointwise geometric median across 50 frames; bounded work arrays."""
    return np.concatenate([geomed(x.transpose(1,0,2,3)) for x in
                           np.array_split(poses,(len(poses)+31)//32)])


def fold_targets(clips,train_index):
    return clips.data['gt_rel_50'][train_index].detach().cpu().numpy()


def train_anchor(targets,device):
    center = geomed(targets.reshape(-1,17,3))
    center[0] = 0.
    return torch.as_tensor(center/1000.,dtype=torch.float32,device=device)


def fit_prototypes(clip_centers_mm,seed,device):
    n = len(clip_centers_mm)
    k = 16 if n>=16 else min(16,max(4,n//4))
    if n < k:
        raise ValueError(f'K-means needs at least {k} train clips; got {n}')
    with threadpool_limits(limits=1):
        assignments = KMeans(n_clusters=k,random_state=seed,n_init=10).fit_predict(clip_centers_mm.reshape(n,51))
    counts = np.bincount(assignments,minlength=k)
    if not np.all(counts):
        raise ValueError(f'Unsupervised K-means returned an empty training cluster: {counts.tolist()}')
    proto = np.stack([geomed(clip_centers_mm[assignments==i]) for i in range(k)])
    proto[:,0] = 0.
    return torch.as_tensor(proto/1000.,dtype=torch.float32,device=device),counts.tolist()


class Decoder(nn.Module):
    def __init__(self,arm,prototypes=None):
        super().__init__()
        if arm not in ARMS or (arm==PROTO) != (prototypes is not None):
            raise ValueError(f'Invalid decoder configuration: {arm}')
        d = 64
        self.proj = nn.Sequential(nn.Linear(36 if arm==SPEC else 40,d),nn.GELU())
        self.conv = nn.Sequential(nn.Conv1d(d,d,5,padding=2,groups=d),nn.Conv1d(d,d,1))
        self.norm = nn.LayerNorm(d)
        k = torch.arange(50)[:,None] * torch.exp(torch.arange(0,d,2)*(-math.log(10000.)/d))
        self.register_buffer('pe',torch.stack((k.sin(),k.cos()),-1).flatten(1))
        self.register_buffer('pelvis_mask',torch.tensor([0.]+[1.]*16)[:,None])
        self.blocks = nn.ModuleList([TopoBlock(d,pair_dim=1 if arm==SPEC else 5) for _ in range(2)])
        self.dynamic = nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,51))
        self.register_buffer('prototypes',None if prototypes is None else prototypes.detach().clone())
        if prototypes is not None:
            self.weights = nn.Linear(d,len(prototypes))
            nn.init.normal_(self.weights.weight,std=.01)
            nn.init.zeros_(self.weights.bias)
        check_no_norm(self)

    def forward(self,x,pairs,mu_train):
        h = self.norm(self.conv(self.proj(x).transpose(1,2)).transpose(1,2)) + self.pe
        for layer in self.blocks:
            h = layer(h,pairs)
        d = self.dynamic(h).reshape(-1,50,17,3)*self.pelvis_mask
        if self.prototypes is None:
            return (mu_train+d)*self.pelvis_mask,d,None
        w = self.weights(h.mean(1)).softmax(-1)
        mu = (w @ self.prototypes.flatten(1)).reshape(-1,17,3)
        d = d-d.mean(1,keepdim=True)
        return (mu[:,None]+d)*self.pelvis_mask,d,w


class Objective(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.register_buffer('edges',torch.tensor(BONES))
        self.distance_loss = arm==DIST
        if self.distance_loss:
            u,v=torch.triu_indices(50,50,offset=2)
            self.register_buffer('u',u); self.register_buffer('v',v)

    def lengths(self,x):
        return torch.linalg.vector_norm(x[...,self.edges[:,0],:]-x[...,self.edges[:,1],:],dim=-1)

    def speed(self,x):
        return torch.linalg.vector_norm(x.diff(dim=1).flatten(2),dim=-1)/math.sqrt(17.)

    def distances(self,x):
        return torch.linalg.vector_norm(x[:,self.u,1:]-x[:,self.v,1:],dim=-1).mean(-1)

    def dist_term(self,pred,gt):
        return F.smooth_l1_loss(self.distances(pred),self.distances(gt),beta=.02)

    def forward(self,pred,gt):
        pose = ((pred-gt).square().sum(-1)+1e-8).sqrt().mean()
        bone = F.smooth_l1_loss(self.lengths(pred),self.lengths(gt))
        vel = F.smooth_l1_loss(self.speed(pred),self.speed(gt))
        loss = pose+.25*bone+.15*vel
        return loss+.15*self.dist_term(pred,gt) if self.distance_loss else loss


class WeightAverage:
    def __init__(self):
        self.total = {}
        self.count = 0

    @torch.no_grad()
    def add(self,model):
        for n,p in model.named_parameters():
            if self.count==0:
                self.total[n] = p.detach().clone()
            else:
                self.total[n].add_(p.detach())
        self.count += 1

    @torch.no_grad()
    def apply(self,model):
        if not self.count:
            raise ValueError('No parameters accumulated for SWA')
        for n,p in model.named_parameters():
            p.copy_(self.total[n]/self.count)


def fit(clips,train_index,arm,seed,epochs,average,mu,scale,prototypes,check):
    """No test index, action IDs, or other metadata are accepted here."""
    if not 0<average<=epochs:
        raise ValueError('Invalid SWA epoch count')
    torch.manual_seed(seed)
    order = torch.Generator(device='cpu').manual_seed(seed)
    net = Decoder(arm,prototypes).to(clips.device)
    obj = Objective(arm).to(clips.device)
    opt = torch.optim.AdamW(net.parameters(),lr=1.5e-3,weight_decay=.02,fused=clips.device.type=='cuda')
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-5)
    swa = WeightAverage()
    durations = []
    for epoch in range(epochs):
        start = perf_counter()
        shuffled = train_index[torch.randperm(len(train_index),generator=order).to(clips.device)]
        for idx in shuffled.split(32):
            check()
            out,_,_ = net(*clips.inputs(idx,arm,scale),mu)
            loss = obj(out,clips.data['gt_rel_50'][idx]/1000.)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at {arm}, seed={seed}, epoch={epoch+1}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        sched.step()
        if epoch>=epochs-average:
            swa.add(net)
        if clips.device.type=='cuda':
            torch.cuda.synchronize(clips.device)
        durations.append(perf_counter()-start)
    swa.apply(net)
    return net.eval(),durations


@torch.inference_mode()
def predict(net,clips,indices,arm,scale,mu,perm,check):
    poses,weights = [],[]
    for idx in indices.split(32):
        check()
        pose,_,w = net(*clips.inputs(idx,arm,scale,perm),mu)
        poses.append(pose.cpu().numpy()*1000.)
        if w is not None:
            weights.append(w.cpu().numpy())
    pose,w = np.concatenate(poses),np.concatenate(weights) if weights else None
    if not np.isfinite(pose).all() or (w is not None and not np.isfinite(w).all()):
        raise FloatingPointError(f'Nonfinite predictions or weights: {arm}')
    return pose,w
