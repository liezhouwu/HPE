"""Training views and fixed-budget Stage 2A fitting routines."""
from itertools import product
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from neural import DualStream, LowDoF, flip, loss

A_NAMES = ('A1_K9_DynOnly','A1_K9_DynOnly_Mean','A2_K9_DualStream','A3_K9_DualStream_ResV2')
B_NAMES = ('B1_K1_Adapter_RelOnly','B2_K1_Adapter_Joint')
A_EPOCHS, PRE_EPOCHS = 45,50
BASE_CAPS = (.15,.08)
CAPS = ((.10,.05),(.15,.08))
GRID = tuple(product((.0003,.001),(15,30),(.01,.05),CAPS))
BATCH = 27


class SubjectFeatures:
    def __init__(self,dyn,spa,allowed):
        self.dyn,self.spa = dyn,spa
        self.allowed = frozenset(map(int,allowed))
        if not self.allowed or not self.allowed.issubset(range(30)):
            raise ValueError('Invalid subject allowlist')

    def one(self,subject):
        if subject not in self.allowed:
            raise ValueError(f'Subject outside active set {subject}')
        return self.dyn[subject],self.spa[subject]

    def many(self,subjects):
        if not len(subjects) or not set(subjects).issubset(self.allowed) or len(set(subjects))!=len(subjects):
            raise ValueError('Invalid fitting subjects')
        return tuple(torch.cat(t) for t in zip(*(self.one(i) for i in subjects)))

    def scaler(self,subjects,channels=3):
        dyn,spa = self.many(subjects)
        if channels==1:
            dyn = dyn.mean(-2,keepdim=True)
        # A common frequency scale preserves the physical sign-flip operation.
        dmean,dstd = dyn.mean((0,1,3),keepdim=True),dyn.std((0,1,3),correction=0,keepdim=True)
        smean,sstd = spa.mean((0,1),keepdim=True),spa.std((0,1),correction=0,keepdim=True)
        def normalize(features):
            x_d,x_s = features
            if channels==1:
                x_d = x_d.mean(-2,keepdim=True)
            return (x_d-dmean)/dstd.clamp_min(1.e-6),(x_s-smean)/sstd.clamp_min(1.e-6)
        return normalize


def augment(x,generator):
    b,t,c,f = x.shape
    rand = lambda shape:torch.rand(shape,device=x.device,generator=generator)
    x = torch.where(rand((b,1,1,1))<.5,flip(x),x)
    center = (f-1)/2
    coordinate = (torch.arange(f,device=x.device)-center)[None,:]
    scale = .9+.2*rand((b,1))
    grid = (coordinate/scale+center).clamp(0,f-1)
    left = grid.long()
    right = (left+1).clamp_max(f-1)
    wt = (grid-left)[:,None,None,:]
    first = x.gather(-1,left[:,None,None,:].expand_as(x))
    second = x.gather(-1,right[:,None,None,:].expand_as(x))
    return first+(second-first)*wt+.025*torch.randn(x.shape,device=x.device,generator=generator)


class Timing:
    def __init__(self,device):
        self.device = device
        self.seconds,self.steps,self.calls = {},{},{}

    def done(self,phase,tick,steps=0,count=1):
        if self.device.type=='cuda':
            torch.cuda.synchronize(self.device)
        self.seconds[phase] = self.seconds.get(phase,0)+perf_counter()-tick
        self.steps[phase] = self.steps.get(phase,0)+steps
        self.calls[phase] = self.calls.get(phase,0)+count


def fixed_fit(model,features,basis,bases,target,epochs,lr,wd,timing,phase,*,seed=42,pretrain=False,adapter=False):
    start = perf_counter()
    device = target.device
    rng = torch.Generator(device=device).manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=lr,weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    dyn,spa = features
    root,rel = bases
    labels = torch.arange(27,device=device).repeat(len(target)//27)
    assert target.shape[0] == len(labels) and epochs > 0
    if phase=='shuffle_adapt':
        labels = labels[torch.randperm(len(labels),device=device,generator=rng)]
    model.train()
    steps = 0
    for _ in range(epochs):
        for idx in torch.randperm(len(target),device=device,generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            x = augment(dyn[idx],rng) if pretrain else dyn[idx]
            output = model(x,spa[idx],basis,root[idx],rel[idx])
            value = loss(output,target[idx],labels[idx])
            if adapter:
                # Anchor FiLM and both residual output layers at exact zero.
                l2 = [p.square().mean() for n,p in model.named_parameters() if p.requires_grad and
                      ('_gamma' in n or '_beta' in n or '_adapter.2.' in n)]
                value = value+.10*torch.stack(l2).sum()
            value.backward()
            torch.nn.utils.clip_grad_norm_(params,5.)
            opt.step()
            steps += 1
        scheduler.step()
    if not bool(value.isfinite()):
        raise FloatingPointError(f'Nonfinite loss: {phase}')
    timing.done(phase,start,steps)
    return model.eval()


@torch.inference_mode()
def infer(model,feature,basis,bases,control='clean'):
    dyn,spa = feature
    if control=='doppler_flip':
        dyn = flip(dyn)
    if control=='frame_shuffle':
        rng = torch.Generator(device=dyn.device).manual_seed(42)
        order = torch.rand(dyn.shape[:2],generator=rng,device=dyn.device).argsort(1)
        rows = torch.arange(len(dyn),device=dyn.device)[:,None]
        dyn,spa = dyn[rows,order],spa[rows,order]
    return model(dyn,spa,basis,*bases)[:2]


def identifier(device,spatial=True,channels=3):
    torch.manual_seed(42)
    return DualStream(spatial=spatial,channels=channels).to(device)


def adapter_for(backbone,joint,caps,device):
    torch.manual_seed(143)
    return LowDoF(backbone,joint,caps).to(device)
