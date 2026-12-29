"""Step 20c-2 Arm 2 recipe with explicit, unsupervised integer targets."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression

from gt_manifold_cluster import geometric_median, soft_targets
from p2_io import BACKBONE, K, historical_module

BACKBONE_MODULE=historical_module('p2_freqtime_backbone',BACKBONE)
GRID=((.001,.2,1.),(.01,.4,1.),(.001,.2,3.),(.01,.4,3.))
C_GRID=(.003,.01,.03,.1,.3,1.)
EPOCHS, BATCH = 80, 32
FLOOR=-10000.


def build(dropout):
    net=BACKBONE_MODULE.make_model('freqtime_mix',dropout)
    assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in net.modules())
    return net


def configure(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False


def augment(x,rng):
    b,channels,f,t=x.shape; device=x.device
    def uniform(shape): return torch.rand(shape,device=device,generator=rng)
    def band(n,cap):
        width=torch.randint(1,cap+1,(b,1),device=device,generator=rng)
        start=(uniform((b,1))*(n-width+1)).long()
        positions=torch.arange(n,device=device)[None,:]
        return (positions>=start)&(positions<start+width)
    mask=(band(f,4)[:,None,:,None]|band(t,8)[:,None,None,:]) & (uniform((b,1,1,1))<.5)
    scale=torch.randn((b,channels,1,1),device=device,generator=rng)*.1
    scale=torch.where(uniform((b,1,1,1))<.5,scale.exp(),1.)
    return (x*scale).masked_fill(mask,0.)


def loss_terms(z,ids,q,const_rel,rel_bank,yz_bank,rel_gt,yz_gt):
    """Identical Arm 2 objective; relative tensors and root-YZ are in meters."""
    logp=F.log_softmax(z,dim=1); p=logp.exp()
    conf=(1+(p*logp).sum(1)/np.log(K)).clamp(0.,1.)
    w=conf[:,None,None]
    pred=(1-w)*const_rel+w*torch.einsum('bk,kjd->bjd',p,rel_bank)
    rel=((pred[:,None]-rel_gt).square().sum(-1)+1e-8).sqrt().sum(-1).mean()/17.
    yz=((conf[:,None]*(p@yz_bank)-yz_gt).square().sum(-1)+1e-8).sqrt().mean()
    return -(q[ids]*logp).sum(1).mean(),rel,yz,conf


def train_geometry(gt,ids,persons,bank):
    root=gt[:,:,0].mean(1)/1000.
    centered=np.stack([a-root[persons==s].mean(0) for a,s in zip(root,persons)])
    yz=centered[:,1:]
    yz_bank=np.zeros((K,2))
    for c in np.flatnonzero(bank.present): yz_bank[c]=geometric_median(yz[ids==c])
    return soft_targets(bank.distance),bank.const_rel[1:]/1000.,bank.rel[:,1:]/1000.,yz_bank,(gt[:,:,1:]-gt[:,:,:1])/1000.,yz


def fit_neural(x,cluster_ids,room_ids,geometry,present,params,seed,epochs,device,tag):
    """Fit using only the provided source records; no held tensor or label input."""
    start=perf_counter(); wd,drop,weight=params; assert params in GRID
    random.seed(seed); torch.manual_seed(seed)
    rng=torch.Generator(device=device).manual_seed(seed)
    net=build(drop).to(device,memory_format=torch.channels_last)
    mu=x.mean((0,3),dtype=np.float64)[...,None].astype(np.float32)
    sd=x.std((0,3),dtype=np.float64)[...,None].clip(min=1e-6).astype(np.float32)
    to=lambda a:torch.as_tensor(a,device=device)
    xx,yy,rr=to((x-mu)/sd),to(cluster_ids),to(room_ids)
    q,const,bank,yz_bank,rel,yz=(to(np.ascontiguousarray(v,dtype=np.float32)) for v in geometry)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=wd)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
    net.train(); hist=[]
    for ep in range(1,epochs+1):
        sums=[]
        for rows in torch.randperm(len(xx),device=device,generator=rng).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            z=net(augment(xx[rows],rng).contiguous(memory_format=torch.channels_last),rr[rows])
            ce,re,rt,c=loss_terms(z,yy[rows],q,const,bank,yz_bank,rel[rows],yz[rows])
            loss=ce+weight*(10*re+5*rt)
            loss.backward(); optimizer.step()
            sums.append(torch.stack((loss,ce,re,rt,c.mean())).detach()*len(rows))
        scheduler.step()
        vals=(torch.stack(sums).sum(0)/len(xx)).tolist(); assert np.isfinite(vals).all()
        hist.append(dict(zip(('loss','geo_ce','rel_m','root_yz_m','mean_conf'),vals)))
        if ep==epochs or ep%10==0: print(f'{tag}: {ep}/{epochs} loss={vals[0]:.5f}',flush=True)
    return (net.eval(),mu,sd,present.copy()),dict(seconds=perf_counter()-start,epochs=hist)


@torch.inference_mode()
def neural_logits(fitted,x):
    net,mu,sd,present=fitted; assert not net.training
    tx=torch.as_tensor((x-mu)/sd,device=next(net.parameters()).device)
    z=np.concatenate([net(b.contiguous(memory_format=torch.channels_last)).cpu().numpy() for b in tx.split(BATCH)]).astype(np.float64)
    z[:,~present]=FLOOR; assert np.isfinite(z).all()
    return z


def fit_linear(x,cluster_ids,c):
    mean=x.mean(0); std=x.std(0).clip(min=1e-6)
    present=np.unique(cluster_ids)
    clf=None if len(present)==1 else LogisticRegression(C=c,solver='lbfgs',max_iter=1000,random_state=42).fit((x-mean)/std,cluster_ids)
    return mean,std,present,clf


def linear_logits(fitted,x):
    mean,std,present,clf=fitted
    z=np.full((len(x),K),FLOOR)
    if clf is None: z[:,present]=0.
    else:
        standardized=(x-mean)/std
        z[:,present]=clf.decision_function(standardized) if len(present)>2 else clf.predict_log_proba(standardized)
    assert np.isfinite(z).all()
    return z
