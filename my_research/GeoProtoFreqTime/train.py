"""Unchanged Step 20c-1 backbone/recipe with Step 20c-2 supervision."""
import os
import random

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from protocol import C1, LABEL, ROOM_ID, VERSION, atomic, destination, load_module
from losses import loss_terms

BACKBONE = load_module('step20c1_backbone', C1/'models.py')
GRID = {'geo_softce': ((.001,.2,0.),(.01,.2,0.),(.01,.4,0.),(.05,.4,0.)),
        'geo_proto_e2e': ((.001,.2,1.),(.01,.4,1.),(.001,.2,3.),(.01,.4,3.))}
EPOCHS, BATCH = 80, 32


def model_for(dropout):
    return BACKBONE.make_model('freqtime_mix', dropout)


def augment(x, rng):
    b, channels, f, t = x.shape
    device = x.device
    def uniform(shape):
        return torch.rand(shape, device=device, generator=rng)
    def band(n, cap):
        width = torch.randint(1, cap+1, (b,1), device=device, generator=rng)
        start = (uniform((b,1))*(n-width+1)).long()
        positions = torch.arange(n, device=device)[None,:]
        return (positions>=start)&(positions<start+width)
    mask = (band(f,4)[:,None,:,None]|band(t,8)[:,None,None,:]) & (uniform((b,1,1,1))<.5)
    scale = torch.randn((b,channels,1,1), device=device, generator=rng)*.1
    scale = torch.where(uniform((b,1,1,1))<.5,scale.exp(),1.)
    return (x*scale).masked_fill(mask,0.)


def configure(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False


def fit(x,rows,geo,arm,params,seed,epochs,device,path,stop_after=None):
    start=perf_counter()
    wd,drop,weight=params
    if params not in GRID[arm]:
        raise ValueError('Configuration outside the registered grid')
    random.seed(seed); torch.manual_seed(seed)
    rng=torch.Generator(device=device).manual_seed(seed)
    net=model_for(drop).to(device,memory_format=torch.channels_last)
    src=x[rows]
    mu=src.mean((0,3),dtype=np.float64)[...,None].astype(np.float32)
    sd=src.std((0,3),dtype=np.float64)[...,None].clip(min=1e-6).astype(np.float32)
    to=lambda a:torch.as_tensor(a,device=device)
    xx,yy,rooms=to((src-mu)/sd),to(LABEL[rows]),to(ROOM_ID[rows])
    Q=to(geo.Q.astype(np.float32))
    if weight:
        const,bank,rb,rel,yz=(to(np.asarray(v,dtype=np.float32)) for v in
                             (geo.const_rel,geo.rel_bank,geo.root_bank_yz,geo.target_rel,geo.target_root_yz.copy()))
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=wd)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    recipe=dict(version=VERSION,arm=arm,params=params,rows=rows.tolist(),seed=seed,epochs=epochs,device=str(device))
    done,elapsed,history=0,0.,[]
    if destination(path).exists():
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['recipe']!=recipe or not 0<=state['done']<=epochs or len(state['history'])!=state['done']:
            raise ValueError(f'Checkpoint recipe mismatch: {path}')
        net.load_state_dict(state['model']); opt.load_state_dict(state['opt']); lr.load_state_dict(state['lr'])
        rng.set_state(state['rng']); torch.set_rng_state(state['cpu_rng']); random.setstate(state['py_rng'])
        if device.type=='cuda': torch.cuda.set_rng_state(state['cuda_rng'],device)
        done,elapsed,history=state['done'],state['elapsed'],state['history']
        print(f'Resume {path.stem}: {done}/{epochs}',flush=True)
    net.train()
    last=epochs if stop_after is None else min(stop_after,epochs)
    for ep in range(done+1,last+1):
        sums=[]
        for ids in torch.randperm(len(xx),device=device,generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            z=net(augment(xx[ids],rng).contiguous(memory_format=torch.channels_last),rooms[ids])
            if weight:
                ce,r,root,c=loss_terms(z,yy[ids],Q,const,bank,rb,rel[ids],yz[ids])
                loss=ce+weight*(10*r+5*root)
                row=(loss,ce,r,root,c.mean())
            else:
                loss=-(Q[yy[ids]]*F.log_softmax(z,dim=1)).sum(1).mean()
                row=(loss,)
            loss.backward(); opt.step()
            sums.append(torch.stack(row).detach()*len(ids))
        lr.step()
        values=(torch.stack(sums).sum(0)/len(xx)).tolist()
        if not np.isfinite(values).all(): raise FloatingPointError('Nonfinite loss')
        history.append(dict(zip(('loss','geo_ce','rel_m','root_yz_m','mean_conf'),values)))
        if ep==last or ep%10==0:
            print(f'{arm}/{path.stem}: {ep}/{epochs} loss={values[0]:.6f}',flush=True)
        state=dict(recipe=recipe,done=ep,elapsed=elapsed+perf_counter()-start,history=history,
                   model=net.state_dict(),opt=opt.state_dict(),lr=lr.state_dict(),rng=rng.get_state(),
                   cpu_rng=torch.get_rng_state(),py_rng=random.getstate(),
                   cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None)
        atomic(path,lambda f:torch.save(state,f))
    if device.type=='cuda': torch.cuda.synchronize(device)
    return (net.eval(),mu,sd),elapsed+perf_counter()-start


@torch.inference_mode()
def logits(trained,x):
    net,mu,sd=trained
    net.eval()
    tx=torch.as_tensor((x-mu)/sd,device=next(net.parameters()).device)
    z=np.concatenate([net(b.contiguous(memory_format=torch.channels_last)).cpu().numpy() for b in tx.split(BATCH)]).astype(np.float64)
    if not np.isfinite(z).all(): raise FloatingPointError('Nonfinite logits')
    return z
