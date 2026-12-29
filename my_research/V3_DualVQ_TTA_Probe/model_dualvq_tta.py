"""BN-free dual EMA VQ with reconstruction-only test-time adaptation."""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

PARENTS = (0,1,2,0,4,5,0,7,8,9,8,11,12,8,14,15)


class TemporalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.depthwise = nn.Conv1d(128,128,3,padding=dilation,dilation=dilation,groups=128)
        self.mix = nn.Sequential(nn.Linear(128,256),nn.GELU(),nn.Linear(256,128))

    def forward(self,x):
        h = self.depthwise(self.norm(x).transpose(1,2)).transpose(1,2)
        return x+self.mix(h)


class SharedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(9,32,(3,6),stride=(1,4),padding=(1,0)),nn.GroupNorm(8,32),nn.GELU(),
            nn.Conv2d(32,64,(3,4),stride=(1,4),padding=(1,0)),nn.GroupNorm(8,64),nn.GELU(),
            nn.Conv2d(64,128,(3,7),padding=(1,0)),nn.GroupNorm(8,128),nn.GELU())
        self.time = nn.Sequential(TemporalBlock(1),TemporalBlock(3),nn.LayerNorm(128))

    def forward(self,x):
        return self.time(self.stem(x.permute(0,2,1,3)).squeeze(-1).transpose(1,2))


class VectorQuantizer(nn.Module):
    def __init__(self, size, dim=64, decay=.95):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(size,dim)*.1,requires_grad=False)
        self.register_buffer('ema_count',torch.ones(size))
        self.register_buffer('ema_sum',self.embedding.detach().clone())
        self.register_buffer('initialized',torch.tensor(False))
        self.size,self.decay=size,decay

    @torch.no_grad()
    def initialize(self,z):
        idx=torch.arange(self.size,device=z.device)*len(z)//self.size
        self.embedding.copy_(z[idx]); self.ema_sum.copy_(self.embedding); self.initialized.fill_(True)

    @torch.no_grad()
    def update(self,z,ids):
        assignment=F.one_hot(ids,self.size).float()
        self.ema_count.lerp_(assignment.sum(0),1-self.decay)
        self.ema_sum.lerp_(assignment.T@z,1-self.decay)
        self.embedding.copy_(self.ema_sum/self.ema_count.clamp_min(1e-6)[:,None])

    def forward(self,x,ema=False,adapt=False):
        z=x.reshape(-1,x.shape[-1]).float()
        if ema and not self.initialized.item(): self.initialize(z.detach())
        # Clone the source EMA table so in-forward buffer updates cannot invalidate autograd.
        table=self.embedding if adapt else self.embedding.detach().clone()
        distance=(z.square().sum(1,keepdim=True)+table.square().sum(1)-2*z@table.T)/z.shape[1]
        ids=distance.detach().argmin(1)
        code=table[ids].reshape_as(x)
        q=code.detach()+(x-x.detach())
        if adapt: q=q+(code-code.detach())
        commit=F.mse_loss(x,code.detach())
        if adapt: commit=commit+F.mse_loss(code,x.detach())
        if ema: self.update(z.detach(),ids)
        utilization=torch.softmax(-distance/.1,dim=1).mean(0) if adapt else None
        hard=F.one_hot(ids,self.size).float().mean(0)
        perplexity=torch.exp(-(hard*hard.clamp_min(1e-12).log()).sum())
        return q,commit,utilization,perplexity,ids.reshape(x.shape[:-1])


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx,g):
        return -g


def mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b),nn.LayerNorm(b),nn.GELU(),nn.Linear(b,c))


class DualVQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=SharedEncoder()
        self.sem=mlp(128,128,64)
        self.env=mlp(256,128,64)
        self.cs=VectorQuantizer(128)
        self.ce=VectorQuantizer(64)
        self.rel_head=mlp(64,128,48)
        self.root_head=mlp(64,128,3)
        self.rec_decoder=mlp(128,256,9*114)
        self.sem_room=mlp(64,64,3)
        self.env_room=mlp(64,64,3)
        self.register_buffer('rel_center',torch.zeros(16,3))
        self.register_buffer('root_center',torch.zeros(3))

    def encode(self,x,*,ema=False,adapt=False):
        h=self.encoder(x)
        s=self.sem(h)
        e=self.env(torch.cat([h.mean(1),h.std(1,unbiased=False)],dim=-1))
        return s,e,self.cs(s,ema,adapt),self.ce(e,ema,adapt)

    def pose(self,qs):
        r=self.rel_head(qs).reshape(*qs.shape[:2],16,3)+self.rel_center
        rel=torch.cat([torch.zeros_like(r[:,:,:1]),r],dim=2)
        root=self.root_head(qs)+self.root_center
        return rel,root,rel+root[:,:,None,:]

    def reconstruct(self,qs,qe):
        z=torch.cat([qs,qe[:,None].expand(-1,qs.shape[1],-1)],dim=-1)
        return self.rec_decoder(z).reshape(*qs.shape[:2],9,114)

    def decode(self,qs,qe):
        rel,root,xyz=self.pose(qs)
        return dict(rel=rel,root=root,xyz=xyz,rec=self.reconstruct(qs,qe))

    def forward(self,x,*,ema=False):
        s,e,sv,ev=self.encode(x,ema=ema)
        return dict(self.decode(sv[0],ev[0]),s=s,e=e,sv=sv,ev=ev)


def rec_loss(rec,x):
    return F.l1_loss(rec,x)+F.mse_loss(rec,x)


def bone_lengths(pose):
    return torch.linalg.vector_norm(pose[:,:,1:]-pose[:,:,list(PARENTS)],dim=-1)


def supervised_loss(model,o,x,y,rooms,bones):
    root=y[:,:,0]; rel=y-root[:,:,None]
    rel_err=o['rel']-rel
    pose=rel_err.abs().mean()+torch.linalg.vector_norm(rel_err,dim=-1).mean()
    bone=(bone_lengths(o['rel'])-bones).abs().mean()
    st=o['s'].mean(1); e=o['e']
    sem_cls=F.cross_entropy(model.sem_room(Reverse.apply(st)),rooms)
    env_cls=F.cross_entropy(model.env_room(e),rooms)
    ortho=F.cosine_similarity(st,e,dim=-1).square().mean()
    return (pose+F.smooth_l1_loss(o['root'],root,beta=.1)+.25*bone+.5*rec_loss(o['rec'],x)
            +.25*(o['sv'][1]+o['ev'][1])+.1*(sem_cls+env_cls)+.05*ortho)


def run_unlabeled_tta(model, target_csi, *, steps=15, lr=2e-4, batch_size=8, seed=42):
    """Return an independent adapted model; target data interface accepts CSI only."""
    if target_csi.ndim!=4 or tuple(target_csi.shape[1:])!=(50,9,114) or not len(target_csi):
        raise ValueError('TTA expects nonempty [N,50,9,114] CSI; no labels')
    if steps<0 or lr<=0 or batch_size<=0: raise ValueError('Invalid TTA parameters')
    adapted=deepcopy(model).eval().requires_grad_(False)
    adapted.encoder.requires_grad_(True)
    adapted.ce.embedding.requires_grad_(True); adapted.cs.embedding.requires_grad_(True)
    opt=torch.optim.AdamW([{'params':adapted.encoder.parameters()}, {'params':[adapted.ce.embedding]},
                           {'params':[adapted.cs.embedding],'lr':.1*lr,'weight_decay':0.}],lr=lr)
    before=adapted.cs.embedding.detach().clone()
    device=before.device
    gen=torch.Generator().manual_seed(seed)
    batches=[]; logs=[]
    for step in range(steps):
        if not batches:
            batches=list(torch.randperm(len(target_csi),generator=gen).split(batch_size))
        x=target_csi[batches.pop(0).to(target_csi.device)].to(device=device,dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        _,_,sv,ev=adapted.encode(x,adapt=True)
        reconstruction=rec_loss(adapted.reconstruct(sv[0],ev[0]),x)
        # KL(usage || uniform) gives a differentiable diversity penalty on soft assignments.
        diversity=sum(math.log(len(p))+(p*p.clamp_min(1e-12).log()).sum() for p in (sv[2],ev[2]))
        anchoring=F.mse_loss(adapted.cs.embedding,before)
        loss=reconstruction+.25*(sv[1]+ev[1])+.01*diversity+1e-3*anchoring
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite TTA loss')
        loss.backward(); opt.step()
        logs.append(dict(step=step+1,loss=loss.item(),rec_loss=reconstruction.item(),
                         semantic_perplexity=sv[3].item(),environment_perplexity=ev[3].item(),
                         semantic_anchor_mse=anchoring.item()))
    return adapted,logs
