"""BN-free physical encoders, decoders and zero-initialized single-person adapters."""
import torch
from torch import nn
from torch.nn import functional as F


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def flip(x):
    """Frequency reflection on [batch, frame, antenna, signed bin]."""
    return x.flip(-1)


class TCN(nn.Module):
    def __init__(self,width,dilation,drop):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.local = nn.Conv1d(width,width,3,padding=dilation,dilation=dilation,groups=width)
        self.channel = nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Dropout(drop),nn.Linear(width,width))

    def forward(self,x):
        y = self.local(self.norm(x).transpose(1,2)).transpose(1,2)
        return x+self.channel(y)


class SignedDopplerEncoder(nn.Module):
    def __init__(self,channels):
        super().__init__()
        layers = []
        for left,right in ((channels,16),(16,24),(24,32)):
            layers.extend((nn.Conv2d(left,right,(3,1),stride=(2,1),padding=(1,0)),nn.GroupNorm(4,right),nn.GELU()))
        self.freq = nn.Sequential(*layers)
        self.proj = nn.Linear(32*6,96)
        self.temporal = nn.Sequential(*(TCN(96,d,.15) for d in (1,2,4)))

    def forward(self,x):
        y = self.freq(x.permute(0,2,3,1)).flatten(1,2).transpose(1,2)
        return self.temporal(self.proj(y))


class SpatialCKMEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.LayerNorm(339),nn.Linear(339,64),nn.GELU(),nn.Dropout(.2),TCN(64,1,.2),TCN(64,2,.2))


class Readout(nn.Module):
    def __init__(self,width,hidden,out):
        super().__init__()
        self.proj = nn.Linear(width,hidden)
        self.hidden = nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,hidden),nn.GELU(),nn.Dropout(.15))
        self.out = zero(nn.Linear(hidden,out))

    def forward(self,x):
        y = F.gelu(self.proj(x))
        return self.out(y+self.hidden(y))


def decode(z,basis):
    rel = (z @ basis.T).reshape(*z.shape[:-1],17,3)
    return torch.cat((torch.zeros_like(rel[...,:1,:]),rel[...,1:,:]),-2)


class DualStream(nn.Module):
    def __init__(self,spatial=True,channels=3):
        super().__init__()
        self.channels = channels
        self.dynamic = SignedDopplerEncoder(channels)
        self.spatial = SpatialCKMEncoder() if spatial else None
        width = 160 if spatial else 96
        self.rel_head = Readout(width,128,16)
        self.root_head = Readout(64 if spatial else 96,64,3)
        self.action = nn.Linear(width,27)

    def encode(self,dyn,spa):
        h = self.dynamic(dyn)
        s = self.spatial(spa) if self.spatial is not None else h
        return (torch.cat((h,s),dim=-1) if self.spatial is not None else h), s

    def forward(self,dyn,spa,basis,root,rel):
        h,s = self.encode(dyn,spa)
        return root+self.root_head(s),rel+decode(self.rel_head(h),basis),self.action(h.mean(1))


def cap(x,limit):
    # Smooth vector-norm bounds in metres. Identity to first order at zero.
    norm = x.square().sum(-1,keepdim=True).add(1.e-20).sqrt()
    return x*((limit/norm)*(norm/limit).tanh())


class LowDoF(nn.Module):
    def __init__(self,backbone,joint,caps=(.15,.08)):
        super().__init__()
        self.backbone = backbone.requires_grad_(False)
        self.joint = joint
        self.root_cap,self.rel_cap = caps
        self.d_gamma = nn.Parameter(torch.zeros(3))
        self.d_beta = nn.Parameter(torch.zeros(3))
        self.s_gamma = nn.Parameter(torch.zeros(339))
        self.s_beta = nn.Parameter(torch.zeros(339))
        self.rel_adapter = nn.Sequential(nn.Linear(160,32),nn.GELU(),zero(nn.Linear(32,16)))
        self.root_adapter = nn.Sequential(nn.Linear(64,24),nn.GELU(),zero(nn.Linear(24,3))) if joint else None

    def train(self,mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self,dyn,spa,basis,root,rel):
        dyn = dyn*(1+self.d_gamma[None,None,:,None])+self.d_beta[None,None,:,None]
        spa = spa*(1+self.s_gamma)+self.s_beta
        h,s = self.backbone.encode(dyn,spa)
        # Frozen action scores are excluded from adapter optimization.
        pose = rel+cap(decode(self.rel_adapter(h),basis),self.rel_cap)
        if self.root_adapter is not None:
            root = root+cap(self.root_adapter(s),self.root_cap)
        return root,pose,None


def loss(output,target,labels):
    root,rel,logits = output
    gt_root = target[...,0,:]
    gt_rel = target-gt_root[...,None,:]
    root_error,rel_error = root-gt_root,rel-gt_rel
    speed = .5*(root_error.diff(dim=1).abs().mean()+rel_error.diff(dim=1).abs().mean())
    result = rel_error.norm(dim=-1).mean()+.5*root_error.norm(dim=-1).mean()+.3*speed
    return result if logits is None else result+.05*F.cross_entropy(logits,labels,label_smoothing=.1)
