"""Fold-standardized BN-free classifier and resumable fixed-epoch fits."""
from time import perf_counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from guard_and_io import OUT, LABEL, rows, safe, output, atomic

BATCH=27
FULL_EPOCHS=30


class Block(nn.Sequential):
    def __init__(self,a,b,stride):
        super().__init__(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),nn.Dropout2d(.15))


class CleanComplexFreqTimeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(Block(6,24,(2,3)),Block(24,40,(2,2)),Block(40,64,(2,2)),Block(64,88,(1,2)))
        self.att=nn.Conv2d(88,1,1)
        self.embed=nn.Sequential(nn.Linear(176,128),nn.LayerNorm(128))
        self.head=nn.Linear(128,27)

    def forward(self,x):
        y=self.encoder(x); v=y.flatten(2); w=self.att(y).flatten(2).softmax(-1)
        e=self.embed(torch.cat(((w*v).sum(-1),v.mean(-1)),dim=1))
        return F.normalize(e,dim=-1),self.head(e)


def block_shuffle(x):
    pieces=x.split(30,dim=-1); order=np.random.default_rng(42).permutation(len(pieces))
    return torch.cat([pieces[i] for i in order],dim=-1)


class Trainer:
    def __init__(self, x, gt, device, epochs, mode):
        self.x=torch.as_tensor(x,device=device); self.gt=gt.reshape(810,50,17,3)
        self.y=torch.as_tensor(LABEL,device=device); self.device=device; self.epochs=epochs
        self.log=[]; self.folder=output(OUT/f'fits_{mode}_{epochs}_{device.type}'); self.folder.mkdir(exist_ok=True)

    def fit(self, name, fit, bank):
        tick=perf_counter(); fit=list(map(int,fit)); idx=rows(fit)
        torch.manual_seed(42)
        model=CleanComplexFreqTimeNet().to(self.device); optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,self.epochs)
        p=output(self.folder/f'{name}.pt')
        if p.exists():
            ck=torch.load(safe(p),weights_only=True,map_location=self.device)
            if ck['ids']!=fit or ck['version']!='stage2b-fit-v1' or ck['epochs']!=self.epochs or not torch.equal(ck['bank'],bank):
                raise ValueError(f'Invalid fit checkpoint: {p}')
            model.load_state_dict(ck['model']); mu,sd=ck['mu'],ck['sd']; losses=ck['losses']; steps=0
        else:
            raw=self.x[idx].float(); mu=raw.mean((0,3),keepdim=True); sd=raw.std((0,3),correction=0,keepdim=True).clamp_min(1e-6); del raw
            q=self.gt[idx]; rel=(q-q[...,:1,:]).mean(1); losses=[]; steps=0
            for ep in range(self.epochs):
                total=torch.zeros((),device=self.device)
                for k in torch.randperm(len(idx),device=self.device).split(BATCH):
                    a=(self.x[idx[k.cpu().numpy()]].float()-mu)/sd; a+=torch.randn_like(a)*.015
                    t,f=np.random.default_rng(42+steps).integers([0,0],[288,23]); a[...,t:t+9]=0; a[:,:,f:f+1]=0
                    _,z=model(a); pos=(z.softmax(-1)@bank.flatten(1)).reshape(-1,17,3)
                    loss=F.cross_entropy(z,self.y[idx[k.cpu().numpy()]],label_smoothing=.05)+.005*(pos-rel[k]).norm(dim=-1).mean()
                    optim.zero_grad(set_to_none=True); loss.backward(); optim.step(); total+=loss.detach(); steps+=1
                sched.step(); losses.append(float(total/(len(idx)//BATCH)))
                if not np.isfinite(losses[-1]): raise FloatingPointError(name)
            atomic(p,lambda f:torch.save(dict(model=model.state_dict(),mu=mu,sd=sd,ids=fit,bank=bank,
                    losses=losses,epochs=self.epochs,version='stage2b-fit-v1'),f))
        if self.device.type=='cuda': torch.cuda.synchronize()
        self.log.append(dict(fit=name,subjects=len(fit),steps=steps,seconds=perf_counter()-tick,loss_first=losses[0],loss_last=losses[-1],reused=not steps))
        return model.eval(),mu,sd

    @torch.inference_mode()
    def infer(self,fitted,ids,shuffle=False):
        model,mu,sd=fitted; ez=[]; zz=[]
        for ii in np.array_split(rows(ids),len(ids)):
            x=(self.x[ii].float()-mu)/sd
            e,z=model(block_shuffle(x) if shuffle else x); ez.append(e); zz.append(z)
        return torch.cat(ez),torch.cat(zz)
