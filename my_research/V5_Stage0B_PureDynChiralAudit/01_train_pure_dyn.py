"""Pure dynamic training with nested source-room OOF predictions."""
from time import perf_counter
from common import *
from scipy.optimize import minimize_scalar
import torch
from torch import nn

ARMS=('Dyn_amp_m4','Dyn_conj_raw_m4','Dyn_conj_clutterfree_m4')


def clutterfree(x):
    centered=x-np.median(x,axis=1,keepdims=True)
    return centered/(np.sqrt(np.square(centered).mean((1,2),keepdims=True))+1e-6)


def shuffle_order():
    return np.random.default_rng(42).permutation(50)


def reverse(x):
    return x[:,::-1].copy()


def inputs(data,arm,permutation=None):
    signal='amp' if arm==ARMS[0] else 'conj'
    x=np.concatenate([data[f'spec_{w}_{signal}_m4'] for w in (32,128)],axis=-1)
    if permutation is not None:
        x=x[:,permutation]
    if arm!=ARMS[2]:
        return x
    similarity=data['S_dyn_cir_m4']
    if permutation is not None:
        similarity=similarity[:,permutation][:,:,permutation]
    activity=1-(similarity.sum(-1)-similarity.diagonal(axis1=1,axis2=2))/49
    adjacent=1-np.diagonal(similarity,offset=-1,axis1=1,axis2=2)
    adjacent=np.pad(adjacent,((0,0),(1,0)),constant_values=0)
    return np.concatenate((clutterfree(x),activity[...,None],adjacent[...,None]),axis=-1)


class MixStyle(nn.Module):
    def forward(self,x,rooms):
        if not self.training or rooms is None or torch.rand((),device=x.device).item()>=.5:
            return x
        mask=rooms[:,None]!=rooms[None,:]
        j=(torch.rand(mask.shape,device=x.device)*mask).argmax(-1)
        j=torch.where(mask.any(-1),j,torch.arange(len(x),device=x.device))
        mu=x.mean(-1,keepdim=True).detach()
        sd=(x.var(-1,correction=0,keepdim=True)+1e-6).sqrt().detach()
        beta=x.new_full((len(x),1,1),.1)
        w=torch.distributions.Beta(beta,beta).sample()
        return (x-mu)/sd*(w*sd+(1-w)*sd[j])+w*mu+(1-w)*mu[j]


class TemporalBlock(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv1d(64,64,3,padding=dilation,dilation=dilation,groups=64,bias=False),
                                  nn.Conv1d(64,192,1,bias=False),nn.GroupNorm(8,192),nn.GELU(),
                                  nn.Dropout(.2),nn.Conv1d(192,64,1,bias=False),nn.GroupNorm(8,64))

    def forward(self,x):
        return x+self.layers(x)


class PureDynTemporalNet(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(channels,64,1,bias=False),nn.GroupNorm(8,64),nn.GELU())
        self.mix=MixStyle()
        self.blocks=nn.Sequential(*(TemporalBlock(d) for d in (1,2,4)))
        self.head=nn.Conv1d(64,51,1)
        self.register_buffer('joint_mask',torch.tensor([0.]+[1.]*16).view(1,1,17,1))
        assert all('BatchNorm' not in type(m).__name__ and 'InstanceNorm' not in type(m).__name__ for m in self.modules())

    def forward(self,x,rooms=None):
        x=self.blocks(self.mix(self.stem(x),rooms))
        x=self.head(x).transpose(1,2).reshape(-1,50,17,3)
        return (x-x.mean(1,keepdim=True))*self.joint_mask


def fit_predict(x,shuffled,targets,train,test,arm,seed,epochs,device):
    start=perf_counter()
    torch.manual_seed(seed)
    if arm==ARMS[2]:
        mean,std=0.,1.
    else:
        mean=x[train].mean((0,1),dtype=np.float64).astype(np.float32)
        std=x[train].std((0,1),dtype=np.float64).astype(np.float32).clip(1e-6)
    tensor=lambda a:torch.from_numpy(np.ascontiguousarray(a,dtype=np.float32)).to(device)
    xx=tensor(((x[train]-mean)/std).transpose(0,2,1))
    yy=tensor(targets[train]/1000.)
    room_ids=torch.as_tensor(np.searchsorted(ROOMS,ROOM[train]),device=device)
    model=PureDynTemporalNet(x.shape[-1]).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=device.type=='cuda')
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
    order=torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        for ids in torch.randperm(len(train),generator=order).to(device).split(32):
            optimizer.zero_grad(set_to_none=True)
            y=model(xx[ids],room_ids[ids])
            loss=torch.linalg.vector_norm(y-yy[ids],dim=-1).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
    model.eval()
    def predict(features):
        with torch.inference_mode():
            x_test=tensor(((features[test]-mean)/std).transpose(0,2,1))
            pred=np.concatenate([model(b).cpu().numpy()*1000. for b in x_test.split(32)])
        if not np.isfinite(pred).all() or np.max(np.abs(pred.mean(1,dtype=float)))>1e-4 or np.count_nonzero(pred[:,:,0]):
            raise ValueError('Nonfinite or incorrectly centered dynamic prediction')
        return pred
    pred=predict(x)
    altered=predict(shuffled) if shuffled is not None else None
    return pred,altered,perf_counter()-start,sum(p.numel() for p in model.parameters())


def shrink(pred,target):
    def loss(alpha):
        return float(np.linalg.norm(alpha*pred-target,axis=-1).mean())
    opt=minimize_scalar(loss,bounds=(0,1),method='bounded',options={'xatol':1e-6})
    return min((0.,1.,float(opt.x)),key=loss)


def protocol(data, out, device, *, smoke=False, loao=False):
    start=perf_counter()
    folds=list(outer_folds(loao,smoke))
    rows=np.sort(np.concatenate([test for _,_,test in folds]))
    slots={r:i for i,r in enumerate(rows)}
    result=[]
    for arm in (ARMS[-1:] if loao else ARMS):
        x=inputs(data,arm)
        scrambled=inputs(data,arm,shuffle_order())
        for seed in ((42,) if smoke or loao else (42,43,44)):
            shape=(len(rows),50,17,3)
            pred,shuffled,scaled,scaled_shuffled=(np.empty(shape,dtype=np.float32) for _ in range(4))
            oof, oof_rows, oof_fit_room, oof_fold, oof_offsets, alphas, fits = [],[],[],[],[0],[],[]
            epochs=15 if smoke else (25 if loao else 40)
            for fold,train,test in folds:
                raw,altered,fit_s,count=fit_predict(x,scrambled,data['d_gt'],train,test,arm,seed,epochs,device)
                inner=np.empty((len(train),50,17,3),dtype=np.float32)
                inner_s=0.
                for room in sorted(set(ROOM[train])):
                    mask=ROOM[train]==room
                    inner[mask],_,elapsed,_=fit_predict(x,None,data['d_gt'],train[~mask],train[mask],arm,seed,epochs,device)
                    inner_s+=elapsed
                alpha=shrink(inner,data['d_gt'][train])
                pos=[slots[i] for i in test]
                pred[pos],shuffled[pos],scaled[pos],scaled_shuffled[pos]=raw,altered,alpha*raw,alpha*altered
                oof.append(inner); oof_rows.append(train); oof_fold.extend([fold]*len(train))
                oof_fit_room.extend([next(r for r in sorted(set(ROOM[train])) if r!=held) for held in ROOM[train]])
                oof_offsets.append(oof_offsets[-1]+len(train)); alphas.append(alpha)
                fits.append(dict(fold=fold,fit_s=fit_s,oof_s=inner_s,alpha=alpha,parameters=count,epochs=epochs))
                print(f'{fold} {arm} seed={seed} fit={fit_s:.2f}s oof={inner_s:.2f}s alpha={alpha:.4f}',flush=True)
            filename=out/'preds'/f'{arm}_seed{seed}.npz'
            save(filename,clip_index=rows,clip_keys=np.asarray(KEYS)[rows],target_frames=TARGET,pred_dyn_50=pred,
                 pred_shuffle_50=shuffled,pred_scaled_50=scaled,pred_scaled_shuffle_50=scaled_shuffled,
                 oof_pred_dyn_50=np.concatenate(oof),oof_clip_index=np.concatenate(oof_rows),oof_outer_fold=oof_fold,
                 oof_fit_room=oof_fit_room,oof_offsets=oof_offsets,alpha=alphas,folds=[f for f,_,_ in folds])
            result.append(dict(arm=arm,seed=seed,prediction_file=filename.name,folds=fits))
    write(out/'training.json',dict(jobs=result,wall_s=perf_counter()-start,device=str(device),
                                  loss='mean Euclidean joint error in meters',alpha_fit='source-room OOF MPJPE'))
    return result
