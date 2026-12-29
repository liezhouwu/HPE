"""Fixed historical Part B training recipe and a separate 50-frame Part C probe."""
import json
from functools import lru_cache
from time import perf_counter
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.nn import functional as F
from config import GEMINI,ROOMS,module,safe
from metrics import aggregation,median,paired,pose_values,split,temporal

BMODEL=module('h1_historical_backbone',GEMINI/'FreqTimeSpecNet/models.py')
BATCH=32
B_FIELDS=('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm','top1','top3')
C_FIELDS=('d_root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')
CONTROL=('time_reverse','half_roll','recording_frame_shuffle','static_input_control')
PARENTS=(0,1,2,0,4,5,0,7,8,9,8,11,12,8,14,15)


@lru_cache(None)
def config():
    j=lambda name:json.loads(safe(GEMINI/name).read_text(encoding='utf8'))
    b=j('GeoProtoFreqTime/step20c2_E01_E03.json')['primary']['geo_proto_e2e']['folds']
    t=j('SpecCNNProtoProbe/spec_cnn_proto_E01_E03.json')['folds']
    v=j('GlobalAuditAndRootFix/outputs/phys_root_router_results.json')['models']['geo_proto_e2e']['V3_ruleA_l2_reuseTrel']['calibration']
    return {r:dict(params=b[r]['training']['params'],cal=b[r]['calibration'],C=t[r]['calibration']['tf105']['selected']['C'],axis=v[r]['axis']) for r in ROOMS}


def b_model(dropout=.4):
    return BMODEL.FreqTimeNet(dropout,mix=True)


class CProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial=nn.Sequential(nn.Conv2d(5,24,(5,1),stride=(2,1),padding=(2,0)),nn.GroupNorm(6,24),nn.GELU(),
                                   nn.Conv2d(24,40,(5,1),stride=(2,1),padding=(2,0)),nn.GroupNorm(8,40),nn.GELU())
        self.enc=nn.Conv1d(40*6,64,1)
        self.temporal=nn.ModuleList([nn.Sequential(nn.Conv1d(64,64,3,padding=d,dilation=d),nn.GroupNorm(8,64),nn.GELU()) for d in (1,2,4)])
        self.rel=nn.Conv1d(64,48,1); self.root=nn.Conv1d(64,3,1)

    def forward(self,x):
        x=self.enc(self.spatial(x).flatten(1,2))
        for layer in self.temporal: x=x+layer(x)
        p=self.rel(x).transpose(1,2).reshape(len(x),50,16,3)
        p=torch.cat((torch.zeros_like(p[:,:,:1]),p),2)
        d=self.root(x).transpose(1,2)
        return p,d-d.mean(1,keepdim=True)


def fit_norm(x,fit,held):
    if np.intersect1d(fit,held).size: raise ValueError('Overlapping scaler scopes')
    src=x[fit]
    return (src.mean((0,3),dtype=np.float64)[...,None].astype(np.float32),
            src.std((0,3),dtype=np.float64)[...,None].clip(1e-6).astype(np.float32))


def augment(x,rng):
    # Same train-only masking and lognormal gain as GeoProtoFreqTime/train.py.
    b,_,f,t=x.shape; d=x.device
    rand=lambda shape:torch.rand(shape,device=d,generator=rng)
    def band(n,cap):
        width=torch.randint(1,cap+1,(b,1),device=d,generator=rng)
        start=(rand((b,1))*(n-width+1)).long(); pos=torch.arange(n,device=d)[None,:]
        return (pos>=start)&(pos<start+width)
    mask=(band(f,4)[:,None,:,None]|band(t,8)[:,None,None,:])&(rand((b,1,1,1))<.5)
    gain=torch.randn((b,5,1,1),device=d,generator=rng)*.1
    return (x*torch.where(rand((b,1,1,1))<.5,gain.exp(),1.)).masked_fill(mask,0.)


def rel_y(y): return y-y[:,:,:1]


def train_geom(y,keys,fit,labels):
    rel=rel_y(y[fit])/1000.; L=labels[fit]
    const=median(rel[:,:,1:].reshape(-1,16,3)).astype(np.float32)
    bank=np.stack([median(rel[L==a,:,1:].reshape(-1,16,3)) for a in range(27)]).astype(np.float32)
    p=bank.astype(float)*1000
    dist=np.linalg.norm(p[:,None]-p[None],axis=-1).sum(-1)/17
    logits=-dist/35; np.fill_diagonal(logits,-np.inf)
    q=.1*softmax(logits,axis=1); np.fill_diagonal(q,.9)
    root=y[fit,:,0].mean(1)/1000; loc=keys[fit,1]
    centered=root.copy()
    for k in np.unique(loc): centered[loc==k]-=root[loc==k].mean(0)
    yz=np.stack([median(centered[L==a,1:]) for a in range(27)])
    return const,bank,q,yz,rel[:,:,1:],centered[:,1:],np.stack([median(centered[L==a]) for a in range(27)])*1000


def donor_shuffle(fit,keys,seed):
    out=fit.copy(); rng=np.random.default_rng(seed)
    for room in ROOMS:
        j=np.flatnonzero(keys[fit,0]==room); out[j]=rng.permutation(fit[j])
    assert set(out)==set(fit) and np.any(out!=fit)
    return out


def train_b(x,fit,held,labels,keys,geo,params,seed,epochs,device,target=None):
    t=perf_counter(); torch.manual_seed(seed); rng=torch.Generator(device=device).manual_seed(seed)
    wd,drop,w=params; net=b_model(drop).to(device,memory_format=torch.channels_last)
    mu,sd=fit_norm(x,fit,held); to=lambda a:torch.as_tensor(a,device=device)
    xi=to((x[fit]-mu)/sd); yi=to(labels[fit]); rm=to(np.array([ROOMS.index(v) for v in keys[fit,0]]))
    const,bank,q,yzb,rel,yz,_=geo
    con,ba,qq,yzba,rr,yy=(to(np.asarray(a,np.float32)) for a in (const,bank,q,yzb,rel,yz))
    perm=None if target is None else to(np.searchsorted(fit,target)); opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs); history=[]
    for ep in range(epochs):
        net.train(); running=[]
        for i in torch.randperm(len(fit),device=device,generator=rng).split(BATCH):
            j=i if perm is None else perm[i]; logp=F.log_softmax(net(augment(xi[i],rng).contiguous(memory_format=torch.channels_last),rm[i]),dim=1)
            p=logp.exp(); c=(1+(p*logp).sum(1)/np.log(27.)).clamp(0,1)
            r=(1-c[:,None,None])*con+c[:,None,None]*torch.einsum('bk,kjd->bjd',p,ba)
            rloss=((r[:,None]-rr[j]).square().sum(-1)+1e-8).sqrt().sum(-1).mean()/17
            yloss=((c[:,None]*(p@yzba)-yy[j]).square().sum(-1)+1e-8).sqrt().mean()
            loss=-(qq[yi[j]]*logp).sum(1).mean()+w*(10*rloss+5*yloss)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); running.append(loss.detach()*len(i))
        sch.step(); history.append(float(torch.stack(running).sum()/len(fit)))
        if not np.isfinite(history[-1]):raise FloatingPointError('Part B loss')
    net.eval()
    with torch.inference_mode():
        z=np.concatenate([net(b.contiguous(memory_format=torch.channels_last)).cpu().numpy() for b in to((x[held]-mu)/sd).split(BATCH)])
    if not np.isfinite(z).all(): raise FloatingPointError('Part B nonfinite logits')
    return z.astype(np.float64),history,perf_counter()-t


def score_tf(tf,fit,held,labels,C,target=None):
    x=tf[fit]; m=x.mean(0); sd=x.std(0).clip(1e-6)
    clf=LogisticRegression(C=C,solver='lbfgs',max_iter=1000,random_state=42).fit((x-m)/sd,labels[fit if target is None else target])
    return clf.decision_function((tf[held]-m)/sd)


def route(z,tf,bank,anchor,cfg):
    ca=cfg['cal']; f=ca['fusion']; con,pose,*_,rb=bank
    z=f['alpha']*(z/ca['cnn']['T'])+(1-f['alpha'])*(tf/ca['tf']['T'])
    def prob(T):
        p=softmax(z/T,axis=1); c=np.clip(1+(p*np.log(p+1e-12)).sum(1)/np.log(27.),0,1); return p,c
    p,c=prob(1); w=f['gamma0']*c[:,None,None]; rel=(1-w)*con+w*np.einsum('na,ajk->njk',p,pose)
    root=np.tile(anchor,(len(z),1))
    for k,v in enumerate(cfg['axis']):
        p,c=prob(v['T']); root[:,k]+=v['gamma']*c*(p@rb[:,k])
    return root,rel*1000,z


def fill_pose(root,rel):
    return np.broadcast_to(root[:,None,None]+np.pad(rel,((0,0),(1,0),(0,0)))[:,None],(len(root),50,17,3))


def locked_banks(y,keys,fit,labels):
    # Historical prototype donor 'fit' excludes donor indices 9 and 10; full refit does not.
    keep=fit[(np.array([int(s[1:]) for s in keys[fit,1]])-1)%10<8]
    anchor=median(y[keep,:,0].mean(1)); rel=rel_y(y[keep])[:,:,1:]/1000.; L=labels[keep]
    const=median(rel.reshape(-1,16,3)).astype(np.float32)
    pose=np.stack([median(rel[L==a].reshape(-1,16,3)) for a in range(27)]).astype(np.float32)
    root=y[fit,:,0].mean(1); subjects=keys[fit,1]; centered=root.copy()
    for s in np.unique(subjects):centered[subjects==s]-=root[subjects==s].mean(0)
    idx=np.searchsorted(fit,keep); rb=np.stack([median(centered[idx[L==a]]) for a in range(27)])
    return anchor,(const,pose,rb)


def collect_scores(keys,buckets):
    out={}
    for a,items in buckets.items():
        idx=np.concatenate([v[0] for v in items]); assert np.array_equal(np.sort(idx),np.arange(len(keys)))
        raw={k:np.concatenate([v[1][k] for v in items]) for k in items[0][1]}
        out[a]=aggregation(raw,keys[idx])
    return out


def run_b(grid,tf,y,keys,labels,epochs,seeds,device):
    buckets={}; timing={}; hist=config()
    for room in ROOMS:
        fit,held=split(keys,room); cfg=hist[room]; gt=y[held]; lab=labels[held]
        geo=train_geom(y,keys,fit,labels); anchor,bank=locked_banks(y,keys,fit,labels)
        constant,bank_rel,_=bank
        def put(n,p,z=None): buckets.setdefault(n,[]).append((held,pose_values(p,gt,logits=z,labels=lab)))
        root=np.tile(anchor,(len(held),1)); put('const_sentinel',fill_pose(root,np.tile(constant[None],(len(held),1,1))*1000)); put('action_static_oracle',fill_pose(root,bank_rel[lab]*1000))
        tf_z=score_tf(tf,fit,held,labels,cfg['C'])
        for arm in ('B0','B0_tf','B1','B2','B3','B3_clip_label_shuffle'):
            yy=donor_shuffle(fit,keys,42) if arm.endswith('shuffle') else None
            zfold=[]
            for seed in seeds:
                z,loss,spent=train_b(grid['B3' if yy is not None else arm],fit,held,labels,keys,geo,cfg['params'],seed,epochs,device,yy)
                zfold.append(z); timing[f'{room}/{arm}/{seed}']=dict(seconds=spent,loss=loss)
                print(f'Part B {room} {arm} seed={seed}: {spent:.2f}s',flush=True)
            a_tf=score_tf(tf,fit,held,labels,cfg['C'],yy) if yy is not None else tf_z
            if len(seeds)>1 and yy is None:
                for seed,z in zip(seeds,zfold):
                    rr,ll,zz=route(z,a_tf,bank,anchor,cfg); put(f'{arm}/seed{seed}',fill_pose(rr,ll),zz)
            rr,ll,zz=route(np.stack(zfold).mean(0),a_tf,bank,anchor,cfg); put(arm,fill_pose(rr,ll),zz)
    result=collect_scores(keys,buckets)
    pairs=[('B0_tf','B0'),('B1','B0_tf'),('B2','B0_tf'),('B3','B0_tf'),('B3','B1'),('B3','B2'),('B3','B3_clip_label_shuffle')]
    tests=paired(result,[(a,b,B_FIELDS) for a,b in pairs])
    trigger=any(v['right']=='B0_tf' and v['left'] in ('B1','B2','B3') and v['holm_p']<.05 and ((v['metric']=='rel_mpjpe_mm' and v['delta']<=-3.) or (v['metric']=='top1' and v['delta']>=3.)) for v in tests)
    base=result['B0']['all']; sentinel=result['const_sentinel']['all']
    return dict(scores=result,tests=tests,fit_times=timing,seeds=list(seeds),epochs=epochs,recipe=hist,recheck_trigger=trigger,
                history_comparison=dict(historical_top1_pct=27.90,historical_rel_mm=112.111,
                    top1_delta_pp=base['top1']-27.90,rel_delta_mm=base['rel_mpjpe_mm']-112.111,
                    sentinel_rel_delta_mm=sentinel['rel_mpjpe_mm']-115.357,comparable_members_and_epochs=tuple(seeds)==(42,43,44) and epochs==80))


def train_c(x,y,fit,held,epochs,device,target=None):
    t=perf_counter(); torch.manual_seed(42); rng=torch.Generator(device=device).manual_seed(42)
    net=CProbe().to(device); m,sd=fit_norm(x,fit,held); to=lambda a:torch.tensor(a,dtype=torch.float32,device=device)
    xi=to((x[fit]-m)/sd); y0=y[fit if target is None else target]/1000
    r=to(rel_y(y0)); d=to(y0[:,:,0]-y0[:,:,0].mean(1,keepdims=True)); opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs); history=[]
    for _ in range(epochs):
        net.train(); batch=[]
        for i in torch.randperm(len(fit),device=device,generator=rng).split(BATCH):
            pp,dd=net(xi[i]); root=F.smooth_l1_loss(dd,d[i],beta=.03); pose=F.smooth_l1_loss(pp,r[i],beta=.03)
            edge=lambda v:v[:,:,1:]-v[:,:,PARENTS]
            loss=pose+root+.1*(edge(pp)-edge(r[i])).square().mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); batch.append(loss.detach()*len(i))
        sch.step(); history.append(float(torch.stack(batch).sum()/len(fit)))
        if not np.isfinite(history[-1]):raise FloatingPointError('Part C loss')
    net.eval()
    def predict(v):
        with torch.inference_mode(): out=[net(b) for b in to((v-m)/sd).split(BATCH)]
        return tuple(np.concatenate([z[i].cpu().numpy().astype(float)*1000 for z in out]) for i in range(2))
    return predict,history,perf_counter()-t


def run_c(grid,y,keys,labels,epochs,smoke,device):
    buckets={}; timing={}; arms=('B0_tf','B1','B2','B3')
    for room in ROOMS:
        fit,held=split(keys,room); gt=y[held]; rel=rel_y(y[fit]); root=y[fit,:,0]
        d_median=median((root-root.mean(1,keepdims=True)).reshape(-1,3)); anchor,bank=locked_banks(y,keys,fit,labels); con,pose,_=bank
        const=np.broadcast_to(np.pad(con,((1,0),(0,0)))*1000,gt.shape); d0=np.broadcast_to(d_median,gt[:,:,0].shape)
        oracle=np.broadcast_to(np.pad(pose[labels[held]],((0,0),(1,0),(0,0)))[:,None]*1000,gt.shape)
        def put(name,p,d):
            pred=(anchor+d)[:,:,None]+p
            buckets.setdefault(name,[]).append((held,pose_values(pred,gt,d=d,d_ref=d0)))
        put('const_sentinel',const,np.zeros_like(d0)); put('zero_dynamic_median',const,d0)
        put('action_static_oracle',oracle,d0)
        for i,a in enumerate(arms):
            arm=f'C{i}'; x=grid[a]; predictor,loss,spent=train_c(x,y,fit,held,epochs,device)
            timing[f'{room}/{arm}']=dict(seconds=spent,loss=loss); put(arm,*predictor(x[held]))
            print(f'Part C {room} {arm}: {spent:.2f}s',flush=True)
            if arm in ('C1','C3'):
                for name in CONTROL: put(f'{arm}_{name}',*predictor(temporal(x[held],name)))
        pred,loss,spent=train_c(grid['B3'],y,fit,held,1 if smoke else epochs,device,donor_shuffle(fit,keys,42))
        put('C3_clip_label_shuffle',*pred(grid['B3'][held])); timing[f'{room}/C3_clip_label_shuffle']=dict(seconds=spent,loss=loss)
    result=collect_scores(keys,buckets)
    pairs=[('C1','C0'),('C2','C0'),('C3','C0'),('C3','C1'),('C3','C2'),('C3','C3_clip_label_shuffle')]
    for arm in ('C1','C3'):
        pairs.extend((arm,f'{arm}_{c}') for c in CONTROL)
        pairs.extend([(arm,'const_sentinel'),(arm,'zero_dynamic_median')])
    tests=paired(result,[(a,b,C_FIELDS) for a,b in pairs]); gate=[]
    for row in tests:
        if row['left'] in ('C1','C3') and row['right']=='C0' and row['metric'] in ('d_root_err_mm','rel_mpjpe_mm'):
            a,k=row['left'],row['metric']; control={c:result[f'{a}_{c}']['all'][k]-result[a]['all'][k] for c in ('time_reverse','half_roll','static_input_control')}
            gate.append(dict(arm=a,metric=k,improvement_mm=-row['delta'],holm_p=row['holm_p'],control_gains_mm=control,
                             numeric_pass=row['delta']<=-5 and row['holm_p']<.05 and min(control.values())>0))
    return dict(scores=result,tests=tests,fit_times=timing,epochs=epochs,gate=gate,
                decision=('smoke_not_inferential' if smoke else 'H1_supported' if any(z['numeric_pass'] for z in gate) else 'H1_marginal_or_not_cross_room'),
                clip_static_historical_mm=53.510,action_static_historical_mm=81.547)
