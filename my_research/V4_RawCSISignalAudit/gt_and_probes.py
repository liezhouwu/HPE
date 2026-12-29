"""Pose alignment and subject-disjoint nested linear probes."""
import numpy as np
from scipy import fft, linalg
from scipy.special import softmax
from signal_pipelines import N, PIPES
from stats_utils import finite_mean

FRAMES=np.linspace(10,285,50,dtype=int)
VALID=np.arange(6,N-6)
LAGS=np.arange(-8,9)
# Historical H36M layout: legs (0-6), torso/head (7-10), arms (11-16).
DISTAL=(3,6,13,16)
AXES=['root_x','root_y','root_z']+[f'joint{j}_{ax}' for j in DISTAL for ax in ('x','y','z','radial')]
ALPHAS=(.1,1.,10.,100.,1000.)
PROBE_COLS=('top1','top3','hard_rel_mm','hard_pa_mm','soft_rel_mm','soft_pa_mm')


def corr(x,y):
    x=np.asarray(x,float); y=np.asarray(y,float)
    x=x-x.mean(axis=0); y=y-y.mean(axis=0)
    d=np.linalg.norm(x,axis=0)*np.linalg.norm(y,axis=0)
    return np.divide((x*y).sum(axis=0),d,out=np.full(np.shape(d),np.nan),where=d>1e-12)


def kinetics(gt):
    root=gt[:,0]; rel=gt-root[:,None]; limb=rel[:,DISTAL]
    dr=np.gradient(root,.1,axis=0); dl=np.gradient(limb,.1,axis=0)
    radial=(dl*limb).sum(-1)/np.maximum(np.linalg.norm(limb,axis=-1),1e-6)
    directional=np.c_[dr,np.concatenate((dl,radial[...,None]),axis=-1).reshape(N,-1)]
    vel=np.linalg.norm(np.diff(rel[:,1:],axis=0,prepend=rel[:1,1:]),axis=-1).mean(1)*10
    # Compare both rates over the same 10..285 physical time span.
    span=vel[FRAMES[0]:FRAMES[-1]+1]
    f=fft.rfftfreq(len(span),.1); power=np.abs(fft.rfft((span-span.mean())*np.hanning(len(span))))**2
    return vel,directional,dict(gt_high_freq_fraction=power[(f>=.89)&(f<=5.)].sum()/max(power[1:].sum(),1.e-12))


def physical(gt,pipes,gdiff):
    vel,directional,base=kinetics(gt)
    base['agc_abs_diff_r']=corr(gdiff[VALID],vel[VALID]).item()
    base['root_speed_mean_mm_s']=float(np.linalg.norm(directional[VALID,:3],axis=1).mean())
    base['limb_speed_mean_mm_s']=float(vel[VALID].mean())
    ans={}
    for name,row in pipes.items():
        env=row['envelope']; idx50=FRAMES-VALID[0]
        # Fixed common interior across all lags, avoiding spurious edge changes.
        keep=(VALID>=8)&(VALID<N-8)
        lag=np.array([corr(env[keep],vel[VALID[keep]+l]).item() for l in LAGS])
        result=dict(row['metrics'],lag_r=lag,r_10hz=corr(env[keep],vel[VALID[keep]]).item(),
                    r_10hz_matched=corr(env[idx50[0]:idx50[-1]+1],vel[FRAMES[0]:FRAMES[-1]+1]).item(),
                    r_50=corr(env[idx50],vel[FRAMES]).item())
        result['r_50_minus_10hz_matched']=result['r_50']-result['r_10hz_matched']
        if 'top_envelope' in row:
            result['top20_r_delta']=float(corr(row['top_envelope'][keep],vel[VALID[keep]])-result['r_10hz'])
        if row['signed'] is not None:
            s=row['signed']
            for control,values in [('clean',s),('doppler_flip',-s),('time_reverse',-s[::-1])]:
                result['speed_r_'+control]=corr(values[:,:,None],directional[VALID,None,:])
                if control=='time_reverse':
                    result['envelope_reverse_r']=corr(env[::-1][keep],vel[VALID[keep]]).item()
                for j,metric in enumerate(('dai','centroid')):
                    r=result['speed_r_'+control][j]
                    result[f'{metric}_max_abs_r_{control}']=float(np.nanmax(np.abs(r))) if np.isfinite(r).any() else np.nan
        ans[name]=result
    return base,ans


def split_fit(x,y,train,query,alpha):
    if np.intersect1d(train,query).size: raise ValueError('Fit/query row overlap')
    fit=x[train].astype(float); mu=fit.mean(0); sd=fit.std(0); sd[sd<1e-9]=1.
    fit=(fit-mu)/sd; target=np.eye(27)[y[train]]; bias=target.mean(0)
    cov=fit.T@fit; cov.flat[::len(cov)+1]+=alpha
    beta=linalg.solve(cov,fit.T@(target-bias),assume_a='pos',check_finite=False)
    return ((x[query]-mu)/sd)@beta+bias


def choose(x,y,train,people):
    subjects=np.unique(people[train]); n=len(subjects)
    if n<3:
        # Smoke same-room fits have only one donor; no data-driven selection.
        return 10.,0
    shards=np.array_split(subjects,3)
    scores=[]
    for alpha in ALPHAS:
        v=[]
        for group in shards:
            val=np.isin(people[train],group); a= train[~val]; b=train[val]
            assert not np.intersect1d(people[a],people[b]).size
            ok=split_fit(x,y,a,b,alpha).argmax(1)==y[b]
            v.extend(ok[people[b]==p].mean() for p in group)
        scores.append(np.mean(v))
    return ALPHAS[int(np.argmax(scores))],3


def pose_bank(gt,y,train):
    rel=gt[train]-gt[train,:,:1]
    rows=[]
    for label in range(27):
        # Geometric median of each recording's static relative pose (jointwise 3D).
        cloud=rel[y[train]==label].mean(1); estimate=cloud.mean(0)
        for _ in range(40):
            w=1/np.maximum(np.linalg.norm(cloud-estimate,axis=-1,keepdims=True),1e-6)
            nxt=(w*cloud).sum(0)/w.sum(0)
            if np.max(np.abs(nxt-estimate))<1e-5: break
            estimate=nxt
        estimate[0]=0.; rows.append(estimate)
    return np.stack(rows)


def pose_error(pred,gt):
    x=pred[:,None].astype(float); y=(gt-gt[:,:,:1]).astype(float)
    rel=np.linalg.norm(x-y,axis=-1).mean((1,2))
    a=x-x.mean(-2,keepdims=True); mu=y.mean(-2,keepdims=True); b=y-mu
    u,s,vh=np.linalg.svd(a.swapaxes(-1,-2)@b)
    sign=np.where(np.linalg.det(u@vh)<0,-1.,1.)
    u[...,-1]*=sign[...,None]
    scale=(s[...,0]+s[...,1]+sign*s[...,2])/np.maximum((a*a).sum((-1,-2)),1e-12)
    pa=np.linalg.norm((a@(u@vh))*scale[...,None,None]+mu-y,axis=-1).mean((1,2))
    return rel,pa


def probes(blocks,gt,keys):
    keys=np.asarray(keys); rooms,people,actions=keys.T; y=np.array([int(a[1:])-1 for a in actions]); n=len(y)
    out={}; cfg={}
    for protocol,groups in [('within',people),('loro',rooms)]:
        values={}; fitted={}
        for group in np.unique(groups):
            held=np.flatnonzero(groups==group)
            train=np.flatnonzero((groups!=group)&((rooms==rooms[held[0]]) if protocol=='within' else True))
            if np.intersect1d(people[train],people[held]).size: raise ValueError('Subject leakage')
            assert all((y[train]==c).any() for c in range(27))
            bank=pose_bank(gt,y,train)
            fitted[group]={}
            for pipe,variants in blocks.items():
                x=variants['clean']; alpha,inner=choose(x,y,train,people)
                fitted[group][pipe]=dict(alpha=alpha,inner_group_folds=inner,n_fit_subjects=len(np.unique(people[train])))
                for variant,features in variants.items():
                    logits=split_fit(np.concatenate((x,features),axis=0),y,train,held+n,alpha)
                    pred=np.argsort(-logits,axis=1,kind='stable'); top1=pred[:,0]==y[held]; top3=(pred[:,:3]==y[held,None]).any(1)
                    hard=pose_error(bank[pred[:,0]],gt[held])
                    # Fixed unit logit temperature, no held labels for calibration.
                    prob=softmax(logits,axis=1)
                    soft=pose_error(np.einsum('nc,cjd->njd',prob,bank),gt[held])
                    arr=values.setdefault(f'{pipe}/{variant}',np.full((n,len(PROBE_COLS)),np.nan))
                    arr[held]=np.column_stack((top1,top3,*hard,*soft))
        if any(not np.isfinite(v).all() for v in values.values()): raise ValueError('Incomplete probe predictions')
        out[protocol]=values; cfg[protocol]=fitted
    return out,cfg

