"""Frozen Step 20a routing and two disjoint calibration reports."""
from itertools import product
import numpy as np
from scipy.special import log_softmax,softmax
from losses import median_rel,median_root,subject_center
from protocol import ACTION,ACTIONS,KEYS,PERSON,ROOM,ROOMS,V1,fold,load_module

EVAL=load_module('step20a_evaluation',V1/'eval_harness.py')
ENDPOINTS, summarize, paired_holm_tests = EVAL.ENDPOINTS,EVAL.summarize,EVAL.paired_holm_tests
TEMPS=(.5,1.,1.5,2.,3.)
ALPHAS=(0.,.25,.5,.75,1.)
GAMMAS=(0.,.2,.4,.6,.8,1.)
TEMPS_FINE=(.25,.35,.5,.75,1.,1.5,2.,3.)
ALPHAS_FINE=(0.,.125,.25,.375,.5,.625,.75,.875,1.)


def prototypes(gt,fit,source):
    if not np.isin(fit,source).all(): raise ValueError('Fit must be within source')
    r=gt[source,:,0].mean(1)
    centered=subject_center(r,PERSON[source]); keep=np.isin(source,fit)
    xyz=np.stack([median_root(centered[keep&(ACTION[source]==a)]) for a in ACTIONS])
    rel=(gt[fit,:,1:]-gt[fit,:,:1])/1000.
    return median_root(r[keep]),xyz,median_rel(rel),np.stack([median_rel(rel[ACTION[fit]==a]) for a in ACTIONS])


def inner_groups(gt,source,held):
    rooms=np.unique(ROOM[source]); groups=[]
    if len(rooms)!=2 or np.intersect1d(source,held).size: raise ValueError('Invalid outer split')
    for tr_room,va_room in (rooms,rooms[::-1]):
        tr=source[ROOM[source]==tr_room]; pos=np.flatnonzero(ROOM[source]==va_room); va=source[pos]
        g=gt[va]
        groups.append((pos,prototypes(gt,tr,tr),(g[:,:,1:]-g[:,:,:1])/1000.,g[:,:,0].mean(1)))
    return groups


def confidence(z,T=1.):
    p=softmax(z/T,axis=1)
    c=np.clip(1+(p*np.log(p+1e-12)).sum(1)/np.log(27),0,1)
    c[np.ptp(p,axis=1)==0]=0
    return p,c


def relative(z,const,bank,gamma):
    p,c=confidence(z); g=(gamma*c)[:,None,None]
    return (1-g)*const+g*(p@bank.reshape(27,48)).reshape(-1,16,3)


def assemble(root,rel):
    n=len(rel)
    return np.broadcast_to(root,(n,3))[:,None,None]+np.concatenate((np.zeros((n,50,1,3)),np.broadcast_to(rel[:,None],(n,50,16,3))),axis=2)


def rel_error(z,gamma,groups):
    error=sum(np.linalg.norm(relative(z[pos],const,bank,gamma)[:,None]-y,axis=-1).sum()
              for pos,(_,_,const,bank),y,_ in groups)
    return float(error*(1000/(sum(len(pos) for pos,*_ in groups)*50*17)))


def branch(z,groups,temps=TEMPS):
    return min((round(rel_error(z/t,g,groups),10),g,t) for t,g in product(temps,GAMMAS))


def route(cnn_oof,members,tf_oof,tf_held,groups,bank,*,fine=False):
    temps,alphas=(TEMPS_FINE,ALPHAS_FINE) if fine else (TEMPS,ALPHAS)
    ce,cg,ct=branch(cnn_oof,groups,temps); te,tg,tt=branch(tf_oof,groups,temps)
    cnn_oof,tf_oof=cnn_oof/ct,tf_oof/tt
    e,alpha,gamma=min((round(rel_error(a*cnn_oof+(1-a)*tf_oof,g,groups),10),a,g)
                      for a,g in product(alphas,GAMMAS))
    z=alpha*cnn_oof+(1-alpha)*tf_oof
    grid={}
    for T,g in product(temps,GAMMAS):
        residual=[]
        for pos,(c,d,_,_),_,target in groups:
            p,conf=confidence(z[pos],T)
            residual.append(c+g*conf[:,None]*(p@d)-target)
        grid[T,g]=np.mean(np.concatenate(residual)**2,axis=0)
    axis=[min((float(v[j]),T,g) for (T,g),v in grid.items()) for j in range(3)]
    held_m=members/ct
    cnn,tf=held_m.mean(0),tf_held/tt
    fused=alpha*cnn+(1-alpha)*tf
    c,d,r,b=bank
    rc=relative(cnn,r,b,cg)*1000.; rf=relative(fused,r,b,gamma)*1000.
    root=np.empty((len(cnn),3))
    for i,(_,T,g) in enumerate(axis):
        p,conf=confidence(fused,T); root[:,i]=(c+g*conf[:,None]*np.einsum('na,ad->nd',p,d))[:,i]
    cfg=dict(cnn=dict(T=ct,gamma0=cg,inner_rel_mm=ce),tf=dict(T=tt,gamma0=tg,inner_rel_mm=te),
             fusion=dict(alpha=alpha,gamma0=gamma,inner_rel_mm=e,axis_Tgrid=[dict(T=T,gamma0=g,mse_mm2=m) for m,T,g in axis]))
    oof=dict(cnn=cnn_oof,tf=tf_oof,fused=z,cnn_seed42=cnn_oof)
    held=dict(cnn=cnn,tf=tf,fused=fused,**{f'cnn_seed{s}':v for s,v in zip((42,43,44),held_m)})
    pred=dict(const_root_cnn_rel=assemble(c,rc),const_root_fused_rel=assemble(c,rf),ours=assemble(root,rf))
    return cfg,oof,held,pred


def classification(z,y):
    order=np.argsort(-z,axis=1,kind='stable'); c=np.zeros((27,27),int)
    np.add.at(c,(y,order[:,0]),1)
    den=c.sum(0)+c.sum(1)
    q=log_softmax(z,axis=1); h=float(-(np.exp(q)*q).sum(1).mean()/np.log(27))
    return dict(**{f'top{k}':float(np.any(order[:,:k]==y[:,None],axis=1).mean()) for k in (1,3,5)},
                macro_f1=float(np.divide(2*c.diagonal(),den,out=np.zeros(27),where=den>0).mean()),
                nll=float(-q[np.arange(len(y)),y].mean()),entropy_norm=h,mean_conf=float(confidence(z)[1].mean()))


def permutation(n):
    p=np.random.default_rng(42).permutation(n)
    return np.roll(p,1) if np.array_equal(p,np.arange(n)) else p


def sentinel(gt):
    pred=np.empty_like(gt)
    for r in ROOMS:
        fit,_,src,held=fold(r)
        root,_,rel,_=prototypes(gt,fit,src)
        pred[held]=assemble(root,np.broadcast_to(rel.astype(float)*1000.,(len(held),16,3)))
    observed=summarize(pred,gt,KEYS)[0]['overall']
    for k,v in dict(abs_mpjpe_mm=227.957,rel_mpjpe_mm=115.357,pa_mpjpe_mm=102.716).items():
        if abs(observed[k]-v)>=.05: raise ValueError(f'Sentinel failed: {k}: {observed[k]} vs {v}')
    return observed
