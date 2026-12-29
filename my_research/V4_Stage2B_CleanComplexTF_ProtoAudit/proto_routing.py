"""Fold-local pose banks, convex decoding and query-isolated adaptation."""
from itertools import product
import numpy as np
import torch
import torch.nn.functional as F

TEMPS=(.5,.75,1.,1.5,2.)
ALPHAS=(0.,.1,.2,.35,.5,.7)
GAMMAS=(5.,10.,15.,20.)


def bank(gt,ids):
    if not ids or len(set(ids))!=len(ids): raise ValueError('Invalid bank fit')
    x=gt[ids]; cloud=(x-x[...,:1,:]).mean(2); mu=cloud.mean(0)
    for _ in range(40):
        w=(cloud-mu).norm(dim=-1,keepdim=True).clamp_min(1e-6).reciprocal()
        mu=(cloud*w).sum(0)/w.sum(0)
    mu[:,0]=0.
    return mu


def decode(z,bank,temp=1.):
    p=(z/temp).softmax(-1)
    r=(p@bank.flatten(1)).reshape(*z.shape[:-1],17,3)
    return r,p


def rel_score(z,b,gt,t=1.):
    pred,_=decode(z,b,t)
    target=gt-gt[...,:1,:]
    return (pred.unsqueeze(-3)-target).norm(dim=-1).mean((-1,-2))


def fit_mixture(packets, mixtures):
    cfg=list(product(mixtures,TEMPS)); scores=[]
    for w,t in cfg:
        scores.append(torch.cat([rel_score((1-w)*z+w*h,b,y,t) for z,h,b,y in packets]).mean())
    i=int(torch.stack(scores).argmin())
    return cfg[i],float(scores[i])


def mix(z,h,config):
    w,t=config
    return ((1-w)*z+w*h)/t


def anchor_proto(fetch, anchor, shuffle=False):
    e,_=fetch(anchor)
    if e.shape[0]!=27: raise ValueError('Expected 27 labeled support recordings')
    if shuffle:
        # permute the class association only, leaving the feature store untouched.
        p=np.random.default_rng(42+int(anchor)).permutation(27)
        e=e[np.argsort(p)]
    return F.normalize(e,dim=-1)


def pool(fetch, ids, anchor, query, transductive):
    if anchor not in ids or query not in ids or query==anchor or len(set(ids))!=len(ids):
        raise ValueError('Invalid support/query population')
    others=[i for i in ids if i!=anchor and (transductive or i!=query)]
    if not others: return None
    pairs=[fetch(i) for i in others]
    return tuple(torch.cat(x) for x in zip(*pairs))


def blend(e,z,p,config):
    a,g,t=config
    return ((1-a)*z+a*g*(e@p.T))/t


def propagate(p,unlabeled,config,weight,steps,balance=True):
    if unlabeled is None: return p
    e,z=unlabeled; current=p
    for _ in range(steps):
        q=blend(e,z,current,config).softmax(-1)
        if balance:
            for _ in range(8):
                q=q/q.sum(0,keepdim=True).clamp_min(1e-12)
                q=q/q.sum(1,keepdim=True).clamp_min(1e-12)
        # Class-weighted mean keeps the fixed anchor comparable across N.
        update=(q.T@e)/q.sum(0)[:,None].clamp_min(1e-12)
        current=F.normalize(weight*p+(1-weight)*update,dim=-1)
    return current


def tune_tier(episodes,smoke):
    # One encoder per source-room episode; all entries share its basis and
    # no episode includes outer target subjects. Validation GT is scoring only.
    pre=[]
    for ids,fetch,b,gt in episodes:
        emb,z=zip(*(fetch(i) for i in ids)); E=torch.stack(emb); Z=torch.stack(z)
        proto=F.normalize(E,dim=-1); n=len(ids); a,q=np.where(~np.eye(n,dtype=bool))
        e=E[q]; z=Z[q]; p=proto[a]; sims=e@p.transpose(-1,-2)
        # Each episode weights each query person equally.
        y=gt[ids][q].reshape(-1,50,17,3); pre.append((z.reshape(-1,27),sims.reshape(-1,27),b,y))
    configs=list(product(ALPHAS,GAMMAS,TEMPS)); all_scores=[]
    # Calibration scores use frame-level MPJPE. Streaming micro-batches avoids
    # a 120 x samples x frames x joints tensor.
    for a,g,t in configs:
        all_scores.append(torch.cat([rel_score((1-a)*z+a*g*s,b,y,t) for z,s,b,y in pre]).mean())
    index=int(torch.stack(all_scores).argmin()); t1=configs[index]
    # Inductive tuning: propagate on all remaining *other* people. In smoke
    # two people imply an empty pool, so exercise transductive propagation.
    grid=list(product((.5,.8),(1,3),(.2,.5,.7)))
    scores=[]
    for w,steps,alpha in grid:
        c=(alpha,t1[1],t1[2]); values=[]
        for ids,get,b,gt in episodes:
            for anchor in ids:
                p=anchor_proto(get,anchor)
                for query in ids:
                    if query==anchor: continue
                    pp=propagate(p,pool(get,ids,anchor,query,smoke),c,w,steps)
                    e,z=get(query)
                    values.append(rel_score(blend(e,z,pp,c),b,gt[query]).mean())
        scores.append(torch.stack(values).mean())
    j=int(torch.stack(scores).argmin())
    return dict(t1=t1,t1_cv_mm=float(all_scores[index]),t2=grid[j],t2_cv_mm=float(scores[j]))
