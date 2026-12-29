"""Fixed-label-budget, subject-disjoint F3 root-only spatial audit."""
import numpy as np
import torch


def root_predict(x,y,q,cfg,method):
    from algebra import standardize, ridge, gpr
    x=x.reshape(-1,x.shape[-1]); y=y.reshape(-1,3); shape=q.shape[:-1]
    norm=standardize(x); fit=norm(x); query=norm(q.reshape(-1,x.shape[-1])); chunks=query.split(1350)
    if method=='Ridge': solver=ridge(fit,y,cfg['alpha'])
    else:
        predict=gpr(fit,y,cfg['length']*fit.shape[-1],cfg['noise'])
        solver=lambda a:predict(a,cfg['beta'])
    return torch.cat([solver(a) for a in chunks]).reshape(*shape,3)


def budgets(ids):
    ids=np.array(ids,dtype=int); n=len(ids)
    if n not in (2,10) or len(set(ids))!=n or not np.isin(ids,np.arange(30)).all() or len(set(ids//10))!=1:
        raise ValueError('Invalid room membership')
    rng=np.random.default_rng(42); cycle=rng.permutation(ids)
    for k in (1,3,9):
        for i in range(n):
            real_k=min(k,n-1)
            # A cyclic block design gives exactly k supports and (10-k)
            # queries per subject over 10 groups; overlapping query sets are necessary.
            support=cycle[(i+np.arange(real_k))%n]
            test=np.sort(np.setdiff1d(ids,support))
            actions=np.array_split(rng.permutation(27),real_k)
            samples=np.array([(s,a) for s,aa in zip(support,actions) for a in aa])
            if samples.shape!=(27,2) or len(set(samples[:,1]))!=27 or set(samples[:,0])&set(test):
                raise ValueError('Invalid label budget')
            yield k,i,samples,test


def score_root(gt,pred):
    err=pred-gt
    return torch.cat((err.norm(dim=-1).mean((1,2))[:,None],err.square().mean((1,2))),dim=1)


def evaluate(history,ids,room,put):
    gt,r0,x= [history[k] for k in ('gt','root','f3')]; f=history['folds'][room]
    for k,fold,pairs,q in budgets(ids):
        u,a=pairs.T; sample_gt=gt[u,a,...,0,:]; base=r0[u,a]
        diff=(sample_gt-base).mean((0,1))-f['prior']; var=f['variance']/len(set(u)); shift=f['prior']+(1-var/(diff.square()+1e-12)).clamp(0,1)*diff
        y=sample_gt-base-shift
        # Rank diagnostics exclude action labels; one support location has rank 0.
        by_person=torch.stack([sample_gt[u==i].mean((0,1)) for i in np.unique(u)])
        sv=torch.linalg.svdvals(by_person-by_person.mean(0)); rank=int((sv>1.e-3).sum())
        for method in ('Ridge','GPR_Gated'):
            if k==1 and method=='GPR_Gated':
                qq,pred=f['gpr'][int(u[0])]; pred=pred[[qq.index(j) for j in q]]
            else:
                pred=r0[q]+shift+root_predict(x[u,a],y,x[q],f['config']['models'][method]['params'],method)
            put(f'R_Budget27_{k}Subj/{method}',q,score_root(gt[q,...,0,:],pred),fold,rank)
