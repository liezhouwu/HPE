"""Equal-subject summaries and paired, two-sided sign flips."""
import numpy as np


def finite_mean(a,axis=0):
    a=np.asarray(a,dtype=float)
    count=np.isfinite(a).sum(axis=axis)
    return np.divide(np.nansum(a,axis=axis),count,out=np.full(np.shape(count),np.nan),where=count>0)


def subjects(matrix,people):
    return np.stack([finite_mean(matrix[people==p]) for p in np.unique(people)])


def holm(p):
    p=np.asarray(p,dtype=float)
    order=np.argsort(p,kind='stable'); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out


def paired(family,seed=42,draws=10_000):
    if not family: return []
    n=len(family[0][1]); rng=np.random.default_rng(seed)
    signs=rng.choice([-1.,1.],size=(draws,n)); rows=[]
    for label,delta,better in family:
        d=np.asarray(delta,dtype=float)
        if d.shape!=(n,) or not np.isfinite(d).all():
            raise ValueError(f'Invalid paired coverage for {label}')
        obs=float(d.mean())
        p=(1+np.count_nonzero(np.abs(signs@d/n)>=abs(obs)-1e-12))/(draws+1)
        rows.append(dict(comparison=label,delta=obs,p=float(p),n=n,wins=int((d*better>1e-12).sum())))
    for row,p in zip(rows,holm([r['p'] for r in rows])):
        row['holm_p']=float(p)
    return rows


def sanitize(a):
    if isinstance(a,np.ndarray): return sanitize(a.tolist())
    if isinstance(a,np.generic): return sanitize(a.item())
    if isinstance(a,float) and not np.isfinite(a): return None
    if isinstance(a,dict): return {k:sanitize(v) for k,v in a.items()}
    if isinstance(a,(tuple,list)): return [sanitize(v) for v in a]
    return a
