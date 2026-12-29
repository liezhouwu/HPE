"""Exact subject-paired E04 inference. No Monte Carlo and no +1."""
from itertools import product
import numpy as np

SIGNS = np.array(list(product((-1.,1.),repeat=10)))
SIGNS.setflags(write=False)


def exact_flip(deltas):
    d=np.asarray(deltas,dtype=np.float64)
    if d.shape!=(10,) or not np.isfinite(d).all():
        raise ValueError('E04 requires exactly ten finite paired subject differences')
    obs=abs(d.mean())
    return float(np.count_nonzero(np.abs(SIGNS@d/10)>=obs-1e-12)/len(SIGNS))


def holm(values):
    p=np.asarray(values,dtype=float)
    if p.ndim!=1 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Invalid p values')
    order=np.argsort(p,kind='stable'); adj=np.empty_like(p)
    adj[order]=np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adj


PAIRS = (
    ('3x3/GPR','1x27/GPR'),('6x3/GPR','1x27/GPR'),('3x9/GPR','1x27/GPR'),('9x3/GPR','1x27/GPR'),
    ('9x3/GPR','9x3/EB'),('9x3/GPR','ours_v2'),('9x3/GPR','Upper_Nystrom_GPR_F3'),
    ('9x3/GPR','9x3/clip_label_shuffle'),
)


def family(by_subject,ids):
    from config import METRICS, PERSONS
    if tuple(ids)!=PERSONS[30:]:
        raise ValueError('Expected aligned S31–S40 subject pairs')
    rows=[]
    for left,right in PAIRS:
        for metric in METRICS[:2]:
            d=np.array([by_subject[left][s][metric]-by_subject[right][s][metric] for s in ids])
            rows.append(dict(left=left,right=right,metric=metric,delta_mm=float(d.mean()),wins=int((d<0).sum()),
                             n=10,exact_p=exact_flip(d)))
    for row,p in zip(rows,holm([r['exact_p'] for r in rows])):
        row['holm_p']=float(p)
    return rows
