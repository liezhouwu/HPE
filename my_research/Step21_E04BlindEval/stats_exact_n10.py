"""Fixed subject-level comparisons for a single 10-subject E04 cohort."""
import numpy as np

METRICS=('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')
SUBJECTS=tuple(f'S{i:02d}' for i in range(31,41))
EXACT_SIGNS=2*((np.arange(1024)[:,None]>>np.arange(10))&1)-1
MC_SIGNS=np.random.default_rng(42).choice((-1.,1.),size=(10000,10))


def sign_flip(deltas):
    d=np.asarray(deltas,dtype=np.float64)
    if d.shape!=(10,) or not np.isfinite(d).all(): raise ValueError('Expected exactly 10 finite paired subject deltas')
    obs=abs(d.sum()); tol=8*np.finfo(float).eps*np.abs(d).sum()
    count=int(np.count_nonzero(np.abs(EXACT_SIGNS@d)>=obs-tol))
    mc=int(np.count_nonzero(np.abs(MC_SIGNS@d)>=obs-tol))
    return dict(exact_p=count/1024.,exact_count=count,mc_p=(1+mc)/10001.,mean_delta_mm=float(d.mean()),
                diff_std_mm=float(d.std(ddof=0)),win_count=int((d<0).sum()),n_subjects=10)


def holm(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or (p<0).any() or (p>1).any(): raise ValueError('Invalid p values')
    order=np.argsort(p,kind='stable'); result=np.empty_like(p)
    result[order]=np.maximum.accumulate(np.minimum(1.,p[order]*np.arange(len(p),0,-1)))
    return result


def pair(scores,left,right,metric):
    a=scores[left]['by_subject']; b=scores[right]['by_subject']
    if set(a)!=set(SUBJECTS) or set(b)!=set(SUBJECTS): raise ValueError('Unexpected subject IDs')
    return dict(left=left,right=right,metric=metric,**sign_flip([a[s][metric]-b[s][metric] for s in SUBJECTS]))


def adjust(rows):
    adj=holm([r['exact_p'] for r in rows]); mc=holm([r['mc_p'] for r in rows])
    return [dict(r,exact_p_holm=float(a),mc_p_holm=float(b)) for r,a,b in zip(rows,adj,mc)]


def families(scores,models):
    from e04_io import MODELS
    def group(name,refs,metrics):
        rows=[pair(scores,'ours_v2',r,m) for r in refs for m in metrics]
        return dict(name=name,status='complete',size=len(rows),tests=adjust(rows))
    result=[group('1_vs_const',('const_sentinel',),METRICS),group('2_vs_perm',('e04_permuted',),METRICS)]
    for name,metric in (('3a_baselines_abs',METRICS[0]),('3b_baselines_pa',METRICS[3])):
        if set(models)==set(MODELS): result.append(group(name,MODELS,(metric,)))
        else: result.append(dict(name=name,status='incomplete',size=5,missing=[m for m in MODELS if m not in models],tests=[]))
    return result+[group(f'baseline_{m}_4metrics',(m,),METRICS) for m in models]


def permutation():
    p=np.random.default_rng(42).permutation(270)
    h=int(np.arange(1,271)@(p+1))
    assert h==4923349 and not np.array_equal(p,np.arange(270))
    return p,h
