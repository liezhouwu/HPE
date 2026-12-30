"""Subject-equal inference and geometric pose operators (millimetres)."""
import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import cdist


def geomed(x, tol=1e-6, max_iter=200):
    x = np.asarray(x, dtype=float)
    y = x.mean(0)
    for _ in range(max_iter):
        delta = x-y
        distances = np.linalg.norm(delta, axis=-1)
        valid = distances > 1e-12
        weights = np.divide(1, distances, out=np.zeros_like(distances), where=valid)
        gradient = (weights[..., None]*delta).sum(0)
        norm = np.linalg.norm(gradient, axis=-1)
        shrink = 1-np.minimum(1, np.divide((~valid).sum(0), norm, out=np.ones_like(norm), where=norm>0))
        total = weights.sum(0)[..., None]
        step = np.divide(gradient, total, out=np.zeros_like(gradient), where=total>0)*shrink[..., None]
        y += step
        if np.max(np.linalg.norm(step, axis=-1)) <= tol:
            break
    return y


def align_pose(x, y, scale=True):
    """Similarity transform of x into y, with proper rotations only."""
    a, b = x-x.mean(-2, keepdims=True), y-y.mean(-2, keepdims=True)
    u, s, vt = np.linalg.svd(a.swapaxes(-1, -2)@b)
    sign = np.where(np.linalg.det(u@vt) < 0, -1, 1)
    u[..., :, -1] *= sign[..., None]
    z = a@(u@vt)
    if scale:
        var = (a*a).sum(axis=(-1, -2))
        numerator = s[..., :2].sum(-1)+s[..., 2]*sign
        factor = np.divide(numerator, var,
                           out=np.zeros_like(numerator), where=var>1e-20)
        z *= factor[..., None, None]
    return z+y.mean(-2, keepdims=True)


def corr(x, y):
    a, b = x-x.mean(), y-y.mean()
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/denominator) if denominator > 1e-12 else 0.0


def paired(delta):
    delta = np.asarray(delta, float)
    signs = np.random.default_rng(42).choice((-1., 1.), (10000,len(delta)))
    statistic = delta.mean()
    exceed = np.count_nonzero(np.abs(signs@delta/len(delta)) >= abs(statistic)-1e-12)
    return dict(n=len(delta), delta=float(statistic), wins=int((delta>0).sum()), p=(1+int(exceed))/10001)


def holm(rows):
    running = 0.
    for i, row in enumerate(sorted(rows, key=lambda r:r['p'])):
        running = min(1., max(running, (len(rows)-i)*row['p']))
        row['holm_p'] = running
    return rows


def distribution(values):
    x = np.asarray(values, float)
    q10, q25, med, q75, q90 = np.quantile(x,[.1,.25,.5,.75,.9])
    return dict(mean=float(x.mean()), median=float(med), q25=float(q25), q75=float(q75),
                iqr=float(q75-q25), p10=float(q10), p90=float(q90))


def distances(x):
    v = x.reshape(len(x), -1)
    return cdist(v,v)


def r2(y, p, baseline=None):
    if baseline is None:
        baseline = np.mean(y, axis=0)
    ref = np.mean((y-baseline)**2, axis=0)
    return np.divide(ref-np.mean((y-p)**2, axis=0), ref,
                     out=np.full_like(ref, np.nan, dtype=float), where=ref>1e-12)
