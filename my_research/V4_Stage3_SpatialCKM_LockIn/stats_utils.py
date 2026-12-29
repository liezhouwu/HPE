"""Equal-subject paired tests; repeated calibration folds are not observations."""
import numpy as np
from config import METRICS, SEED

FIELDS = (*METRICS, 'root_rmse_x_mm', 'root_rmse_y_mm', 'root_rmse_z_mm')


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind='stable')
    out = np.empty_like(p)
    out[order] = np.minimum(1., np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out


def family(pairs):
    rng = np.random.default_rng(SEED)
    signs = rng.choice([-1.,1.], size=(10_000,30))
    rows = []
    for left, right, names, a, b in pairs:
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.shape != (30,len(names)) or not np.isfinite(a-b).all():
            raise ValueError('Expected 30 aligned finite paired subject rows')
        for name, d in zip(names, (a-b).T):
            obs = float(d.mean())
            p = (1+int((np.abs(signs@d/30)>=abs(obs)-1e-12).sum()))/10001
            rows.append(dict(left=left,right=right,metric=name,delta=obs,raw_p=p,wins=int((d<0).sum()),n=30))
    for row, p in zip(rows, holm([r['raw_p'] for r in rows])):
        row['holm_p'] = float(p)
    return rows
