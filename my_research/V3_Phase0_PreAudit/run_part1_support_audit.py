"""Part 1: GT support diagnostics; never consumed by a model or hyperparameter fit."""
import sys
from audit_common import DATA_ROOT, GEMINI, ROOMS, dump, frames, keys_for, launch, load_gt, safe

if __name__ == '__main__' and len(sys.argv) == 1:
    raise SystemExit(launch([('run_part1_support_audit.py','--worker')]))

import numpy as np

INTERVALS = {'min_max':(0,100),'p01_p99':(1,99),'p05_p95':(5,95)}


def clamp(points, low, high):
    return np.clip(points,low,high)


def stats(x, frame):
    pct = [0,1,5,25,50,75,95,99,100] if frame else [0,100]
    names = ['min' if k==0 else 'max' if k==100 else f'p{k:02}' for k in pct]
    return {**{'mean':x.mean(0).tolist(),'sd':x.std(0).tolist()},
            **dict(zip(names,np.percentile(x,pct,axis=0).tolist()))}


def error(gt, pred):
    e = pred-gt
    return dict(root_err_mm=float(np.linalg.norm(e,axis=-1).mean()),rmse_xyz_mm=np.sqrt(np.square(e).mean(0)).tolist())


def nn_oracle(target, anchors):
    d = target[:,None,:]-anchors[None,:,:]
    chosen = np.square(d).sum(2).argmin(1)
    out = error(target,anchors[chosen])
    out['min_x_rmse_if_optimized_separately_mm'] = float(np.sqrt(np.square(d[:,:,0]).min(1).mean()))
    return out


def budget(gt):
    # Measured direction/temporal heterogeneity only: freeze the Step21 error shapes and scale magnitudes.
    path = safe(GEMINI/'Step21_E04BlindEval'/'predictions'/'ours_v2_E04.npz')
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['keys'],keys_for(('E04',)))
        np.testing.assert_array_equal(z['target_frames'],frames())
        if z['mode'].item()!='full': raise ValueError(path)
        pred = z['pred'].astype(float)
    if pred.shape != gt.shape or not np.isfinite(pred).all(): raise ValueError(path)
    e = pred-gt
    root, rel = e[:,:,:1], e-e[:,:,:1]
    r0, l0 = (float(np.linalg.norm(v,axis=-1).mean()) for v in (root,rel))
    x0 = float(np.sqrt(np.square(root[...,0]).mean()))
    abs0 = float(np.linalg.norm(e,axis=-1).mean())
    rho = (abs0**2-r0**2-l0**2)/(2*r0*l0)
    rows = []
    for L in (60.,75.,90.,110.):
        orth = float(np.sqrt(270.**2-L**2))
        coupled = float(-rho*L+np.sqrt(270.**2-(1-rho*rho)*L**2))
        lo, hi = 0., 500.
        for _ in range(45):
            mid = (lo+hi)/2
            val = np.linalg.norm(root*(mid/r0)+rel*(L/l0),axis=-1).mean()
            if val < 270.: lo = mid
            else: hi = mid
        rows.append(dict(rel_mm=L, orthogonal_root_limit_mm=orth, orthogonal_x_rmse_proxy_mm=orth*x0/r0,
                         coupled_root_limit_mm=coupled,coupled_x_rmse_proxy_mm=coupled*x0/r0,
                         scaled_error_root_limit_mm=lo,scaled_error_x_rmse_proxy_mm=lo*x0/r0))
    return dict(rows=rows, reference=str(path), effective_rho=rho, pooled_x_to_root_ratio=x0/r0,
                measured_abs_mm=abs0, measured_root_mm=r0,measured_rel_mm=l0,
                note='Scenario estimates, not universal thresholds; X uses the frozen baseline error-shape ratio. No E04 CSI or model selection.')


def run():
    gt = load_gt(keys_for(ROOMS),frames())
    roots = gt[:,:,0].reshape(4,10,27,50,3)
    subject = roots.mean((2,3))
    groups = [(r,roots[i].reshape(-1,3),subject[i]) for i,r in enumerate(ROOMS)]
    src = roots[:3].reshape(-1,3); subsrc = subject[:3].reshape(-1,3)
    target = roots[3].reshape(-1,3)
    groups.insert(3,('E01-E03',src,subsrc))
    out = dict(protocol=dict(recordings=len(gt),selected_frames=frames().tolist(),units='mm',pelvis_idx=0),
               distributions={r:dict(frame=stats(x,True),subject=stats(s,False),subject_means_mm=s.tolist()) for r,x,s in groups},
               overlap={},box_oracles={},nearest_neighbor={})
    for name,x,y in [('frame',src,target),('subject',subsrc,subject[3])]:
        out['overlap'][name] = {}
        for tag,pct in INTERVALS.items():
            lo,hi = np.percentile(x,pct,axis=0)
            inside = (y>=lo)&(y<=hi)
            out['overlap'][name][tag] = dict(low_mm=lo.tolist(),high_mm=hi.tolist(),
                xyz_pct=(100.*inside.mean(0)).tolist(),joint_xyz_pct=float(100.*inside.all(1).mean()))
            if name=='frame' and tag!='p05_p95':
                out['box_oracles'][tag] = error(y,clamp(y,lo,hi))
    out['nearest_neighbor'] = {'30_subject_means':nn_oracle(target,subsrc),
                               '3_room_centers':nn_oracle(target,subject[:3].mean(1))}
    out['budget_270_mm'] = budget(gt[810:])
    dump('part1_support.json',out)
    print(f"Part 1: box {out['box_oracles']}; NN {out['nearest_neighbor']}",flush=True)


if __name__ == '__main__':
    if sys.argv[1:] != ['--worker']: raise SystemExit('Invoke without arguments.')
    run()
