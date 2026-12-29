"""Calibrate on one labeled subject, evaluate on other people in the same room."""
import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import time

import numpy as np
import torch

from model import CSIEncoder, PoseAE, RootHead, RoomModel, bone_variance, calibrate_room, joint_loss, pose_loss
from my_method.SSMTTAScreen import build_cache as tta
from my_method.SSMDecodeScreen import build_cache as data, train_eval as shared

HERE = Path(__file__).resolve().parent
BASE, NO = shared.BASE, 'no_calib'
C3, C27, MM, RIDGE = 'room_calib_3clip', 'room_calib_27clip', 'mismatched_room_calib_27clip', 'calib_ridge_27clip'
ARMS = (BASE, NO, C3, C27, MM, RIDGE)
GRID = tuple(dict(lr=lr, steps=n, reg=reg) for lr, n, reg in product((.003,.01),(40,80),(.001,.01)))
ALPHAS = (10, 100, 1000)
ROOM, PERSON, ACTION = np.asarray(data.KEYS).T
SUBJECTS = {s: np.flatnonzero(PERSON == s) for s in sorted(set(PERSON))}
PERSON_ROOM = {s: r for r, group in data.PEOPLE.items() for s in group}


def read_record(key):
    data.validate_key(key)
    record = tta.read_record(tta.CACHE, key, ('x', 'y'))
    path = tta.cache_file(data.CACHE, key)
    with np.load(path, allow_pickle=False) as z:
        if tuple(z['key']) != key or z['version'].item() != data.VERSION:
            raise ValueError(f'Wrong Step 12 metadata: {key}')
        np.testing.assert_allclose(z['y_rel'], record['y'], rtol=0, atol=1e-6)
        root = z['y_root_dyn']
    if root.shape != (50, 3) or root.dtype != np.float32 or not np.isfinite(root).all():
        raise ValueError(f'Invalid root target: {key}')
    return record['x'], np.concatenate((record['y'].reshape(50,48), root), axis=-1)


def select_pairs(split):
    selected = tuple(split['select'])
    if len(set(selected)) != 4 or set(selected) & (set(split['fit']) | set(split['held'])):
        raise ValueError('Expected four distinct select subjects only')
    groups = {r: tuple(s for s in selected if PERSON_ROOM[s] == r) for r in data.ROOMS}
    pairs = [(a,b) for group in groups.values() for a in group for b in group if a != b]
    if sorted(len(g) for g in groups.values()) != [0,2,2] or len(pairs) != 4:
        raise ValueError('Expected two subjects per source room')
    return pairs


def rotations(held):
    if len(set(held)) != 10 or len({PERSON_ROOM[s] for s in held}) != 1:
        raise ValueError('Expected ten held subjects from one room')
    return [(s, tuple(o for o in held if o != s)) for s in held]


def top3_actions(fit_y, fit_actions):
    pose, root = fit_y[..., :48], fit_y[..., 48:]
    pose = pose - pose.mean(axis=1, keepdims=True)
    energy = np.sqrt(np.mean(pose**2, axis=(1,2))) + np.sqrt(np.mean(root**2, axis=(1,2)))
    scores = {a: float(energy[fit_actions == a].mean()) for a in data.ACTIONS if a not in data.STATIC}
    if not np.isfinite(list(scores.values())).all():
        raise ValueError('Missing fit actions or nonfinite energy')
    return sorted(scores, key=lambda a: (-scores[a], a))[:3], scores


def batches(n, rng):
    return torch.randperm(n, generator=rng).numpy().reshape(-1,16)


@torch.no_grad()
def predict(model, x):
    return torch.cat([model(b)[0] for b in x.split(27)])


def fit_source(x, y, fit, select, anchor):
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(42)
    yf = y[fit]
    ae = PoseAE(anchor).to(x.device)
    opt = torch.optim.AdamW(ae.parameters(), lr=.002, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 80)
    ae_history = []
    for epoch in range(1, 81):
        losses = []
        for idx in batches(len(fit), rng):
            opt.zero_grad(set_to_none=True)
            pred, z = ae(yf[idx, :, :48])
            loss = (pose_loss(pred, yf[idx, :, :48]) + .001*z.square().mean()
                    + .005*z.diff(n=2, dim=1).square().mean() + .05*bone_variance(pred))
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        sched.step()
        ae_history.append(float(torch.stack(losses).mean()))
        if epoch % 20 == 0:
            print(f'  PoseAE {epoch}/80 loss {ae_history[-1]:.5f}', flush=True)
    ae.eval().requires_grad_(False)
    with torch.no_grad():
        zfit = ae.encode(yf[..., :48])
        recon = float(pose_loss(ae.decode(zfit), yf[..., :48])*1000)
    torch.manual_seed(42)
    rng.manual_seed(42)
    model = RoomModel(ae, CSIEncoder(), RootHead()).to(x.device)
    model.adapter.requires_grad_(False)
    opt = torch.optim.AdamW([*model.csi.parameters(), *model.root.parameters()], lr=.001, weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60)
    xf, xs, ys = x[fit], x[select], y[select]
    best, best_score, best_epoch, history = None, float('inf'), 0, []
    for epoch in range(1,61):
        model.csi.train()
        losses = []
        for idx in batches(len(fit), rng):
            opt.zero_grad(set_to_none=True)
            pred, z = model(xf[idx])
            loss = joint_loss(pred, yf[idx]) + .2*(z-zfit[idx]).square().mean()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        model.eval()
        val = predict(model, xs)
        mm = float(1000*pose_loss(val[..., :48], ys[..., :48]))
        if not np.isfinite(mm):
            raise ValueError('Nonfinite source validation')
        if mm < best_score:
            best, best_score, best_epoch = {k:v.detach().clone() for k,v in model.state_dict().items()}, mm, epoch
        history.append(dict(epoch=epoch, train_loss=float(torch.stack(losses).mean()), select_relative_mpjpe_mm=mm))
        sched.step()
        if epoch % 15 == 0:
            print(f'  Joint source {epoch}/60 select {mm:.2f} mm', flush=True)
    model.load_state_dict(best)
    return model.eval().requires_grad_(False), dict(pose_ae_history=ae_history, fit_ae_recon_mm=recon,
                                                   encoder_history=history, best_epoch=best_epoch)


@dataclass
class Ridge:
    mu: np.ndarray
    sigma: np.ndarray
    intercept: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, x, y, alpha):
        x = x.reshape(-1,171).astype(np.float64)
        y = y.reshape(-1,51).astype(np.float64)
        mu, sigma, intercept = x.mean(0), x.std(0).clip(1e-6), y.mean(0)
        z = (x-mu)/sigma
        w = np.linalg.solve(z.T@z + alpha*np.eye(171), z.T@(y-intercept))
        return cls(mu,sigma,intercept,w)

    def __call__(self, x):
        return ((x-self.mu)/self.sigma @ self.weights + self.intercept).astype(np.float32)


def calibration_ids(s, actions=None):
    ids = SUBJECTS[s]
    return ids if actions is None else ids[np.isin(ACTION[ids], actions)]


def rel_mm(p, y):
    return float(1000*pose_loss(p[..., :48], y[..., :48]))


def tune(model, xs, y, raw, truth, split, top, held_room):
    pairs = select_pairs(split)
    if any(PERSON_ROOM[s] == held_room for pair in pairs for s in pair):
        raise ValueError('Held room entered select tuning')
    trials = {}
    for arm, actions in ((C3,top),(C27,None),(RIDGE,None)):
        entries = []
        for cfg in (GRID if arm != RIDGE else tuple(dict(alpha=a) for a in ALPHAS)):
            rows = []
            for cal, target in pairs:
                fit, ev = calibration_ids(cal, actions), SUBJECTS[target]
                if arm == RIDGE:
                    pred = torch.from_numpy(Ridge.fit(raw[fit], truth[fit], cfg['alpha'])(raw[ev])).to(y.device)
                else:
                    pred = predict(calibrate_room(model, xs[fit], y[fit], cfg), xs[ev])
                rows.append(dict(calibrator=cal, test_subject=target, relative_mpjpe_mm=rel_mm(pred,y[ev])))
            entries.append(dict(config=cfg, pairs=rows, select_relative_mpjpe_mm=float(np.mean([q['relative_mpjpe_mm'] for q in rows]))))
        trials[arm] = dict(grid=entries, selected=min(entries,key=lambda q:q['select_relative_mpjpe_mm']))
    return trials


class RoundScores:
    """Average error components per recording; denominators depend only on truth."""
    def __init__(self, truth):
        self.truth = truth
        self.entries = {a: {} for a in ARMS}
        self.total = {a: {} for a in ARMS}
        self.count = {a: np.zeros(len(truth), int) for a in ARMS}

    def add(self, arm, cal, subjects, prediction):
        ids = np.concatenate([SUBJECTS[s] for s in subjects])
        if arm in (C3,C27,RIDGE) and cal in subjects:
            raise ValueError('Calibrator self evaluation')
        stats = shared.summarize(np.asarray(prediction), self.truth[ids])
        for name, val in stats.items():
            acc = self.total[arm].setdefault(name,np.zeros(len(self.truth)))
            acc[ids] += val
        self.count[arm][ids] += 1
        for i,s in enumerate(subjects):
            mask = np.arange(len(ids))//27 == i
            entries = self.entries[arm].setdefault(s,{})
            if cal in entries:
                raise ValueError('Duplicate calibrator')
            entries[cal] = shared.group_metrics(stats, mask)

    def report(self):
        all_metrics, spread = {}, {}
        for arm in ARMS:
            expected = 4 if arm == MM else 9 if arm in (C3,C27,RIDGE) else 1
            if not (self.count[arm] == expected).all():
                raise ValueError(f'Wrong coverage: {arm}')
            m = shared.report({k:v/self.count[arm] for k,v in self.total[arm].items()})
            spread[arm] = {}
            for s, by_cal in self.entries[arm].items():
                rows = list(by_cal.values())
                summary = m['by_subject'][s]
                values = {k: np.array([row[k] for row in rows]) for k in summary if k.endswith(('_mm','_pct'))}
                if not all(np.isclose(np.mean(v),summary[k],atol=1e-10) for k,v in values.items()):
                    raise ValueError('Round-mean/subject aggregation mismatch')
                spread[arm][s] = dict(count=len(rows), std={k:float(np.std(v)) for k,v in values.items()}, by_calibrator=by_cal)
            all_metrics[arm] = m
        return all_metrics, spread


def paired_tests(scores):
    pairs = [(C3,BASE),(C3,NO),(C27,BASE),(C27,NO),(C27,MM),(C3,MM),(RIDGE,BASE),(RIDGE,NO)]
    people = sorted(SUBJECTS)
    signs = np.random.default_rng(42).choice((-1.,1.),(10000,len(people)))
    rows = []
    for left,right in pairs:
        for metric in shared.ENDPOINTS:
            d = np.array([scores[left]['by_subject'][s][metric]-scores[right]['by_subject'][s][metric] for s in people])
            p = (1+np.count_nonzero(np.abs(signs @ d / len(d)) >= abs(d.mean())-1e-12))/(len(signs)+1)
            rows.append(dict(arm=left,reference=right,metric=metric,mean_delta=float(d.mean()),p=float(p),
                             subjects=len(d),subject_deltas=dict(zip(people,d.tolist()))))
    adjusted = 0.
    for i,row in enumerate(sorted(rows,key=lambda v:v['p'])):
        adjusted=max(adjusted,min(1.,(len(rows)-i)*row['p']))
        row['p_holm']=adjusted
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=HERE/'room_calib_probe_E01_E03.json')
    ap.add_argument('--device',default='cuda')
    args=ap.parse_args()
    if args.out.exists():
        ap.error('Choose a fresh output path')
    start=time.perf_counter()
    torch.backends.cudnn.benchmark=False
    raw,truth=map(np.stack,zip(*(read_record(k) for k in data.KEYS)))
    x,y=(torch.from_numpy(v).to(args.device) for v in (raw,truth))
    scores=RoundScores(truth)
    folds={}
    ckpts=args.out.parent/'checkpoints'/args.out.stem
    ckpts.mkdir(parents=True,exist_ok=True)
    for room in data.ROOMS:
        split=data.split_fold(room)
        fit,select,held=(np.concatenate([SUBJECTS[s] for s in split[k]]) for k in ('fit','select','held'))
        if tuple(map(len,(fit,select,held))) != (432,108,270):
            raise ValueError('Wrong split sizes')
        print(room,flush=True)
        top,energy=top3_actions(truth[fit],ACTION[fit])
        anchor=shared.geometric_median(shared.prepend_root(truth[fit]),tol=1e-6,max_iter=50)[1:]
        xf=x[fit].double()
        mu,sigma=xf.mean((0,1)).float(),xf.std((0,1),correction=0).float().clamp_min(1e-6)
        xs=(x-mu)/sigma
        model,training=fit_source(xs,y,fit,select,anchor)
        trials=tune(model,xs,y,raw,truth,split,top,room)
        configs={a:t['selected']['config'] for a,t in trials.items()}
        print(f'  selected {configs}, Top-3 {top}',flush=True)
        const=np.broadcast_to(np.r_[anchor.ravel(),np.zeros(3,np.float32)],truth[held].shape)
        scores.add(BASE,'none',split['held'],const)
        scores.add(NO,'none',split['held'],predict(model,xs[held]).cpu().numpy())
        for cal,others in rotations(split['held']):
            ev=np.concatenate([SUBJECTS[s] for s in others])
            for arm,actions in ((C3,top),(C27,None),(RIDGE,None)):
                train=calibration_ids(cal,actions)
                if arm == RIDGE:
                    p=Ridge.fit(raw[train],truth[train],configs[arm]['alpha'])(raw[ev])
                else:
                    p=predict(calibrate_room(model,xs[train],y[train],configs[arm]),xs[ev]).cpu().numpy()
                scores.add(arm,cal,others,p)
        for cal in split['select']:
            ids=SUBJECTS[cal]
            p=predict(calibrate_room(model,xs[ids],y[ids],configs[C27]),xs[held]).cpu().numpy()
            scores.add(MM,cal,split['held'],p)
        checkpoint=ckpts/f'{room}.pt'
        torch.save(model.state_dict(),checkpoint)
        folds[room]=dict(subjects=split,selected_actions=top,fit_action_energy=energy,training=training,
                         select_trials=trials,x_mu=mu.tolist(),x_sigma=sigma.tolist(),anchor=anchor.tolist(),checkpoint=str(checkpoint))
        shared.atomic_json(args.out.with_suffix('.progress.json'),dict(folds=folds))
    metrics,spread=scores.report()
    result=dict(protocol=dict(seed=42,rooms=data.ROOMS,recordings=len(truth),device=str(args.device),
                               pose_epochs=80,encoder_epochs=60,batch=16,root_weight=.25,
                               calibrated_targets='one labeled calibrator, disjoint unlabeled test people',
                               nondeployable_as_zero_label_room_transfer=True,uses_e04=False,uses_env=False,
                               uses_raw_mat=False,uses_old_csi_cache=False,ridge_root='direct cached-target regression',
                               nonlinear_root='prediction demeaned over 50 frames; cached target centered over all 297 frames',
                               mismatched_config='same locked K=27 configuration',
                               aggregation='mean per-calibrator metrics per subject; pooled uses recording errors with fixed target denominators',
                               paired='10000 two-sided subject sign flips, joint Holm across 24 tests'),
                folds=folds,held=metrics,across_calibrators=spread,paired_tests=paired_tests(metrics),
                elapsed_seconds=time.perf_counter()-start)
    shared.atomic_json(args.out,result)
    print(f'Saved {args.out} in {result["elapsed_seconds"]:.1f}s',flush=True)


if __name__ == '__main__':
    main()
