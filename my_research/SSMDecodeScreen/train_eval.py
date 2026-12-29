"""Train and score the four source-only Step 12 sequence decoder arms."""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from my_method.SSMDecodeScreen.build_cache import CACHE, KEYS, ROOMS, PEOPLE, ACTIONS, STATIC, load_record, split_fold
from my_method.SSMDecodeScreen.model import SSMDecodePose
from my_method.AlignedDopplerScreen.screen import geometric_median
from my_method.ComplexSpatialProbe.probe import error_stats, recovery

ARMS = dict(ssm_complex_lag4=(4, 4), ssm_mag_lag4=(4, 1), energy_only_lag4=(4, 0), ssm_complex_lag0=(0, 4))
BASE = 'constant_geom_median'
CONTROLS = ('recording_frame_shuffle', 'ssm_shuffle_only', 'time_reverse_output_realigned')
PRIMARY = 'ssm_complex_lag4'
ENDPOINTS = ('relative_mpjpe_mm', 'recording_dynamic_recovery_pct', 'root_dynamic_recovery_pct')
SEED, EPOCHS, BATCH = 42, 60, 16


def scale_env(env, mu, sigma):
    return torch.cat(((env - mu) / sigma, (env - env.mean(1, keepdim=True)) / sigma), dim=-1)


def fold_scale(env, fit_ids):
    x = env[fit_ids].double()
    return x.mean((0, 1)).float(), x.std((0, 1), unbiased=False).float().clamp_min(1e-6)


def arm_ssm(ssm, retained):
    if retained != 4:
        ssm = ssm.clone()
        ssm[:, retained:] = 0
    return ssm


def permutations(n):
    rng = np.random.default_rng(SEED)
    return np.stack([rng.permutation(50) for _ in range(n)])


def control_forward(model, env, ssm, mode='original', perm=None):
    if mode in CONTROLS[:2]:
        if perm is None or perm.shape != env.shape[:2]:
            raise ValueError('Expected one permutation per recording')
        b = torch.arange(len(env), device=env.device)[:, None, None]
        ssm = ssm.permute(0, 2, 3, 1)[b, perm[:, :, None], perm[:, None, :]].permute(0, 3, 1, 2)
        if mode == CONTROLS[0]:
            env = env.gather(1, perm[..., None].expand_as(env))
    elif mode == CONTROLS[2]:
        return model(env.flip((1,)), ssm.flip((-2, -1))).flip((1,))
    elif mode != 'original':
        raise ValueError(mode)
    return model(env, ssm)


@torch.inference_mode()
def predict(model, env, ssm, mode='original', perm=None):
    model.eval()
    result = []
    for i in range(0, len(env), BATCH):
        sl = slice(i, i+BATCH)
        result.append(control_forward(model, env[sl], ssm[sl], mode,
                                      None if perm is None else perm[sl]))
    return torch.cat(result).cpu().numpy()


def train(env, ssm, y, fit, select, anchor, checkpoint, epochs):
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    model = SSMDecodePose(anchor).to(env.device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    best, history = float('inf'), []
    val_y = y[select].cpu().numpy()
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros(3, device=env.device)
        for idx in fit[torch.randperm(len(fit), generator=rng).numpy()].reshape(-1, BATCH):
            optim.zero_grad(set_to_none=True)
            pred = model(env[idx], ssm[idx])
            diff = pred - y[idx]
            rel = diff[..., :48].reshape(-1, 16, 3).norm(dim=-1).mean()
            root = diff[..., 48:].norm(dim=-1).mean()
            loss = rel + .25 * root
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optim.step()
            total += torch.stack((loss.detach(), rel.detach(), root.detach())) * len(idx)
        p = predict(model, env[select], ssm[select])
        stats = error_stats(p, val_y, 'cross_room')
        score = float(1000 * stats['relative'].mean())
        rec = recovery(stats['rel_dyn'], stats['rel_zero'])[0]
        if not np.isfinite(score) or not np.isfinite(p).all():
            raise ValueError('Nonfinite validation prediction')
        losses = (total / len(fit)).tolist()
        history.append(dict(epoch=epoch, lr=optim.param_groups[0]['lr'], train_loss_m=losses[0],
                            train_relative_loss_m=losses[1], train_root_loss_m=losses[2],
                            select_relative_mpjpe_mm=score, select_recording_dynamic_recovery_pct=rec))
        if score < best:
            best, best_epoch = score, epoch
            tmp = checkpoint.with_suffix('.tmp')
            torch.save(model.state_dict(), tmp)
            tmp.replace(checkpoint)
        sched.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f'  epoch {epoch:02d}/{epochs}: select {score:.2f} mm, dynamic {rec:+.2f}%, best {best_epoch}', flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location=env.device, weights_only=True))
    return model, dict(history=history, best_epoch=best_epoch, best_select=history[best_epoch-1],
                       parameters=sum(p.numel() for p in model.parameters()), checkpoint=str(checkpoint))


def prepend_root(x):
    x = x[..., :48].reshape(*x.shape[:-1], 16, 3)
    return np.concatenate((np.zeros_like(x[..., :1, :]), x), axis=-2)


def pa_per_recording(pred, truth):
    """Batched equivalent of the shared proper-rotation similarity transform."""
    p, y = prepend_root(pred.astype(np.float64)), prepend_root(truth.astype(np.float64))
    ym = y.mean(-2, keepdims=True)
    y0, p0 = y-ym, p-p.mean(-2, keepdims=True)
    u, s, vh = np.linalg.svd(y0.swapaxes(-1, -2) @ p0, full_matrices=False)
    sign = np.linalg.det(vh.swapaxes(-1, -2) @ u.swapaxes(-1, -2)) < 0
    q = np.where(sign, -1., 1.)
    v = vh.swapaxes(-1, -2).copy()
    v[..., -1] *= q[..., None]
    rot = v @ u.swapaxes(-1, -2)
    norm2 = (p0*p0).sum((-2, -1))
    valid = (norm2 > 1e-24) & ((y0*y0).sum((-2,-1)) > 1e-24)
    scale = np.divide(s[..., 0] + s[..., 1] + q*s[..., 2], norm2,
                      out=np.zeros_like(norm2), where=valid)
    aligned = (p0 @ rot) * scale[..., None, None] + ym
    return np.linalg.norm(aligned-y, axis=-1).mean((1, 2))


def summarize(pred, y):
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError('Incomplete or nonfinite predictions')
    stats = error_stats(pred.astype(np.float64), y.astype(np.float64), 'cross_room')
    stats['pa'] = pa_per_recording(pred, y)
    return stats


def group_metrics(stats, ids):
    if not np.any(ids):
        raise ValueError('Empty metrics group')
    def r(a, b):
        return recovery(stats[a][ids], stats[b][ids])
    rel, pool, nr = r('rel_dyn', 'rel_zero')
    root, root_pool, nt = r('root_dyn', 'root_zero')
    return dict(recordings=int(ids.sum()), valid_relative_recordings=nr, valid_root_recordings=nt,
                relative_mpjpe_mm=float(stats['relative'][ids].mean()*1000),
                pa_mpjpe_mm=float(stats['pa'][ids].mean()*1000),
                recording_dynamic_recovery_pct=rel, pooled_dynamic_recovery_pct=pool,
                root_dynamic_recovery_pct=root, root_pooled_dynamic_recovery_pct=root_pool,
                root_dyn_err_mm=float(stats['root_dyn'][ids].mean()*1000))


def report(stats):
    rooms, people, actions = np.asarray(KEYS).T
    static = np.isin(actions, STATIC)
    return dict(overall=group_metrics(stats, np.ones(len(KEYS), bool)),
                large_18=group_metrics(stats, ~static), static_root_9=group_metrics(stats, static),
                by_room={r: group_metrics(stats, rooms == r) for r in ROOMS},
                by_subject={s: group_metrics(stats, people == s) for s in sum(PEOPLE.values(), ())},
                by_action={a: group_metrics(stats, actions == a) for a in ACTIONS})


def inference(scores):
    left = scores[PRIMARY]['original']['by_subject']
    refs = {a: scores[a]['original']['by_subject'] for a in (BASE, *ARMS) if a != PRIMARY}
    refs.update({c: scores[PRIMARY][c]['by_subject'] for c in CONTROLS})
    people = sorted(left)
    signs = np.random.default_rng(SEED).choice((-1., 1.), (10000, len(people)))
    rows = []
    for ref, right in refs.items():
        for metric in ENDPOINTS:
            d = np.array([left[s][metric] - right[s][metric] for s in people])
            obs = d.mean()
            p = (1 + np.count_nonzero(np.abs(signs @ d / len(d)) >= abs(obs)-1e-12)) / (len(signs)+1)
            rows.append(dict(reference=ref, metric=metric, subjects=len(d), mean_delta=float(obs),
                             subject_deltas=dict(zip(people, d.tolist())), p=float(p)))
    prev = 0.
    for i, row in enumerate(sorted(rows, key=lambda x: x['p'])):
        prev = max(prev, min(1., (len(rows)-i)*row['p']))
        row['p_holm'] = prev
    return rows


def atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--out', type=Path, default=HERE/'ssm_decode_E01_E03.json')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='Use 60 for the specified screen')
    args = parser.parse_args()
    if args.epochs < 1 or args.out.exists():
        parser.error('Need positive epochs and a fresh output path')
    started = time.perf_counter()
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    dataset = [load_record(args.cache, key) for key in KEYS]
    arrays = {name: np.stack([r[name] for r in dataset]) for name in dataset[0]}
    del dataset
    labels = np.concatenate((arrays.pop('y_rel').reshape(len(KEYS), 50, 48), arrays.pop('y_root_dyn')), axis=-1)
    y = torch.from_numpy(labels).to(device)
    inputs = {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}
    person = np.asarray(KEYS)[:, 1]
    perm = torch.from_numpy(permutations(len(KEYS))).to(device)
    predictions = {arm: {m: np.full_like(labels, np.nan) for m in ('original', *CONTROLS)
                         if not (arm == 'energy_only_lag4' and m == 'ssm_shuffle_only')} for arm in ARMS}
    predictions[BASE] = {'original': np.full_like(labels, np.nan)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpts = args.out.parent / 'checkpoints' / args.out.stem
    ckpts.mkdir(parents=True, exist_ok=True)
    folds = {}
    for room in ROOMS:
        fold = split_fold(room)
        fit, select, held = (np.flatnonzero(np.isin(person, fold[s])) for s in ('fit', 'select', 'held'))
        assert (len(fit), len(select), len(held)) == (432, 108, 270)
        anchor = geometric_median(prepend_root(labels[fit]), tol=1e-6, max_iter=50)[1:]
        predictions[BASE]['original'][held] = np.r_[anchor.ravel(), np.zeros(3)]
        folds[room] = dict(subjects=fold, median_rel=anchor.tolist(), arms={})
        for arm, (lag, count) in ARMS.items():
            print(f'{room} / {arm}', flush=True)
            env = inputs[f'env_lag{lag}']
            mu, sig = fold_scale(env, fit)
            env = scale_env(env, mu, sig)
            ssm = arm_ssm(inputs[f'ssm_lag{lag}'], count)
            model, training = train(env, ssm, y, fit, select, anchor, ckpts/f'{room}_{arm}.pt', args.epochs)
            training.update(env_mu=mu.tolist(), env_sigma=sig.tolist())
            for mode, buf in predictions[arm].items():
                buf[held] = predict(model, env[held], ssm[held], mode, perm[held])
            folds[room]['arms'][arm] = training
            atomic_json(args.out.with_suffix('.progress.json'), dict(completed_folds=folds))
    scores = {arm: {mode: report(summarize(p, labels)) for mode, p in modes.items()} for arm, modes in predictions.items()}
    result = dict(protocol=dict(rooms=ROOMS, recordings=len(KEYS), seed=SEED, epochs=args.epochs, batch_size=BATCH,
                                optimizer='AdamW', lr=1e-3, weight_decay=1e-2, schedule='cosine', max_grad_norm=1.,
                                root_loss_weight=.25, train_steps_per_epoch=27, device=str(device),
                                torch_version=str(torch.__version__), lag_selection='specified sorted 8/2 per source room',
                                root_recovery='un-centered y_root_dyn vs zero; valid target norm >1e-12',
                                regression='relative: 16/17 for MPJPE; root: all recordings in training',
                                inference='30 paired held subjects, shared seed-42 signs, Holm jointly on 21 tests',
                                reads_e04=False, uses_old_csi_cache=False, cache=str(args.cache)),
                  folds=folds, held=scores, paired_tests=inference(scores), elapsed_seconds=time.perf_counter()-started)
    atomic_json(args.out, result)
    print(f'Saved {args.out} ({result["elapsed_seconds"]:.1f} s)', flush=True)


if __name__ == '__main__':
    main()
