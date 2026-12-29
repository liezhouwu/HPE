"""Fit two source stages, select subject-local adaptation on source validation, score held."""
import argparse
import copy
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

from build_cache import CACHE, HERE, SSM_CHANNEL, SSM_NAME, VERSION, read_record, source
from model import BasisAdapter, CSIEncoder, PoseAE, PoseSystem, bone_variance, pose_loss, safe_cosine_ssm, ssm_pearson_loss
from my_method.SSMDecodeScreen import train_eval as shared

BASE = shared.BASE
NO_TTA = 'no_tta'
CSI = 'tta_csi_ssm'
SHUFFLE = 'tta_shuffled_ssm'
ORACLE = 'tta_gt_ssm_oracle'
ARMS = (NO_TTA, CSI, SHUFFLE, ORACLE, BASE)
METRICS = ('relative_mpjpe_mm', 'pa_mpjpe_mm', 'recording_dynamic_recovery_pct', 'pooled_dynamic_recovery_pct')
GRID = tuple(dict(lr=lr, steps=steps, prior=prior, gate=.1)
             for lr, steps, prior in product((.003, .01), (30, 60), (.05, .2)))


def batches(idx, generator):
    return idx[torch.randperm(len(idx), generator=generator).numpy()].reshape(-1, 16)


def ae_objective(ae, y):
    pred, z = ae(y)
    return (pose_loss(pred, y) + .001*z.square().mean()
            + .005*z.diff(n=2, dim=1).square().mean() + .05*bone_variance(pred))


def fit_manifold(y, fit, anchor):
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(42)
    ae = PoseAE(anchor).to(y.device)
    opt = torch.optim.AdamW(ae.parameters(), lr=.002, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 80)
    hist = []
    for epoch in range(1, 81):
        losses = []
        for ids in batches(fit, rng):
            opt.zero_grad(set_to_none=True)
            loss = ae_objective(ae, y[ids])
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        hist.append(float(torch.stack(losses).mean()))
        sched.step()
        if epoch % 20 == 0:
            print(f'  PoseAE {epoch}/80 loss {hist[-1]:.5f}', flush=True)
    ae.eval().requires_grad_(False)
    with torch.no_grad():
        z = torch.cat([ae.encode(y[ids]) for ids in np.array_split(fit, 27)])
        mu, sigma = z.mean((0, 1)), z.std((0, 1), correction=0)
        v_z_fit = z.var(dim=1, correction=0).mean().item()
        fit_recon = float(pose_loss(ae.decode(z), y[fit])*1000)
    return ae, z, mu, sigma, dict(history=hist, fit_recon_mm=fit_recon, v_z_fit=v_z_fit,
                                    fit_mu=mu.tolist(), fit_sigma=sigma.tolist())


def fit_encoder(ae, zfit, x, y, fit, select):
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(42)
    csi = CSIEncoder().to(x.device)
    opt = torch.optim.AdamW(csi.parameters(), lr=.001, weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60)
    best_score, best, hist = float('inf'), None, []
    xf, yf = x[fit], y[fit]
    for epoch in range(1, 61):
        csi.train()
        losses = []
        for ids in batches(np.arange(len(fit)), rng):
            opt.zero_grad(set_to_none=True)
            z = csi(xf[ids])
            loss = pose_loss(ae.decode(z), yf[ids]) + .2*(z-zfit[ids]).square().mean()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        csi.eval()
        with torch.no_grad():
            mm = float(pose_loss(ae.decode(csi(x[select])), y[select])*1000)
        if not np.isfinite(mm):
            raise ValueError('Nonfinite source validation')
        if mm < best_score:
            best_score, best, best_epoch = mm, copy.deepcopy(csi.state_dict()), epoch
        hist.append(dict(epoch=epoch, loss=float(torch.stack(losses).mean()), select_relative_mpjpe_mm=mm))
        sched.step()
        if epoch % 15 == 0:
            print(f'  CSI encoder {epoch}/60 select {mm:.2f} mm', flush=True)
    csi.load_state_dict(best)
    return PoseSystem(ae, csi, BasisAdapter().to(x.device)).eval().requires_grad_(False), dict(history=hist, best_epoch=best_epoch)


def adapt_subject(model, x, target, weights, mu, sigma, config):
    """Inputs are CSI/SSM only; call separately for each subject and arm."""
    work = copy.deepcopy(model).eval().requires_grad_(False)
    work.adapter.requires_grad_(True)
    optimizer = torch.optim.AdamW(work.adapter.parameters(), lr=config['lr'], weight_decay=0.)
    for _ in range(config['steps']):
        optimizer.zero_grad(set_to_none=True)
        pred, z = work(x)
        align = ssm_pearson_loss(pred, target)
        prior = ((z-mu)/(sigma+1e-4)).square().mean() + work.adapter.penalty()
        gate = ((1-weights)*z.var(dim=1, correction=0).mean(-1)).mean()
        loss = align + config['prior']*prior + config['gate']*gate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(work.adapter.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        result, z = work(x)
        archive = dict(ssm_loss=float(ssm_pearson_loss(result, target)), latent_time_var=float(z.var(dim=1, correction=0).mean()))
    return result, work, archive


def score(pred, y, ids):
    p, gt = (np.pad(t, ((0, 0), (0, 0), (0, 3))) for t in (pred, y))
    stats = shared.summarize(p, gt)
    rooms, people, actions = np.asarray(source.KEYS)[ids].T
    static = np.isin(actions, source.STATIC)
    def group(mask):
        row = shared.group_metrics(stats, mask)
        return {key: row[key] for key in ('recordings', *METRICS)}
    return dict(overall=group(np.ones(len(ids), bool)), large_18=group(~static), static_root_9=group(static),
                by_room={r: group(rooms == r) for r in sorted(set(rooms))},
                by_subject={s: group(people == s) for s in sorted(set(people))},
                by_action={a: group(actions == a) for a in source.ACTIONS})


def paired_tests(scores):
    pairs = [(CSI, BASE), (CSI, NO_TTA), (CSI, SHUFFLE), (ORACLE, BASE), (ORACLE, NO_TTA), (ORACLE, CSI)]
    people = sorted(scores[CSI]['by_subject'])
    signs = np.random.default_rng(42).choice((-1, 1), (10000, len(people)))
    rows = []
    for left, right in pairs:
        for metric in (METRICS[0], METRICS[2], METRICS[3]):
            d = np.array([scores[left]['by_subject'][s][metric]-scores[right]['by_subject'][s][metric] for s in people])
            obs = d.mean()
            p = (1+np.count_nonzero(np.abs(signs @ d / len(d)) >= abs(obs)-1e-12))/(len(signs)+1)
            rows.append(dict(arm=left, reference=right, metric=metric, subjects=len(d), mean_delta=float(obs),
                             subject_deltas=dict(zip(people, d.tolist())), p=float(p)))
    prev = 0.
    for i, row in enumerate(sorted(rows, key=lambda r: r['p'])):
        prev = max(prev, min(1., (len(rows)-i)*row['p']))
        row['p_holm'] = prev
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', type=Path, default=HERE/'ssm_tta_E01_E03.json')
    args = ap.parse_args()
    if args.out.exists():
        ap.error('Choose a fresh output path')
    start = time.perf_counter()
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    meta = json.loads((CACHE/'cache_meta.json').read_text(encoding='utf8'))
    if meta['version'] != VERSION or meta['recordings'] != 810 or meta['ssm_channel'] != SSM_CHANNEL:
        raise ValueError('Unexpected cache metadata')
    # Non-oracle TTA is given no labels; fit/select labels are loaded per fold.
    records = [read_record(CACHE, k, ('x', 'target', 'energy')) for k in source.KEYS]
    x, target, energy = (torch.from_numpy(np.stack([r[k] for r in records])).to(device) for k in ('x', 'target', 'energy'))
    person = np.asarray(source.KEYS)[:, 1]
    by_person = {s: np.flatnonzero(person == s) for s in sorted(set(person))}
    perm = torch.as_tensor(shared.permutations(len(person)), device=device)
    r = torch.arange(len(person), device=device)[:, None, None]
    shuffled = target[r, perm[:, :, None], perm[:, None, :]]
    shape = (len(person), 50, 48)
    predictions = {a: np.full(shape, np.nan, np.float32) for a in ARMS}
    truth = np.full(shape, np.nan, np.float32)
    folds = {}
    ckpt_dir = args.out.parent/'checkpoints'/args.out.stem
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def load_y(ids):
        return np.stack([read_record(CACHE, source.KEYS[i], ('y',))['y'] for i in ids]).reshape(-1, 50, 48)

    for room in source.ROOMS:
        print(room, flush=True)
        subjects = source.split_fold(room)
        fit, select, held = (np.flatnonzero(np.isin(person, subjects[s])) for s in ('fit','select','held'))
        if tuple(map(len,(fit,select,held))) != (432,108,270):
            raise ValueError('Wrong split sizes')
        y = torch.zeros(shape, device=device)
        y[fit] = torch.from_numpy(load_y(fit)).to(device)
        y[select] = torch.from_numpy(load_y(select)).to(device)
        anchor = shared.geometric_median(shared.prepend_root(y[fit].cpu().numpy()), tol=1e-6, max_iter=50)[1:]
        ae, zfit, mu, sigma, manifold = fit_manifold(y, fit, anchor)
        # No cross-recording X statistics enter the input except these fit-only z scores.
        xf = x[fit].double()
        x_mu, x_sigma = xf.mean((0,1)).float(), xf.std((0,1), correction=0).float().clamp_min(1e-6)
        xs = (x-x_mu)/x_sigma
        model, encoder = fit_encoder(ae, zfit, xs, y, fit, select)
        med_energy = energy[fit].median()
        weights = torch.sigmoid(torch.log((energy+1e-12)/(med_energy+1e-12)))
        def adapt(s, ssm, config):
            ids = by_person[s]
            if len(ids) != 27:
                raise ValueError('Need exactly 27 recordings for a single subject')
            return adapt_subject(model, xs[ids], ssm, weights[ids], mu, sigma, config)
        trials = []
        for cfg in GRID:
            recordings = {}
            for s in subjects['select']:
                ids = by_person[s]
                pred, _, _logs = adapt(s, target[ids], cfg)
                recordings[s] = float(pose_loss(pred, y[ids])*1000)
            trials.append(dict(config=cfg, select_mm=float(np.mean(list(recordings.values()))), by_subject_mm=recordings))
        chosen = min(trials, key=lambda t: t['select_mm'])
        config = chosen['config']
        with torch.no_grad():
            select_no_tta = float(pose_loss(model(xs[select])[0], y[select])*1000)
        print(f'  select config {config}; {chosen["select_mm"]:.2f} mm vs no TTA {select_no_tta:.2f} mm', flush=True)
        by_subject = {}
        for s in subjects['held']:
            ids = by_person[s]
            with torch.no_grad():
                predictions[NO_TTA][ids] = model(xs[ids])[0].cpu().numpy()
            predictions[BASE][ids] = anchor.ravel()
            by_subject[s] = {}
            for name, t in ((CSI,target), (SHUFFLE,shuffled)):
                pred, _, logs = adapt(s, t[ids], config)
                predictions[name][ids] = pred.cpu().numpy()
                by_subject[s][name] = logs
        # Evaluation and explicitly labeled oracle only, after held CSI adaptations finish.
        truth[held] = load_y(held)
        held_tensor = torch.from_numpy(truth[held]).to(device)
        with torch.no_grad():
            re, _ = ae(held_tensor)
            manifold['held_oracle_recon_mm'] = float(pose_loss(re, held_tensor)*1000)
        for s in subjects['held']:
            ids = by_person[s]
            oracle_target = safe_cosine_ssm(torch.from_numpy(truth[ids]).to(device))
            pred, _, logs = adapt(s, oracle_target, config)
            predictions[ORACLE][ids] = pred.cpu().numpy()
            by_subject[s][ORACLE] = logs
        torch.save(model.state_dict(), ckpt_dir/f'{room}.pt')
        folds[room] = dict(subjects=subjects, pose_ae=manifold, encoder=encoder, fit_anchor=anchor.tolist(),
                           x_mu=x_mu.tolist(), x_sigma=x_sigma.tolist(), fit_median_raw_energy=float(med_energy),
                           select_grid=trials, selected=chosen, select_no_tta_mm=select_no_tta, held_adaptation=by_subject)
        shared.atomic_json(args.out.with_suffix('.progress.json'), dict(folds=folds))
    held_scores = {a: score(predictions[a], truth, np.arange(len(person))) for a in ARMS}
    protocol = dict(seed=42, recordings=len(person), rooms=source.ROOMS, device=str(device),
                    channel=SSM_CHANNEL, channel_name=SSM_NAME, ssm_source='ssm_lag4',
                    pose_epochs=80, csi_epochs=60, train_batch=16, tta_batch=27,
                    tta_selection='select CSI relative MPJPE, no step-zero grid candidate',
                    x_normalization='recording demean/RMS then fit-only per-feature z-score',
                    energy_gate='sigmoid(log((energy+1e-12)/(fit median+1e-12)))',
                    proximal='sum squared Frobenius of V, W_z, b_x, b_z',
                    uses_env=False, uses_e04=False, old_csi_cache=False,
                    oracle=dict(arm=ORACLE, deployable=False, uses_held_labels=True),
                    inference='30 subjects, seed 42, 10000 two-sided paired flips, joint Holm across 18 tests')
    shared.atomic_json(args.out, dict(protocol=protocol, cache_ridge=meta['ridge'], folds=folds,
                                      held=held_scores, paired_tests=paired_tests(held_scores),
                                      elapsed_seconds=time.perf_counter()-start))
    print(f'Saved {args.out} in {time.perf_counter()-start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
