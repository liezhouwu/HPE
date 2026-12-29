"""Test incremental same-frame mean x packet-innovation evidence on real CSI."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from my_method.FullBackboneControl.screen import FRAMES, base, save
from my_method.SourceMotionAudit.label_dependence import score

SEED = 43
RANDOM_WIDTH = 256
SHIFTS = (17, 29)
REAL_ARMS = ('main', 'matched_additive', 'aligned_product', 'shifted_training')
TEMPORAL_ARMS = ('shift_17', 'shift_29', 'clip_mean_context')
FACTORS = ('centroid_dynamic_skill_pct', 'articulation_skill_pct')


def center(x):
    return x - x.mean(1, keepdims=True)


def views(raw):
    x = raw.reshape(*raw.shape[:-2], 19, 6, 10).mean(-2)
    mean = x.mean(-1, keepdims=True)
    dims = x.shape[:-3]
    return mean.reshape(*dims, 57), (x-mean).reshape(*dims, 570)


def read_atlas(root, cache):
    atlas = {}
    for room in base.ROOMS:
        people = [f'S{i:02d}' for i in range(1, 31) if base.room_of(f'S{i:02d}') == room]
        for s in people:
            keys = [(room, s, a) for a in base.ALL_ACTIONS]
            m, r, y = [], [], []
            for key in keys:
                c = np.load(base.cache_path(cache, *key), mmap_mode='r', allow_pickle=False)
                pose = np.load(root.joinpath(*key, 'ground_truth.npy'), allow_pickle=False)
                if c.shape != (297, 1, 3, 114, 10) or pose.shape != (297, 17, 3):
                    raise ValueError(f'invalid source cache or pose: {key}')
                mean, residual = views(c[FRAMES, 0].astype(np.float32))
                m.append(mean)
                r.append(residual)
                y.append(pose[FRAMES].astype(np.float32))
            atlas[s] = (*map(np.stack, (m, r, y)), keys)
        print('loaded source room', room, flush=True)
    return atlas


def select(atlas, people):
    m, r, y, keys = zip(*(atlas[s] for s in people))
    values = [np.concatenate(v) for v in (m, r, y)]
    if not all(np.isfinite(v).all() for v in values):
        raise ValueError('non-finite source data')
    return (*values, sum(keys, []))


def statistics(x):
    return x.mean((0, 1)), np.maximum(x.std((0, 1)), 1e-5)


class Embedding:
    def __init__(self, m, r):
        self.stat = [statistics(m), statistics(r)]
        rng = np.random.default_rng(SEED + 10001)
        self.freq = [rng.standard_normal((v.shape[-1], RANDOM_WIDTH), dtype=np.float32) / np.sqrt(v.shape[-1])
                     for v in (m, r, m, r)]
        self.phase = rng.uniform(0, 2*np.pi, (4, RANDOM_WIDTH)).astype(np.float32)

    def __call__(self, m, r):
        m, r = [(a - b)/s for a, (b, s) in zip((m, r), self.stat)]
        common, response, extra_m, extra_r = [np.cos(x @ w.astype(np.float32) + b)
                                              for x, w, b in zip((m, r, m, r), self.freq, self.phase)]
        raw = np.concatenate((m, r, common, response), axis=-1)
        return raw, extra_m, extra_r


def cross(m, r, condition):
    if condition == 'clip_mean_context':
        return m.mean(1, keepdims=True) * r
    if condition.startswith('shift_'):
        return np.roll(m, int(condition.split('_')[-1]), axis=1) * r
    return m * r


def flat(x):
    return x.reshape(-1, x.shape[-1])


def covariance(x, y):
    return x.T @ y / len(x)


def with_ridge(cov, value):
    return cov + np.eye(len(cov), dtype=cov.dtype) * value


class Readout:
    def __init__(self, common, extra, labels):
        main_stats = statistics(center(common))
        self.main_scale = main_stats[1]
        main = flat(center(common) / self.main_scale)
        self.project = None
        if extra is None:
            all_design = main
        else:
            contrast = flat(center(extra))
            self.project = np.linalg.solve(with_ridge(covariance(main, main), .001), covariance(main, contrast))
            contrast -= main @ self.project
            self.extra_scale = np.maximum(contrast.std(0), 1e-5)
            all_design = np.concatenate((main, contrast / self.extra_scale), axis=-1)
        self.coeff = np.linalg.solve(with_ridge(covariance(all_design, all_design), .1),
                                     covariance(all_design, flat(center(labels.reshape(*labels.shape[:2], 51)))))
        self.anchor = labels.mean((0, 1))
        self.intercept = common.mean((0, 1)) / self.main_scale
        if extra is not None:
            self.extra_intercept = (extra.mean((0, 1)) - self.intercept @ self.project) / self.extra_scale

    def __call__(self, common, extra=None):
        main = common / self.main_scale
        design = main - self.intercept
        if self.project is not None:
            component = (extra - main @ self.project) / self.extra_scale
            design = np.concatenate((design, component - self.extra_intercept), axis=-1)
        return self.anchor + (design @ self.coeff).reshape(*common.shape[:2], 17, 3)


def dynamic(p, y):
    p, y = center(p.astype(np.float64)), center(y.astype(np.float64))
    def partition(a):
        c = a.mean(-2, keepdims=True)
        return c, a-c
    def skill(a, b):
        denom = np.square(b).sum(-1).mean()
        return float(100*(1-np.square(a-b).sum(-1).mean()/denom)) if denom > 0 else None
    return {k: skill(a, b) for k, a, b in zip(FACTORS, partition(p), partition(y))}


def summarize(p, y, keys, held, pooled_official):
    r, s, _ = np.asarray(keys).T
    masks = {s0: s == s0 for s0 in sorted(set(s))}
    by_subject = {s0: dynamic(p[b], y[b]) for s0, b in masks.items()}
    pooled = {}
    for name, b in [('held', r == held), ('seen', r != held)]:
        if b.any():
            metrics = score(p[b], y[b]) if pooled_official else dynamic(p[b], y[b])
            pooled[name] = {k: v for k, v in metrics.items() if k in (*FACTORS, 'mpjpe_mm', 'pa_mpjpe_mm', 'root_error_mm')}
    return dict(**pooled, by_subject=by_subject)


def run_cell(fit, val, held):
    m, r, y, _ = fit
    qm, qr, qy, keys = val
    emb = Embedding(m, r)
    x, cm, rr = emb(m, r)
    qx, qc, qv = emb(qm, qr)
    extra = dict(main=None, matched_additive=(cm + rr)*.5,
                 aligned_product=cm * rr, shifted_training=cross(cm, rr, 'shift_17'))
    extra_query = dict(main=None, matched_additive=(qc + qv)*.5,
                       aligned_product=qc * qv, shifted_training=qc * qv)
    rows = {'zero': summarize(np.broadcast_to(y.mean((0, 1)), qy.shape), qy, keys, held, True)}
    for arm in REAL_ARMS:
        f = Readout(x, extra[arm], y)
        p = f(qx, extra_query[arm])
        rows[arm] = summarize(p, qy, keys, held, True)
        print(held, arm, rows[arm]['held'], flush=True)
        if arm == 'aligned_product':
            for choice in TEMPORAL_ARMS:
                pred = f(qx, cross(qc, qv, choice))
                rows[choice] = summarize(pred, qy, keys, held, False)
    return rows


def gate(rows, people):
    controls = ('matched_additive', 'shifted_training', *TEMPORAL_ARMS)
    def score(slice, key):
        s = {arm: slice(rows[arm])[key] for arm in (*controls, 'aligned_product')}
        if not all(v is not None for v in s.values()):
            return None
        return s['aligned_product']-max(s[a] for a in controls)

    result = {}
    for k in FACTORS:
        delta = score(lambda a: a['held'], k)
        skills = [score(lambda a: a['by_subject'][s], k) for s in people]
        wins = sum(g is not None and g > 0 for g in skills)
        result[k] = dict(gain_pp=delta, wins=wins,
                         passed=delta is not None and delta >= 2 and wins >= 6 and rows['aligned_product']['held'][k] > 0)
    return result


def check():
    rng = np.random.default_rng(107)
    pose = rng.normal(0, .1, (17, 3)).astype(np.float32)
    cm = rng.choice([-1., 1.], (64, 50, 1)).astype(np.float32)
    rr = rng.choice([-1., 1.], (64, 50, 1)).astype(np.float32)
    x = np.concatenate((cm, rr), axis=-1)
    y = pose + cm[..., None] * rr[..., None] * np.array([.1, 0, 0], dtype=np.float32)
    add, joint = Readout(x[:48], (cm + rr)[:48], y[:48]), Readout(x[:48], (cm * rr)[:48], y[:48])
    pred = joint(x[48:], (cm*rr)[48:])
    assert dynamic(pred, y[48:])[FACTORS[0]] > 98
    assert dynamic(add(x[48:], (cm+rr)[48:]), y[48:])[FACTORS[0]] < 1
    wrong = joint(x[48:], cross(cm, rr, 'shift_17')[48:])
    assert dynamic(wrong, y[48:])[FACTORS[0]] < 1
    np.testing.assert_allclose(joint(x[-1:, -1:], (cm*rr)[-1:, -1:]), pred[-1:, -1:], atol=1e-6)
    raw = rng.random((3, 114, 10)).astype(np.float32)
    m, r = views(raw)
    restored = raw.reshape(3, 19, 6, 10).mean(2)
    np.testing.assert_allclose(m.reshape(3, 19, 1) + r.reshape(3, 19, 10), restored, atol=5e-8)
    print('synthetic complementarity, view reconstruction and single-frame checks passed', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--cache-root', type=Path, default=ROOT / 'csi_cache')
    p.add_argument('--dataset-root', type=Path, default=ROOT.parents[1] / 'my_dataset')
    args = p.parse_args()
    check()
    if args.check_only:
        return
    if args.out is None or args.out.exists():
        p.error('specify a new --out path')
    atlas = read_atlas(args.dataset_root, args.cache_root)
    training, validation = base.source_split(SEED)
    report = dict(seed=SEED, frames=list(map(int, FRAMES)), complete=False, cells={})
    for held in base.ROOMS:
        fit = [s for s in training if base.room_of(s) != held]
        held_people = [s for s in atlas if base.room_of(s) == held]
        seen_people = [s for s in validation if base.room_of(s) != held]
        rows = run_cell(select(atlas, fit), select(atlas, seen_people + held_people), held)
        report['cells'][held] = dict(fit=fit, held=held_people, seen=seen_people,
                                     arms=rows, gate=gate(rows, held_people))
        save(args.out, report)
    report['complete'] = True
    report['passed'] = {k: sum(cell['gate'][k]['passed'] for cell in report['cells'].values()) >= 2 for k in FACTORS}
    save(args.out, report)
    print('gate', report['passed'], flush=True)


if __name__ == '__main__':
    main()
