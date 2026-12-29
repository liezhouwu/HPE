'''Source-only GraphPose-Fi test: does odd/even packet agreement identify accurate motion?'''

import json
from pathlib import Path

import numpy as np
import torch

from graph_audit import graph, load_graph
from readout import center
from run import FRAMES, ROOMS, ROOT, SHIFTS, evaluate_predictions_mm

DEVICE = torch.device('cuda')
BINS = 4
ADVANCE_PP = 1.0
ADVANCE_MM = 0.5


def packet_views(x):
    if x.shape[-1] != 10:
        raise ValueError('expected ten CSI packets')
    # Preserve subcarrier and channel order and fill each missing packet with its pair mate.
    return tuple(x[..., k::2].repeat_interleave(2, dim=-1) for k in (0, 1))


def smooth(x):
    left = np.concatenate((x[:, :1], x[:, :-1]), axis=1)
    right = np.concatenate((x[:, 1:], x[:, -1:]), axis=1)
    return (left + 2*x + right) / 4


def agreement(a, b):
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.sum(a*b, axis=-1) / np.maximum(denominator, 1e-12)


def optimal_gain(p, y, axis=None):
    numerator = np.sum(p*y, axis=axis)
    denominator = np.sum(p*p, axis=axis)
    return np.clip(numerator / np.maximum(denominator, 1e-12), 0, 1)


def binned_gate(feature, p, y):
    edges = np.quantile(feature, np.arange(1, BINS) / BINS)
    ids = np.searchsorted(edges, feature, side='right')
    fallback = optimal_gain(p, y)
    gains = np.array([optimal_gain(p[ids == i], y[ids == i]) if np.any(ids == i) else fallback
                      for i in range(BINS)])
    return edges, gains


@torch.inference_mode()
def extract(model, subjects):
    ds = graph.MMFiFrames(ROOT.parents[1] / 'my_dataset', ROOT / 'csi_cache', subjects, labels=True)
    preds, a, b, truth = [], [], [], []
    for i, _ in enumerate(ds.sequences):
        batch, targets = zip(*(ds[i*ds.frame_count + f] for f in FRAMES))
        inputs = torch.from_numpy(np.stack(batch)).to(DEVICE)
        for view, dest in zip((inputs, *packet_views(inputs)), (preds, a, b)):
            points = torch.cat([graph.forward(model, x, DEVICE) for x in view.split(32)])
            dest.append(points.cpu().numpy().astype(np.float64))
        truth.append(np.asarray(targets, dtype=np.float64))
        if (i + 1) % 54 == 0:
            print(f'predicted {i + 1}/{len(ds.sequences)} clips', flush=True)
    return np.asarray(ds.sequences), np.stack(preds), np.stack(a), np.stack(b), np.stack(truth)


def evaluate(ids, pred, a, b, truth):
    pred_c, truth_c = pred.mean(axis=-2), truth.mean(axis=-2)
    frozen_body = pred-pred_c[:, :, None, :] + pred_c.mean(axis=1)[:, None, None, :]
    y, p = center(truth_c), center(pred_c)
    lowpass = smooth(p)
    a, b = center(a.mean(axis=-2)), center(b.mean(axis=-2))
    strength = np.linalg.norm(lowpass, axis=-1)
    quality = agreement(smooth(a), smooth(b))
    result = {}
    for room in ROOMS:
        test = ids[:, 0] == room
        fit = ~test
        if set(ids[fit, 1]) & set(ids[test, 1]):
            raise ValueError('calibration subjects must not overlap researchers’ scoring subjects')
        target = y[test]
        z = lowpass[test]
        g = optimal_gain(lowpass[fit], y[fit])
        ge, gg = binned_gate(quality[fit], lowpass[fit], y[fit])
        me, mg = binned_gate(strength[fit], lowpass[fit], y[fit])
        after_gate = lambda q: z * gg[np.searchsorted(ge, q, side='right')][..., None]
        q = quality[test]
        arm = dict(constant=np.zeros_like(z), raw=p[test], smooth=z,
                   shrink_raw=optimal_gain(p[fit], y[fit])*p[test], shrink_smooth=g*z,
                   packet_average_shrink=optimal_gain(((a+b)/2)[fit], y[fit])*((a+b)/2)[test],
                   magnitude_gate=z*mg[np.searchsorted(me, strength[test], side='right')][..., None],
                   agreement_gate=after_gate(q),
                   **{f'agreement_shift_{k}': after_gate(np.roll(q, k, axis=1)) for k in SHIFTS},
                   oracle_scalar=z*optimal_gain(z, target),
                   oracle_frame=z*optimal_gain(z, target, axis=-1)[..., None])

        def scores(index):
            body, gt, yt = frozen_body[test][index], truth[test][index], target[index]
            truth_energy = np.square(yt).mean()
            values = {}
            for name, motion in arm.items():
                m = motion[index]
                # Preserve the same clip-mean translation after time-varying gain.
                m = center(m)
                # The pointwise oracle is optimized before removal of its mean; projection
                # can only reduce its squared error against the zero-mean target.
                points = (body + m[:, :, None]).reshape(-1, 17, 3)
                mpjpe, pa = evaluate_predictions_mm(points, gt.reshape(-1, 17, 3))
                values[name] = dict(skill_pct=float(100*(1 - np.square(m-yt).mean()/truth_energy)),
                                    mpjpe_mm=mpjpe, pa_mpjpe_mm=pa)
            return values

        held_subjects = ids[test, 1]
        result[room] = dict(calibration_subjects=sorted(set(ids[fit, 1])),
                            test_subjects=sorted(set(held_subjects)), clips=int(test.sum()),
                            shrink_gain=float(g), agreement_edges=ge.tolist(), agreement_gains=gg.tolist(),
                            magnitude_edges=me.tolist(), magnitude_gains=mg.tolist(),
                            mean_replicate_cosine=float(q.mean()), pooled=scores(slice(None)),
                            by_subject={s: scores(held_subjects == s) for s in sorted(set(held_subjects))})
    return result


def main():
    torch.set_num_threads(4)
    report = dict(frames=FRAMES, shifts=SHIFTS, gain_range=[0, 1], bins=BINS,
                  screening_gain_pp=ADVANCE_PP, screening_mpjpe_mm=ADVANCE_MM, seeds={})
    out = Path(__file__).with_name('replicate_42_43_44.json')
    for seed in (42, 43, 44):
        print(f'seed={seed}', flush=True)
        model, subjects, info = load_graph(seed, DEVICE)
        info['folds'] = evaluate(*extract(model, subjects))
        report['seeds'][str(seed)] = info
        for room, fold in info['folds'].items():
            print(room, {k: [round(v['skill_pct'], 3), round(v['mpjpe_mm'], 3)]
                         for k, v in fold['pooled'].items()}, flush=True)
        stage = out.with_suffix('.tmp')
        stage.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        stage.replace(out)


if __name__ == '__main__':
    main()
