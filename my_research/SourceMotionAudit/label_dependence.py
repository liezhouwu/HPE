'''Counterfactual training-label controls for absolute single-frame CSI regression.'''

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from my_method.MatchedMomentPose import screen as ref


base = ref.base
ARMS = ('aligned', 'shuffle_all', 'shuffle_shape', 'shuffle_centroid', 'clip_mean')


def label_arms(y, seed):
    rng = np.random.default_rng(seed + 10_000)
    index = torch.as_tensor(np.stack([rng.permutation(y.shape[1]) for _ in range(len(y))]), device=y.device)
    shifted = y.gather(1, index[..., None, None].expand_as(y))
    c, cs = y.mean(2, keepdim=True), shifted.mean(2, keepdim=True)
    return dict(aligned=y, shuffle_all=shifted, shuffle_shape=c+(shifted-cs),
                shuffle_centroid=cs+(y-c), clip_mean=y.mean(1, keepdim=True).expand_as(y)), index


def decompose(p, y):
    p, y = [np.asarray(a, dtype=np.float64) for a in (p, y)]
    c, yc = p.mean(2), y.mean(2)
    geometry_error = (p-c[:, :, None])-(y-yc[:, :, None])
    c_error = c-yc

    def ms(a):
        return float(np.square(a).sum(-1).mean()*1e6)

    # Factors of the same squared XYZ error, not additive MPJPE.
    c_clip = c_error.mean(1, keepdims=True)
    g_clip = geometry_error.mean(1, keepdims=True)
    c_dynamic = c_error-c_clip
    g_dynamic = geometry_error-g_clip
    c_zero = ms(base.center(yc, 1))
    result = dict(centroid_clip_bias_mse_mm2=ms(c_clip), centroid_dynamic_mse_mm2=ms(c_dynamic),
                  shape_clip_bias_mse_mm2=ms(g_clip), shape_dynamic_mse_mm2=ms(g_dynamic),
                  root_error_mm=float(np.linalg.norm(p[:, :, 0]-y[:, :, 0], axis=-1).mean()*1e3),
                  centroid_dynamic_skill_pct=100*(1-ms(c_dynamic)/c_zero) if c_zero else None)
    terms = list(result.values())[:4]
    np.testing.assert_allclose(sum(terms), ms(p-y), rtol=1e-9, atol=1e-6)
    return result


def score(p, y):
    return dict(**base.metrics(p, y), **decompose(p, y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(42, 43), required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, default=base.ROOT / 'csi_cache')
    parser.add_argument('--dataset-root', type=Path, default=base.ROOT.parents[1] / 'my_dataset')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists; use a new path')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    report = dict(seed=args.seed, device=args.device, torch=str(torch.__version__), epochs=ref.EPOCHS,
                  batch=2*ref.HALF, train_frames=base.TRAIN_FRAMES.tolist(),
                  eval_frames=base.EVAL_FRAMES.tolist(), folds={})
    for room in base.ROOMS:
        groups = base.split_fold(args.seed, room)
        fit = base.load_split(args, groups['fit'], base.TRAIN_FRAMES)
        select = base.load_split(args, groups['select'], base.EVAL_FRAMES)
        held = base.load_split(args, groups['held'], base.EVAL_FRAMES)
        schedule, _ = ref.make_schedule(fit, args.seed)
        treatments, permutation = label_arms(fit[1], args.seed)
        source_mean = fit[1].mean((0, 1)).cpu().numpy()
        fold = report['folds'][room] = dict(groups=groups, steps_per_epoch=len(schedule[0]),
                                          shuffled_fixed_fraction=(permutation == torch.arange(
                                              permutation.shape[1], device=permutation.device)).float().mean().item(),
                                          arms={})
        y = held[1].cpu().numpy()
        subject = np.array([s for _, s, _ in held[2]])
        fold['source_mean'] = score(np.broadcast_to(source_mean, y.shape), y)
        for arm in ARMS:
            model, result = ref.fit(args.seed, fit, select, schedule, 'none', train_labels=treatments[arm])
            p = base.predict(model, held).cpu().numpy()
            result['held'] = score(p, y)
            result['held_by_subject'] = {s: score(p[subject == s], y[subject == s]) for s in sorted(set(subject))}
            fold['arms'][arm] = result
            h = result['held']
            print(f'{args.seed} {room} {arm} abs={h["mpjpe_mm"]:.3f} '
                  f'shape_skill={h["articulation_skill_pct"]:.3f} centroid_skill={h["centroid_dynamic_skill_pct"]:.3f}',
                  flush=True)
        tmp = args.out.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        tmp.replace(args.out)


if __name__ == '__main__':
    main()
