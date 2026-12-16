"""Attribute the E04 epoch-24 checkpoint trough without fitting a target correction."""
import csv
from itertools import product
from math import factorial

import numpy as np
import torch

from probe_official_pose_trajectory import OUT, RUN, dt, e04_features, head, load_args, write_score_table
from summarize_pose_attribution import archived_overall


FIELDS = ('constant_root_xyz', 'framewise_root_xyz', 'relative_pose')


def terms(pose):
    root = pose[:, :, :1, :]
    center = root.mean(axis=(0, 1), keepdims=True)
    return center, root - center, pose - root


def attribution(before, after, truth):
    pieces = terms(before), terms(after)
    settings = tuple(product((0, 1), repeat=len(FIELDS)))
    scores = {}
    for setting in settings:
        pred = sum(pieces[source][k] for k, source in enumerate(setting))
        # E04 subjects are consecutive and each contributes 27 complete recordings.
        assert pred.shape == truth.shape == (270, 297, 17, 3)
        d = np.linalg.norm(pred - truth, axis=-1).reshape(10, -1)
        scores[setting] = np.r_[d.mean(), d.mean(axis=1)]
    zero = (0, 0, 0)
    one = (1, 1, 1)
    components = np.zeros((len(FIELDS), 11))
    for i in range(len(FIELDS)):
        for setting in settings:
            if setting[i]:
                continue
            k = sum(setting)
            weight = factorial(k) * factorial(len(FIELDS) - k - 1) / factorial(len(FIELDS))
            flipped = tuple(1 if j == i else x for j, x in enumerate(setting))
            components[i] += weight * (scores[setting] - scores[flipped])
    np.testing.assert_allclose(components.sum(axis=0), scores[zero] - scores[one], atol=1e-9, rtol=0)
    return scores[zero], scores[one], components


def main():
    torch.set_num_threads(1)
    alt = OUT.with_name(OUT.name + '_exhaust')
    with (alt / 'e04_preview_first25.csv').open(encoding='utf-8-sig') as f:
        preview = {int(row['epoch']): float(row['mpjpe_mm']) for row in csv.DictReader(f)}
    assert set(preview) == set(range(1, 26)) and min(preview, key=preview.get) == 24
    model, features, _, keys, archived, truth = e04_features(load_args())
    subjects = dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS
    assert [key[1] for key in keys] == [s for s in subjects for _ in range(27)]
    pred = {'formal_50': archived.astype(np.float64) * 1000}
    truth = truth.astype(np.float64) * 1000
    with torch.inference_mode():
        for epoch in (24, 25):
            ckpt = dt.load_checkpoint(alt / f'epoch_{epoch:03}.pt')
            assert ckpt['epoch'] == epoch
            model.load_state_dict(ckpt['head'], strict=False)
            pred[f'exhaust_{epoch}'] = (torch.cat([head(model, f) for f in features]).cpu().numpy()
                                        .reshape(truth.shape).astype(np.float64) * 1000)
    baseline = archived_overall(RUN / 'results/full/e04_all_seed_42.npz')
    rows = []
    for start in ('exhaust_25', 'formal_50'):
        finish = 'exhaust_24'
        prior, best, effects = attribution(pred[start], pred[finish], truth)
        actual = preview[25] if start == 'exhaust_25' else float(baseline['mpjpe'])
        np.testing.assert_allclose([prior[0], best[0]], [actual, preview[24]], atol=1e-8, rtol=0)
        for i, who in enumerate(('ALL', *subjects)):
            rows.append((start, finish, who, 80190 if i == 0 else 8019, prior[i], best[i],
                         prior[i]-best[i], *effects[:, i]))
        mean_x = [float(terms(pred[name])[0][0, 0, 0, 0]) for name in (start, finish)]
        print(f'E04_TROUGH {start}->{finish} MPJPE={prior[0]:.3f}->{best[0]:.3f} '
              f'effect_constant={effects[0, 0]:+.3f} effect_framewise={effects[1, 0]:+.3f} '
              f'effect_pose={effects[2, 0]:+.3f} Xmean={mean_x[0]:+.3f}->{mean_x[1]:+.3f} '
              f'improved={(prior[1:] > best[1:]).sum()}/10', flush=True)
    write_score_table(alt / 'e04_preview_epoch24_attribution.csv', ('from', 'to', 'subject', 'n_frames',
                        'old_mpjpe_mm', 'new_mpjpe_mm', 'total_gain_mm', *(k + '_gain_mm' for k in FIELDS)), rows)


if __name__ == '__main__':
    main()
