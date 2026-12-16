"""Preview a fixed prefix of the saved replay, without selecting for training."""
from argparse import ArgumentParser
import sys

import numpy as np
import torch

from probe_official_pose_trajectory import (EPOCHS, OUT, dt, e04_features, group_e04_head_batches,
                                            head, load_args, load_live_scores, write_score_table)
from summarize_official_p3_selection import s31_selected


def main():
    sys.path.insert(0, str(dt.HERE.parents[1]))
    from evaluate.mmfi_evaluation import evaluate_predictions_mm

    torch.set_num_threads(1)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--through', type=int, choices=(25, 35), default=25)
    cutoff = parser.parse_args().through
    prefix = f'e04_preview_first{cutoff}'
    epochs = tuple(range(1, cutoff + 1))
    alt = OUT.with_name(OUT.name + "_exhaust")
    paths = {e: alt / f"epoch_{e:03}.pt" for e in epochs}
    assert all(p.is_file() for p in paths.values()), "Wait until all first-half checkpoints exist"
    model, feats, _, keys, archived, truth = e04_features(load_args())
    subjects = dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS
    assert [key[1] for key in keys] == [s for s in subjects for _ in range(27)]
    truth = truth.reshape(-1, 17, 3).astype(np.float64)
    live = load_live_scores(alt)
    assert all(e in live for e in EPOCHS if e <= epochs[-1]), "Missing corresponding results from live watch"
    rows, best, subject_scores = [], None, {}
    with torch.inference_mode():
        if cutoff > 25:
            feats = group_e04_head_batches(model, feats, archived)
        for epoch, path in paths.items():
            snap = dt.load_checkpoint(path)
            assert snap['epoch'] == epoch
            model.load_state_dict(snap['head'], strict=False)
            pred = torch.cat([head(model, f) for f in feats]).cpu().numpy()
            distances = np.linalg.norm((pred - truth) * 1000, axis=-1)
            assert np.isfinite(distances).all()
            row = (epoch, len(pred), float(distances.mean()), float(distances[:, 0].mean()), snap['train_mse'])
            if epoch in live:
                np.testing.assert_allclose(row[2:4], live[epoch][2:5:2], atol=1e-4, rtol=0)
            rows.append(row)
            for subject, value in zip(subjects, distances.reshape(10, -1).mean(axis=1), strict=True):
                subject_scores[epoch, subject] = dict(mpjpe_mm=float(value))
            if best is None or row[2] < best[0][2]:
                best = row, pred
            print(f"E04_PREVIEW epoch={epoch} MPJPE={row[2]:.3f} root={row[3]:.3f}", flush=True)
    row, pred = best
    mp, pa = evaluate_predictions_mm(pred, truth)
    np.testing.assert_allclose(mp, row[2], atol=1e-8, rtol=0)
    best_common = min((r for r in rows if r[0] in EPOCHS), key=lambda r: (r[2], r[0]))
    write_score_table(alt / f'{prefix}.csv', ('epoch', 'n_frames', 'mpjpe_mm', 'root_error_mm',
                                                       'source_train_mse'), rows)
    write_score_table(alt / f'{prefix}_by_subject.csv', ('epoch', 'subject', 'n_frames', 'mpjpe_mm'),
                      ((e, s, 8019, r['mpjpe_mm']) for (e, s), r in subject_scores.items()))
    s31_choice = s31_selected(subject_scores, epochs, ('mpjpe_mm',))
    s32_hindsight = min(epochs, key=lambda e: sum(subject_scores[e, s]['mpjpe_mm'] for s in dt.TARGET_SUBJECTS))
    error_held_out = lambda e: sum(subject_scores[e, s]['mpjpe_mm'] for s in dt.TARGET_SUBJECTS) / len(dt.TARGET_SUBJECTS)
    dt.atomic_save(alt / f'{prefix}.json', dict(diagnostic_only=True, last_epoch=cutoff, n_frames=len(pred),
                   best_epoch=row[0], best_mpjpe_mm=mp, pa_mpjpe_at_best_mm=pa, root_error_at_best_mm=row[3],
                   best_common_epoch=best_common[0], best_common_mpjpe_mm=best_common[2],
                   extra_selection_gain_mm=best_common[2] - mp,
                   s31_diagnostic_selected=s31_choice,
                   s32_s40_hindsight_epoch=s32_hindsight,
                   s32_s40_hindsight_mpjpe_mm=error_held_out(s32_hindsight)))
    print(f"E04_S31_ONLY {s31_choice}; held-out hindsight={s32_hindsight}/{error_held_out(s32_hindsight):.3f}", flush=True)
    print(f"E04_PREVIEW best_epoch={row[0]} MPJPE={mp:.3f} PA={pa:.3f}; "
          f"common_best_epoch={best_common[0]} common_MPJPE={best_common[2]:.3f}", flush=True)


if __name__ == '__main__':
    main()
