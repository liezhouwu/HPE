"""Check how much of the E04 root-X shift is predictable from MM-Fi's source layouts."""
import json
import sys
from pathlib import Path

import numpy as np

from summarize_pose_attribution import HERE, archived_overall, load_predictions, write_rows

RUN = HERE / "official_p3_fp16_pretrain_run"


def manifest(room):
    return [(f"E{room:02}", f"S{s:02}", f"A{a:02}")
            for s in range(10 * (room - 1) + 1, 10 * room + 1) for a in range(1, 28)]


def labels(root, keys):
    truth = np.stack([np.load(root.joinpath(*k, "ground_truth.npy"), allow_pickle=False) for k in keys])
    if truth.shape != (270, 297, 17, 3) or not np.isfinite(truth).all():
        raise ValueError("Unexpected MM-Fi label coverage")
    return truth.astype(np.float64) * 1000


def main():
    sys.path.insert(0, str(HERE.parents[1]))
    from evaluate.mmfi_evaluation import evaluate_predictions_mm

    conf = json.loads((HERE / "official_p3.json").read_text(encoding="utf-8-sig"))
    root = Path(conf["dataset_root"])
    source = np.stack([labels(root, manifest(room))[:, :, 0, 0] for room in (1, 2, 3)]).reshape(3, 10, 27, 297)
    keys = manifest(4)
    path = RUN / "results/full/e04_all_seed_42.npz"
    pred = load_predictions(path, keys).astype(np.float64) * 1000
    # Predict the orientation shift in Room 2 using only the two configurations of Room 1.
    e1, e2, e3 = source[:, :, :, :296].mean((1, 2, 3))
    source_mean = float(np.mean([e1, e2, e3]))
    source_layout_estimate = e3 + e2 - e1
    pred_mean = float(pred[:, :, 0, 0].mean())
    variants = {"unchanged": 0.0, "source_room1_shift_only": e2 - e1,
                "recenter_x_to_source_mean": source_mean - pred_mean,
                "recenter_x_to_source_layout_estimate": source_layout_estimate - pred_mean}
    # E04 labels are only consulted after all variant offsets are fixed.
    truth = labels(root, keys)
    x = truth[:, :, 0, 0].reshape(10, 27, 297)
    actual = x.mean()
    refs = np.concatenate((source, x[None]))
    print("ROOT_X_MEANS", refs.mean((1, 2, 3)).round(3).tolist(),
          "FIRST_10", refs[:, :, :, :10].mean((1, 2, 3)).round(3).tolist())
    print(f"within-room configuration changes E02-E01={e2-e1:.3f}, E04-E03={actual-e3:.3f}, "
          f"target layout estimate={source_layout_estimate:.3f}, actual={actual:.3f} mm")
    rows = []
    error = pred - truth
    for variant, dx in variants.items():
        shifted = error + np.array([dx, 0.0, 0.0])
        joint_mm = np.linalg.norm(shifted, axis=-1)
        for who, mask in [("ALL", slice(None)), *((f"S{s}", slice(27*(s-31), 27*(s-30))) for s in range(31, 41))]:
            rows.append((variant, who, joint_mm[mask].size // 17, dx, joint_mm[mask].mean(),
                         joint_mm[mask, :, 0].mean(), shifted[mask, :, 0, 0].mean()))
        print(f"ROOT_X_DIAGNOSTIC {variant} dx={dx:+.3f} MPJPE={rows[-11][4]:.3f} "
              f"root={rows[-11][5]:.3f} Xbias={rows[-11][6]:+.3f} mm")
    archived = archived_overall(path)
    baseline, shifted = [evaluate_predictions_mm((pred + np.array([variants[k], 0, 0])).reshape(-1, 17, 3) / 1000,
                                                  truth.reshape(-1, 17, 3) / 1000)
                         for k in ("unchanged", "source_room1_shift_only")]
    np.testing.assert_allclose(baseline, [float(archived[k]) for k in ("mpjpe", "pa_mpjpe")], atol=1e-8, rtol=0)
    np.testing.assert_allclose(shifted, [rows[11][4], baseline[1]], atol=1e-8, rtol=0)
    gains = np.array([a[4] - b[4] for a, b in zip(rows[1:11], rows[12:22], strict=True)])
    print(f"SHARED_EVALUATOR PA={baseline[1]:.6f}->{shifted[1]:.6f}, "
          f"subject gains {gains.min():.3f}..{gains.max():.3f} mm, improved {(gains > 0).sum()}/10")
    # Perturb the source-only estimate by holding out each of the 20 Room 1 training subjects in turn.
    source_people = source[:2, :, :, :296].mean((2, 3))
    offsets = [(e2 - np.delete(source_people[0], i).mean()) for i in range(10)] + [
        np.delete(source_people[1], i).mean() - e1 for i in range(10)]
    other = np.square(error[..., 1:]).sum(axis=-1)
    loo = [float(np.sqrt(np.square(error[..., 0] + dx) + other).mean()) for dx in offsets]
    print(f"LEAVE_ONE_SOURCE_SUBJECT_OUT X shift {min(offsets):.3f}..{max(offsets):.3f} mm, "
          f"E04 MPJPE {min(loo):.3f}..{max(loo):.3f} mm")
    write_rows(HERE / "attribution/official_p3_room_layout_root_x.csv",
               ("variant", "subject", "n_frames", "applied_x_offset_mm", "mpjpe_mm", "root_error_mm",
                "root_x_bias_mm"), rows)
    start = refs[:, :, :, :10].mean((1, 3))
    full = refs.mean((1, 3))
    fields = ("action", *(f"E0{e}_{period}_x_mean_mm" for period in ("first10", "full") for e in range(1, 5)))
    write_rows(HERE / "attribution/official_p3_room_layout_actions.csv", fields,
               [(f"A{a+1:02}", *start[:, a], *full[:, a]) for a in range(27)])
    print("E04 higher than all source layouts:", (start[3] > start[:3].max(0)).sum(),
          "actions in first 10 frames;", (full[3] > full[:3].max(0)).sum(), "actions in all frames")


if __name__ == "__main__":
    main()
