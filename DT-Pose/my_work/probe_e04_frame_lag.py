"""Check sensitivity to a constant CSI-to-pose frame offset using archived E04 predictions."""
import json
from pathlib import Path

import numpy as np

from summarize_pose_attribution import HERE, load_predictions, within_recording_correlation, write_rows


def scan_lags(pred, gt, limit):
    # Keep the same ground-truth frames for every lag; never wrap across recordings.
    end = gt.shape[1] - limit
    reference = gt[:, limit:end]
    for lag in range(-limit, limit + 1):
        shifted = pred[:, limit + lag:end + lag]
        errors = shifted - reference
        root_errors = errors[:, :, 0]
        yield (lag, reference.shape[0] * reference.shape[1],
               float(np.linalg.norm(errors, axis=-1).mean(dtype=np.float64)),
               float(np.linalg.norm(root_errors, axis=-1).mean(dtype=np.float64)),
               float(np.linalg.norm(errors - root_errors[:, :, None], axis=-1).mean(dtype=np.float64)),
               within_recording_correlation(shifted[:, :, 0, 0], reference[:, :, 0, 0]))


def main():
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8-sig"))
    dataset = HERE / config["dataset_root"]
    expected = [("E04", f"S{s:02d}", f"A{a:02d}") for s in range(31, 41) for a in range(1, 28)]
    gt = np.stack([np.load(dataset.joinpath(*seq, "ground_truth.npy"), allow_pickle=False) for seq in expected])
    gt = gt.astype(np.float32, copy=False) * 1000
    location = HERE / "attribution"
    results = Path("results/full")
    runs = {
        "sequence_24_epoch_30": HERE / results / "e04_all_seed_42.npz",
        "global_24_pose50_epoch_50": location / "global_24_pose50" / results / "e04_all_epoch_050_seed_42.npz",
        "global_30_pose50_epoch_50": location / "global_30_pose50" / results / "e04_all_epoch_050_seed_42.npz",
    }
    rows = []
    for run, path in runs.items():
        pred = load_predictions(path, expected).astype(np.float32, copy=False) * 1000
        measures = list(scan_lags(pred, gt, limit=30))
        rows.extend((run, *measure) for measure in measures)
        nominal = next(measure for measure in measures if measure[0] == 0)
        best = min(measures, key=lambda measure: measure[2])
        best_r = max(measures, key=lambda measure: measure[5])
        print(f"{run}: nominal {nominal[2]:.3f} mm, best {best[2]:.3f} mm at {best[0]:+d}; "
              f"root centered r nominal {nominal[5]:.3f}, max {best_r[5]:.3f} at {best_r[0]:+d}")
    write_rows(location / "e04_frame_lag_diagnostic.csv",
               ("run", "prediction_frame_offset", "n_frames", "mpjpe_mm", "root_error_mm",
                "root_aligned_mpjpe_mm", "root_x_within_recording_r"), rows)


if __name__ == "__main__":
    main()
