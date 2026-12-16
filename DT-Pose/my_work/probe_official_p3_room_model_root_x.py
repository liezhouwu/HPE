"""Compare the fixed DT-Pose head's root localization on source rooms and E04."""
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import run_official_p3 as runner
from probe_official_pose_trajectory import RUN, load_args
from summarize_pose_attribution import load_predictions, write_rows


FRAMES = (0, 98, 197, 295)  # Same four source-training-eligible indices for every recording.


def measure(predicted, truth):
    diff = (predicted.astype(np.float64) - truth) * 1000
    pred_x = predicted[..., 0, 0].astype(np.float64) * 1000
    true_x = truth[..., 0, 0].astype(np.float64) * 1000
    room_correlation = float(np.corrcoef(pred_x.ravel(), true_x.ravel())[0, 1])
    constant_root_x = true_x.mean()
    fixed_x_mae = np.abs(true_x - constant_root_x).mean()
    return (pred_x.size, pred_x.mean(), true_x.mean(), diff[..., 0, 0].mean(),
            np.abs(diff[..., 0, 0]).mean(), fixed_x_mae, room_correlation,
            np.linalg.norm(diff[..., 0, :], axis=-1).mean(), np.linalg.norm(diff, axis=-1).mean())


def main():
    torch.set_num_threads(1)
    args = load_args()
    data = runner.SourceFrames(args.dataset_root, pairs=False, use_cache=True)
    assert len(data.paths) == 810
    checkpoint = runner.dt.load_checkpoint(RUN / "checkpoints/seed_42/full/best.pt")
    assert checkpoint["phase"] == "train" and checkpoint["epoch"] == 50
    model = runner.dt.pose_model().eval()
    model.load_state_dict(checkpoint["state_dict"])
    del checkpoint
    keys = [("E04", f"S{s}", a) for s in range(31, 41) for a in runner.dt.ALL_ACTIONS]
    base = Path(args.dataset_root)
    archive = RUN / "results/full/e04_all_seed_42.npz"
    target = load_predictions(archive, keys)
    labels = np.stack([np.load(base.joinpath(*k, "ground_truth.npy"), allow_pickle=False) for k in keys])
    assert labels.shape == target.shape == (270, 297, 17, 3)
    rows = []
    predicted_rooms, true_rooms = [], []
    with torch.inference_mode():
        for i in range(3):
            indexes = [j * runner.ANCHORS + f for j in range(i * 270, (i+1) * 270) for f in FRAMES]
            predictions, ground_truths = [], []
            for x, y in DataLoader(Subset(data, indexes), batch_size=args.batch_size, num_workers=0):
                predictions.append(model(x)[0].numpy())
                ground_truths.append(y.numpy())
            predicted, truth = (np.concatenate(z).reshape(270, len(FRAMES), 17, 3)
                                for z in (predictions, ground_truths))
            predicted_rooms.append(predicted)
            true_rooms.append(truth)
            row = (f"E0{i+1}", "matched_4_over_297", *measure(predicted, truth))
            rows.append(row)
            print(f"ROOM_ROOT {row[0]} n={row[2]} predictedX={row[3]:+.3f} trueX={row[4]:+.3f} "
                  f"Xbias={row[5]:+.3f} Xmae={row[6]:.3f} Xcorr={row[8]:.3f} MPJPE={row[10]:.3f}", flush=True)
    full = [("source_pool", "matched_4_over_297", *measure(np.concatenate(predicted_rooms), np.concatenate(true_rooms))),
            ("E04", "matched_4_over_297", *measure(target[:, FRAMES], labels[:, FRAMES])),
            ("E04", "full", *measure(target, labels))]
    for row in full:
        print(f"ROOM_ROOT {row[0]} {row[1]} n={row[2]} predictedX={row[3]:+.3f} trueX={row[4]:+.3f} "
              f"Xbias={row[5]:+.3f} Xmae={row[6]:.3f} Xcorr={row[8]:.3f} MPJPE={row[10]:.3f}", flush=True)
    archive_error, archive_bias = full[-1][-1], full[-1][5]
    assert abs(archive_error - 379.41058639) < 1e-5 and abs(archive_bias + 323.321) < .01
    write_rows(runner.HERE / "attribution/official_p3_room_model_root_x.csv",
               ("room", "coverage", "frames", "mean_predicted_root_x_mm", "mean_true_root_x_mm", "root_x_bias_mm",
                "root_x_mae_mm", "oracle_room_mean_root_x_mae_mm", "root_x_corr", "root_error_mm", "mpjpe_mm"),
               chain(rows, full))


if __name__ == "__main__":
    main()
