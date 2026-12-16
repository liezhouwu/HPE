"""Diagnose E04 localization inside the source root-X range using fixed, matched pose samples."""
import csv
import json
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import reproduce_dt_pose as dt
from evaluate.mmfi_evaluation import compute_similarity_transform
from summarize_pose_attribution import load_predictions


def make_rows(pred, gt, actions):
    pred, gt = pred.astype(np.float64) * 1000, gt.astype(np.float64) * 1000
    diff = pred - gt
    aligned = [compute_similarity_transform(g, p, True)[1] for p, g in zip(pred, gt, strict=True)]
    pa = np.linalg.norm(np.asarray(aligned) - gt, axis=-1).mean(axis=1)
    return np.column_stack((actions, gt[:, 0, 0], np.linalg.norm(diff, axis=-1).mean(axis=1),
                            np.linalg.norm(diff[:, 0], axis=-1), diff[:, 0, 0], pa))


def grouped(data, width):
    bins = defaultdict(list)
    for action, x, *errors in data:
        bins[int(action), int(np.floor(x / width))].append(errors)
    return {key: np.asarray(values) for key, values in bins.items()}


def matched_summary(source, target, width):
    src, tgt = grouped(source, width), grouped(target, width)
    keys = sorted(key for key in src.keys() & tgt.keys() if min(len(src[key]), len(tgt[key])) >= 5)
    if not keys:
        raise ValueError(f"No common action/root-X strata of width {width}")
    src_counts = np.asarray([len(src[key]) for key in keys])
    tgt_counts = np.asarray([len(tgt[key]) for key in keys])
    src_means = [src[key].mean(axis=0) for key in keys]
    tgt_means = [tgt[key].mean(axis=0) for key in keys]
    return (width, len(keys), int(src_counts.sum()), int(tgt_counts.sum()),
            *np.average(src_means, axis=0, weights=src_counts),
            *np.average(src_means, axis=0, weights=tgt_counts),
            *np.average(tgt_means, axis=0, weights=tgt_counts))


def main():
    args = Namespace(**json.loads((dt.HERE / "config.json").read_text(encoding="utf-8-sig")))
    args.work, args.smoke_limit = dt.HERE, 0
    for key in ("dataset_root", "cache_root"):
        setattr(args, key, str((dt.HERE / getattr(args, key)).resolve()))
    args.device = "cpu"
    torch.set_num_threads(4)
    manifest = dt.source_manifest(args)
    frame_ix = dt.segment_frame_indices("16shot")
    source = dt.DTPoseFrames(args, dt.SOURCE_SCENES, manifest["validation_subjects"], shot="16shot")
    checkpoint = dt.require_checkpoint(dt.checkpoint_root(args) / "best.pt", args, "train")
    model = dt.pose_model().eval()
    model.load_state_dict(checkpoint["state_dict"])
    preds, truths = [], []
    with torch.inference_mode():
        for batch in dt.make_loader(args, source):
            pred, _ = model(batch["csi"])
            preds.append(pred.numpy())
            truths.append(batch["pose"].numpy())
    src_actions = np.repeat([int(key[2][1:]) for key in source.sequences], len(frame_ix))
    src = make_rows(np.concatenate(preds), np.concatenate(truths), src_actions)
    expected = [("E04", f"S{s:02d}", f"A{a:02d}") for s in range(31, 41) for a in range(1, 28)]
    archive = dt.HERE / "results/full/e04_all_seed_42.npz"
    gt = np.stack([np.load(Path(args.dataset_root).joinpath(*key, "ground_truth.npy"), allow_pickle=False)
                   for key in expected])
    pred = load_predictions(archive, expected)
    def take_frames(a):
        return a[:, frame_ix, :, :].reshape(-1, 17, 3)
    tgt = make_rows(take_frames(pred), take_frames(gt), np.repeat([int(key[2][1:]) for key in expected], len(frame_ix)))
    train = dt.DTPoseFrames(args, dt.SOURCE_SCENES, manifest["train_subjects"], mode="predict")
    train_x = np.concatenate([dt.labels(directory / "ground_truth.npy")[:, 0, 0]
                              for _, _, _, directory in train.sequences]) * 1000
    low, high = np.quantile(train_x, (0.05, 0.95))
    print(f"source training root-X P05-P95: {low:.2f} to {high:.2f} mm", flush=True)
    location = dt.HERE / "attribution"
    metrics = ("mpjpe_mm", "root_error_mm", "root_x_bias_mm", "pa_mpjpe_mm")
    with (location / "e04_root_x_overlap.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dataset", "training_root_x_range", "frames", "fraction", *metrics))
        for name, data in (("source_validation", src), ("e04", tgt)):
            x = data[:, 1]
            for region, mask in (("all", np.ones(len(data), dtype=bool)), ("below_p05", x < low),
                                 ("p05_to_p95", (x >= low) & (x <= high)), ("above_p95", x > high)):
                row = (name, region, int(mask.sum()), float(mask.mean()), *data[mask, 2:].mean(axis=0))
                writer.writerow(row)
                print(row, flush=True)
    with (location / "e04_root_x_matched.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("root_x_bin_mm", "common_strata", "source_frames", "e04_frames",
                         *(f"{g}_{m}" for g in ("source", "source_reweighted", "e04") for m in metrics)))
        for width in (25, 50, 100):
            row = matched_summary(src, tgt, width)
            writer.writerow(row)
            print(f"matched: {row}", flush=True)


if __name__ == "__main__":
    main()
