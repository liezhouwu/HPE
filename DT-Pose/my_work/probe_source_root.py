"""Test root localization using frozen DT-Pose features and source labels only."""
from argparse import ArgumentParser, Namespace
import csv
import json
from pathlib import Path

import numpy as np
import torch

import reproduce_dt_pose as dt


def infer(model, args, scenes, subjects, shot, *, target=False):
    dataset = dt.DTPoseFrames(args, scenes, subjects, shot=shot, mode="predict" if target else "pose")
    features, predictions, truths = [], [], []
    with torch.inference_mode():
        for batch in dt.make_loader(args, dataset):
            prediction, feature = model(batch["csi"].to(args.device, non_blocking=True))
            features.append(feature.cpu().numpy())
            predictions.append(prediction.cpu().numpy())
            if not target:
                truths.append(batch["pose"].numpy())
    if target:
        # Read reference labels after predictions are produced and the probe is fitted.
        truths = [dt.labels(path / "ground_truth.npy")[list(dataset.frame_indices)]
                  for _, _, _, path in dataset.sequences]
    result = tuple(np.concatenate(parts).astype(np.float64) for parts in (features, predictions, truths))
    if any(len(values) != len(dataset) or not np.isfinite(values).all() for values in result):
        raise ValueError(f"Incomplete feature or pose predictions for {scenes}")
    print(f"{scenes}: {len(subjects)} subjects, {len(dataset)} frames, features={result[0].shape[1]}", flush=True)
    return result


def root_error(pred, gt):
    return float(np.linalg.norm(pred - gt, axis=-1).mean() * 1000)


def fit_ridge(features, roots, val_features, val_roots):
    center = features.mean(axis=0)
    scale = features.std(axis=0).clip(min=1e-8)
    root_mean = roots.mean(axis=0)
    x = (features - center) / scale
    vx = (val_features - center) / scale
    covariance = x.T @ x / len(x)
    rhs = x.T @ (roots - root_mean) / len(x)
    identity = np.eye(x.shape[1])
    candidates = []
    for alpha in (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0):
        weights = np.linalg.solve(covariance + alpha * identity, rhs)
        validation_error = root_error(vx @ weights + root_mean, val_roots)
        candidates.append((validation_error, alpha, weights))
    error, alpha, weights = min(candidates, key=lambda result: result[:2])
    print(f"source validation-selected alpha={alpha}; root error={error:.2f} mm", flush=True)
    return center, scale, weights, root_mean, alpha


def metric_rows(name, model_poses, truth, features, fitted):
    center, scale, weights, root_mean, _ = fitted
    ridge_roots = (features - center) / scale @ weights + root_mean
    poses = model_poses - model_poses[:, :1, :]
    variants = (("DT-Pose", model_poses), ("source_mean_root", poses + root_mean),
                ("source_ridge_root", poses + ridge_roots[:, None, :]))
    rows = []
    for variant, prediction in variants:
        d = prediction[:, 0] - truth[:, 0]
        rows.append((name, variant, len(truth), root_error(prediction, truth),
                     root_error(prediction[:, 0], truth[:, 0]), float(d[:, 0].mean() * 1000),
                     float(prediction[:, 0, 0].std() * 1000)))
    return rows


def official_encoder_contrast(exps=None, filename="official_p3_encoder_root_probe.csv"):
    from probe_official_pose_trajectory import RUN, load_args
    from summarize_pose_attribution import load_predictions, write_rows

    args = load_args()
    args.device = "cuda"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    source = dt.source_manifest(args)
    assert len(source["train_subjects"]) == 24 and len(source["validation_subjects"]) == 6
    exps = exps or (
        ("early_tf32", dt.HERE / "official_p3_tf32_run/checkpoints/seed_42/full/pretrain/last.pt", 1),
        ("final_fp16", RUN / "checkpoints/seed_42/full/pretrain/last.pt", 100),
    )
    rows = []
    target_keys = dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS
    target = dt.DTPoseFrames(args, dt.TARGET_SCENES, target_keys, mode="predict")
    expected = [seq[:3] for seq in target.sequences]
    fixed_poses = load_predictions(RUN / "results/full/e04_all_seed_42.npz", expected).reshape(-1, 17, 3)
    for name, path, epoch in exps:
        ckpt = dt.load_checkpoint(path)
        assert ckpt["epoch"] == epoch and ckpt["phase"] == "pretrain"
        assert ckpt["recipe"]["protocol"] == "protocol3" and ckpt["recipe"]["seed"] == 42
        encoder = dt.pretrain_model(args).encoder
        encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in ckpt["state_dict"].items()
                                 if k.startswith("encoder.")})
        model = dt.ViT_Pose_Decoder(encoder).cuda().eval()
        del ckpt
        train = infer(model, args, dt.SOURCE_SCENES, source["train_subjects"], "16shot")
        val = infer(model, args, dt.SOURCE_SCENES, source["validation_subjects"], "16shot")
        fitted = fit_ridge(train[0], train[2][:, 0], val[0], val[2][:, 0])
        target_features, _, target_truth = infer(model, args, dt.TARGET_SCENES, target_keys, "full", target=True)
        assert len(target_truth) == len(fixed_poses) == 80190
        for split, pred, features, truth in (
                ("source_validation", val[1], val[0], val[2]),
                ("E04", fixed_poses, target_features, target_truth)):
            for domain, variant, n, mp, root, x_bias, x_std in metric_rows(split, pred, truth, features, fitted):
                if variant == "DT-Pose":
                    continue
                row = (name, epoch, domain, variant, n, fitted[-1], mp if domain == "E04" else "",
                       root, x_bias, x_std)
                rows.append(row)
                print(f"ENCODER_ROOT {name} {domain} {variant} alpha={fitted[-1]} frames={n} "
                      f"root={root:.3f} Xbias={x_bias:.3f} Xstd={x_std:.3f}" +
                      (f" fixed_shape_MPJPE={mp:.3f}" if domain == "E04" else ""), flush=True)
        del model, train, val, target_features, target_truth
    write_rows(dt.HERE / "attribution" / filename,
               ("encoder_snapshot", "pretrain_epoch", "split", "root_predictor", "n_frames", "source_alpha",
                "fixed_shape_mpjpe_mm", "root_error_mm", "root_x_bias_mm", "root_x_pred_std_mm"), rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--official-encoder-contrast", action="store_true")
    if parser.parse_args().official_encoder_contrast:
        official_encoder_contrast()
        return
    args = Namespace(**json.loads((dt.HERE / "config.json").read_text(encoding="utf-8-sig")))
    args.work = dt.HERE
    args.smoke_limit = 0
    for key in ("dataset_root", "cache_root"):
        setattr(args, key, str((dt.HERE / getattr(args, key)).resolve()))
    torch.set_num_threads(2)
    source = dt.source_manifest(args)
    checkpoint = dt.require_checkpoint(dt.checkpoint_root(args) / "best.pt", args, "train")
    model = dt.pose_model().to(args.device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    shot = "16shot"
    train = infer(model, args, dt.SOURCE_SCENES, source["train_subjects"], shot)
    val = infer(model, args, dt.SOURCE_SCENES, source["validation_subjects"], shot)
    fitted = fit_ridge(train[0], train[2][:, 0], val[0], val[2][:, 0])
    rows = metric_rows("source_validation", val[1], val[2], val[0], fitted)
    target = infer(model, args, dt.TARGET_SCENES, dt.ADAPT_SUBJECTS + dt.TARGET_SUBJECTS, "full", target=True)
    rows += metric_rows("E04", target[1], target[2], target[0], fitted)
    location = dt.HERE / "attribution"
    location.mkdir(exist_ok=True)
    columns = ("split", "root_predictor", "n_frames", "mpjpe_mm", "root_error_mm", "root_x_bias_mm",
               "root_x_pred_std_mm")
    output = location / "source_root_probe.csv"
    tmp = output.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    tmp.replace(output)
    for split, variant, n, *scores in rows:
        print(f"{split} {variant} {n}: " + ", ".join(f"{value:.2f}" for value in scores))


if __name__ == "__main__":
    main()
