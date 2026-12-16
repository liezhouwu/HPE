"""HPE-Li++ reproduction on MMFi P3 cross-scene using cached MetaFi++ inputs."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METAFI_SCRIPT = ROOT / "MetaFi++" / "my_work" / "reproduce_metafi_pp.py"
spec = importlib.util.spec_from_file_location("metafi_data", METAFI_SCRIPT)
metafi = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = metafi
spec.loader.exec_module(metafi)
sys.path.insert(0, str(HERE))
from hpe_models import DSKNetTransMMFI
sys.path.insert(0, str(ROOT))
from evaluate.evaluate_predictions import evaluate_archive
from evaluate.mmfi_evaluation import evaluate_predictions_mm


def seed_everything(seed: int, cudnn_benchmark: bool) -> None:
    metafi.seed_everything(seed, cudnn_benchmark)


def run_epoch(model, loader, optimizer, device, *, amp=False, max_batches=0,
              log_interval=200, prefix=""):
    training = optimizer is not None
    model.train(training)
    loss_sum = count = 0
    scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    started = time.perf_counter()
    for batch_index, batch in enumerate(loader, 1):
        csi = batch["csi"].to(device=device, dtype=torch.float32, non_blocking=True)
        gt = batch["pose"].to(device=device, dtype=torch.float32, non_blocking=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=amp and device.type == "cuda"):
                pred, _ = model(csi)
                loss = torch.nn.functional.mse_loss(pred.float(), gt)
            if not torch.isfinite(pred).all() or not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite prediction or MSE in {prefix} batch={batch_index}")
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        loss_sum += float(loss.detach()) * len(gt)
        count += len(gt)
        if log_interval and batch_index % log_interval == 0:
            print(f"{prefix} batch={batch_index}/{len(loader)} mse={loss_sum/count:.6f} "
                  f"elapsed_s={time.perf_counter()-started:.1f}", flush=True)
        if max_batches and batch_index >= max_batches:
            break
    return loss_sum / count


def _loader(ds, args, shuffle=False):
    sampler = metafi.SequenceBatchSampler(ds, args.batch_size, shuffle=shuffle, seed=args.seed)
    return DataLoader(ds, batch_sampler=sampler, num_workers=args.workers,
                      pin_memory=torch.cuda.is_available())


def train_source(args, *, run_name=None):
    isolated = run_name is not None
    run_name = run_name or f"seed_{args.seed}"
    seed_everything(args.seed, args.cudnn_benchmark)
    train_subjects, val_subjects = metafi.source_split(args.seed, args.validation_ratio)
    frame_indices = metafi.segment_frame_indices(args.source_train_shot)
    out = HERE / "checkpoints" / run_name
    out.mkdir(parents=True, exist_ok=not isolated)
    manifest_dir = HERE / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    with (manifest_dir / f"source_{run_name}.json").open("x" if isolated else "w", encoding="utf-8") as f:
        json.dump({
            "seed": args.seed, "validation_ratio": args.validation_ratio,
            "source_train_shot": args.source_train_shot, "train_frame_indices": frame_indices,
            "train_subjects": train_subjects, "validation_subjects": val_subjects,
            "actions": metafi.ALL_ACTIONS, "scenes": ["E01", "E02", "E03"]
        }, f, indent=2)
    train_ds = metafi.MMFiWifiFrames(args.dataset_root, ("E01", "E02", "E03"), train_subjects,
                                     cache_root=args.cache_root, frame_indices=frame_indices)
    val_ds = metafi.MMFiWifiFrames(args.dataset_root, ("E01", "E02", "E03"), val_subjects,
                                   cache_root=args.cache_root)
    train_loader, val_loader = _loader(train_ds, args, True), _loader(val_ds, args)
    model = DSKNetTransMMFI().to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = float("inf")
    with (out / "training.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_mse", "val_mpjpe", "val_pa_mpjpe"])
        for epoch in range(1, args.epochs + 1):
            tr = run_epoch(model, train_loader, optimizer, torch.device(args.device), amp=args.amp,
                           max_batches=args.max_batches, log_interval=args.log_interval,
                           prefix=f"seed={args.seed} epoch={epoch}/{args.epochs} phase=train")
            should_validate = epoch == 1 or epoch % args.validation_interval == 0 or epoch == args.epochs
            mpjpe = pa = float("nan")
            if should_validate:
                model.eval()
                preds, gts = [], []
                with torch.inference_mode():
                    for batch in val_loader:
                        pred, _ = model(batch["csi"].to(args.device, dtype=torch.float32))
                        preds.append(pred.cpu().numpy()); gts.append(batch["pose"].numpy())
                        if args.max_batches and len(preds) >= args.max_batches:
                            break
                mpjpe, pa = evaluate_predictions_mm(np.concatenate(preds), np.concatenate(gts))
                print(f"seed={args.seed} epoch={epoch}/{args.epochs} phase=val_done "
                      f"mpjpe={mpjpe:.6f} pa={pa:.6f}", flush=True)
                if mpjpe < best:
                    best = mpjpe
                    torch.save({"state_dict": model.state_dict(), "seed": args.seed, "epoch": epoch,
                                "val_mpjpe": mpjpe, "source_train_shot": args.source_train_shot,
                                "train_frame_indices": frame_indices, "train_subjects": train_subjects,
                                "validation_subjects": val_subjects}, out / "best.pt")
            writer.writerow([epoch, tr, mpjpe, pa]); f.flush()


def adapt_s31(args):
    seed_everything(args.seed, args.cudnn_benchmark)
    source = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
    model = DSKNetTransMMFI().to(args.device)
    model.load_state_dict(source["state_dict"])
    ds = metafi.MMFiWifiFrames(args.dataset_root, ("E04",), ("S31",),
        cache_root=args.cache_root, frame_indices=metafi.segment_frame_indices(args.adapt_shot))
    loader = _loader(ds, args, True)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.adapt_lr, momentum=0.9)
    for epoch in range(args.adapt_epochs):
        run_epoch(model, loader, optimizer, torch.device(args.device), amp=args.amp,
                  log_interval=args.log_interval,
                  prefix=f"seed={args.seed} adapt_epoch={epoch+1}/{args.adapt_epochs} phase=adapt")
    out = getattr(args, "adapt_checkpoint_output", None)
    if out is None:
        out = HERE / "checkpoints" / f"seed_{args.seed}" / f"s31_adapt_{args.adapt_shot}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "source_checkpoint": str(args.source_checkpoint),
                "adapt_subject": "S31", "adapt_actions": metafi.ALL_ACTIONS,
                "adapt_shot": args.adapt_shot, "seed": args.seed}, out)
    print(f"saved adaptation checkpoint: {out}")


def predict_target(args):
    subjects = tuple(f"S{i:02d}" for i in range(31, 41)) if args.setting == "e04_all" else metafi.TARGET_SUBJECTS
    ds = metafi.MMFiWifiFrames(args.dataset_root, ("E04",), subjects, cache_root=args.cache_root)
    loader = _loader(ds, args)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = DSKNetTransMMFI().to(args.device)
    model.load_state_dict(checkpoint["state_dict"]); model.eval()
    grouped = {}
    with torch.inference_mode():
        for batch in loader:
            pred, _ = model(batch["csi"].to(args.device, dtype=torch.float32))
            for i in range(len(pred)):
                key = (batch["scene"][i], batch["subject"][i], batch["action"][i])
                grouped.setdefault(key, np.empty((metafi.FRAMES_PER_SEQUENCE, 17, 3), np.float32))
                grouped[key][int(batch["frame"][i])] = pred[i].cpu().numpy()
    metadata = [{"setting": args.setting, "scene": k[0], "subject": k[1], "action": k[2]}
                for k in sorted(grouped)]
    predictions = np.stack([grouped[(m["scene"], m["subject"], m["action"])] for m in metadata])
    suffix = f"{args.setting}_{args.adapt_shot}" if args.setting == "s31_adapt" else args.setting
    result_tag = getattr(args, "result_tag", None)
    if result_tag:
        suffix = f"{suffix}_{result_tag}"
    out = HERE / "results" / f"{suffix}_seed_{args.seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, predictions=predictions, metadata=np.asarray(json.dumps(metadata)))
    csv_path = out.with_suffix(".csv")
    evaluate_archive(out, Path(args.dataset_root), csv_path)
    print(f"saved prediction archive: {out}\nsaved metrics: {csv_path}")


def smoke_test(args):
    sample_ds = metafi.MMFiWifiFrames(args.dataset_root, ("E04",), ("S32",), ("A01",),
                                      cache_root=args.cache_root)
    sample = sample_ds[0]
    assert tuple(sample["csi"].shape) == (1, 3, 114, 10)
    assert tuple(sample["pose"].shape) == (17, 3)
    model = DSKNetTransMMFI().to(args.device).eval()
    with torch.inference_mode():
        pred, _ = model(sample["csi"].unsqueeze(0).to(args.device, dtype=torch.float32))
    assert pred.shape == (1, 17, 3) and torch.isfinite(pred).all()
    model.train()
    train_pred, _ = model(sample["csi"].unsqueeze(0).repeat(2, 1, 1, 1, 1).to(args.device, dtype=torch.float32))
    loss = torch.nn.functional.mse_loss(train_pred, sample["pose"].unsqueeze(0).repeat(2, 1, 1).to(args.device))
    loss.backward()
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    assert evaluate_predictions_mm(sample["pose"].numpy()[None], sample["pose"].numpy()[None]) == (0.0, 0.0)
    assert tuple(len(metafi.segment_frame_indices(x)) for x in
                 ("4shot", "8shot", "16shot", "32shot", "64shot", "full")) == (4, 8, 16, 32, 64, 297)
    print(f"smoke test passed: cached CSI={tuple(sample['csi'].shape)} "
          f"pose={tuple(sample['pose'].shape)} model_output={tuple(pred.shape)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=HERE / "config.json")
    seed_flags = p.add_mutually_exclusive_group()
    seed_flags.add_argument("--seed", type=int)
    seed_flags.add_argument("--seeds", nargs="+", type=int, help="Run source training serially for these seeds")
    for name, typ in (("epochs", int), ("batch-size", int), ("workers", int),
                      ("lr", float), ("adapt-epochs", int), ("adapt-lr", float),
                      ("max-batches", int), ("validation-ratio", float), ("log-interval", int), ("validation-interval", int)):
        p.add_argument("--" + name, dest=name.replace("-", "_"), type=typ)
    p.add_argument("--dataset-root", type=Path); p.add_argument("--cache-root", type=Path)
    p.add_argument("--device"); p.add_argument("--source-train-shot", choices=metafi.SHOT_FRAME_COUNTS)
    p.add_argument("--adapt-shot", choices=metafi.SHOT_FRAME_COUNTS)
    p.add_argument("--source-checkpoint", type=Path); p.add_argument("--checkpoint", type=Path)
    p.add_argument("--adapt-checkpoint-output", type=Path)
    p.add_argument("--result-tag")
    p.add_argument("--amp", action="store_true", default=None)
    p.add_argument("--cudnn-benchmark", action="store_true", default=None)
    p.add_argument("--smoke-test", action="store_true"); p.add_argument("--train", action="store_true")
    p.add_argument("--adapt-s31", action="store_true"); p.add_argument("--predict-e04-all", action="store_true")
    p.add_argument("--predict-zero-label", action="store_true"); p.add_argument("--predict-s31-adapt", action="store_true")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8-sig"))
    for k, v in cfg.items():
        if k != "seeds" and hasattr(a, k) and getattr(a, k) is None: setattr(a, k, v)
    for k in ("cache_root", "source_checkpoint", "checkpoint", "adapt_checkpoint_output"):
        v = getattr(a, k)
        if v is not None:
            v = Path(v); setattr(a, k, v if v.is_absolute() else HERE / v)
    required = ("dataset_root", "cache_root", "seed", "validation_ratio", "epochs", "batch_size",
                "workers", "lr", "adapt_epochs", "adapt_lr", "max_batches", "log_interval", "validation_interval",
                "device", "source_train_shot", "adapt_shot", "amp", "cudnn_benchmark")
    missing = [k for k in required if getattr(a, k) is None and not (k == "seed" and a.seeds)]
    if missing: p.error("missing config values: " + ", ".join(missing))
    if a.validation_interval < 1 or a.log_interval < 1: p.error("validation/log intervals must be positive")
    if a.seeds is not None:
        if not a.train or any((a.smoke_test, a.adapt_s31, a.predict_e04_all,
                               a.predict_zero_label, a.predict_s31_adapt)):
            p.error("--seeds requires --train without any other action")
        if len(set(a.seeds)) != len(a.seeds) or any(not 0 <= seed < 2**32 for seed in a.seeds):
            p.error("--seeds must contain distinct integers in [0, 2**32)")
        if a.source_train_shot not in metafi.SHOT_FRAME_COUNTS:
            p.error("invalid source_train_shot")
        runs = [(seed, f"{a.source_train_shot}_seed_{seed}") for seed in a.seeds]
        for _, run_name in runs:
            for path in (HERE / "checkpoints" / run_name, HERE / "manifests" / f"source_{run_name}.json"):
                if path.exists() or path.is_symlink():
                    p.error(f"output already exists: {path}; move it aside before retrying this seed")
        for seed, run_name in runs:
            a.seed = seed
            print(f"seed={a.seed} phase=train_start output={HERE / 'checkpoints' / run_name}", flush=True)
            train_source(a, run_name=run_name)
            print(f"seed={a.seed} phase=train_done", flush=True)
        return
    if a.smoke_test: smoke_test(a)
    if a.train: train_source(a)
    if a.adapt_s31: adapt_s31(a)
    if a.predict_e04_all or a.predict_zero_label or a.predict_s31_adapt:
        a.setting = ("e04_all" if a.predict_e04_all else "zero_label" if a.predict_zero_label else "s31_adapt")
        if a.setting == "s31_adapt" and a.checkpoint is None:
            a.checkpoint = HERE / "checkpoints" / f"seed_{a.seed}" / f"s31_adapt_{a.adapt_shot}.pt"
        if a.checkpoint is None: p.error("prediction requires --checkpoint or checkpoint in config")
        predict_target(a)
    if not any((a.smoke_test, a.train, a.adapt_s31, a.predict_e04_all,
                a.predict_zero_label, a.predict_s31_adapt)):
        p.error("select an action; see --help")


if __name__ == "__main__":
    main()


