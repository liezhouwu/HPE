"""GraphPose-Fi on MMFi P3 cross-scene."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from csi_cache import build_cache
from evaluate.evaluate_predictions import evaluate_archive
from evaluate.mmfi_evaluation import evaluate_predictions_mm
from mmfi import ACTIONS, FRAMES_PER_SEQUENCE, S31, TEST_SUBJECTS, MMFiFrames, source_split
from model.model import GraphPoseFiNet, _weights_init
from utils import param_groups_simple, setup_seed

SOURCE_TRAIN_FRAMES = FRAMES_PER_SEQUENCE - 1  # Matches the official source feeder.
CSV_FIELDS = ("epoch", "train_mse", "val_mpjpe", "val_pa_mpjpe", "train_seconds",
              "validation_seconds", "epoch_seconds", "elapsed_seconds")


def make_model(device):
    return GraphPoseFiNet(num_keypoints=17, num_coor=3, pretrained_weights=False).to(device)


def loader(dataset, args, *, train=False, drop_last=False, seed=None):
    generator = torch.Generator().manual_seed(args.seed if seed is None else seed)
    return DataLoader(dataset, batch_size=min(args.batch_size, args.max_device_batch_size),
                      shuffle=train, drop_last=drop_last, num_workers=args.workers,
                      pin_memory=torch.device(args.device).type == "cuda", generator=generator)


def forward(model, csi, device, bf16=False, *, fp16_encoder=False):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        csi = csi.to(device, non_blocking=True).unsqueeze(-1)
        return model(csi, fp16_encoder=True)[0] if fp16_encoder else model(csi)[0]


def run_epoch(model, batches, args, prefix, optimizer=None, metrics=False, *, scaler=None):
    training = optimizer is not None
    model.train(training)
    device = torch.device(args.device)
    total_mse = total_loss = total_mpjpe = total_pa = 0.0
    frames = 0
    accumulation = args.batch_size // batches.batch_size
    started = time.perf_counter()
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(training):
        for index, (csi, gt) in enumerate(batches, 1):
            gt = gt.to(args.device, non_blocking=True)
            pred = forward(model, csi, device, args.bf16, fp16_encoder=args.fp16_encoder).float()
            residual = pred - gt
            loss = torch.linalg.vector_norm(residual, dim=-1).mean()
            n = len(gt)
            frames += n
            total_loss += loss.detach().item() * n
            total_mse += residual.detach().square().mean().item() * n
            if training:
                group_start = ((index - 1) // accumulation) * accumulation * batches.batch_size
                effective_frames = min(args.batch_size, len(batches.dataset) - group_start)
                if batches.drop_last:
                    effective_frames = min(args.batch_size, len(batches) * batches.batch_size - group_start)
                batch_loss = loss * (n / effective_frames)
                (batch_loss if scaler is None else scaler.scale(batch_loss)).backward()
                if index % accumulation == 0 or index == len(batches):
                    if scaler is None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                        optimizer.step()
                    else:
                        scaler.unscale_(optimizer)
                        # GradScaler skips the update and lowers its scale if it detected overflow.
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            if metrics:
                mpjpe, pa = evaluate_predictions_mm(pred.detach().cpu().numpy(), gt.cpu().numpy())
                total_mpjpe += n * mpjpe
                total_pa += n * pa
            if index % args.log_interval == 0 or index == len(batches):
                print(f"{prefix} batch={index}/{len(batches)} mse={total_mse / frames:.6f} "
                      f"elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    if not frames:
        raise ValueError("empty epoch: reduce the device batch size or check the dataset")
    return total_mse / frames, total_loss / frames, total_mpjpe / frames, total_pa / frames


def local_timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def atomic_save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def write_training_logs(out, history, started_at, elapsed, status, adaptation):
    atomic_json(out / "training_time.json", {
        "status": status, "started_at": started_at, "updated_at": local_timestamp(),
        "elapsed_seconds": round(elapsed, 3), "completed_epochs": len(history),
        "epoch_times": [{key: row[key] for key in (
            "epoch", "train_seconds", "validation_seconds", "epoch_seconds", "validation_ran"
        )} for row in history],
    })
    if not adaptation:
        path = out / "source_validation.csv"
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(history)
        tmp.replace(path)


def load_model_checkpoint(path, stage):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != stage:
        raise ValueError(f"expected a {stage} checkpoint: {path}")
    return checkpoint


def fit(args, train_dataset, val_dataset, out, *, adaptation=False, source=None, stop_after=None):
    """Checkpoint at epoch boundaries. stop_after is for the bounded smoke test."""
    setup_seed(args.seed)
    out.mkdir(parents=True, exist_ok=True)
    stage = "s31_adapt" if adaptation else "source"
    epochs = args.adapt_epochs if adaptation else args.epochs
    lr = args.adapt_lr if adaptation else args.lr
    best_path = out / ("s31_adapt_full.pt" if adaptation else "best.pt")
    last_path = out / "last.pt"
    resume_config = {
        "dataset_root": str(args.dataset_root), "cache_root": str(args.cache_root),
        "seed": args.seed, "epochs": epochs, "lr": lr, "weight_decay": args.weight_decay,
        "batch_size": args.batch_size, "max_device_batch_size": args.max_device_batch_size,
        "validation_interval": args.validation_interval, "bf16": args.bf16, "fp16_encoder": args.fp16_encoder,
        "train_sequences": list(train_dataset.sequences), "train_frame_count": train_dataset.frame_count,
        "validation_sequences": [] if adaptation else list(val_dataset.sequences),
    }
    model = make_model(args.device)
    optimizer = torch.optim.AdamW(param_groups_simple(model, lr=lr, wd=args.weight_decay),
                                  lr=lr, weight_decay=0.0, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda", init_scale=128.0) if args.fp16_encoder else None
    precision = "fp16_encoder" if args.fp16_encoder else "bf16" if args.bf16 else "fp32"

    def lr_factor(epoch):
        if adaptation:
            return 1.0
        if epoch < 5:
            return (epoch + 1) / 5
        progress = (epoch - 5) / max(1, epochs - 5)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    history, best, elapsed = [], float("inf"), 0.0
    started_at = local_timestamp()
    provenance = {"stage": stage, "seed": args.seed}
    if args.resume:
        checkpoint = load_model_checkpoint(last_path, stage)
        saved_config = {"bf16": False, "fp16_encoder": False, **checkpoint["resume_config"]}
        if saved_config != resume_config:
            raise ValueError("resume settings differ from last.pt")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if scaler is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        history, best = checkpoint["history"], checkpoint["best_mpjpe"]
        elapsed, started_at = history[-1]["elapsed_seconds"], checkpoint["started_at"]
        provenance = checkpoint["provenance"]
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if checkpoint["cuda_rng"] and torch.device(args.device).type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        if adaptation and len(history) == epochs:
            # Recover the export if interrupted after committing the final epoch.
            atomic_save(best_path, {**provenance, "state_dict": model.state_dict(), "epoch": epochs})
        del checkpoint
    elif last_path.exists() or best_path.exists():
        raise FileExistsError(f"checkpoint already exists in {out}. Use --resume or choose another seed.")
    elif adaptation:
        checkpoint = load_model_checkpoint(source, "source")
        if checkpoint["seed"] != args.seed or "val_mpjpe" not in checkpoint:
            raise ValueError("adaptation requires the source-validation best checkpoint for this seed")
        model.load_state_dict(checkpoint["state_dict"])
        provenance.update(source_checkpoint=str(source), source_epoch=checkpoint["epoch"],
                          adapt_subject="S31", adapt_actions=ACTIONS, adapt_shot="full")
        del checkpoint
    else:
        model.apply(_weights_init)
        provenance.update(train_subjects=sorted({s for _, s, _ in train_dataset.sequences}),
                          validation_subjects=sorted({s for _, s, _ in val_dataset.sequences}))

    print(f"seed={args.seed} phase={stage} device={args.device} precision={precision} "
          f"train_sequences={len(train_dataset.sequences)} train_frames_per_action={train_dataset.frame_count} "
          f"validation_interval={args.validation_interval} log_interval={args.log_interval}", flush=True)
    started = time.perf_counter()
    write_training_logs(out, history, started_at, elapsed, "running", adaptation)
    try:
        for epoch in range(len(history) + 1, min(epochs, stop_after or epochs) + 1):
            epoch_clock = time.perf_counter()
            epoch_key = "adapt_epoch" if adaptation else "epoch"
            prefix = f"seed={args.seed} {epoch_key}={epoch}/{epochs}"
            train_batches = loader(train_dataset, args, train=True, drop_last=not adaptation,
                                   seed=args.seed + epoch)
            train_mse, train_loss, _, _ = run_epoch(
                model, train_batches, args, f"{prefix} phase={'adapt' if adaptation else 'train'}",
                optimizer, scaler=scaler)
            train_seconds = time.perf_counter() - epoch_clock
            print(f"{prefix} phase=train_done mse={train_mse:.6f} loss_mpjpe_m={train_loss:.6f} "
                  f"train_s={train_seconds:.1f}", flush=True)
            validate = not adaptation and (epoch == 1 or epoch % args.validation_interval == 0 or epoch == epochs)
            mpjpe = pa = "nan"  # Match MetaFi++ CSV cells when validation is skipped.
            val_seconds = 0.0
            if validate:
                val_clock = time.perf_counter()
                _, _, mpjpe, pa = run_epoch(model, loader(val_dataset, args), args,
                                             f"{prefix} phase=val", metrics=True)
                val_seconds = time.perf_counter() - val_clock
                print(f"{prefix} phase=val_done mpjpe={mpjpe:.6f} pa={pa:.6f} val_s={val_seconds:.1f} "
                      f"elapsed_s={elapsed + time.perf_counter() - started:.1f}", flush=True)
            scheduler.step()
            export = {**provenance, "state_dict": model.state_dict(), "epoch": epoch}
            if validate and mpjpe < best:
                best = mpjpe
                atomic_save(best_path, {**export, "val_mpjpe": mpjpe})
            row = {"epoch": epoch, "train_mse": train_mse, "val_mpjpe": mpjpe, "val_pa_mpjpe": pa,
                   "train_seconds": train_seconds, "validation_seconds": val_seconds,
                   "epoch_seconds": time.perf_counter() - epoch_clock,
                   "elapsed_seconds": elapsed + time.perf_counter() - started, "validation_ran": validate}
            atomic_save(last_path, {
                **export, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "provenance": provenance, "resume_config": resume_config, "started_at": started_at,
                "history": [*history, row], "best_mpjpe": best, "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()
                if torch.device(args.device).type == "cuda" else [],
            })
            history.append(row)
            if adaptation and epoch == epochs:
                atomic_save(best_path, export)
                print(f"saved adaptation checkpoint: {best_path}", flush=True)
            write_training_logs(out, history, started_at, elapsed + time.perf_counter() - started,
                                "running", adaptation)
    except KeyboardInterrupt:
        write_training_logs(out, history, started_at, elapsed + time.perf_counter() - started,
                            "interrupted", adaptation)
        raise
    status = "completed" if len(history) == epochs else "interrupted"
    write_training_logs(out, history, started_at, elapsed + time.perf_counter() - started, status, adaptation)


def predict(args, setting, dataset, checkpoint_path, out):
    stage = "s31_adapt" if setting == "s31_adapt" else "source"
    if dataset.labels or dataset.frame_count != FRAMES_PER_SEQUENCE:
        raise ValueError("prediction requires full sequences and CSI-only loading")
    if any(scene != "E04" or subject not in TEST_SUBJECTS[setting]
           for scene, subject, _ in dataset.sequences):
        raise ValueError(f"invalid targets for {setting}")
    checkpoint = load_model_checkpoint(checkpoint_path, stage)
    if checkpoint["seed"] != args.seed or (stage == "s31_adapt" and checkpoint["adapt_subject"] != "S31"):
        raise ValueError("checkpoint seed or adaptation subject does not match this setting")
    if stage == "source" and "val_mpjpe" not in checkpoint:
        raise ValueError("prediction requires the source-validation best checkpoint")
    model = make_model(args.device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    predictions = np.empty((len(dataset), 17, 3), dtype=np.float32)
    batches = loader(dataset, args)
    device = torch.device(args.device)
    start = 0
    clock = time.perf_counter()
    with torch.inference_mode():
        for index, csi in enumerate(batches, 1):
            pred = forward(model, csi, device, args.bf16, fp16_encoder=args.fp16_encoder)
            pred = pred.float().cpu().numpy()
            predictions[start:start + len(pred)] = pred
            start += len(pred)
            if index % args.log_interval == 0 or index == len(batches):
                print(f"seed={args.seed} setting={setting} phase=predict batch={index}/{len(batches)} "
                      f"elapsed_s={time.perf_counter() - clock:.1f}", flush=True)
    if start != len(predictions) or not np.isfinite(predictions).all():
        raise ValueError("missing or nonfinite pose predictions")
    metadata = [{"setting": setting, "scene": scene, "subject": subject, "action": action}
                for scene, subject, action in dataset.sequences]
    result_name = "s31_adapt_full" if setting == "s31_adapt" else setting
    out.mkdir(parents=True, exist_ok=True)
    archive = out / f"{result_name}_seed_{args.seed}.npz"
    temporary = archive.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, predictions=predictions.reshape(-1, FRAMES_PER_SEQUENCE, 17, 3),
                        metadata=np.asarray(json.dumps(metadata)))
    csv_path = archive.with_suffix(".csv")
    temporary_csv = csv_path.with_suffix(".csv.tmp")
    evaluate_archive(temporary, args.dataset_root, temporary_csv)
    temporary.replace(archive)
    temporary_csv.replace(csv_path)
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        overall = next(row for row in csv.DictReader(stream) if row["row_type"] == "overall")
    print(f"seed={args.seed} setting={setting} mpjpe={float(overall['mpjpe']):.6f} "
          f"pa={float(overall['pa_mpjpe']):.6f} unit=mm frames={overall['n_frames']}", flush=True)
    print(f"saved prediction archive: {archive}\nsaved metrics: {csv_path}", flush=True)
    return csv_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("train", "adapt-s31", "predict-e04-all", "predict-zero-label", "predict-s31-adapt",
                 "build-cache", "smoke-test"):
        mode.add_argument(f"--{name}", dest="mode", action="store_const", const=name)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="override the input checkpoint for adaptation or prediction")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--fp16-encoder", action=argparse.BooleanOptionalAction, default=None,
                           help="run only the ResNet-34 encoder under CUDA FP16 autocast")
    precision.add_argument("--bf16", action="store_true", default=None, help="use BF16 autocast")
    for name, kind in {
        "dataset_root": str, "cache_root": str, "seed": int, "epochs": int, "batch_size": int,
        "max_device_batch_size": int, "lr": float, "weight_decay": float, "workers": int, "device": str,
        "adapt_epochs": int, "adapt_lr": float, "validation_interval": int, "log_interval": int,
    }.items():
        parser.add_argument("--" + name.replace("_", "-"), type=kind)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        parser.error("config must be a JSON object")
    using_default_cache = args.cache_root is None
    if args.bf16:
        args.fp16_encoder = False
    elif args.fp16_encoder:
        args.bf16 = False
    for key, value in config.items():
        if not hasattr(args, key) or key in ("mode", "resume", "checkpoint", "config"):
            parser.error(f"unknown config option {key}")
        if getattr(args, key) is None:
            setattr(args, key, value)
    for key in ("fp16_encoder", "bf16"):
        if getattr(args, key) is None:
            setattr(args, key, False)
        elif not isinstance(getattr(args, key), bool):
            parser.error(f"{key} must be a JSON boolean")
    if args.fp16_encoder and args.bf16:
        parser.error("choose one mixed precision mode")
    required = ("seed", "epochs", "batch_size", "max_device_batch_size", "lr", "weight_decay",
                "workers", "device", "adapt_epochs", "adapt_lr", "validation_interval", "log_interval")
    missing = [key for key in required if getattr(args, key) is None]
    if missing:
        parser.error("missing config options: " + ", ".join(missing))
    if args.resume and (args.mode not in ("train", "adapt-s31") or args.checkpoint is not None):
        parser.error("--resume is for source or adaptation training and restores last.pt")
    if args.mode == "build-cache" and using_default_cache:
        args.cache_root = "cache"
    for key in ("dataset_root", "cache_root", "checkpoint"):
        value = getattr(args, key)
        setattr(args, key, (HERE / value).resolve() if value else None)
    if args.mode == "build-cache" and (args.cache_root is None or not args.cache_root.is_relative_to(HERE)):
        parser.error("--build-cache must write inside my_work")
    if args.dataset_root is None or not args.dataset_root.is_dir():
        parser.error(f"invalid dataset root: {args.dataset_root}")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.mode != "build-cache":
        device = torch.device(args.device)
        if args.fp16_encoder and (device.type != "cuda" or not torch.cuda.is_available()):
            parser.error("FP16 encoder mode requires CUDA. Use --no-fp16-encoder for FP32.")
        if args.bf16:
            if device.type == "cuda" and not torch.cuda.is_bf16_supported():
                parser.error("BF16 is not supported by the selected CUDA device")
            if device.type not in ("cuda", "cpu"):
                parser.error("BF16 requires a CUDA or CPU device")
    if min(args.epochs, args.adapt_epochs, args.batch_size, args.max_device_batch_size,
           args.validation_interval, args.log_interval) < 1 or args.workers < 0:
        parser.error("epochs, batch sizes and intervals must be positive, workers nonnegative")
    if args.batch_size % min(args.batch_size, args.max_device_batch_size):
        parser.error("--batch-size must be divisible by the effective device batch size")
    return args


def main():
    args = parse_args()
    if args.mode == "build-cache":
        build_cache(args.dataset_root, args.cache_root)
        return
    if args.mode == "smoke-test":
        from smoke_test import smoke_test
        smoke_test(args, sys.modules[__name__])
        return
    out = HERE / "checkpoints" / f"seed_{args.seed}"
    if args.mode == "train":
        train, val = source_split(args.seed)
        train_data = MMFiFrames(args.dataset_root, args.cache_root, train, labels=True,
                                frame_count=SOURCE_TRAIN_FRAMES)
        val_data = MMFiFrames(args.dataset_root, args.cache_root, val, labels=True)
        manifest = HERE / "manifests" / f"source_seed_{args.seed}.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest, {"seed": args.seed, "validation_ratio": 0.2, "train_subjects": train,
                              "validation_subjects": val, "actions": ACTIONS, "scenes": ["E01", "E02", "E03"],
                              "train_frame_indices": list(range(SOURCE_TRAIN_FRAMES))})
        fit(args, train_data, val_data, out)
    elif args.mode == "adapt-s31":
        train_data = MMFiFrames(args.dataset_root, args.cache_root, S31, labels=True)
        fit(args, train_data, None, out / "s31_adapt_full", adaptation=True,
            source=args.checkpoint or out / "best.pt")
    else:
        setting = args.mode.removeprefix("predict-").replace("-", "_")
        subjects = TEST_SUBJECTS[setting]
        data = MMFiFrames(args.dataset_root, args.cache_root, subjects, labels=False)
        default = out / "s31_adapt_full" / "s31_adapt_full.pt" if setting == "s31_adapt" else out / "best.pt"
        predict(args, setting, data, args.checkpoint or default, HERE / "results")


if __name__ == "__main__":
    main()
