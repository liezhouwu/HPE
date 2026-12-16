"""Train and evaluate the Denoising AE + SDy-CNN reproduction on MMFi P3."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from math import exp
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from model import DenoisingAutoencoder, PoseModel, PROFILES, add_noise
from mmfi_data import (
    ACTIONS, ALL_FRAMES, HERE, SETTINGS, TARGET, MMFiFrames, SequenceBatchSampler,
    build_local_cache, source_split, train_frames,
)
from evaluate.evaluate_predictions import evaluate_archive
from evaluate.mmfi_evaluation import evaluate_predictions_mm

CONFIG = HERE / "config.json"
CACHE = HERE / "cache"


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def loader_for(dataset, args, batch_size, shuffle):
    return DataLoader(
        dataset, batch_sampler=SequenceBatchSampler(dataset, batch_size, args.seed, shuffle),
        num_workers=args.workers, pin_memory=args.device.type == "cuda",
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed),
    )


def dataset_for(args, subjects, *, labeled=False, frames=ALL_FRAMES):
    return MMFiFrames(args.dataset_root, args.cache_roots, subjects, labeled=labeled, frames=frames)


def forward_loss(model, batch, device, stage, std, generator=None):
    csi = batch["csi"].to(device, non_blocking=True)
    if stage == "ae":
        truth = csi
    else:
        truth = batch["pose"].to(device, non_blocking=True)
    prediction = model(add_noise(csi, std, generator))
    return F.mse_loss(prediction.float(), truth), prediction, truth


def run_epoch(model, loader, optimizer, scaler, args, stage, prefix, std):
    training = optimizer is not None
    model.train(training)
    generator = None if training else torch.Generator(device=args.device).manual_seed(args.seed)
    loss_sum = count = 0
    predictions, targets = [], []
    clock = time.perf_counter()
    with torch.inference_mode(mode=not training):
        for index, batch in enumerate(loader, 1):
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                loss, pred, truth = forward_loss(model, batch, args.device, stage, std, generator)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += float(loss.detach()) * len(truth)
            count += len(truth)
            if not training and stage == "source":
                predictions.append(pred.float().cpu().numpy())
                targets.append(truth.cpu().numpy())
            if args.log_interval and index % args.log_interval == 0:
                print(f"{prefix} batch={index}/{len(loader)} mse={loss_sum / count:.6f} "
                      f"elapsed_s={time.perf_counter() - clock:.1f}", flush=True)
    metrics = (float("nan"), float("nan"))
    if predictions:
        metrics = evaluate_predictions_mm(np.concatenate(predictions), np.concatenate(targets))
    return loss_sum / count, *metrics


def write_logs(out, stage, snapshot, status):
    history = snapshot["history"]
    write_json(out / "training_time.json", {
        "status": status, "started_at": snapshot["started_at"], "updated_at": timestamp(),
        "elapsed_seconds": round(history[-1]["elapsed_seconds"], 3) if history else 0.,
        "completed_epochs": len(history),
        "epoch_times": [
            {k: round(row[k], 3) for k in ("train_seconds", "validation_seconds", "epoch_seconds")}
            | {"epoch": row["epoch"], "validation_ran": row["validation_ran"]} for row in history
        ],
    })
    name = {"source": "source_validation.csv", "ae": "ae_validation.csv", "adapt": "adapt_training.csv"}[stage]
    metrics = {"source": ["val_mpjpe", "val_pa_mpjpe"], "ae": ["val_mse"], "adapt": []}[stage]
    fields = ["epoch", "train_mse", *metrics, "train_seconds", "validation_seconds", "epoch_seconds", "elapsed_seconds"]
    path = out / name
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def load_upstream(path, args, stage):
    if not path.is_file():
        raise FileNotFoundError(f"missing {stage} checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    key = checkpoint["identity"]
    if (key["stage"], key["profile"], key["seed"], key["dataset_root"]) != (
        stage, args.profile, args.seed, str(args.dataset_root)
    ):
        raise ValueError(f"checkpoint stage, profile, seed or dataset mismatch: {path}")
    if stage in ("ae", "source") and key["manifest"] != manifest_for(args):
        raise ValueError(f"checkpoint source split or shot mismatch: {path}")
    return checkpoint


def manifest_for(args):
    train, validation = source_split(args.seed, args.validation_ratio)
    return {
        "seed": args.seed, "validation_ratio": args.validation_ratio,
        "source_train_shot": args.source_train_shot,
        "train_frame_indices": list(train_frames(args.source_train_shot)),
        "train_subjects": [subject for _, subject in train],
        "validation_subjects": [subject for _, subject in validation],
        "actions": list(ACTIONS), "scenes": ["E01", "E02", "E03"],
    }


def train(args, stage):
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train_subjects, validation_subjects = source_split(args.seed, args.validation_ratio)
    manifest = manifest_for(args)
    upstream = None
    if stage == "ae":
        if args.profile == "original":
            raise ValueError("original profile uses the SDy-CNN Estimator directly")
        model = DenoisingAutoencoder()
        epochs, batch_size, std = args.ae_epochs, args.ae_batch_size, 0.30
        out = args.checkpoints / "denoiser"
    else:
        model = PoseModel(args.profile)
        std = 0.30 if args.profile == "noisy30" else 0.0
        batch_size = args.batch_size
        if stage == "adapt":
            upstream = args.checkpoints / "best.pt"
            model.load_state_dict(load_upstream(upstream, args, "source")["state_dict"])
            epochs, out = args.adapt_epochs, args.checkpoints / "s31_adapt"
            train_subjects, validation_subjects = TARGET[:1], ()
        else:
            epochs, out = args.epochs, args.checkpoints
            if model.encoder is not None:
                upstream = args.checkpoints / "denoiser" / "best.pt"
                state = load_upstream(upstream, args, "ae")["state_dict"]
                model.encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items()
                                               if k.startswith("encoder.")})
    frames = ALL_FRAMES if stage == "adapt" else train_frames(args.source_train_shot)
    train_loader = loader_for(dataset_for(args, train_subjects, labeled=stage != "ae", frames=frames),
                              args, batch_size, shuffle=True)
    val_loader = None
    if validation_subjects:
        val_loader = loader_for(dataset_for(args, validation_subjects, labeled=stage != "ae"),
                                args, batch_size, shuffle=False)
    if stage != "adapt":
        manifest_path = HERE / "manifests" / f"source_seed_{args.seed}.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError(f"source split or shot differs from {manifest_path}; use a different seed")
        if not manifest_path.exists():
            write_json(manifest_path, manifest)
    fit(args, stage, model, train_loader, val_loader, out, epochs, std, manifest, upstream)


def fit(args, stage, model, train_loader, val_loader, out, epochs, std, manifest, upstream=None):
    params = [p for p in model.to(args.device).parameters() if p.requires_grad]
    if stage == "ae":
        optimizer = torch.optim.RMSprop(params, lr=0.0002, momentum=0.5, alpha=0.9, eps=1e-7)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: 1.0 if e < 45 else exp(-0.1))
    else:
        lr = args.adapt_lr if stage == "adapt" else (0.0059 if args.profile == "noisy30" else 0.0033)
        optimizer = torch.optim.Adam(params, lr=lr)
        scheduler = None
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and args.device.type == "cuda")
    identity = {
        "version": 1, "stage": stage, "profile": args.profile, "seed": args.seed,
        "dataset_root": str(args.dataset_root), "cache_roots": list(map(str, args.cache_roots)),
        "device": str(args.device), "amp": scaler.is_enabled(), "noise_std": std,
        "batch_size": train_loader.batch_sampler.batch_size, "lr": optimizer.param_groups[0]["lr"],
        "validation_interval": args.validation_interval, "manifest": manifest,
        "upstream_sha256": sha256(upstream.read_bytes()).hexdigest() if upstream else None,
        "adapt_subject": "S31" if stage == "adapt" else None,
    }
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    best_path = out / "best.pt" if stage != "adapt" else out.parent / "s31_adapt_full.pt"
    snapshot = {"identity": identity, "history": [], "started_at": timestamp(),
                "best_score": float("inf"), "best": None}
    if args.resume:
        snapshot = torch.load(last, map_location="cpu", weights_only=True)
        if snapshot["identity"] != identity:
            raise ValueError(f"resume settings or upstream checkpoint changed: {last}")
        model.load_state_dict(snapshot["state_dict"])
        optimizer.load_state_dict(snapshot["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(snapshot["scheduler"])
        scaler.load_state_dict(snapshot["scaler"])
        torch.set_rng_state(snapshot["torch_rng"])
        if args.device.type == "cuda":
            torch.cuda.set_rng_state(snapshot["cuda_rng"], device=args.device)
        # A Ctrl-C can fall between committing last.pt and publishing best.pt.
        published = torch.load(best_path, map_location="cpu", weights_only=True) if best_path.is_file() else None
        if (published is None or published.get("identity") != identity
                or published.get("epoch") != snapshot["best"]["epoch"]):
            save_checkpoint(best_path, snapshot["best"])
    elif last.exists() or best_path.exists():
        raise FileExistsError(f"checkpoint already exists in {out}; use --resume or a different seed")
    history = snapshot["history"]
    completed = len(history)
    if epochs < completed:
        raise ValueError(f"requested {epochs} epochs, but last.pt has {completed}")
    elapsed_before = history[-1]["elapsed_seconds"] if history else 0.0
    job_clock = time.perf_counter()
    print(f"seed={args.seed} profile={args.profile} stage={stage} "
          f"validation_interval={args.validation_interval} log_interval={args.log_interval} "
          f"source_train_shot={args.source_train_shot} train_frames_per_action={len(train_loader.dataset.frames)} "
          f"resume_epoch={completed}", flush=True)
    write_logs(out, stage, snapshot, "running")
    try:
        for epoch in range(completed + 1, epochs + 1):
            clock = time.perf_counter()
            train_loader.batch_sampler.epoch = epoch - 1
            epoch_key = "adapt_epoch" if stage == "adapt" else "epoch"
            prefix = f"seed={args.seed} {epoch_key}={epoch}/{epochs}"
            phase = "adapt" if stage == "adapt" else "train"
            train_mse, _, _ = run_epoch(model, train_loader, optimizer, scaler, args,
                                        stage, f"{prefix} phase={phase}", std)
            if not np.isfinite(train_mse):
                raise FloatingPointError(f"non-finite {stage} training loss at epoch {epoch}")
            train_seconds = time.perf_counter() - clock
            validate = val_loader is not None and (epoch in (1, epochs) or epoch % args.validation_interval == 0)
            val_mse = mpjpe = pa = float("nan")
            val_seconds = 0.
            if validate:
                val_clock = time.perf_counter()
                val_mse, mpjpe, pa = run_epoch(model, val_loader, None, scaler, args,
                                               stage, f"{prefix} phase=val", std)
                val_seconds = time.perf_counter() - val_clock
            score = val_mse if stage == "ae" else mpjpe
            if validate and not np.isfinite(score):
                raise FloatingPointError(f"non-finite {stage} source validation score at epoch {epoch}")
            if scheduler is not None:
                scheduler.step()
            elapsed = elapsed_before + time.perf_counter() - job_clock
            row = {
                "epoch": epoch, "train_mse": train_mse, "val_mse": val_mse,
                "val_mpjpe": mpjpe, "val_pa_mpjpe": pa, "train_seconds": train_seconds,
                "validation_seconds": val_seconds, "epoch_seconds": time.perf_counter() - clock,
                "elapsed_seconds": elapsed, "validation_ran": validate,
            }
            state = model.state_dict()
            improved = stage == "adapt" or (validate and score < snapshot["best_score"])
            best = snapshot["best"]
            if improved:
                best = {"state_dict": state, "identity": identity, "seed": args.seed, "epoch": epoch,
                        "val_mse": val_mse, "val_mpjpe": mpjpe, "val_pa_mpjpe": pa}
            next_snapshot = {
                "state_dict": state, "identity": identity, "history": [*snapshot["history"], row],
                "started_at": snapshot["started_at"], "best_score": score if improved else snapshot["best_score"],
                "best": best, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "scheduler": None if scheduler is None else scheduler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(args.device) if args.device.type == "cuda" else None,
            }
            save_checkpoint(last, next_snapshot)
            # state_dict tensors alias model parameters and BN buffers across optimizer steps.
            if improved:
                next_snapshot["best"] = best | {"state_dict": {k: v.detach().to("cpu", copy=True)
                                                                for k, v in state.items()}}
                save_checkpoint(best_path, next_snapshot["best"])
            snapshot = next_snapshot
            if validate:
                result = f"mse={val_mse:.6f}" if stage == "ae" else f"mpjpe={mpjpe:.6f} pa={pa:.6f}"
                print(f"{prefix} phase=val_done {result} val_s={val_seconds:.1f} elapsed_s={elapsed:.1f}", flush=True)
            if stage == "adapt":
                print(f"{prefix} phase=adapt_done mse={train_mse:.6f} elapsed_s={elapsed:.1f}", flush=True)
            write_logs(out, stage, snapshot, "running")
    except KeyboardInterrupt:
        if last.is_file():
            snapshot = torch.load(last, map_location="cpu", weights_only=True)
        write_logs(out, stage, snapshot, "interrupted")
        raise
    write_logs(out, stage, snapshot, "completed")
    if stage == "adapt":
        print(f"saved adaptation checkpoint: {best_path}", flush=True)


@torch.inference_mode()
def predict_action(model, csi, batch_size, device, std, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    csi = torch.from_numpy(csi.astype(np.float32)).to(device)
    csi = add_noise(csi, std, generator)
    return np.concatenate([model(batch).float().cpu().numpy() for batch in csi.split(batch_size)])


def save_results(out, predictions, sequences, setting, dataset_root):
    metadata = [{"setting": setting, "scene": scene, "subject": subject, "action": action}
                for scene, subject, action in sequences]
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, predictions=predictions, metadata=np.asarray(json.dumps(metadata)))
    temporary.replace(out)
    csv_path = out.with_suffix(".csv")
    evaluate_archive(out, dataset_root, csv_path)
    print(f"saved prediction archive: {out}\nsaved metrics: {csv_path}", flush=True)
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        return next(row for row in csv.DictReader(f) if row["row_type"] == "overall")


def predict(args, setting):
    adapted = setting == "s31_adapt"
    path = args.checkpoints / ("s31_adapt_full.pt" if adapted else "best.pt")
    stage = "adapt" if adapted else "source"
    checkpoint = load_upstream(path, args, stage)
    if adapted and checkpoint["identity"]["adapt_subject"] != "S31":
        raise ValueError(f"expected adaptation on E04/S31: {path}")
    model = PoseModel(args.profile)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(args.device).eval()
    dataset = dataset_for(args, SETTINGS[setting])
    std = checkpoint["identity"]["noise_std"]
    predictions = np.empty((len(dataset.sequences), len(ALL_FRAMES), 17, 3), dtype=np.float32)
    for i, (_, subject, action) in enumerate(dataset.sequences):
        csi, _ = dataset.action(i)
        noise_seed = args.seed + 100 * int(subject[1:]) + int(action[1:])
        predictions[i] = predict_action(model, csi, args.batch_size, args.device, std, noise_seed)
    result = f"{setting}_full" if adapted else setting
    out = args.results / f"{result}_seed_{args.seed}.npz"
    row = save_results(out, predictions, dataset.sequences, setting, args.dataset_root)
    print(f"setting={setting} sequences={len(predictions)} mpjpe={float(row['mpjpe']):.6f} "
          f"pa={float(row['pa_mpjpe']):.6f} unit=mm", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    for command in ("train-denoiser", "train", "adapt-s31", "predict-e04-all", "predict-zero-label",
                    "predict-s31-adapt", "build-cache", "smoke-test"):
        commands.add_argument(f"--{command}", dest="command", action="store_const", const=command)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--resume", action="store_true", help="resume at the next epoch in last.pt")
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--device")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--seed", type=int)
    cli = parser.parse_args()
    defaults = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    overrides = json.loads(cli.config.read_text(encoding="utf-8-sig")) if cli.config != CONFIG else {}
    if unknown := set(overrides) - set(defaults):
        parser.error(f"unknown config keys: {sorted(unknown)}")
    settings = defaults | overrides | {k: v for k, v in vars(cli).items() if v is not None}
    args = argparse.Namespace(**settings)
    args.dataset_root = (HERE / args.dataset_root).resolve()
    args.device = torch.device("cpu" if args.command == "smoke-test" and cli.device is None else args.device)
    if args.profile not in PROFILES or args.source_train_shot not in ("full", "64shot"):
        parser.error("invalid profile or source_train_shot")
    if min(args.ae_epochs, args.epochs, args.adapt_epochs, args.batch_size, args.ae_batch_size,
           args.validation_interval) < 1 or min(args.workers, args.log_interval) < 0:
        parser.error("epochs, batch sizes and validation_interval must be positive; workers/log_interval >= 0")
    if args.resume and args.command not in ("train-denoiser", "train", "adapt-s31"):
        parser.error("--resume requires a training or adaptation command")
    args.shared_cache_root = (HERE / args.shared_cache_root).resolve() if args.shared_cache_root else None
    args.cache_roots = tuple(root for root in (CACHE, args.shared_cache_root) if root is not None)
    suffix = Path() if args.profile == "denoised" else Path(args.profile)
    args.checkpoints = HERE / "checkpoints" / suffix / f"seed_{args.seed}"
    args.results = HERE / "results" / suffix
    return args


def main():
    args = parse_args()
    stages = {"train-denoiser": "ae", "train": "source", "adapt-s31": "adapt"}
    if args.command == "build-cache":
        build_local_cache(args.dataset_root, CACHE, args.shared_cache_root)
    elif args.command == "smoke-test":
        from smoke_test import smoke_test
        smoke_test(args)
    elif args.command in stages:
        train(args, stages[args.command])
    else:
        predict(args, args.command.removeprefix("predict-").replace("-", "_"))


if __name__ == "__main__":
    main()
