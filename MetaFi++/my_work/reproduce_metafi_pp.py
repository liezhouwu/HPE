"""MetaFi++ adaptation for MMFi P3 cross-scene (WiFi CSI only)."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from models.mynetwork import posenet, weights_init  # noqa: E402

sys.path.insert(0, str(ROOT))
from csi_cache import (  # noqa: E402
    cache_path as shared_cache_path,
    load_cached_action,
    load_raw_action,
    preprocess_action,
    build_cache as build_shared_cache,
)
from evaluate.mmfi_evaluation import evaluate_predictions_mm  # noqa: E402

ALL_ACTIONS = tuple(f"A{i:02d}" for i in range(1, 28))
SOURCE_SUBJECTS = tuple(f"S{i:02d}" for i in range(1, 31))
TARGET_SUBJECTS = tuple(f"S{i:02d}" for i in range(32, 41))
FRAMES_PER_SEQUENCE = 297
PACKETS_PER_FRAME = 10
DEFAULT_CACHE_ROOT = HERE / "cache" / "packed_csi"
SHOT_FRAME_COUNTS = {"4shot": 4, "8shot": 8, "16shot": 16, "32shot": 32, "64shot": 64, "full": FRAMES_PER_SEQUENCE}


def seed_everything(seed: int, cudnn_benchmark: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = cudnn_benchmark
    torch.backends.cudnn.deterministic = not cudnn_benchmark


def source_split(seed: int, validation_ratio: float = 0.2) -> tuple[tuple[str, ...], tuple[str, ...]]:
    rng = np.random.default_rng(seed)
    subjects = np.asarray(SOURCE_SUBJECTS)
    order = rng.permutation(len(subjects))
    n_val = max(1, int(round(len(subjects) * validation_ratio)))
    val = tuple(sorted(subjects[order[:n_val]].tolist()))
    train = tuple(sorted(subjects[order[n_val:]].tolist()))
    return train, val


def _preprocessed_path(action_dir: Path, cache_root: str) -> Path | None:
    if not cache_root:
        return None
    return shared_cache_path(cache_root, action_dir.parts[-3], action_dir.parts[-2], action_dir.name)


def _read_action(action_dir: str, cache_root: str = "") -> tuple[np.ndarray, np.ndarray]:
    path = Path(action_dir)
    processed = _preprocessed_path(path, cache_root)
    if processed is not None and processed.is_file():
        windows = load_cached_action(cache_root, path.parts[-3], path.parts[-2], path.name)[:, None]
    else:
        windows = preprocess_action(load_raw_action(path))
    expected = (FRAMES_PER_SEQUENCE, 1, 3, 114, PACKETS_PER_FRAME)
    if windows.shape != expected:
        raise ValueError(f"unexpected preprocessed CSI shape {windows.shape}: {path}")
    gt = np.load(path / "ground_truth.npy", allow_pickle=False).astype(np.float32)
    if gt.shape != (FRAMES_PER_SEQUENCE, 17, 3):
        raise ValueError(f"unexpected XYZ labels {gt.shape}: {path}")
    return windows, gt


def build_packed_cache(dataset_root: str | Path, cache_root: str | Path,
                       cache_dtype: str = "float32",
                       scenes: tuple[str, ...] = ("E01", "E02", "E03", "E04")) -> None:
    build_shared_cache(dataset_root, cache_root, cache_dtype, scenes)


@lru_cache(maxsize=2)
def _cached_action(action_dir: str, cache_root: str = "") -> tuple[np.ndarray, np.ndarray]:
    return _read_action(action_dir, cache_root)


def segment_frame_indices(shot: str) -> tuple[int, ...]:
    """Return one representative frame from each equal temporal segment."""
    if shot not in SHOT_FRAME_COUNTS:
        choices = ", ".join(SHOT_FRAME_COUNTS)
        raise ValueError(f"shot must be one of {choices}, got {shot!r}")
    count = SHOT_FRAME_COUNTS[shot]
    if shot == "full":
        return tuple(range(FRAMES_PER_SEQUENCE))
    edges = np.linspace(0, FRAMES_PER_SEQUENCE, count + 1, dtype=np.int64)
    return tuple(int((start + end) // 2) for start, end in zip(edges[:-1], edges[1:]))


class SequenceBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, shuffle=False, seed=0):
        self.dataset, self.batch_size, self.shuffle, self.seed, self.epoch = dataset, batch_size, shuffle, seed, 0

    def __iter__(self):
        order = np.arange(len(self.dataset.sequences))
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        if self.shuffle:
            rng.shuffle(order)
        n_frames = len(self.dataset.frame_indices)
        for seq_idx in order:
            positions = np.arange(n_frames, dtype=np.int64)
            if self.shuffle:
                rng.shuffle(positions)
            start = seq_idx * n_frames
            for offset in range(0, n_frames, self.batch_size):
                yield (start + positions[offset:offset + self.batch_size]).tolist()

    def __len__(self):
        n_frames = len(self.dataset.frame_indices)
        return len(self.dataset.sequences) * ((n_frames + self.batch_size - 1) // self.batch_size)


class MMFiWifiFrames(Dataset):
    """Frame labels paired with centered 32-packet CSI windows."""

    def __init__(self, dataset_root: str | Path, scenes: tuple[str, ...],
                 subjects: tuple[str, ...], actions: tuple[str, ...] = ALL_ACTIONS,
                 cache_root: str | Path | None = None,
                 frame_indices: tuple[int, ...] | None = None):
        self.root = Path(dataset_root)
        self.cache_root = str(Path(cache_root)) if cache_root is not None else ""
        self.frame_indices = (tuple(range(FRAMES_PER_SEQUENCE)) if frame_indices is None
                              else tuple(frame_indices))
        if not self.frame_indices or any(frame < 0 or frame >= FRAMES_PER_SEQUENCE
                                         for frame in self.frame_indices):
            raise ValueError("frame_indices must contain valid MMFi frame indices")
        self.sequences: list[tuple[str, str, str, Path]] = []
        for scene in scenes:
            for subject in subjects:
                subject_dir = self.root / scene / subject
                if not subject_dir.is_dir():
                    continue
                for action in actions:
                    action_dir = subject_dir / action
                    if action_dir.is_dir():
                        self.sequences.append((scene, subject, action, action_dir))
        self.index = [(seq_idx, frame) for seq_idx in range(len(self.sequences))
                      for frame in self.frame_indices]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict:
        seq_idx, frame = self.index[idx]
        scene, subject, action, action_dir = self.sequences[seq_idx]
        windows, gt = _cached_action(str(action_dir), self.cache_root)
        return {"csi": torch.from_numpy(windows[frame]), "pose": torch.from_numpy(gt[frame]),
                "scene": scene, "subject": subject, "action": action, "frame": frame}


def _pose_metrics(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    return evaluate_predictions_mm(pred.reshape(-1, 17, 3), gt.reshape(-1, 17, 3))


def _run_epoch(model, loader, optimizer, device, calculate_metrics: bool = True,
               scaler: torch.amp.GradScaler | None = None, max_batches: int = 0,
               log_interval: int = 0, log_prefix: str = "") -> tuple[float, float, float]:
    training = optimizer is not None
    model.train(training)
    loss_sum = count = 0
    predictions, targets = [], []
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    started = time.perf_counter()
    with torch.inference_mode(mode=not training):
        for batch_index, batch in enumerate(loader, start=1):
            csi = batch["csi"].to(device=device, dtype=torch.float32, non_blocking=True)
            gt = batch["pose"].to(device=device, dtype=torch.float32, non_blocking=True)
            with torch.set_grad_enabled(training):
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=scaler is not None):
                    pred, _ = model(csi)
                    loss = torch.nn.functional.mse_loss(pred.float(), gt)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    if scaler is None:
                        loss.backward()
                        optimizer.step()
                    else:
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
            loss_sum += float(loss.detach()) * len(gt)
            count += len(gt)
            if calculate_metrics:
                predictions.append(pred.detach().cpu().numpy())
                targets.append(gt.detach().cpu().numpy())
            if log_interval and batch_index % log_interval == 0:
                print(f"{log_prefix} batch={batch_index}/{total_batches} "
                      f"mse={loss_sum / count:.6f} elapsed_s={time.perf_counter() - started:.1f}",
                      flush=True)
            if max_batches and batch_index >= max_batches:
                break
    if not calculate_metrics:
        return loss_sum / count, float("nan"), float("nan")
    mpjpe, pa_mpjpe = _pose_metrics(np.concatenate(predictions), np.concatenate(targets))
    return loss_sum / count, mpjpe, pa_mpjpe


def _write_training_time(path: Path, started_at: str, started_clock: float,
                         completed_epochs: int, status: str,
                         epoch_seconds: list[dict]) -> None:
    path.write_text(json.dumps({
        "status": status,
        "started_at": started_at,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_seconds": round(time.perf_counter() - started_clock, 3),
        "completed_epochs": completed_epochs,
        "epoch_times": epoch_seconds,
    }, indent=2), encoding="utf-8")


def train_source(args) -> None:
    seed_everything(args.seed, args.cudnn_benchmark)
    train_subjects, val_subjects = source_split(args.seed, args.validation_ratio)
    manifest_dir = HERE / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    train_frame_indices = segment_frame_indices(args.source_train_shot)
    (manifest_dir / f"source_seed_{args.seed}.json").write_text(json.dumps({
        "seed": args.seed, "validation_ratio": args.validation_ratio,
        "source_train_shot": args.source_train_shot,
        "train_frame_indices": train_frame_indices,
        "train_subjects": train_subjects, "validation_subjects": val_subjects,
        "actions": ALL_ACTIONS, "scenes": ["E01", "E02", "E03"]
    }, indent=2), encoding="utf-8")

    train_ds = MMFiWifiFrames(args.dataset_root, ("E01", "E02", "E03"), train_subjects,
                              cache_root=args.cache_root, frame_indices=train_frame_indices)
    val_ds = MMFiWifiFrames(args.dataset_root, ("E01", "E02", "E03"), val_subjects,
                            cache_root=args.cache_root)
    train_loader = DataLoader(train_ds, batch_sampler=SequenceBatchSampler(
        train_ds, args.batch_size, shuffle=True, seed=args.seed), num_workers=args.workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_sampler=SequenceBatchSampler(
        val_ds, args.batch_size, shuffle=False), num_workers=args.workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=args.workers > 0)
    device = torch.device(args.device)
    model = posenet().to(device)
    model.apply(weights_init)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
    scaler = (torch.amp.GradScaler("cuda")
              if args.amp and device.type == "cuda" else None)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: max(0.0, 1.0 - epoch / args.epochs))
    out = HERE / "checkpoints" / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    time_path = out / "training_time.json"
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    started_clock = time.perf_counter()
    epoch_times: list[dict] = []
    _write_training_time(time_path, started_at, started_clock, 0, "running", epoch_times)
    print(f"seed={args.seed} cudnn_benchmark={args.cudnn_benchmark} "
          f"validation_interval={args.validation_interval} log_interval={args.log_interval} "
          f"cache_dtype={args.cache_dtype} source_train_shot={args.source_train_shot} "
          f"train_frames_per_action={len(train_frame_indices)}", flush=True)
    with (out / "source_validation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_mse", "val_mpjpe", "val_pa_mpjpe",
                         "train_seconds", "validation_seconds", "epoch_seconds", "elapsed_seconds"])
        try:
            for epoch in range(1, args.epochs + 1):
                epoch_clock = time.perf_counter()
                train_clock = time.perf_counter()
                train_mse, _, _ = _run_epoch(
                    model, train_loader, optimizer, device, calculate_metrics=False,
                    scaler=scaler, max_batches=args.max_batches, log_interval=args.log_interval,
                    log_prefix=f"seed={args.seed} epoch={epoch}/{args.epochs} phase=train",
                )
                train_seconds = time.perf_counter() - train_clock
                should_validate = (epoch == 1 or epoch % args.validation_interval == 0 or
                                   epoch == args.epochs)
                if should_validate:
                    val_clock = time.perf_counter()
                    _, val_mpjpe, val_pa = _run_epoch(
                        model, val_loader, None, device,
                        scaler=scaler if args.amp else None,
                        max_batches=args.max_batches, log_interval=args.log_interval,
                        log_prefix=f"seed={args.seed} epoch={epoch}/{args.epochs} phase=val",
                    )
                    val_seconds = time.perf_counter() - val_clock
                else:
                    val_mpjpe = val_pa = float("nan")
                    val_seconds = 0.0
                epoch_seconds_value = time.perf_counter() - epoch_clock
                scheduler.step()
                elapsed_seconds = time.perf_counter() - started_clock
                writer.writerow([epoch, train_mse, val_mpjpe, val_pa, train_seconds,
                                 val_seconds, epoch_seconds_value, elapsed_seconds])
                f.flush()
                if should_validate:
                    if val_mpjpe < best:
                        best = val_mpjpe
                        torch.save({"state_dict": model.state_dict(), "seed": args.seed,
                                    "epoch": epoch, "val_mpjpe": val_mpjpe,
                                    "source_train_shot": args.source_train_shot,
                                    "train_frame_indices": train_frame_indices,
                                    "train_subjects": train_subjects,
                                    "validation_subjects": val_subjects},
                                   out / "best.pt")
                    print(f"seed={args.seed} epoch={epoch}/{args.epochs} phase=val_done "
                          f"mpjpe={val_mpjpe:.6f} pa={val_pa:.6f} val_s={val_seconds:.1f} "
                          f"elapsed_s={elapsed_seconds:.1f}", flush=True)
                epoch_times.append({"epoch": epoch, "train_seconds": round(train_seconds, 3),
                                    "validation_seconds": round(val_seconds, 3),
                                    "epoch_seconds": round(epoch_seconds_value, 3),
                                    "validation_ran": should_validate})
                _write_training_time(time_path, started_at, started_clock, epoch, "running", epoch_times)
            _write_training_time(time_path, started_at, started_clock, args.epochs,
                                 "completed", epoch_times)
        except KeyboardInterrupt:
            _write_training_time(time_path, started_at, started_clock, len(epoch_times),
                                 "interrupted", epoch_times)
            raise


def adapt_s31(args) -> None:
    seed_everything(args.seed, args.cudnn_benchmark)
    source = torch.load(args.source_checkpoint, map_location="cpu", weights_only=False)
    model = posenet()
    model.load_state_dict(source["state_dict"])
    device = torch.device(args.device)
    model.to(device)
    dataset = MMFiWifiFrames(
        args.dataset_root, ("E04",), ("S31",), cache_root=args.cache_root,
        frame_indices=segment_frame_indices(args.adapt_shot),
    )
    loader = DataLoader(dataset, batch_sampler=SequenceBatchSampler(
        dataset, args.batch_size, shuffle=True, seed=args.seed), num_workers=args.workers)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.adapt_lr, momentum=0.9)
    for epoch in range(args.adapt_epochs):
        _run_epoch(
            model, loader, optimizer, device, calculate_metrics=False,
            log_interval=args.log_interval,
            log_prefix=f"seed={args.seed} adapt_epoch={epoch + 1}/{args.adapt_epochs} phase=adapt",
        )
    out = HERE / "checkpoints" / f"seed_{args.seed}" / f"s31_adapt_{args.adapt_shot}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "source_checkpoint": str(args.source_checkpoint),
                "adapt_subject": "S31", "adapt_actions": ALL_ACTIONS,
                "adapt_shot": args.adapt_shot, "seed": args.seed}, out)
    print(f"saved adaptation checkpoint: {out}")


def predict_target(args) -> None:
    from evaluate.evaluate_predictions import evaluate_archive
    subject_filter = None if args.setting == "e04_all" else TARGET_SUBJECTS
    subjects = tuple(f"S{i:02d}" for i in range(31, 41)) if subject_filter is None else subject_filter
    dataset = MMFiWifiFrames(args.dataset_root, ("E04",), subjects,
                             cache_root=args.cache_root)
    loader = DataLoader(dataset, batch_sampler=SequenceBatchSampler(
        dataset, args.batch_size), num_workers=args.workers, pin_memory=torch.cuda.is_available())
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = posenet()
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device(args.device); model.to(device).eval()
    grouped = {}
    with torch.inference_mode():
        for batch in loader:
            pred, _ = model(batch["csi"].to(device=device, dtype=torch.float32, non_blocking=True))
            for i in range(len(pred)):
                key = (batch["scene"][i], batch["subject"][i], batch["action"][i])
                grouped.setdefault(key, np.empty((FRAMES_PER_SEQUENCE, 17, 3), dtype=np.float32))
                grouped[key][int(batch["frame"][i])] = pred[i].cpu().numpy()
    metadata = [{"setting": args.setting, "scene": k[0], "subject": k[1], "action": k[2]}
                for k in sorted(grouped)]
    predictions = np.stack([grouped[(m["scene"], m["subject"], m["action"])] for m in metadata])
    result_name = f"{args.setting}_{args.adapt_shot}" if args.setting == "s31_adapt" else args.setting
    out = HERE / "results" / f"{result_name}_seed_{args.seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, predictions=predictions, metadata=np.asarray(json.dumps(metadata)))
    csv_path = out.with_suffix(".csv")
    evaluate_archive(out, Path(args.dataset_root), csv_path)
    print(f"saved prediction archive: {out}\nsaved metrics: {csv_path}")


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError(f"config must contain a JSON object: {path}")
    return config


def _apply_config(args: argparse.Namespace) -> argparse.Namespace:
    config = _load_config(args.config)
    for name, value in config.items():
        if not hasattr(args, name):
            raise ValueError(f"unknown config key {name!r} in {args.config}")
        if getattr(args, name) is None:
            setattr(args, name, value)
    for name in ("cache_root", "checkpoint", "source_checkpoint", "adapt_checkpoint"):
        value = getattr(args, name)
        if value is not None:
            value = Path(value)
            if not value.is_absolute():
                value = HERE / value
            setattr(args, name, value)
    required = ("dataset_root", "seed", "validation_ratio", "epochs", "batch_size", "lr",
                "workers", "amp", "cache_root", "max_batches", "device", "adapt_epochs",
                "adapt_lr", "cache_dtype", "validation_interval", "log_interval",
                "cudnn_benchmark", "source_train_shot", "adapt_shot")
    missing = [name for name in required if getattr(args, name, None) is None]
    if missing:
        raise ValueError(f"missing config values: {', '.join(missing)}")
    if args.validation_interval < 1 or args.log_interval < 1:
        raise ValueError("validation_interval and log_interval must be positive")
    for name in ("source_train_shot", "adapt_shot"):
        if getattr(args, name) not in SHOT_FRAME_COUNTS:
            raise ValueError(f"{name} must be one of {tuple(SHOT_FRAME_COUNTS)}")
    return args


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--dataset-root", dest="dataset_root", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--validation-ratio", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--amp", action="store_true", default=None, help="use CUDA mixed precision")
    parser.add_argument("--cache-root", dest="cache_root", type=Path, default=None)
    parser.add_argument("--max-batches", type=int, default=None, help="stop after N batches per epoch for throughput checks")
    parser.add_argument("--source-train-shot", dest="source_train_shot", default=None,
                        choices=tuple(SHOT_FRAME_COUNTS))
    parser.add_argument("--adapt-shot", dest="adapt_shot", default=None,
                        choices=tuple(SHOT_FRAME_COUNTS))
    parser.add_argument("--cache-dtype", dest="cache_dtype", default=None, choices=("float16", "float32"))
    parser.add_argument("--validation-interval", dest="validation_interval", type=int, default=None)
    parser.add_argument("--log-interval", dest="log_interval", type=int, default=None)
    parser.add_argument("--cudnn-benchmark", dest="cudnn_benchmark", action="store_true", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--build-cache", action="store_true", help="pack frame NPY files into action-level caches")
    parser.add_argument("--train", action="store_true", help="run formal source training")
    parser.add_argument("--source-checkpoint", dest="source_checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--adapt-checkpoint", dest="adapt_checkpoint", type=Path, default=None)
    parser.add_argument("--adapt-s31", action="store_true")
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--predict-e04-all", action="store_true", help="evaluate E04 subjects S31-S40")
    parser.add_argument("--predict-zero-label", action="store_true", help="evaluate E04 S32-S40 without target labels")
    parser.add_argument("--predict-s31-adapt", action="store_true", help="evaluate E04 S32-S40 after S31 adaptation")
    parser.add_argument("--setting", choices=("e04_all", "zero_label", "s31_adapt"), default=None)
    parser.add_argument("--adapt-epochs", dest="adapt_epochs", type=int, default=None)
    parser.add_argument("--adapt-lr", dest="adapt_lr", type=float, default=None)
    return parser


def smoke_test(dataset_root: str) -> None:
    ds = MMFiWifiFrames(dataset_root, ("E04",), ("S32",), ("A01",))
    sample = ds[0]
    assert sample["csi"].shape == (1, 3, 114, PACKETS_PER_FRAME)
    assert sample["pose"].shape == (17, 3)
    metrics = evaluate_predictions_mm(sample["pose"].numpy()[None], sample["pose"].numpy()[None])
    assert metrics == (0.0, 0.0)
    assert source_split(42) == source_split(42)
    assert tuple(len(segment_frame_indices(mode)) for mode in ("4shot", "8shot", "16shot", "32shot", "64shot", "full")) == (4, 8, 16, 32, 64, 297)
    print("smoke test passed: CSI window, XYZ labels, shot sampling, identity metrics, fixed split")


def main() -> None:
    args = _apply_config(_make_parser().parse_args())
    if args.predict_e04_all or args.predict_zero_label or args.predict_s31_adapt:
        args.predict = True
        args.setting = ("e04_all" if args.predict_e04_all else
                        "zero_label" if args.predict_zero_label else "s31_adapt")
        if args.setting == "s31_adapt":
            args.checkpoint = args.adapt_checkpoint
    if args.build_cache:
        build_packed_cache(args.dataset_root, args.cache_root, args.cache_dtype)
        return
    if args.smoke_test:
        smoke_test(args.dataset_root)
    if args.train:
        train_source(args)
    if args.adapt_s31:
        if args.source_checkpoint is None:
            raise SystemExit("--adapt-s31 requires source_checkpoint in config")
        adapt_s31(args)
    if args.predict:
        if args.checkpoint is None:
            raise SystemExit("prediction requires checkpoint in config")
        if args.setting is None:
            raise SystemExit("prediction requires --setting or a --predict-* action")
        predict_target(args)


if __name__ == "__main__":
    main()

