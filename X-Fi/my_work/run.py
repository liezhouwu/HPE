"""X-Fi WiFi-CSI reproduction for MMFi P3 cross-scene."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from functools import lru_cache
from itertools import islice
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, Dataset, Sampler

from models.mynetwork import posenet
from xfi_csi import XFiCSI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from csi_cache import FRAMES_PER_SEQUENCE, build_cache, cache_path, load_raw_action, preprocess_action
from csi_cache.cache import EXPECTED_CACHE_SHAPE
from evaluate.evaluate_predictions import evaluate_archive
from evaluate.mmfi_evaluation import evaluate_predictions_mm

PROTOCOL = "p3_cross_scene_wifi_csi"
ACTIONS = tuple(f"A{i:02d}" for i in range(1, 28))
SUBJECTS = tuple(f"S{i:02d}" for i in range(1, 41))
STAGES = ("pretrain-csi", "train", "adapt-s31")
SETTINGS = ("e04_all", "zero_label", "s31_adapt")
TRAIN_FIELDS = ("epoch", "train_mse", "val_mpjpe", "val_pa_mpjpe", "train_seconds",
                "validation_seconds", "epoch_seconds", "elapsed_seconds")


def sequences(subjects):
    return [(f"E{(int(s[1:]) - 1) // 10 + 1:02d}", s, a) for s in subjects for a in ACTIONS]


def source_split(seed):
    # Match MetaFi++'s subject-level split (seed 44 by default).
    order = np.random.default_rng(seed).permutation(30)
    return tuple(sorted(SUBJECTS[i] for i in order[6:])), tuple(sorted(SUBJECTS[i] for i in order[:6]))


def test_sequences(setting):
    return sequences(SUBJECTS[30 if setting == "e04_all" else 31:])


@lru_cache(maxsize=2)
def raw_frames(action_dir):
    return preprocess_action(load_raw_action(action_dir))


class WifiFrames(Dataset):
    def __init__(self, dataset_root, cache_root, sequence_ids, labels):
        self.dataset_root = dataset_root
        self.cache_root = cache_root
        self.sequences = sequence_ids
        self.labels = labels
        self.cached = {}
        self.poses = {}
        for key in sequence_ids:
            path = dataset_root.joinpath(*key)
            if not (path / "wifi-csi").is_dir() or (labels and not (path / "ground_truth.npy").is_file()):
                raise FileNotFoundError(f"Incomplete MMFi sequence: {path}")

    def __len__(self):
        return len(self.sequences) * FRAMES_PER_SEQUENCE

    def __getitem__(self, index):
        seq_idx, frame = divmod(index, FRAMES_PER_SEQUENCE)
        key = self.sequences[seq_idx]
        path = self.dataset_root.joinpath(*key)
        if key not in self.cached:
            for root in (self.cache_root, HERE / "cache"):
                packed = cache_path(root, *key)
                if packed.is_file():
                    data = np.load(packed, mmap_mode="r", allow_pickle=False)
                    if data.shape != EXPECTED_CACHE_SHAPE:
                        raise ValueError(f"Unexpected CSI shape {data.shape}: {packed}")
                    self.cached[key] = data
                    break
            else:
                self.cached[key] = None
        frames = self.cached[key]
        if frames is None:
            frames = raw_frames(path)
        csi = np.array(frames[frame, 0], dtype=np.float32, copy=True)
        if not self.labels:
            return csi
        if key not in self.poses:
            gt = np.load(path / "ground_truth.npy", allow_pickle=False).astype(np.float32)
            if gt.shape != (FRAMES_PER_SEQUENCE, 17, 3):
                raise ValueError(f"Unexpected ground-truth shape {gt.shape}: {path}")
            self.poses[key] = gt
        return csi, self.poses[key][frame]


class EpochSampler(Sampler):
    def __init__(self, length, seed, limit):
        self.length, self.seed, self.limit = length, seed, min(length, limit)
        self.epoch = 0

    def __len__(self):
        return self.limit

    def __iter__(self):
        return islice(iter(np.random.default_rng(self.seed + self.epoch).permutation(self.length)), self.limit)


def make_loader(args, seqs, *, labels=True, training=False, max_batches=None):
    ds = WifiFrames(args.dataset_root, args.cache_root, seqs, labels)
    sampler = EpochSampler(len(ds), args.seed, max_batches * args.batch_size if max_batches else len(ds)) if training else None
    return DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                      pin_memory=args.device.type == "cuda", persistent_workers=args.workers > 0)


def run_epoch(model, loader, device, prefix, log_interval, optimizer=None, max_batches=None):
    model.train(optimizer is not None)
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    start, loss_sum, count = time.perf_counter(), 0.0, 0
    predictions, targets = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for batch, (csi, gt) in enumerate(islice(loader, total_batches), 1):
            csi, gt = csi.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            pred = model(csi)
            loss = mse_loss(pred, gt)
            value = loss.item()
            if not np.isfinite(value):
                raise ValueError(f"{prefix} batch={batch}: non-finite MSE")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            else:
                predictions.append(pred.cpu().numpy())
                targets.append(gt.cpu().numpy())
            loss_sum += value * len(gt)
            count += len(gt)
            if batch % log_interval == 0 or batch == total_batches:
                print(f"{prefix} batch={batch}/{total_batches} mse={loss_sum / count:.6f} "
                      f"elapsed_s={time.perf_counter() - start:.1f}", flush=True)
    metrics = evaluate_predictions_mm(np.concatenate(predictions), np.concatenate(targets)) if predictions else (None, None)
    return loss_sum / count, *metrics


def save_pt(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def save_json(path, state):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    temp.replace(path)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def stage_dir(args, stage):
    return {"pretrain-csi": args.out / "csi", "train": args.out, "adapt-s31": args.out / "s31"}[stage]


def load_stage(args, stage):
    path = stage_dir(args, stage) / ("last.pt" if stage == "adapt-s31" else "best.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    meta = checkpoint["meta"]
    if (meta["stage"], meta["seed"], meta["protocol"], meta["dataset_root"], meta["smoke"]) != (
        stage, args.seed, PROTOCOL, str(args.dataset_root), args.smoke_test,
    ):
        raise ValueError(f"Unexpected checkpoint provenance: {path}")
    return checkpoint["state_dict"]


def train_stage(args, stage, *, smoke=False):
    source_train, source_val = source_split(args.seed)
    adapting = stage == "adapt-s31"
    train_ids = sequences(("S31",) if adapting else source_train)
    val_ids = [] if adapting else sequences(source_val)
    lr = args.adapt_lr if adapting else args.lr
    max_batches = 1 if smoke else (None if adapting else args.max_steps)
    torch.manual_seed(args.seed)
    model = posenet()
    directory = stage_dir(args, stage)
    last_path = directory / "last.pt"
    if args.resume != last_path.exists():
        msg = "Resume checkpoint missing" if args.resume else "Checkpoint exists. Use --resume or another seed"
        raise ValueError(f"{msg}: {last_path}")
    if stage != "pretrain-csi":
        if not args.resume and not adapting:
            model.load_state_dict(load_stage(args, "pretrain-csi"))
        model = XFiCSI(model)
        if not args.resume and adapting:
            model.load_state_dict(load_stage(args, "train"))
    model.to(args.device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    meta = dict(stage=stage, seed=args.seed, protocol=PROTOCOL, dataset_root=str(args.dataset_root),
                smoke=smoke, train_subjects=sorted({key[1] for key in train_ids}),
                validation_subjects=sorted({key[1] for key in val_ids}),
                batch_size=args.batch_size, lr=lr, max_steps=max_batches, val_every=args.val_every)
    directory.mkdir(parents=True, exist_ok=True)
    history, best_mpjpe, best_epoch, started_at = [], float("inf"), None, now()
    if args.resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if checkpoint["meta"] != meta:
            raise ValueError(f"Resume configuration differs from checkpoint: {last_path}")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        best_mpjpe, best_epoch, started_at = checkpoint["best_mpjpe"], checkpoint["best_epoch"], checkpoint["started_at"]
        del checkpoint
    if len(history) > args.epochs:
        raise ValueError("--epochs must be at least the number of completed epochs")
    train_loader = make_loader(args, train_ids, training=True, max_batches=max_batches)
    val_loader = make_loader(args, val_ids) if val_ids else None
    if not adapting:
        save_json(args.out / "source_manifest.json", dict(
            seed=args.seed, validation_ratio=0.2, train_subjects=source_train,
            validation_subjects=source_val, actions=ACTIONS, scenes=["E01", "E02", "E03"],
        ))
    elapsed_before = history[-1][-1] if history else 0.0
    started = time.perf_counter() - elapsed_before
    print(f"seed={args.seed} stage={stage} validation_interval={args.val_every} log_interval={args.log_interval} "
          f"train_sequences={len(train_ids)} validation_sequences={len(val_ids)} start_epoch={len(history) + 1}", flush=True)

    def write_logs(status):
        csv_path = directory / ("adapt_training.csv" if adapting else "source_validation.csv")
        temp = csv_path.with_suffix(".tmp")
        with temp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(TRAIN_FIELDS)
            writer.writerows(history)
        temp.replace(csv_path)
        save_json(directory / "training_time.json", dict(
            status=status, started_at=started_at, updated_at=now(),
            elapsed_seconds=round(time.perf_counter() - started, 3), completed_epochs=len(history),
            epoch_times=[dict(epoch=r[0], train_seconds=round(r[4], 3), validation_seconds=round(r[5], 3),
                              epoch_seconds=round(r[6], 3), validation_ran=r[2] is not None) for r in history],
        ))

    try:
        for epoch in range(len(history) + 1, args.epochs + 1):
            train_loader.sampler.epoch = epoch
            epoch_start = time.perf_counter()
            epoch_key, phase = ("adapt_epoch", "adapt") if adapting else ("epoch", "train")
            prefix = f"seed={args.seed} {epoch_key}={epoch}/{args.epochs}"
            loss, _, _ = run_epoch(model, train_loader, args.device, f"{prefix} phase={phase}",
                                   args.log_interval, optimizer)
            train_seconds = time.perf_counter() - epoch_start
            mpjpe, pa, val_seconds = None, None, 0.0
            if val_loader is not None and (epoch % args.val_every == 0 or epoch == args.epochs):
                val_start = time.perf_counter()
                _, mpjpe, pa = run_epoch(model, val_loader, args.device, f"{prefix} phase=val",
                                         args.log_interval, max_batches=1 if smoke else None)
                val_seconds = time.perf_counter() - val_start
                print(f"{prefix} phase=val_done mpjpe={mpjpe:.6f} pa={pa:.6f} val_s={val_seconds:.1f} "
                      f"elapsed_s={time.perf_counter() - started:.1f}", flush=True)
            row = [epoch, loss, mpjpe, pa, train_seconds, val_seconds, time.perf_counter() - epoch_start,
                   time.perf_counter() - started]
            state = dict(state_dict=model.state_dict(), epoch=epoch, meta=meta)
            if mpjpe is not None and mpjpe < best_mpjpe:
                best_mpjpe, best_epoch = mpjpe, epoch
                save_pt(directory / "best.pt", dict(state, val_mpjpe=mpjpe))
            save_pt(last_path, dict(state, optimizer=optimizer.state_dict(), history=history + [row],
                                   best_mpjpe=best_mpjpe, best_epoch=best_epoch, started_at=started_at))
            history.append(row)
            write_logs("running")
    except KeyboardInterrupt:
        write_logs("interrupted")
        raise
    write_logs("completed")
    if adapting:
        print(f"saved adaptation checkpoint: {last_path}", flush=True)


def predict(args, setting, *, smoke=False):
    stage = "adapt-s31" if setting == "s31_adapt" else "train"
    model = XFiCSI(posenet())
    model.load_state_dict(load_stage(args, stage))
    model.to(args.device).eval()
    seqs = test_sequences(setting)
    if smoke:
        seqs = seqs[:1]
    loader = make_loader(args, seqs, labels=False)
    predictions = []
    with torch.inference_mode():
        for csi in loader:
            predictions.append(model(csi.to(args.device, non_blocking=True)).cpu().numpy())
    predictions = np.concatenate(predictions).reshape(len(seqs), FRAMES_PER_SEQUENCE, 17, 3)
    metadata = [dict(setting=setting, scene=e, subject=s, action=a) for e, s, a in seqs]
    name = "s31_adapt_full" if setting == "s31_adapt" else setting
    out = args.results / f"{name}_seed_{args.seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, predictions=predictions, metadata=np.asarray(json.dumps(metadata)))
    csv_path = out.with_suffix(".csv")
    evaluate_archive(out, args.dataset_root, csv_path)
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        overall = next(row for row in csv.DictReader(stream) if row["row_type"] == "overall")
    print(f"seed={args.seed} setting={setting} mpjpe={float(overall['mpjpe']):.6f} "
          f"pa={float(overall['pa_mpjpe']):.6f} unit=mm", flush=True)
    print(f"saved prediction archive: {out}\nsaved metrics: {csv_path}", flush=True)
    return csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for cmd in (*STAGES, "predict-e04-all", "predict-zero-label", "predict-s31-adapt", "build-cache", "smoke-test"):
        mode.add_argument(f"--{cmd}", action="store_true")
    parser.add_argument("--dataset", "--dataset-root", dest="dataset_root", type=Path,
                        default=Path("D:/OUC/summer_vocation/dataset/my_dataset"))
    parser.add_argument("--cache-root", type=Path, default=ROOT / "csi_cache")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--epochs", type=int, help="Total epochs including resumed epochs (source: 100, S31: 5)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--adapt-lr", type=float, default=0.0001)
    parser.add_argument("--max-steps", type=int, default=1000, help="Source batches per epoch; 0 uses all frames")
    parser.add_argument("--val-every", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=200)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.epochs = (5 if args.adapt_s31 else 100) if args.epochs is None else args.epochs
    if min(args.epochs, args.batch_size, args.val_every, args.log_interval) < 1 or min(args.workers, args.max_steps, args.seed) < 0:
        parser.error("epochs, batch size and intervals must be positive; workers, max steps and seed must be nonnegative")
    args.dataset_root, args.cache_root = args.dataset_root.resolve(), args.cache_root.resolve()
    args.out, args.results = HERE / "checkpoints" / f"seed_{args.seed}", HERE / "results"
    if args.build_cache:
        build_cache(args.dataset_root, HERE / "cache")
    elif args.smoke_test:
        from smoke import smoke_test
        smoke_test(args)
    else:
        for stage in STAGES:
            if getattr(args, stage.replace("-", "_")):
                train_stage(args, stage)
                return
        for setting in SETTINGS:
            if getattr(args, f"predict_{setting}"):
                predict(args, setting)
                return


if __name__ == "__main__":
    main()
