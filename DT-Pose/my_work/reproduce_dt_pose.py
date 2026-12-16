"""DT-Pose on the MetaFi++ MMFi P3 cross-scene protocol."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# These sibling modules are read-only inputs, including when workers spawn on Windows.
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "MetaFi++" / "my_work"))
if (HERE / ".deps").is_dir():
    sys.path.insert(0, str(HERE / ".deps"))

from reproduce_metafi_pp import (
    ALL_ACTIONS, FRAMES_PER_SEQUENCE, SHOT_FRAME_COUNTS, TARGET_SUBJECTS,
    MMFiWifiFrames, SequenceBatchSampler, seed_everything, segment_frame_indices, source_split,
)
from csi_cache import cache_path
from csi_cache.cache import EXPECTED_CACHE_SHAPE
from evaluate.evaluate_predictions import evaluate_archive
from evaluate.mmfi_evaluation import evaluate_predictions_mm
from dtpose_model import MAE_Encoder, MAE_ViT, ViT_Pose_Decoder

SOURCE_SCENES = ("E01", "E02", "E03")
TARGET_SCENES = ("E04",)
ADAPT_SUBJECTS = ("S31",)
SETTINGS = ("e04_all", "zero_label", "s31_adapt")
COMMON_KEYS = ("dataset_root", "cache_root", "seed", "validation_ratio", "source_train_shot")
SOURCE_CSV = ("epoch", "train_mse", "val_mpjpe", "val_pa_mpjpe", "train_seconds",
              "validation_seconds", "epoch_seconds", "elapsed_seconds")


@lru_cache(maxsize=810)
def csi_frames(path):
    # Keep memory maps for one full source split. File-backed pages are loaded on demand.
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.shape != EXPECTED_CACHE_SHAPE:
        raise ValueError(f"unexpected CSI cache shape {data.shape}: {path}")
    return data[:, 0]


@lru_cache(maxsize=1080)
def labels(path):
    gt = np.load(path, allow_pickle=False).astype(np.float32)
    if gt.shape != (FRAMES_PER_SEQUENCE, 17, 3):
        raise ValueError(f"unexpected XYZ label shape {gt.shape}: {path}")
    return gt


class DTPoseFrames(MMFiWifiFrames):
    """Keep MetaFi++ sequence order/indices; emit DT-Pose CSI without the singleton axis."""

    def __init__(self, args, scenes, subjects, *, shot="full", mode="pose"):
        frames = segment_frame_indices(shot)
        if mode == "pairs":
            frames = tuple(i for i in frames if i + 1 < FRAMES_PER_SEQUENCE)
        super().__init__(args.dataset_root, scenes, subjects, cache_root=args.cache_root,
                         frame_indices=frames)
        expected = [(scene, subject, action) for scene in scenes for subject in subjects
                    if int(scene[1:]) == (int(subject[1:]) - 1) // 10 + 1 for action in ALL_ACTIONS]
        if not expected or [seq[:3] for seq in self.sequences] != expected:
            raise ValueError(f"incomplete or unexpected MMFi split: {scenes}, {subjects}")
        self.mode = mode
        if args.smoke_limit:
            self.sequences = self.sequences[:args.smoke_limit]
            self.index = self.index[:len(self.sequences) * len(self.frame_indices)]
        self.paths = [cache_path(self.cache_root, *seq[:3]) for seq in self.sequences]
        for path, seq in zip(self.paths, self.sequences):
            if not path.is_file():
                raise FileNotFoundError(f"missing shared CSI cache: {path}")
            if mode == "pose" and not (seq[3] / "ground_truth.npy").is_file():
                raise FileNotFoundError(seq[3] / "ground_truth.npy")

    def __getitem__(self, idx):
        seq, frame = self.index[idx]
        csi = csi_frames(self.paths[seq])
        result = {"csi": csi[frame].astype(np.float32)}  # copy read-only mmap for torch collation
        if self.mode == "pairs":
            result["next_csi"] = csi[frame + 1].astype(np.float32)
        elif self.mode == "pose":
            result["pose"] = labels(self.sequences[seq][3] / "ground_truth.npy")[frame]
        return result


def make_loader(args, dataset, *, train=False, pairs=False, global_pose=False):
    options = dict(num_workers=args.workers, pin_memory=args.device.startswith("cuda"),
                   persistent_workers=args.workers > 0, generator=torch.Generator().manual_seed(args.seed))
    if pairs:
        return DataLoader(dataset, batch_size=args.pretrain_micro_batch, shuffle=True, **options)
    if global_pose:
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, **options)
    return DataLoader(dataset, batch_sampler=SequenceBatchSampler(
        dataset, args.batch_size, shuffle=train, seed=args.seed), **options)


def source_manifest(args):
    train, val = source_split(args.seed, args.validation_ratio)
    if getattr(args, "all_source_subjects", False):
        train, val = tuple(sorted((*train, *val))), ()
    return dict(seed=args.seed, validation_ratio=args.validation_ratio,
                source_train_shot=args.source_train_shot,
                train_frame_indices=segment_frame_indices(args.source_train_shot),
                train_subjects=train, validation_subjects=val, actions=ALL_ACTIONS, scenes=SOURCE_SCENES)


def pretrain_model(args):
    return MAE_ViT(encoder_layer=4, decoder_layer=2, mask_ratio=args.mask_ratio)


def pose_model():
    return ViT_Pose_Decoder(MAE_Encoder(num_layer=4))


def pretrain_lr_factor(epoch_index, total_epochs, warmup_epochs):
    if epoch_index < warmup_epochs:
        return (epoch_index + 1) / warmup_epochs
    progress = (epoch_index - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return 0.5 * (1 + math.cos(math.pi * progress))


def contrastive_weight(epoch, total_epochs):
    progress = (epoch - 1) / max(1, total_epochs - 1)
    return 0.0001 + (0.01 - 0.0001) * progress


def pretrain_loss(model, batch, move, args, epoch):
    current = move(batch["csi"])
    pair = torch.cat((current, move(batch["next_csi"])))
    recon, mask, features, projected = model(pair, "train")
    n = len(current)
    mse = ((recon[:n].float() - current).square() * mask[:n]).mean() / args.mask_ratio
    features = F.normalize(features[:n].float(), dim=1)
    diagonal = torch.eye(n, dtype=torch.bool, device=current.device)
    uniformity = (features @ features.T).float().masked_fill(diagonal, 0).square().mean()
    # Same diagonal-positive InfoNCE as official utils.py, without reordering logits.
    logits = projected[:n].float() @ projected[n:].float().T / 0.5
    contrastive = F.cross_entropy(logits.float(), torch.arange(n, device=current.device))
    weight = contrastive_weight(epoch, args.pretrain_epochs)
    return mse + 0.01 * uniformity + weight * contrastive, mse, n


def run_epoch(model, loader, args, epoch, phase, prefix, optimizer=None, scaler=None):
    training = optimizer is not None
    device = torch.device(args.device)
    model.train(training)
    loader.generator.manual_seed(args.seed + epoch - 1)
    if isinstance(loader.batch_sampler, SequenceBatchSampler):
        loader.batch_sampler.epoch = epoch - 1
    move = lambda tensor: tensor.to(device, dtype=torch.float32, non_blocking=True)
    batches = min(len(loader), args.smoke_batches) if args.smoke_batches else len(loader)
    accumulation = args.pretrain_batch_size // args.pretrain_micro_batch if phase == "pretrain" else 1
    started = time.perf_counter()
    loss_sum = mse_sum = count = accumulated = 0
    predictions, targets = [], []
    if training:
        optimizer.zero_grad(set_to_none=True)
    with torch.inference_mode(mode=not training):
        for i, batch in enumerate(loader, 1):
            with torch.autocast(device.type, dtype=torch.float16, enabled=scaler is not None):
                if phase == "pretrain":
                    loss, mse, n = pretrain_loss(model, batch, move, args, epoch)
                else:
                    pred, _ = model(move(batch["csi"]))
                    gt = move(batch["pose"])
                    diff = pred.float() - gt
                    loss, mse, n = diff.norm(dim=-1).mean(), diff.square().mean(), len(gt)
            if training:
                # Accumulate sample-weighted gradients, including a final short batch/group.
                backward = loss * (n / (args.pretrain_batch_size if phase == "pretrain" else n))
                (scaler.scale(backward) if scaler is not None else backward).backward()
                accumulated += n
                if i % accumulation == 0 or i == batches:
                    if phase == "pretrain" and accumulated != args.pretrain_batch_size:
                        for p in model.parameters():
                            if p.grad is not None:
                                p.grad.mul_(args.pretrain_batch_size / accumulated)
                    if scaler is None:
                        optimizer.step()
                    else:
                        scaler.step(optimizer)
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    accumulated = 0
            elif phase == "val":
                predictions.append(pred.float().cpu().numpy())
                targets.append(gt.cpu().numpy())
            loss_sum += float(loss.detach()) * n
            mse_sum += float(mse.detach()) * n
            count += n
            if i % args.log_interval == 0:
                print(f"{prefix} batch={i}/{batches} mse={mse_sum / count:.6f} "
                      f"elapsed_s={time.perf_counter() - started:.1f}", flush=True)
            if i == batches:
                break
    scores = evaluate_predictions_mm(np.concatenate(predictions), np.concatenate(targets)) if predictions else (math.nan, math.nan)
    if not math.isfinite(loss_sum):
        raise FloatingPointError(f"non-finite objective: {prefix}")
    return mse_sum / count, loss_sum / count, scores


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(path, data, *, checkpoint=False):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if checkpoint:
        torch.save(data, tmp)
    else:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_checkpoint(path):
    if not path.is_file():
        raise FileNotFoundError(f"missing checkpoint: {path}")
    # Only local state-dict checkpoints generated by this runner (RNG includes NumPy state).
    return torch.load(path, map_location="cpu", weights_only=False)


def require_checkpoint(path, args, phase):
    ckpt = load_checkpoint(path)
    keys = COMMON_KEYS + (("adapt_shot",) if phase == "adapt" else ())
    if ckpt["phase"] != phase or any(ckpt["recipe"][k] != getattr(args, k) for k in keys):
        raise ValueError(f"checkpoint phase/split/shot does not match: {path}")
    return ckpt


def checkpoint_root(args):
    return args.work / "checkpoints" / f"seed_{args.seed}" / args.source_train_shot


def adaptation_path(args):
    return checkpoint_root(args) / f"s31_adapt_{args.adapt_shot}.pt"


def write_progress(out, phase, state, status):
    columns = SOURCE_CSV if phase == "train" else ("epoch", "train_mse", "train_loss", "elapsed_seconds")
    path = out / ("source_validation.csv" if phase == "train" else f"{phase}.csv")
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(state["rows"])
    tmp.replace(path)
    atomic_save(out / "training_time.json", dict(status=status, started_at=state["started_at"],
                updated_at=stamp(), elapsed_seconds=round(state["elapsed"], 3),
                completed_epochs=state["epoch"], epoch_times=state["epoch_times"]))


def publish_weights(state, args, phase, epochs):
    if phase == "train" and state["epoch"] > 0 and state["epoch"] == state["best_epoch"]:
        path = checkpoint_root(args) / "best.pt"
    elif phase == "adapt" and state["epoch"] == epochs:
        path = adaptation_path(args)
    else:
        return
    weights = {k: state[k] for k in ("phase", "recipe", "epoch", "state_dict", "parent")}
    weights.update(seed=args.seed, source_train_shot=args.source_train_shot)
    if phase == "train":
        weights.update(source_manifest(args), val_mpjpe=state["best_mpjpe"])
    else:
        weights.update(adapt_subject="S31", adapt_actions=ALL_ACTIONS, adapt_shot=args.adapt_shot,
                       source_checkpoint=str(checkpoint_root(args) / "best.pt"))
    atomic_save(path, weights, checkpoint=True)


def publish_pose_snapshot(state, args, out):
    if state["phase"] != "train" or state["epoch"] not in getattr(args, "keep_pose_epochs", ()):
        return
    snapshot = {k: state[k] for k in ("phase", "recipe", "epoch", "state_dict", "parent")}
    atomic_save(out / f"epoch_{state['epoch']:03d}.pt", snapshot, checkpoint=True)


def train_stage(args, phase):
    seed_everything(args.seed, args.cudnn_benchmark)
    root = checkpoint_root(args)
    pairs = phase == "pretrain"
    adapt = phase == "adapt"
    out = root / ("pretrain" if pairs else f"adapt_{args.adapt_shot}" if adapt else ".")
    last = out / "last.pt"
    keys = COMMON_KEYS + ("device", "amp", "cudnn_benchmark", "smoke_limit", "smoke_batches")
    keys += (("pretrain_epochs", "pretrain_batch_size", "pretrain_micro_batch", "pretrain_lr",
              "pretrain_weight_decay", "warmup_epochs", "mask_ratio") if pairs else
             ("adapt_epochs", "adapt_shot", "adapt_lr", "batch_size") if adapt else
             ("epochs", "batch_size", "lr", "pose_weight_decay", "validation_interval"))
    recipe = {k: getattr(args, k) for k in keys}
    global_pose = phase == "train" and getattr(args, "global_pose_shuffle", False)
    if global_pose:
        recipe["global_pose_shuffle"] = True
    if phase == "train" and getattr(args, "all_source_subjects", False):
        recipe["all_source_subjects"] = True
    resume = load_checkpoint(last) if args.resume else None
    final_weights = adaptation_path(args) if adapt else root / "best.pt"
    if resume is not None and (resume["recipe"] != recipe or resume["phase"] != phase):
        raise ValueError(f"resume configuration differs from {last}")
    pretrain_override = getattr(args, "pretrained_from", None)
    if resume is not None and pretrain_override is not None:
        if Path(resume["parent"]["path"]).resolve() != pretrain_override.resolve():
            raise ValueError(f"pretraining checkpoint differs from the parent recorded in {last}")
    if resume is None and (last.exists() or (not pairs and final_weights.exists())):
        raise FileExistsError(f"existing {phase} run: use --resume or a different seed/shot ({out})")

    manifest = source_manifest(args)
    if adapt:
        dataset = DTPoseFrames(args, TARGET_SCENES, ADAPT_SUBJECTS, shot=args.adapt_shot)
    else:
        dataset = DTPoseFrames(args, SOURCE_SCENES, manifest["train_subjects"],
                               shot=args.source_train_shot, mode="pairs" if pairs else "pose")
    loader = make_loader(args, dataset, train=True, pairs=pairs, global_pose=global_pose)
    val = (make_loader(args, DTPoseFrames(args, SOURCE_SCENES, manifest["validation_subjects"]))
           if phase == "train" and manifest["validation_subjects"] else None)

    model = (pretrain_model(args) if pairs else pose_model()).to(args.device)
    parent = resume["parent"] if resume is not None else None
    scheduler = None
    if pairs:
        epochs = args.pretrain_epochs
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr * args.pretrain_batch_size / 256,
                                      betas=(0.9, 0.95), weight_decay=args.pretrain_weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda e: pretrain_lr_factor(e, epochs, args.warmup_epochs))
    else:
        epochs = args.adapt_epochs if adapt else args.epochs
        if resume is None:
            predecessor = root / ("best.pt" if adapt else "pretrain/last.pt")
            if not adapt and pretrain_override is not None:
                predecessor = pretrain_override
            prior = require_checkpoint(predecessor, args, "train" if adapt else "pretrain")
            if adapt:
                model.load_state_dict(prior["state_dict"])
            else:
                if prior["epoch"] != prior["recipe"]["pretrain_epochs"]:
                    raise ValueError("complete --pretrain before starting --train")
                encoder = {k.removeprefix("encoder."): v for k, v in prior["state_dict"].items()
                           if k.startswith("encoder.")}
                model.load_state_dict({k: encoder[k] for k, p in model.named_parameters()
                                       if not p.requires_grad}, strict=False)
                del encoder
            parent = dict(path=str(predecessor), epoch=prior["epoch"])
            del prior
        optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
                                    lr=args.adapt_lr if adapt else args.lr,
                                    momentum=0.9 if adapt else 0.0,
                                    weight_decay=0.0 if adapt else args.pose_weight_decay)
    scaler = torch.amp.GradScaler("cuda") if args.amp and args.device.startswith("cuda") else None
    out.mkdir(parents=True, exist_ok=True)
    if not adapt:
        path = args.work / "manifests" / args.source_train_shot / f"source_seed_{args.seed}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(path, manifest)

    if resume is not None:
        model.load_state_dict(resume["state_dict"])
        optimizer.load_state_dict(resume["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(resume["scheduler"])
        if scaler is not None:
            scaler.load_state_dict(resume["scaler"])
        restore_rng(resume["rng"])
        state = {k: resume[k] for k in ("epoch", "rows", "epoch_times", "elapsed", "started_at", "best_epoch", "best_mpjpe")}
        publish_weights(resume, args, phase, epochs)  # repair derivatives if interrupted after last.pt
        publish_pose_snapshot(resume, args, out)
        del resume
        print(f"seed={args.seed} phase={phase} resumed_epoch={state['epoch']} checkpoint={last}", flush=True)
    else:
        state = dict(epoch=0, rows=[], epoch_times=[], elapsed=0.0, started_at=stamp(),
                     best_epoch=0, best_mpjpe=math.inf)

    def save_last():
        checkpoint = dict(state, phase=phase, recipe=recipe, parent=parent, state_dict=model.state_dict(),
                          optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict() if scheduler else None,
                          scaler=scaler.state_dict() if scaler is not None else None, rng=rng_state())
        atomic_save(last, checkpoint, checkpoint=True)
        publish_weights(checkpoint, args, phase, epochs)
        publish_pose_snapshot(checkpoint, args, out)

    if not args.resume:
        save_last()
    print(f"seed={args.seed} cudnn_benchmark={args.cudnn_benchmark} "
          f"validation_interval={args.validation_interval} log_interval={args.log_interval} "
          f"cache_dtype={csi_frames(dataset.paths[0]).dtype} source_train_shot={args.source_train_shot} "
          f"train_frames_per_action={len(dataset.frame_indices)}", flush=True)
    stop = min(epochs, args.stop_after_epoch) if args.stop_after_epoch else epochs
    write_progress(out, phase, state, "running")
    try:
        for epoch in range(state["epoch"] + 1, stop + 1):
            start = time.perf_counter()
            epoch_key = "adapt_epoch" if adapt else "epoch"
            prefix = f"seed={args.seed} {epoch_key}={epoch}/{epochs}"
            mse, objective, _ = run_epoch(model, loader, args, epoch, phase,
                                          f"{prefix} phase={phase}", optimizer, scaler)
            train_s = time.perf_counter() - start
            validated = val is not None and (epoch in (1, epochs) or epoch % args.validation_interval == 0)
            mpjpe = pa = math.nan
            val_s = 0.0
            if validated:
                val_start = time.perf_counter()
                _, _, (mpjpe, pa) = run_epoch(model, val, args, epoch, "val", f"{prefix} phase=val", scaler=scaler)
                val_s = time.perf_counter() - val_start
                if mpjpe < state["best_mpjpe"]:
                    state.update(best_mpjpe=mpjpe, best_epoch=epoch)
            if scheduler is not None:
                scheduler.step()
            elapsed = time.perf_counter() - start
            state["elapsed"] += elapsed
            row = ([epoch, mse, mpjpe, pa, train_s, val_s, elapsed, state["elapsed"]] if phase == "train"
                   else [epoch, mse, objective, state["elapsed"]])
            state["rows"].append(row)
            state["epoch_times"].append(dict(epoch=epoch, train_seconds=round(train_s, 3),
                                            validation_seconds=round(val_s, 3), epoch_seconds=round(elapsed, 3),
                                            validation_ran=validated))
            state["epoch"] = epoch
            save_last()
            write_progress(out, phase, state, "running")
            if validated:
                print(f"{prefix} phase=val_done mpjpe={mpjpe:.6f} pa={pa:.6f} val_s={val_s:.1f} "
                      f"elapsed_s={state['elapsed']:.1f}", flush=True)
            elif phase != "train":
                print(f"{prefix} phase={phase}_done mse={mse:.6f} loss={objective:.6f} "
                      f"elapsed_s={state['elapsed']:.1f}", flush=True)
    except KeyboardInterrupt:
        saved = load_checkpoint(last)
        write_progress(out, phase, saved, "interrupted")
        raise
    write_progress(out, phase, state, "completed" if state["epoch"] == epochs else "paused")
    if adapt and state["epoch"] == epochs:
        print(f"saved adaptation checkpoint: {adaptation_path(args)}")


def predict_target(args, setting):
    subjects = ADAPT_SUBJECTS + TARGET_SUBJECTS if setting == "e04_all" else TARGET_SUBJECTS
    dataset = DTPoseFrames(args, TARGET_SCENES, subjects, mode="predict")
    loader = make_loader(args, dataset)
    adapted = setting == "s31_adapt"
    epoch = getattr(args, "eval_epoch", None)
    checkpoint = f"epoch_{epoch:03d}.pt" if epoch is not None else "best.pt"
    ckpt = require_checkpoint(adaptation_path(args) if adapted else checkpoint_root(args) / checkpoint,
                              args, "adapt" if adapted else "train")
    model = pose_model().to(args.device).eval()
    model.load_state_dict(ckpt["state_dict"])
    meta = [dict(setting=setting, scene=s, subject=p, action=a) for s, p, a, _ in dataset.sequences]
    predictions = np.empty((len(meta), FRAMES_PER_SEQUENCE, 17, 3), dtype=np.float32)
    flat = predictions.reshape(-1, 17, 3)  # nonshuffled MetaFi++ sampler visits flat indices in order
    offset = 0
    with torch.inference_mode():
        for batch in loader:
            pred, _ = model(batch["csi"].to(args.device, non_blocking=True))
            flat[offset:offset + len(pred)] = pred.cpu().numpy()
            offset += len(pred)
    if offset != len(flat) or not np.isfinite(predictions).all():
        raise ValueError("incomplete or non-finite predictions")
    name = f"s31_adapt_{args.adapt_shot}" if adapted else setting
    if epoch is not None:
        name += f"_epoch_{epoch:03d}"
    selection = getattr(args, "selection_tag", None)
    if selection:
        name += f"_{selection}"
    out = args.work / "results" / args.source_train_shot / f"{name}_seed_{args.seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, predictions=predictions, metadata=np.asarray(json.dumps(meta)))
    csv_path = out.with_suffix(".csv")
    evaluate_archive(out, Path(args.dataset_root), csv_path)
    print(f"saved prediction archive: {out}\nsaved metrics: {csv_path}")
    return out


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--pretrain", dest="action", action="store_const", const="pretrain")
    actions.add_argument("--train", dest="action", action="store_const", const="train")
    actions.add_argument("--adapt-s31", dest="action", action="store_const", const="adapt")
    actions.add_argument("--smoke-test", dest="action", action="store_const", const="smoke")
    for setting in SETTINGS:
        actions.add_argument(f"--predict-{setting.replace('_', '-')}", dest="action", action="store_const", const=setting)
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--source-train-shot", choices=SHOT_FRAME_COUNTS)
    parser.add_argument("--adapt-shot", choices=SHOT_FRAME_COUNTS)
    parser.add_argument("--device")
    parser.add_argument("--resume", action="store_true", help="continue the selected stage from its last completed epoch")
    parser.add_argument("--stop-after-epoch", type=int, help="pause after this absolute epoch without changing the schedule")
    parser.add_argument("--run-dir", type=Path, help="isolated experiment directory under my_work")
    parser.add_argument("--pretrained-from", type=Path, help="completed local pretraining checkpoint")
    parser.add_argument("--global-pose-shuffle", action="store_true",
                        help="shuffle source pose frames globally and drop the last partial batch")
    parser.add_argument("--all-source-subjects", action="store_true",
                        help="train pose with all 30 source subjects, for fixed-epoch comparisons")
    parser.add_argument("--keep-pose-epochs", nargs="+", type=int, default=(), help="retain weights at declared pose epochs")
    parser.add_argument("--eval-epoch", type=int, help="evaluate the retained weights from a declared pose epoch")
    args = parser.parse_args()
    defaults = json.loads((HERE / "config.json").read_text(encoding="utf-8-sig"))
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if config.keys() - defaults.keys():
        parser.error(f"unknown config keys: {sorted(config.keys() - defaults.keys())}")
    for key, value in (defaults | config).items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    for key in ("dataset_root", "cache_root"):
        setattr(args, key, str((HERE / getattr(args, key)).resolve()))
    for key in ("epochs", "pretrain_epochs", "adapt_epochs", "batch_size", "pretrain_batch_size",
                "pretrain_micro_batch", "log_interval", "validation_interval"):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    if (args.pretrain_batch_size % args.pretrain_micro_batch or args.pretrain_micro_batch < 2 or
            not 0 < args.mask_ratio < 1 or int(285 * (1 - args.mask_ratio)) < 1 or
            not 0 < args.validation_ratio < 1 or
            args.workers < 0 or not 0 <= args.warmup_epochs <= args.pretrain_epochs):
        parser.error("invalid batch, mask, split, shot or worker/warmup configuration")
    if args.stop_after_epoch is not None and args.stop_after_epoch < 1:
        parser.error("--stop-after-epoch must be positive")
    if (args.resume or args.stop_after_epoch) and args.action not in ("pretrain", "train", "adapt"):
        parser.error("--resume and --stop-after-epoch are only for training stages")
    args.work = args.run_dir.resolve() if args.run_dir is not None else HERE
    if args.run_dir is not None and not args.work.is_relative_to(HERE):
        parser.error("--run-dir must be under my_work")
    training_options = (args.pretrained_from is not None or args.global_pose_shuffle
                        or args.all_source_subjects or args.keep_pose_epochs)
    if training_options and (args.action != "train" or args.work == HERE):
        parser.error("pose attribution options require --train and an isolated --run-dir")
    if args.all_source_subjects and (args.source_train_shot != "full" or not args.keep_pose_epochs):
        parser.error("--all-source-subjects requires full source data and declared pose epochs")
    if any(not 1 <= e <= args.epochs for e in args.keep_pose_epochs):
        parser.error("--keep-pose-epochs must be within the pose schedule")
    if args.pretrained_from is not None:
        args.pretrained_from = args.pretrained_from.resolve()
    if args.eval_epoch is not None and (args.eval_epoch < 1 or args.action not in ("e04_all", "zero_label")):
        parser.error("--eval-epoch requires a positive epoch and source pose evaluation")
    args.smoke_limit, args.smoke_batches = 0, 0
    return args


def main():
    args = parse_args()
    if args.action == "smoke":
        from smoke_test import smoke_test
        smoke_test(args)
    elif args.action in SETTINGS:
        predict_target(args, args.action)
    else:
        train_stage(args, args.action)


if __name__ == "__main__":
    main()
