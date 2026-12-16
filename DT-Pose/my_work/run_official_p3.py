"""Official DT-Pose MM-Fi P3 training recipe; retain this project's E04 evaluation."""
from argparse import ArgumentParser, Namespace
from importlib.util import module_from_spec, spec_from_file_location
from itertools import islice
import json
import math
import msvcrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
import torch
from torch.utils.data import DataLoader, Dataset

import reproduce_dt_pose as dt

HERE = dt.HERE
OFFICIAL = HERE.parent / "official_code"
SUBJECTS = tuple(f"S{i:02d}" for i in range(1, 31))
ANCHORS = dt.FRAMES_PER_SEQUENCE - 1
RECIPE = "dtpose-official-mmfi-p3-fp32-v1"


SOURCE_CACHE = HERE / "source_mat_cache_v1"


def source_cache_path(directory):
    return dt.cache_path(SOURCE_CACHE, *directory.parts[-3:])


def check_source_cache(root, *, create=False):
    stamp = SOURCE_CACHE / "dataset.json"
    expected = {"dataset_root": str(Path(root).resolve())}
    if create and not stamp.exists():
        SOURCE_CACHE.mkdir(parents=True, exist_ok=True)
        dt.atomic_save(stamp, expected)
    if not stamp.is_file():
        raise FileNotFoundError("Source cache is missing; run build-source-cache first")
    if json.loads(stamp.read_text(encoding="utf-8")) != expected:
        raise ValueError(f"Source cache dataset does not match {root}: {stamp}")


class SourceFrames(Dataset):
    """Official full frame index with optional exact FP32 cache of normalized MAT frames."""

    def __init__(self, root, pairs, use_cache=False):
        self.pairs = pairs
        self.paths = [Path(root) / f"E{(int(s[1:]) - 1) // 10 + 1:02d}" / s / action
                      for s in SUBJECTS for action in dt.ALL_ACTIONS]
        self.cached_paths = None
        if use_cache:
            check_source_cache(root)
            self.cached_paths = [source_cache_path(path) for path in self.paths]
        for index, path in enumerate(self.paths):
            csi = self.cached_paths[index] if use_cache else path / "wifi-csi/frame297.mat"
            if not csi.is_file():
                raise FileNotFoundError(f"Missing MM-Fi CSI input: {csi}")
            if not pairs and not (path / "ground_truth.npy").is_file():
                raise FileNotFoundError(f"Missing MM-Fi labels: {path}")

    def __len__(self):
        return len(self.paths) * ANCHORS

    @staticmethod
    def frame(directory, index):
        # Match feeder/mmfi.py read_frame and collate: normalize at MAT precision, THEN cast.
        path = directory / "wifi-csi" / f"frame{index + 1:03d}.mat"
        x = loadmat(path, variable_names=["CSIamp"])["CSIamp"]
        x[np.isinf(x)] = np.nan
        for i in range(10):
            packet = x[:, :, i]
            missing = np.isnan(packet)
            if missing.any():
                packet[missing] = packet[~missing].mean()
        normalized = (x - np.min(x)) / (np.max(x) - np.min(x))
        if normalized.shape != (3, 114, 10) or not np.isfinite(normalized).all():
            raise ValueError(f"Invalid official CSI input: {path}")
        return normalized.astype(np.float32)

    def __getitem__(self, index):
        sequence, frame = divmod(index, ANCHORS)
        path = self.paths[sequence]
        if self.cached_paths is not None:
            frames = dt.csi_frames(self.cached_paths[sequence])
            if frames.dtype != np.float32:
                raise ValueError(f"Expected FP32 source cache: {self.cached_paths[sequence]}")
            second = frames[frame + 1].copy() if self.pairs else dt.labels(path / "ground_truth.npy")[frame]
            return frames[frame].copy(), second
        second = self.frame(path, frame + 1) if self.pairs else dt.labels(path / "ground_truth.npy")[frame]
        return self.frame(path, frame), second


def build_source_cache(root):
    source = SourceFrames(root, pairs=True)
    check_source_cache(root, create=True)
    created = 0
    for index, directory in enumerate(source.paths, 1):
        path = source_cache_path(directory)
        try:
            old = np.load(path, mmap_mode="r", allow_pickle=False)
            valid = old.shape == dt.EXPECTED_CACHE_SHAPE and old.dtype == np.float32
            del old  # Close the mapping before replacing the file on Windows.
        except (OSError, ValueError):
            valid = False
        if not valid:
            frames = np.stack([source.frame(directory, frame) for frame in range(dt.FRAMES_PER_SEQUENCE)])
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, frames[:, None], allow_pickle=False)
            tmp.replace(path)
            created += 1
        if index % 50 == 0 or index == len(source.paths):
            print(f"source cache: {index}/{len(source.paths)} actions checked, {created} built", flush=True)
    print(f"FP32 source cache ready: {SOURCE_CACHE}", flush=True)


def load_reference(name, path):
    spec = spec_from_file_location(name, OFFICIAL / path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pretrain_loss(model, inputs, next_inputs, epoch, mask_ratio, reference, *, fp16=False):
    frames = torch.cat((inputs, next_inputs))
    if fp16:
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model(frames, "train")
        recon, mask, features, projected = (out.float() for out in outputs)
    else:
        recon, mask, features, projected = model(frames, "train")
    n = len(inputs)
    mse = torch.mean((recon[:n] - inputs) ** 2 * mask[:n]) / mask_ratio
    # Official pretrain.py hard-codes 400 here independently of total_epoch.
    weight = min(0.0001 + (0.01 - 0.0001) * (epoch / 400), 0.01)
    loss = mse + 0.01 * reference.uniformity_loss(features[:n]) + weight * reference.infonce_loss(projected, 0.5)
    return loss, mse


def manifest(args):
    return dict(seed=args.seed, protocol=args.protocol, split_to_use=args.split_to_use,
                source_train_shot="full", train_subjects=SUBJECTS, validation_subjects=[],
                actions=dt.ALL_ACTIONS, scenes=dt.SOURCE_SCENES, train_frame_indices=list(range(ANCHORS)),
                selection="fixed_final_epoch_without_target_validation")


def training_batches(loader, *, exhaust, limit=None):
    # Reaching StopIteration preserves the official RandomSampler tail RNG draw.
    return loader if exhaust and limit is None else islice(loader, len(loader) if limit is None else limit)


def fit(args, phase, *, smoke_batches=0, stop=None):
    pairs = phase == "pretrain"
    root = dt.checkpoint_root(args)
    location = root / "pretrain" if pairs else root
    path = location / "last.pt"
    epochs = args.pretrain_epochs if pairs else args.epochs
    batch = args.pretrain_micro_batch if pairs else args.batch_size
    group = args.pretrain_batch_size // batch if pairs else 1
    prior = None if pairs else dt.require_checkpoint(root / "pretrain/last.pt", args, "pretrain")
    if prior is not None and (prior["epoch"] != args.pretrain_epochs or prior["recipe"]["profile"] != RECIPE or
                              prior["recipe"].get("epoch_iterator") != args.official_config.get("epoch_iterator")):
        raise ValueError("Complete the matching official-profile pretraining before source pose training")
    parent = None if pairs else dict(path=str(root / "pretrain/last.pt"), epoch=prior["epoch"])
    recipe = {key: getattr(args, key) for key in dt.COMMON_KEYS}
    recipe.update(args.official_config, dataset_root=args.dataset_root, profile=RECIPE, device=args.device,
                  smoke_batches=smoke_batches)
    fp16 = pairs and recipe.get("pretrain_autocast_dtype") == "float16"
    exhaust = recipe.get("epoch_iterator") == "exhaust"
    state = dt.load_checkpoint(path) if path.is_file() else None
    if state is not None and (state["recipe"] != recipe or state["phase"] != phase or state["parent"] != parent):
        raise ValueError(f"Resume recipe mismatch: {path}")
    if state is not None and state["epoch"] == epochs:
        if not pairs:
            publish_final(root, state, args)
        dt.write_progress(location, phase, state, "completed")
        print(f"phase={phase} already completed ({epochs}/{epochs})", flush=True)
        return state

    reference = load_reference("dtpose_official_utils", "utils.py")
    reference.setup_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    data = SourceFrames(args.dataset_root, pairs, use_cache=getattr(args, "source_cache", False))
    generator = torch.manual_seed(args.init_rand_seed)  # Official loader shares the CPU default generator.
    loader = DataLoader(data, batch_size=batch, shuffle=True, drop_last=True, generator=generator,
                        num_workers=args.workers)
    scheduler = None
    if pairs:
        model = dt.pretrain_model(args).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.pretrain_lr * args.pretrain_batch_size / 256,
                                      betas=(0.9, 0.95), weight_decay=args.pretrain_weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: min(
            (epoch + 1) / (args.warmup_epochs + 1e-8), 0.5 * (math.cos(epoch / epochs * math.pi) + 1)))
    else:
        # Loading the official serialized encoder consumes no initialization randomness.
        with torch.random.fork_rng(devices=[]):
            encoder = dt.pretrain_model(args).encoder
        encoder.load_state_dict({k.removeprefix("encoder."): t for k, t in prior["state_dict"].items()
                                 if k.startswith("encoder.")})
        model = dt.ViT_Pose_Decoder(encoder).to(args.device)
        optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=args.lr,
                                    weight_decay=args.pose_weight_decay)
    del prior
    scaler = torch.amp.GradScaler("cuda", init_scale=1024) if fp16 else None
    optimizer.zero_grad()
    if state is not None:
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        if scaler is not None:
            scaler.load_state_dict(state["grad_scaler"])
        # Pending gradients must stay scaled until their whole accumulation group is ready.
        parameters = dict(model.named_parameters())
        for key, gradient in state["pending_gradients"].items():
            parameters[key].grad = gradient.to(args.device)
        dt.restore_rng(state["rng"])
        print(f"phase={phase} resumed_epoch={state['epoch']} micro_steps={state['micro_steps']}", flush=True)
        for key in ("state_dict", "optimizer", "scheduler", "pending_gradients", "rng"):
            state.pop(key)
    else:
        state = dict(epoch=0, micro_steps=0, updates=0, rows=[], epoch_times=[], elapsed=0.0,
                     started_at=dt.stamp(), phase=phase, parent=parent, recipe=recipe)
    location.mkdir(parents=True, exist_ok=True)
    dt.write_progress(location, phase, state, "running")
    n_batches = min(len(loader), smoke_batches) if smoke_batches else len(loader)
    if scaler is not None:
        state.setdefault("overflow_skips", 0)
    precision = ("FP16-AMP" if fp16 else
                 "FP32+TF32-matmul" if recipe.get("cuda_matmul_precision") == "tf32" else "FP32")
    print(f"seed={args.seed} phase={phase} {precision} sequences={len(data.paths)} anchors={len(data)} "
          f"batches={n_batches}/{len(loader)} accumulation={group} workers={args.workers} "
          f"epoch_iterator={'exhaust' if exhaust else 'legacy'} "
          f"input={'cache' if data.cached_paths is not None else 'mat'}", flush=True)
    for epoch in range(state["epoch"] + 1, min(epochs, stop or epochs) + 1):
        model.train()
        began = perf_counter()
        mse_sum = loss_sum = 0.0
        batches = training_batches(loader, exhaust=exhaust, limit=n_batches if smoke_batches else None)
        for i, (x, y) in enumerate(batches, 1):
            x, y = x.to(args.device), y.to(args.device)
            if pairs:
                loss, mse = pretrain_loss(model, x, y, epoch - 1, args.mask_ratio, reference, fp16=fp16)
            else:
                prediction, _ = model(x)
                difference = prediction - y
                loss, mse = difference.norm(dim=-1).mean(), difference.detach().square().mean()
            # Official uses summed micro-batch gradients, not an average.
            (loss if scaler is None else scaler.scale(loss)).backward()
            state["micro_steps"] += 1
            if state["micro_steps"] % group == 0:
                if scaler is None:
                    optimizer.step()
                    state["updates"] += 1
                else:
                    scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < scale:
                        state["overflow_skips"] += 1
                    else:
                        state["updates"] += 1
                optimizer.zero_grad()
            mse_sum += float(mse.detach())
            loss_sum += float(loss.detach())
            if i % args.log_interval == 0:
                print(f"seed={args.seed} epoch={epoch}/{epochs} phase={phase} batch={i}/{n_batches} "
                      f"mse={mse_sum / i:.6f} elapsed_s={perf_counter() - began:.1f}", flush=True)
        if not math.isfinite(loss_sum):
            raise FloatingPointError(f"Non-finite {phase} loss at epoch {epoch}")
        if scheduler is not None:
            scheduler.step()
        if not smoke_batches and (not pairs or epoch % 50 == 0):
            # Preserve the official validation loader's RNG draw without opening E04.
            torch.empty((), dtype=torch.int64).random_(generator=generator)
            if pairs:
                # At epochs 50 and 100 official MAE validation shuffles once per E04 frame.
                patch_indexes = np.arange(285)
                for _ in range(10 * len(dt.ALL_ACTIONS) * dt.FRAMES_PER_SEQUENCE):
                    np.random.shuffle(patch_indexes)
        seconds = perf_counter() - began
        state.update(epoch=epoch, elapsed=state["elapsed"] + seconds)
        mse_mean, loss_mean = mse_sum / n_batches, loss_sum / n_batches
        state["rows"].append([epoch, mse_mean, loss_mean, state["elapsed"]] if pairs else
                             [epoch, mse_mean, math.nan, math.nan, seconds, 0.0, seconds, state["elapsed"]])
        state["epoch_times"].append(dict(epoch=epoch, train_seconds=round(seconds, 3), validation_seconds=0.0,
                                         epoch_seconds=round(seconds, 3), validation_ran=False))
        snapshot = dict(state, state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict() if scheduler is not None else None, rng=dt.rng_state(),
                        pending_gradients={k: p.grad.detach().cpu() for k, p in model.named_parameters()
                                           if p.grad is not None})
        if scaler is not None:
            snapshot["grad_scaler"] = scaler.state_dict()
        if not pairs:
            # Write the candidate before committing the resumable epoch.
            dt.publish_pose_snapshot(snapshot, args, root)
        dt.atomic_save(path, snapshot, checkpoint=True)
        status = "completed" if epoch == epochs else "paused" if epoch == stop else "running"
        if not pairs and epoch == epochs:
            publish_final(root, snapshot, args)
        dt.write_progress(location, phase, state, status)
        amp_info = (f" overflow_skips={state['overflow_skips']} loss_scale={scaler.get_scale():g}"
                    if scaler is not None else "")
        print(f"seed={args.seed} epoch={epoch}/{epochs} phase={phase}_done mse={mse_mean:.6f} "
              f"loss={loss_mean:.6f} updates={state['updates']} elapsed_s={state['elapsed']:.1f}{amp_info}", flush=True)
    return dt.load_checkpoint(path)


def publish_final(root, state, args):
    dt.atomic_save(root / "best.pt", dict({k: state[k] for k in ("phase", "recipe", "epoch", "state_dict", "parent")},
                                        **manifest(args)), checkpoint=True)


def run(args):
    target = args.work
    target.mkdir(parents=True, exist_ok=True)
    with (target / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if args.action == "train":
            path = target / "manifests/full/source_seed_42.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            dt.atomic_save(path, manifest(args))
            fit(args, "pretrain")
            fit(args, "train")
        elif args.action == "adapt-s31":
            checkpoint = dt.require_checkpoint(dt.checkpoint_root(args) / "best.pt", args, "train")
            if checkpoint["epoch"] != args.epochs or checkpoint["recipe"].get("profile") != RECIPE:
                raise ValueError("S31 adaptation requires the fixed official-profile pose checkpoint")
            args.resume = (dt.checkpoint_root(args) / f"adapt_{args.adapt_shot}/last.pt").is_file()
            args.stop_after_epoch = None
            dt.train_stage(args, "adapt")
        else:
            dt.predict_target(args, args.action.removeprefix("predict-").replace("-", "_"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="train", choices=(
        "train", "smoke", "build-source-cache", "predict-e04-all", "predict-zero-label", "adapt-s31",
        "predict-s31-adapt"))
    parser.add_argument("--adapt-shot", choices=dt.SHOT_FRAME_COUNTS, default="full")
    parser.add_argument("--source-cache", action="store_true", help="use the exact FP32 source MAT cache")
    parser.add_argument("--tf32", action="store_true", help="select the separate TF32 matmul experiment")
    parser.add_argument("--fp16-pretrain", action="store_true", help="FP16 AMP pretraining, TF32 pose training")
    parser.add_argument("--exhaust-loader", action="store_true",
                        help="match official epoch iterator exhaustion in a separate run directory")
    cli = parser.parse_args()
    read = lambda name: json.loads((HERE / name).read_text(encoding="utf-8-sig"))
    official = read("official_p3.json")
    if cli.exhaust_loader:
        official["epoch_iterator"] = "exhaust"
    args = Namespace(**(read("config.json") | official))
    args.official_config = official
    args.action, args.adapt_shot = cli.action, cli.adapt_shot
    args.source_cache = cli.source_cache
    run_dir = ("official_p3_fp16_pretrain_run" if cli.fp16_pretrain else
               "official_p3_tf32_run" if cli.tf32 else "official_p3_run")
    args.work = HERE / (run_dir + "_exhaust" if cli.exhaust_loader else run_dir)
    args.amp = args.cudnn_benchmark = False
    args.device = "cuda"
    args.source_train_shot = "full"
    args.smoke_batches = args.smoke_limit = 0
    for key in ("dataset_root", "cache_root"):
        setattr(args, key, str((HERE / getattr(args, key)).resolve()))
    if args.action == "build-source-cache":
        build_source_cache(args.dataset_root)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the official training profile")
    if args.action in ("train", "smoke") and (cli.tf32 or cli.fp16_pretrain):
        torch.backends.cuda.matmul.fp32_precision = "tf32"
        args.official_config = official | {"cuda_matmul_precision": "tf32"}
        if cli.fp16_pretrain:
            args.official_config["pretrain_autocast_dtype"] = "float16"
    if args.action == "smoke":
        from smoke_official_p3 import smoke
        smoke(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
