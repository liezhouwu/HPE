"""21-frame temporal detrending screen on MM-Fi P3 E01-E03 only.

This file deliberately reads raw wifi-csi/frame*.mat files and never imports
csi_cache.  All windows are made inside one (room, subject, action) recording.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import scipy.io as scio
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluate.mmfi_evaluation import evaluate_predictions_mm  # noqa: E402
from my_method.TemporalDetrendScreen.model import TemporalDetrendPose  # noqa: E402

ROOMS = ("E01", "E02", "E03")
SOURCE_SUBJECTS = tuple(f"S{i:02d}" for i in range(1, 31))
ALL_ACTIONS = tuple(f"A{i:02d}" for i in range(1, 28))
FRAMES_PER_SEQUENCE = 297
PACKETS_PER_FRAME = 10
CENTER_FRAMES = np.linspace(10, 286, 50, dtype=int)
WINDOW_RADIUS = 10
WINDOW_LENGTH = 21
EPOCHS = 12
BATCH = 128
LR = 1e-3
EPS = 1e-6
PAIRS = ((0, 1), (1, 2), (0, 2))
ARMS = ("win_amp_raw", "win_amp_detrend", "win_conj_detrend")


def room_of(subject: str) -> str:
    if subject not in SOURCE_SUBJECTS:
        raise ValueError(f"Subject outside E01-E03: {subject}")
    return ROOMS[(int(subject[1:]) - 1) // 10]


def room_subjects(room: str) -> tuple[str, ...]:
    return tuple(s for s in SOURCE_SUBJECTS if room_of(s) == room)


def split_fold(seed: int, held: str) -> dict[str, tuple[str, ...]]:
    """Use 8 fit and 2 select subjects in each of the two source rooms."""
    if held not in ROOMS:
        raise ValueError(held)
    fit, select = [], []
    for room in ROOMS:
        if room == held:
            continue
        rng = np.random.default_rng(np.random.SeedSequence([seed, ROOMS.index(room)]))
        subjects = np.asarray(room_subjects(room), dtype=object)
        permuted = subjects[rng.permutation(len(subjects))]
        fit.extend(sorted(permuted[:8].tolist()))
        select.extend(sorted(permuted[8:].tolist()))
    return {"fit": tuple(fit), "select": tuple(select), "held": room_subjects(held)}


def _fill_amp(amp: np.ndarray) -> np.ndarray:
    amp = np.asarray(amp, dtype=np.float32).copy()
    finite = np.isfinite(amp)
    for subcarrier in np.flatnonzero(~finite.all(axis=(0, 2))):
        values = amp[:, subcarrier, :][finite[:, subcarrier, :]]
        fill = float(np.median(values)) if values.size else 0.0
        slab = amp[:, subcarrier, :]
        slab[~np.isfinite(slab)] = fill
    return np.maximum(amp, 0.0)


def aggregate_action(action_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read all 297 raw MAT frames and aggregate packet axis inside each frame."""
    amp_frames, conj_frames = [], []
    csi_dir = action_dir / "wifi-csi"
    for frame_idx in range(1, FRAMES_PER_SEQUENCE + 1):
        path = csi_dir / f"frame{frame_idx:03d}.mat"
        mat = scio.loadmat(path, variable_names=("CSIamp", "CSIphase"))
        amp = np.asarray(mat["CSIamp"], dtype=np.float32)
        phase = np.asarray(mat["CSIphase"], dtype=np.float32)
        if amp.shape != (3, 114, 10) or phase.shape != (3, 114, 10):
            raise ValueError(f"bad raw shape: {path} amp={amp.shape} phase={phase.shape}")
        if not np.isfinite(phase).all():
            raise ValueError(f"nonfinite CSIphase: {path}")
        amp = _fill_amp(amp)
        amp_frames.append(amp.mean(axis=-1))
        h = amp * np.exp(1j * phase)
        products = []
        for a, b in PAIRS:
            c = np.mean(h[a] * np.conj(h[b]), axis=-1)
            products.extend((c.real.astype(np.float32), c.imag.astype(np.float32)))
        conj_frames.append(np.stack(products, axis=0))
    return (np.stack(amp_frames, axis=0).astype(np.float32),
            np.stack(conj_frames, axis=0).astype(np.float32))


def aggregate_cache_path(cache_root: Path, room: str, subject: str, action: str) -> Path:
    return cache_root / room / subject / f"{action}.npz"


def load_or_build_aggregate(dataset_root: Path, cache_root: Path, room: str, subject: str, action: str):
    if room_of(subject) != room or action not in ALL_ACTIONS:
        raise ValueError(f"Invalid source recording: {room}/{subject}/{action}")
    path = aggregate_cache_path(cache_root, room, subject, action)
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            amp, conj = data["amp"], data["conj"]
        if amp.shape == (297, 3, 114) and conj.shape == (297, 6, 114):
            return amp, conj
    action_dir = dataset_root / room / subject / action
    amp, conj = aggregate_action(action_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, amp=amp, conj=conj)
    tmp.replace(path)
    return amp, conj


def normalize_window(window: np.ndarray, detrend: bool) -> np.ndarray:
    x = np.asarray(window, dtype=np.float32)
    if x.ndim != 3 or x.shape[-1] != WINDOW_LENGTH:
        raise ValueError(f"unexpected window shape {x.shape}")
    if detrend:
        x = x - x.mean(axis=-1, keepdims=True)
    rms = float(np.sqrt(np.mean(x * x)))
    return x / (rms + EPS)


def recording_windows(source: np.ndarray, detrend: bool) -> np.ndarray:
    """Only accepts a single complete recording, [297,C,114]."""
    if source.shape not in ((FRAMES_PER_SEQUENCE, 3, 114), (FRAMES_PER_SEQUENCE, 6, 114)):
        raise ValueError(f"Expected one recording, got {source.shape}")
    return np.stack([
        normalize_window(source[t - WINDOW_RADIUS:t + WINDOW_RADIUS + 1].transpose(1, 2, 0), detrend)
        for t in CENTER_FRAMES
    ])


def load_split(dataset_root: Path, aggregate_root: Path, subjects: tuple[str, ...], representation: str, detrend: bool):
    if representation not in ("amp", "conj"):
        raise ValueError(representation)
    for subject in subjects:
        room_of(subject)
    count = len(subjects) * len(ALL_ACTIONS)
    x_all = np.empty((count, len(CENTER_FRAMES), 3 if representation == "amp" else 6, 114, WINDOW_LENGTH), dtype=np.float32)
    y_all = np.empty((count, len(CENTER_FRAMES), 17, 3), dtype=np.float32)
    keys = []
    for subject in subjects:
        room = room_of(subject)
        for action in ALL_ACTIONS:
            amp, conj = load_or_build_aggregate(dataset_root, aggregate_root, room, subject, action)
            source = amp if representation == "amp" else conj
            gt = np.load(dataset_root / room / subject / action / "ground_truth.npy", allow_pickle=False)
            if gt.shape != (FRAMES_PER_SEQUENCE, 17, 3):
                raise ValueError(f"bad ground truth shape: {room}/{subject}/{action}")
            windows = recording_windows(source, detrend)
            labels = gt[CENTER_FRAMES].astype(np.float32)
            labels = labels - labels[:, :1]
            if not (np.isfinite(windows).all() and np.isfinite(labels).all()):
                raise ValueError(f"nonfinite processed data: {room}/{subject}/{action}")
            x_all[len(keys)] = windows
            y_all[len(keys)] = labels
            keys.append((room, subject, action))
    return {
        "x": torch.from_numpy(x_all),
        "y": torch.from_numpy(y_all),
        "keys": keys,
        "frames": len(CENTER_FRAMES),
    }


def metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    p = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    mpjpe, pa = evaluate_predictions_mm(p.reshape(-1, 17, 3), y.reshape(-1, 17, 3))
    root = float(np.linalg.norm(p[..., 0, :] - y[..., 0, :], axis=-1).mean() * 1000)
    centered_p = p - p.mean(axis=2, keepdims=True)
    centered_y = y - y.mean(axis=2, keepdims=True)
    shape = float(np.linalg.norm(centered_p - centered_y, axis=-1).mean() * 1000)
    dp = p - p.mean(axis=1, keepdims=True)
    dy = y - y.mean(axis=1, keepdims=True)
    zero_err = np.linalg.norm(dy, axis=-1).mean(axis=(1, 2))
    dynamic_err = np.linalg.norm(dp - dy, axis=-1).mean(axis=(1, 2))
    percentages = np.divide(100 * (zero_err - dynamic_err), zero_err,
                            out=np.zeros_like(zero_err), where=zero_err > 0)
    return {
        "relative_mpjpe_mm": float(mpjpe),
        "pa_mpjpe_mm": float(pa),
        "root_mm": root,
        "shape_mpjpe_mm": shape,
        "recording_dynamic_recovery_pct": float(np.mean(percentages)),
        "pooled_dynamic_recovery_pct": float(100 * (1 - dynamic_err.sum() / zero_err.sum())) if zero_err.sum() else 0.0,
    }


def constant_prediction(source_y: torch.Tensor, target_y: torch.Tensor) -> np.ndarray:
    mean_pose = source_y.flatten(0, 1).mean(0).numpy()
    return np.broadcast_to(mean_pose, tuple(target_y.shape)).copy()


@torch.inference_mode()
def predict(model, x: torch.Tensor, device: torch.device, mode=None, seed=42) -> np.ndarray:
    model.eval()
    result = []
    for batch in x.flatten(0, 1).split(BATCH):
        batch = batch.to(device=device, dtype=torch.float32)
        if mode is not None:
            batch = transformed(batch, mode, seed)
        result.append(model(batch).cpu())
    return torch.cat(result).reshape(x.shape[0], x.shape[1], 17, 3).numpy()


def fit_model(seed: int, in_channels: int, fit: dict, select: dict, device: torch.device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = TemporalDetrendPose(in_channels=in_channels, mode="shared").to(device)
    x_fit, y_fit = fit["x"], fit["y"]
    model.mean_pose.copy_(y_fit.mean((0, 1)).to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    flat_x, flat_y = x_fit.flatten(0, 1), y_fit.flatten(0, 1)
    best_state, best_value, best_epoch = None, math.inf, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        order = torch.randperm(len(flat_x), generator=rng)
        for idx in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            batch_x = flat_x[idx].to(device=device, dtype=torch.float32)
            batch_y = flat_y[idx].to(device=device, dtype=torch.float32)
            loss = (model(batch_x) - batch_y).norm(dim=-1).mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        select_pred = predict(model, select["x"], device)
        select_score = float(np.linalg.norm(select_pred.astype(np.float64) - select["y"].numpy(), axis=-1).mean() * 1000)
        entry = {"epoch": epoch, "train_relative_mpjpe_mm": total / len(flat_x) * 1000,
                 "select_relative_mpjpe_mm": select_score}
        history.append(entry)
        print(f"epoch {epoch}/{EPOCHS}: train={entry['train_relative_mpjpe_mm']:.2f} select={select_score:.2f}", flush=True)
        if select_score < best_value:
            best_value, best_epoch = select_score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "history": history,
                   "parameters": sum(p.numel() for p in model.parameters()),
                   "input_channels": in_channels}


def shuffle_permutation(seed: int) -> np.ndarray:
    permutation = np.random.default_rng(seed).permutation(WINDOW_LENGTH)
    if permutation[WINDOW_RADIUS] == WINDOW_RADIUS:
        permutation[[0, WINDOW_RADIUS]] = permutation[[WINDOW_RADIUS, 0]]
    return permutation


def transformed(x: torch.Tensor, mode: str, seed: int) -> torch.Tensor:
    if mode == "time_reverse":
        return torch.flip(x, dims=[-1])
    if mode == "time_shuffle":
        return x.index_select(-1, torch.as_tensor(shuffle_permutation(seed), device=x.device))
    raise ValueError(mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset-root", type=Path, default=ROOT.parents[1] / "my_dataset")
    parser.add_argument("--aggregate-root", type=Path, default=ROOT / "my_method" / "TemporalDetrendScreen" / "raw_aggregate_cache")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--aggregate-only", action="store_true", help="Build only the allowed raw aggregate cache")
    args = parser.parse_args()
    if args.aggregate_only:
        for subject in SOURCE_SUBJECTS:
            room = room_of(subject)
            for action in ALL_ACTIONS:
                load_or_build_aggregate(args.dataset_root, args.aggregate_root, room, subject, action)
            print(f"Aggregated {room}/{subject}: {len(ALL_ACTIONS)} recordings", flush=True)
        return
    if args.out.exists():
        parser.error(f"output exists: {args.out}")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"protocol": {"seed": args.seed, "rooms": list(ROOMS), "frames_per_recording": 50,
                            "center_frames": CENTER_FRAMES.tolist(), "window_radius": WINDOW_RADIUS,
                            "window_length": WINDOW_LENGTH, "epochs": EPOCHS, "batch": BATCH,
                            "learning_rate": LR, "target": "root_relative_pose", "uses_csi_cache": False,
                            "reads_e04": False, "actions": list(ALL_ACTIONS),
                            "fold_aggregation": "equal_room_weight",
                            "dynamic_aggregation": "mean_of_recording_percentages; pooled companion included",
                            "shuffle_permutation": shuffle_permutation(args.seed).tolist(),
                            "optimizer": "AdamW", "selection": "minimum select relative_mpjpe_mm",
                            "arms": ["constant_relative", *ARMS]}, "folds": {}}
    for held in ROOMS:
        groups = split_fold(args.seed, held)
        report["folds"][held] = {"subjects": {k: list(v) for k, v in groups.items()}, "arms": {}}
        print(f"held={held} groups=" + str({k: len(v) for k, v in groups.items()}), flush=True)
        # Process one representation at a time to keep memory bounded.
        for arm in ARMS:
            representation = "amp" if arm.startswith("win_amp") else "conj"
            detrend = arm != "win_amp_raw"
            fit = load_split(args.dataset_root, args.aggregate_root, groups["fit"], representation, detrend)
            select = load_split(args.dataset_root, args.aggregate_root, groups["select"], representation, detrend)
            held_data = load_split(args.dataset_root, args.aggregate_root, groups["held"], representation, detrend)
            if not (fit["x"].shape[-1] == select["x"].shape[-1] == held_data["x"].shape[-1] == WINDOW_LENGTH):
                raise AssertionError("window length mismatch")
            record = {"representation": representation, "detrend": detrend,
                      "subjects": groups, "select": {}, "held": {}}
            record["select"]["constant_relative"] = metrics(constant_prediction(fit["y"], select["y"]), select["y"].numpy())
            record["held"]["constant_relative"] = metrics(constant_prediction(fit["y"], held_data["y"]), held_data["y"].numpy())
            model, info = fit_model(args.seed, fit["x"].shape[2], fit, select, device)
            select_pred = predict(model, select["x"], device)
            held_pred = predict(model, held_data["x"], device)
            record["fit"] = info
            record["select"][arm] = metrics(select_pred, select["y"].numpy())
            record["held"][arm] = metrics(held_pred, held_data["y"].numpy())
            record["held"][arm + "_time_reverse"] = metrics(
                predict(model, held_data["x"], device, "time_reverse", args.seed), held_data["y"].numpy())
            record["held"][arm + "_time_shuffle"] = metrics(
                predict(model, held_data["x"], device, "time_shuffle", args.seed), held_data["y"].numpy())
            report["folds"][held]["arms"][arm] = record
            print(f"{held} {arm}: held={record['held'][arm]} reverse={record['held'][arm + '_time_reverse']} shuffle={record['held'][arm + '_time_shuffle']}", flush=True)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            tmp.replace(args.out)
            del fit, select, held_data, model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary = {}
    fields = tuple(report["folds"][ROOMS[0]]["arms"][ARMS[0]]["select"][ARMS[0]])
    for arm in ("constant_relative", *ARMS):
        summary[arm] = {}
        for split_name in ("select", "held"):
            values = []
            for room in ROOMS:
                if arm == "constant_relative":
                    values.append(report["folds"][room]["arms"]["win_amp_raw"][split_name][arm])
                else:
                    values.append(report["folds"][room]["arms"][arm][split_name][arm])
            summary[arm][split_name] = {field: float(np.mean([v[field] for v in values])) for field in fields}
    report["summary"] = summary
    report["summary_deltas_vs_constant"] = {
        arm: {split: {field: summary[arm][split][field] - summary["constant_relative"][split][field]
                      for field in fields} for split in ("select", "held")}
        for arm in ARMS
    }
    report["summary_perturbations"] = {}
    for arm in ARMS:
        for transform in ("time_reverse", "time_shuffle"):
            key = arm + "_" + transform
            vals = [report["folds"][room]["arms"][arm]["held"][key] for room in ROOMS]
            report["summary_perturbations"][key] = {field: float(np.mean([v[field] for v in vals])) for field in fields}
            report["summary_perturbations"][key + "_delta_vs_original"] = {
                field: report["summary_perturbations"][key][field] - summary[arm]["held"][field] for field in fields}
    report["summary_deltas_conj_detrend_vs_amp_detrend"] = {
        split: {field: summary["win_conj_detrend"][split][field] - summary["win_amp_detrend"][split][field]
                for field in fields} for split in ("select", "held")}
    for fold in report["folds"].values():
        for arm, record in fold["arms"].items():
            record["deltas_vs_constant"] = {
                split: {field: record[split][arm][field] - record[split]["constant_relative"][field]
                        for field in fields} for split in ("select", "held")}
            record["perturbation_deltas_vs_original"] = {
                mode: {field: record["held"][f"{arm}_{mode}"][field] - record["held"][arm][field]
                       for field in fields} for mode in ("time_reverse", "time_shuffle")}
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(args.out)
    print(json.dumps({"summary": summary, "deltas_vs_constant": report["summary_deltas_vs_constant"],
                      "perturbations": report["summary_perturbations"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
