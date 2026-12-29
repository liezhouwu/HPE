"""Controlled Amp-only vs. cross-antenna conjugate CSI experiment.

Protocol: seed 42, E01-E03 leave-one-room-out, 50 frames per recording,
6 epochs, AdamW 1e-3, batch 128, and the existing lightweight backbone.
Only the CSI representation and the first convolution's input channel count
change between arms. Targets are root-relative 17-joint coordinates.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import scipy.io as scio
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "MetaFi++" / "my_work")]
from csi_cache import FRAMES_PER_SEQUENCE, cache_path  # noqa: E402
from evaluate.mmfi_evaluation import evaluate_predictions_mm  # noqa: E402
from reproduce_metafi_pp import ALL_ACTIONS, SOURCE_SUBJECTS, seed_everything, source_split  # noqa: E402
from my_method.ConjugateCSIPose.model import ConjugateCSIPose  # noqa: E402

ROOMS = ("E01", "E02", "E03")
SEED = 42
TRAIN_FRAMES = np.linspace(0, FRAMES_PER_SEQUENCE - 1, 50, dtype=int)
EVAL_FRAMES = TRAIN_FRAMES.copy()
EPOCHS = 6
BATCH = 128
LR = 1e-3
EPS = 1e-6
PAIRS = ((0, 1), (1, 2), (0, 2))


def room_of(subject: str) -> str:
    return ROOMS[(int(subject[1:]) - 1) // 10]


def split_fold(seed: int, held: str) -> dict[str, tuple[str, ...]]:
    train, val = source_split(seed)
    # Leave out the complete room for evaluation. The source train/val split is
    # used only to form fit/select sets in the two remaining rooms; filtering the
    # validation subset for the held room would leave only 1--4 subjects there.
    held_subjects = tuple(s for s in SOURCE_SUBJECTS if room_of(s) == held)
    return {
        "fit": tuple(s for s in train if room_of(s) != held),
        "select": tuple(s for s in val if room_of(s) != held),
        "held": held_subjects,
    }


def _fill_amp(amp: np.ndarray) -> np.ndarray:
    """Fill invalid amplitudes by finite median per subcarrier in this frame."""
    amp = np.asarray(amp, dtype=np.float32).copy()
    finite = np.isfinite(amp)
    for subcarrier in range(amp.shape[1]):
        values = amp[:, subcarrier, :][finite[:, subcarrier, :]]
        fill = float(np.median(values)) if values.size else 0.0
        slab = amp[:, subcarrier, :]
        slab[~np.isfinite(slab)] = fill
    return np.maximum(amp, 0.0)


def conjugate_frame(amp: np.ndarray, phase: np.ndarray, reverse_packets: bool = False) -> np.ndarray:
    """Return [6,114,10] real/imag cross-antenna products with frame RMS scaling."""
    amp = _fill_amp(amp)
    phase = np.asarray(phase, dtype=np.float32)
    if phase.shape != (3, 114, 10) or not np.isfinite(phase).all():
        raise ValueError(f"invalid phase shape or value: {phase.shape}")
    if reverse_packets:
        amp = amp[..., ::-1]
        phase = phase[..., ::-1]
    h = amp * np.exp(1j * phase)
    products = []
    for a, b in PAIRS:
        c = h[a] * np.conj(h[b])
        products.extend((c.real.astype(np.float32), c.imag.astype(np.float32)))
    out = np.stack(products, axis=0)
    rms = float(np.sqrt(np.mean(out * out)))
    return (out / (rms + EPS)).astype(np.float32, copy=False)


def read_conjugate_frames(action_dir: Path, frames: np.ndarray, reverse_packets: bool = False) -> np.ndarray:
    result = []
    csi_dir = action_dir / "wifi-csi"
    for frame_idx in frames:
        path = csi_dir / f"frame{int(frame_idx) + 1:03d}.mat"
        mat = scio.loadmat(path, variable_names=("CSIamp", "CSIphase"))
        result.append(conjugate_frame(mat["CSIamp"], mat["CSIphase"], reverse_packets))
    return np.stack(result, axis=0)


def load_split(dataset_root: Path, cache_root: Path, subjects: tuple[str, ...], frames: np.ndarray):
    keys, amp_data, conj_data, pose_data = [], [], [], []
    for subject in subjects:
        room = room_of(subject)
        for action in ALL_ACTIONS:
            key = (room, subject, action)
            action_dir = dataset_root.joinpath(*key)
            cached = np.load(cache_path(cache_root, *key), mmap_mode="r", allow_pickle=False)
            gt = np.load(action_dir / "ground_truth.npy", allow_pickle=False)
            if cached.shape != (FRAMES_PER_SEQUENCE, 1, 3, 114, 10):
                raise ValueError(f"invalid cache shape for {key}: {cached.shape}")
            if gt.shape != (FRAMES_PER_SEQUENCE, 17, 3):
                raise ValueError(f"invalid label shape for {key}: {gt.shape}")
            amp = np.asarray(cached[frames, 0], dtype=np.float32)
            conj = read_conjugate_frames(action_dir, frames)
            pose = np.asarray(gt[frames], dtype=np.float32)
            pose = pose - pose[:, :1]
            if not (np.isfinite(amp).all() and np.isfinite(conj).all() and np.isfinite(pose).all()):
                raise ValueError(f"nonfinite split data: {key}")
            keys.append(key)
            amp_data.append(amp)
            conj_data.append(conj)
            pose_data.append(pose)
    return {
        "amp": torch.from_numpy(np.stack(amp_data)),
        "conj": torch.from_numpy(np.stack(conj_data)),
        "y": torch.from_numpy(np.stack(pose_data)),
        "keys": keys,
        "frames": int(len(frames)),
    }


def metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float | None]:
    p = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    mpjpe, pa = evaluate_predictions_mm(p.reshape(-1, 17, 3), y.reshape(-1, 17, 3))
    per_joint = np.linalg.norm(p - y, axis=-1)
    root = float(per_joint[..., 0].mean() * 1000)
    centered_p = p - p.mean(axis=2, keepdims=True)
    centered_y = y - y.mean(axis=2, keepdims=True)
    shape = float(np.linalg.norm(centered_p - centered_y, axis=-1).mean() * 1000)
    # Dynamic recovery is measured within each recording, around its temporal mean.
    dp = p - p.mean(axis=1, keepdims=True)
    dy = y - y.mean(axis=1, keepdims=True)
    zero_err = float(np.linalg.norm(dy, axis=-1).mean())
    dynamic_err = float(np.linalg.norm(dp - dy, axis=-1).mean())
    return {
        "relative_mpjpe_mm": float(mpjpe),
        "pa_mpjpe_mm": float(pa),
        "root_mm": root,
        "shape_mpjpe_mm": shape,
        "recording_dynamic_recovery_pct": (100.0 * (zero_err - dynamic_err) / zero_err) if zero_err else None,
    }


def evaluate_constant(source_y: torch.Tensor, target: dict) -> dict:
    mean_pose = source_y.flatten(0, 1).mean(0).cpu().numpy()
    y = target["y"].numpy()
    pred = np.broadcast_to(mean_pose, y.shape).copy()
    return metrics(pred, y)


@torch.inference_mode()
def predict(model, x: torch.Tensor, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    for batch in x.flatten(0, 1).split(BATCH):
        out.append(model(batch.to(device=device, dtype=torch.float32)).cpu())
    return torch.cat(out).reshape(x.shape[0], x.shape[1], 17, 3).numpy()


def fit_model(seed: int, arm: str, fit: dict, select: dict, device: torch.device):
    seed_everything(seed)
    in_channels = 3 if arm == "amp" else 6
    model = ConjugateCSIPose(in_channels=in_channels, mode="shared").to(device)
    x_fit = fit[arm].to(device)
    y_fit = fit["y"].to(device)
    model.mean_pose.copy_(y_fit.mean((0, 1)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    rng = torch.Generator(device=device).manual_seed(seed)
    best_state, best_value, best_epoch = None, math.inf, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        order = torch.randperm(len(x_fit.flatten(0, 1)), device=device, generator=rng)
        flat_x, flat_y = x_fit.flatten(0, 1), y_fit.flatten(0, 1)
        for idx in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            pred = model(flat_x[idx])
            loss = (pred - flat_y[idx]).norm(dim=-1).mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        select_pred = predict(model, select[arm], device)
        select_score = metrics(select_pred, select["y"].numpy())["relative_mpjpe_mm"]
        record = {"epoch": epoch, "train_relative_mpjpe_mm": total / len(flat_x) * 1000,
                  "select_relative_mpjpe_mm": select_score}
        history.append(record)
        print(f"{arm} epoch {epoch}/{EPOCHS}: train={record['train_relative_mpjpe_mm']:.2f} select={select_score:.2f}", flush=True)
        if select_score < best_value:
            best_value, best_epoch = select_score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(device)
    return model, {"best_epoch": best_epoch, "history": history,
                   "parameters": sum(p.numel() for p in model.parameters()),
                   "input_channels": in_channels}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache-root", type=Path, default=ROOT / "csi_cache")
    parser.add_argument("--dataset-root", type=Path, default=ROOT.parents[1] / "my_dataset")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output exists: {args.out}")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": {"seed": args.seed, "rooms": list(ROOMS), "train_frames": TRAIN_FRAMES.tolist(),
                     "eval_frames": EVAL_FRAMES.tolist(), "frames_per_recording": 50,
                     "epochs": EPOCHS, "batch": BATCH, "learning_rate": LR,
                     "target": "root_relative_pose", "recording_mean": False,
                     "arms": ["constant_relative", "amp", "conjugate_csi"],
                     "reverse_packets": "test_only_packet_axis_reverse"},
        "folds": {},
    }
    for held in ROOMS:
        groups = split_fold(args.seed, held)
        print(f"held={held} groups=" + str({k: len(v) for k, v in groups.items()}), flush=True)
        fit = load_split(args.dataset_root, args.cache_root, groups["fit"], TRAIN_FRAMES)
        select = load_split(args.dataset_root, args.cache_root, groups["select"], EVAL_FRAMES)
        held_data = load_split(args.dataset_root, args.cache_root, groups["held"], EVAL_FRAMES)
        fold = {"subjects": groups, "arms": {}}
        fold["arms"]["constant_relative"] = {
            "select": evaluate_constant(fit["y"], select),
            "held": evaluate_constant(fit["y"], held_data),
        }
        for arm in ("amp", "conj"):
            model, fit_info = fit_model(args.seed, arm, fit, select, device)
            select_pred = predict(model, select[arm], device)
            held_pred = predict(model, held_data[arm], device)
            held_reverse = predict(model, torch.flip(held_data[arm], dims=[-1]), device)
            key = "amp_only" if arm == "amp" else "conjugate_csi"
            fold["arms"][key] = {
                "fit": fit_info,
                "select": metrics(select_pred, select["y"].numpy()),
                "held": metrics(held_pred, held_data["y"].numpy()),
                "held_packet_reverse": metrics(held_reverse, held_data["y"].numpy()),
            }
            print(f"{held} {key} held={fold['arms'][key]['held']} reverse={fold['arms'][key]['held_packet_reverse']}", flush=True)
        report["folds"][held] = fold
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(args.out)
        del fit, select, held_data
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {}
    for arm in ("constant_relative", "amp_only", "conjugate_csi"):
        fields = ("relative_mpjpe_mm", "pa_mpjpe_mm", "root_mm", "shape_mpjpe_mm", "recording_dynamic_recovery_pct")
        summary[arm] = {field: float(np.mean([report["folds"][room]["arms"][arm]["held"][field]
                                               for room in ROOMS])) for field in fields}
    summary["conjugate_csi_packet_reverse"] = {
        field: float(np.mean([report["folds"][room]["arms"]["conjugate_csi"]["held_packet_reverse"][field]
                              for room in ROOMS]))
        for field in ("relative_mpjpe_mm", "pa_mpjpe_mm", "root_mm", "shape_mpjpe_mm", "recording_dynamic_recovery_pct")
    }
    report["summary"] = summary
    report["summary_deltas_vs_constant"] = {
        arm: {field: summary[arm][field] - summary["constant_relative"][field]
              for field in ("relative_mpjpe_mm", "pa_mpjpe_mm", "shape_mpjpe_mm")}
        for arm in ("amp_only", "conjugate_csi")
    }
    report["summary_deltas_conjugate_vs_amp"] = {
        field: summary["conjugate_csi"][field] - summary["amp_only"][field]
        for field in ("relative_mpjpe_mm", "pa_mpjpe_mm", "shape_mpjpe_mm")
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"summary": summary, "deltas_vs_constant": report["summary_deltas_vs_constant"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

