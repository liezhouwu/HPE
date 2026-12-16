"""Build and read reusable MMFi WiFi CSI caches in official frame format."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io as scio

CACHE_VERSION = "official_frames_v1"
FRAMES_PER_SEQUENCE = 297
PACKETS_PER_FRAME = 10
EXPECTED_CACHE_SHAPE = (FRAMES_PER_SEQUENCE, 1, 3, 114, PACKETS_PER_FRAME)


def cache_path(cache_root: str | Path, scene: str, subject: str, action: str) -> Path:
    return Path(cache_root) / CACHE_VERSION / scene / subject / f"{action}.npy"


def load_raw_action(action_dir: str | Path) -> np.ndarray:
    """Load one action as [3,114,2970], preferring its per-frame NPY files."""
    action_dir = Path(action_dir)
    csi_dir = action_dir / "wifi-csi"
    npys = sorted(csi_dir.glob("frame*.npy"))
    mats = sorted(csi_dir.glob("frame*.mat"))
    frame_files = npys if len(npys) == FRAMES_PER_SEQUENCE else mats
    if len(frame_files) != FRAMES_PER_SEQUENCE:
        raise ValueError(f"expected {FRAMES_PER_SEQUENCE} CSI files in {csi_dir}")
    packets = []
    for frame_file in frame_files:
        if frame_file.suffix == ".npy":
            raw = np.load(frame_file, allow_pickle=False)
        else:
            npy = frame_file.with_suffix(".npy")
            raw = np.load(npy, allow_pickle=False) if npy.is_file() else scio.loadmat(frame_file)["CSIamp"]
        raw = np.asarray(raw, dtype=np.float32)
        if raw.shape != (3, 114, PACKETS_PER_FRAME):
            raise ValueError(f"unexpected CSI shape {raw.shape}: {frame_file}")
        packets.append(raw)
    return np.ascontiguousarray(np.concatenate(packets, axis=2))


def preprocess_action(csi: np.ndarray, dtype: str | np.dtype = np.float32) -> np.ndarray:
    """Apply official per-frame NaN filling and min-max scaling."""
    csi = np.asarray(csi, dtype=np.float32)
    expected = (3, 114, FRAMES_PER_SEQUENCE * PACKETS_PER_FRAME)
    if csi.shape != expected:
        raise ValueError(f"unexpected CSI shape {csi.shape}, expected {expected}")
    frames = np.moveaxis(
        csi.reshape(3, 114, FRAMES_PER_SEQUENCE, PACKETS_PER_FRAME), 2, 0
    )
    frames[~np.isfinite(frames)] = np.nan
    for frame in frames:
        for packet in range(PACKETS_PER_FRAME):
            values = frame[:, :, packet]
            missing = np.isnan(values)
            if missing.any():
                valid = values[~missing]
                values[missing] = valid.mean() if valid.size else 0.0
        low = frame.min()
        high = frame.max()
        scale = high - low
        if scale > 0:
            frame[...] = (frame - low) / scale
        else:
            frame.fill(0.0)
    return np.ascontiguousarray(frames[:, None], dtype=np.dtype(dtype))


def load_cached_action(cache_root: str | Path, scene: str, subject: str, action: str) -> np.ndarray:
    """Load reusable frames as [297,3,114,10] (drops model-only singleton axis)."""
    path = cache_path(cache_root, scene, subject, action)
    data = np.load(path, allow_pickle=False)
    if data.shape != EXPECTED_CACHE_SHAPE:
        raise ValueError(f"unexpected CSI cache shape {data.shape}: {path}")
    return data[:, 0]


def build_cache(dataset_root: str | Path, cache_root: str | Path,
                cache_dtype: str = "float32",
                scenes: tuple[str, ...] = ("E01", "E02", "E03", "E04")) -> None:
    dataset_root, cache_root = Path(dataset_root), Path(cache_root)
    dtype = np.dtype(cache_dtype)
    if dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("cache_dtype must be float16 or float32")
    action_dirs = sorted(
        action_dir for scene in scenes
        for subject_dir in sorted((dataset_root / scene).glob("S*"))
        for action_dir in sorted(subject_dir.glob("A*"))
        if (action_dir / "wifi-csi").is_dir()
    )
    created = skipped = 0
    for action_dir in action_dirs:
        scene, subject, action = action_dir.parts[-3:]
        output = cache_path(cache_root, scene, subject, action)
        if output.is_file():
            try:
                cached = np.load(output, mmap_mode="r", allow_pickle=False)
                if cached.shape == EXPECTED_CACHE_SHAPE and cached.dtype == dtype:
                    skipped += 1
                    continue
            except (OSError, ValueError):
                pass
        output.parent.mkdir(parents=True, exist_ok=True)
        frames = preprocess_action(load_raw_action(action_dir), dtype)
        temporary = output.with_suffix(".tmp.npy")
        np.save(temporary, frames, allow_pickle=False)
        temporary.replace(output)
        created += 1
        if created % 100 == 0:
            print(f"cached {created}/{len(action_dirs)} actions", flush=True)
    print(f"CSI cache ready: created={created} skipped={skipped} dtype={dtype} root={cache_root}", flush=True)
