"""Fixed subject splits and frame-aligned CSI for MMFi P3."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from torch.utils.data import Dataset

from csi_cache.cache import EXPECTED_CACHE_SHAPE, FRAMES_PER_SEQUENCE, cache_path

ACTIONS = tuple(f"A{i:02d}" for i in range(1, 28))
SOURCE = tuple(f"S{i:02d}" for i in range(1, 31))
S31 = ("S31",)
TARGET = tuple(f"S{i:02d}" for i in range(32, 41))
TEST_SUBJECTS = {"e04_all": S31 + TARGET, "zero_label": TARGET, "s31_adapt": TARGET}


def source_split(seed):
    # Same 80/20 subject partition as MetaFi++ for the corresponding seed.
    order = np.random.default_rng(seed).permutation(SOURCE)
    return tuple(sorted(order[6:].tolist())), tuple(sorted(order[:6].tolist()))


@lru_cache(maxsize=1024)
def cached_frames(path):
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    if frames.shape != EXPECTED_CACHE_SHAPE or frames.dtype not in (np.float32, np.float16):
        raise ValueError(f"invalid CSI cache: {path} ({frames.shape}, {frames.dtype})")
    return frames


@lru_cache(maxsize=1024)
def poses(path):
    data = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if data.shape != (FRAMES_PER_SEQUENCE, 17, 3) or not np.isfinite(data).all():
        raise ValueError(f"invalid pose labels: {path}")
    return data


def raw_frame(directory, frame):
    base = directory / "wifi-csi" / f"frame{frame + 1:03d}"
    npy = base.with_suffix(".npy")
    data = (np.load(npy, allow_pickle=False) if npy.is_file()
            else loadmat(base.with_suffix(".mat"))["CSIamp"])
    data = np.asarray(data, dtype=np.float32)
    if data.shape != EXPECTED_CACHE_SHAPE[2:]:
        raise ValueError(f"invalid raw CSI shape {data.shape}: {base}")
    # Same finite-packet mean fill and frame-wise min-max scaling as csi_cache.
    for packet in np.moveaxis(data, -1, 0):
        valid = np.isfinite(packet)
        if not valid.all():
            packet[~valid] = packet[valid].mean() if valid.any() else 0.0
    low, high = data.min(), data.max()
    return (data - low) / (high - low) if high > low else np.zeros_like(data)


class MMFiFrames(Dataset):
    def __init__(self, dataset_root, cache_root, subjects, *, labels, frame_count=FRAMES_PER_SEQUENCE,
                 actions=ACTIONS):
        self.sequences = []
        self.paths = []
        self.labels = labels
        self.frame_count = frame_count
        for subject in subjects:
            scene = f"E{(int(subject[1:]) - 1) // 10 + 1:02d}"
            for action in actions:
                directory = Path(dataset_root) / scene / subject / action
                cache = cache_path(cache_root, scene, subject, action) if cache_root else None
                if not directory.is_dir():
                    raise FileNotFoundError(directory)
                if labels and not (directory / "ground_truth.npy").is_file():
                    raise FileNotFoundError(directory / "ground_truth.npy")
                if cache is not None and not cache.is_file():
                    cache = None
                if cache is None and not (directory / "wifi-csi").is_dir():
                    raise FileNotFoundError(directory / "wifi-csi")
                self.sequences.append((scene, subject, action))
                self.paths.append((directory, cache))

    def __len__(self):
        return len(self.sequences) * self.frame_count

    def __getitem__(self, index):
        sequence, frame = divmod(index, self.frame_count)
        directory, cache = self.paths[sequence]
        if cache is None:
            csi = raw_frame(directory, frame)
        else:
            csi = np.array(cached_frames(cache)[frame, 0], dtype=np.float32, copy=True)
        if self.labels:
            return csi, poses(directory / "ground_truth.npy")[frame]
        return csi
