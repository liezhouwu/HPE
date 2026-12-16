"""MMFi P3 splits and read-through CSI cache."""
from __future__ import annotations

from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np
from torch.utils.data import Dataset, Sampler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from csi_cache import cache_path, load_raw_action, preprocess_action  # noqa: E402
from csi_cache.cache import EXPECTED_CACHE_SHAPE, FRAMES_PER_SEQUENCE  # noqa: E402

ACTIONS = tuple(f"A{i:02d}" for i in range(1, 28))
SOURCE = tuple((f"E{(subject - 1) // 10 + 1:02d}", f"S{subject:02d}") for subject in range(1, 31))
TARGET = tuple(("E04", f"S{subject:02d}") for subject in range(31, 41))
SETTINGS = {"e04_all": TARGET, "zero_label": TARGET[1:], "s31_adapt": TARGET[1:]}
ALL_FRAMES = tuple(range(FRAMES_PER_SEQUENCE))


def source_split(seed, validation_ratio):
    order = np.random.default_rng(seed).permutation(len(SOURCE))
    n_val = round(len(SOURCE) * validation_ratio)
    if not 0 < n_val < len(SOURCE):
        raise ValueError("validation_ratio must leave at least one source subject in each split")
    return tuple(SOURCE[i] for i in sorted(order[n_val:])), tuple(SOURCE[i] for i in sorted(order[:n_val]))


def train_frames(shot):
    if shot == "full":
        return ALL_FRAMES
    if shot == "64shot":
        edges = np.linspace(0, FRAMES_PER_SEQUENCE, 65, dtype=np.int64)
        return tuple(((edges[:-1] + edges[1:]) // 2).tolist())
    raise ValueError(f"unknown source_train_shot: {shot}")


def read_cache(path):
    frames = np.load(path, allow_pickle=False, mmap_mode="r")
    if frames.shape != EXPECTED_CACHE_SHAPE or frames.dtype not in (np.float32, np.float16):
        raise ValueError(f"unexpected CSI cache shape or dtype: {path}")
    return frames[:, 0]


@lru_cache(maxsize=2)
def read_action(path, dataset_root, cache_roots, labeled):
    for root in cache_roots:
        cached = cache_path(root, *path)
        if cached.is_file():
            try:
                frames = read_cache(cached)
            except (OSError, ValueError):
                continue
            break
    else:
        frames = preprocess_action(load_raw_action(dataset_root.joinpath(*path)))[:, 0]
    pose = None
    if labeled:
        gt = dataset_root.joinpath(*path, "ground_truth.npy")
        pose = np.load(gt, allow_pickle=False).astype(np.float32)
        if pose.shape != (FRAMES_PER_SEQUENCE, 17, 3) or not np.isfinite(pose).all():
            raise ValueError(f"invalid MMFi XYZ labels: {gt}")
    return frames, pose


class MMFiFrames(Dataset):
    def __init__(self, root, cache_roots, subjects, *, labeled=False, actions=ACTIONS, frames=ALL_FRAMES):
        self.root, self.cache_roots, self.labeled = Path(root), tuple(cache_roots), labeled
        self.sequences = [(scene, subject, action) for (scene, subject), action in product(subjects, actions)]
        self.frames = tuple(frames)
        if not self.sequences or not self.frames:
            raise ValueError("empty MMFi dataset")
        for key in self.sequences:
            action_dir = self.root.joinpath(*key)
            if not (action_dir / "wifi-csi").is_dir():
                raise FileNotFoundError(action_dir / "wifi-csi")
            if labeled and not (action_dir / "ground_truth.npy").is_file():
                raise FileNotFoundError(action_dir / "ground_truth.npy")

    def action(self, index):
        return read_action(self.sequences[index], self.root, self.cache_roots, self.labeled)

    def __len__(self):
        return len(self.sequences) * len(self.frames)

    def __getitem__(self, index):
        seq, offset = divmod(index, len(self.frames))
        csi, pose = self.action(seq)
        frame = self.frames[offset]
        sample = {"csi": csi[frame].astype(np.float32)}
        if pose is not None:
            sample["pose"] = pose[frame]
        return sample


class SequenceBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, seed, shuffle):
        self.dataset, self.batch_size, self.seed, self.shuffle = dataset, batch_size, seed, shuffle
        self.epoch = 0

    def __len__(self):
        return len(self.dataset.sequences) * ((len(self.dataset.frames) + self.batch_size - 1) // self.batch_size)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        sequences = np.arange(len(self.dataset.sequences))
        if self.shuffle:
            rng.shuffle(sequences)
        n_frames = len(self.dataset.frames)
        for seq in sequences:
            frames = rng.permutation(n_frames) if self.shuffle else np.arange(n_frames)
            for start in range(0, n_frames, self.batch_size):
                yield (seq * n_frames + frames[start:start + self.batch_size]).tolist()


def build_local_cache(root, cache_root, shared_root):
    dataset = MMFiFrames(root, (), SOURCE + TARGET)
    created = skipped = 0
    for key in dataset.sequences:
        out = cache_path(cache_root, *key)
        for candidate in (out, cache_path(shared_root, *key)) if shared_root else (out,):
            if candidate.is_file():
                try:
                    read_cache(candidate)
                except (OSError, ValueError):
                    continue
                skipped += 1
                break
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            temporary = out.with_suffix(".tmp.npy")
            np.save(temporary, preprocess_action(load_raw_action(dataset.root.joinpath(*key))), allow_pickle=False)
            temporary.replace(out)
            created += 1
            if created % 100 == 0:
                print(f"cached {created} actions", flush=True)
    print(f"CSI cache ready: created={created} skipped={skipped} root={cache_root}", flush=True)
