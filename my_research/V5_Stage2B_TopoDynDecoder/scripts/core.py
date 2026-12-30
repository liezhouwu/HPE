"""Stage 2B data perimeter, fold construction and atomic outputs."""
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path
from threading import Lock

import numpy as np

OUT = Path(__file__).resolve().parents[1]
BENCH = OUT.parent.parent
DATA = Path('D:/OUC/summer_vocation/dataset/my_dataset')
STAGE1 = OUT.parent / 'V5_Stage1_KinematicAndSSMProbe'
STAGE2A = OUT.parent / 'V5_Stage2A_SignalTruthAndOracleGate'
ROOMS = ('E01', 'E02', 'E03')
ACTIONS = tuple(f'A{i:02}' for i in range(1, 28))
STATIC = ('A02', 'A03', 'A07', 'A08', 'A11', 'A13', 'A14', 'A17', 'A18')
PERIODIC = ('A12', 'A16', 'A19', 'A25')
LARGE = tuple(a for a in ACTIONS if a not in STATIC)
GROUPS = dict(all_27=ACTIONS, large_18=LARGE, periodic_4=PERIODIC,
              non_periodic_14=tuple(a for a in LARGE if a not in PERIODIC), static_root_9=STATIC)
TARGET_FRAMES = np.linspace(10, 285, 50, dtype=int)
DENSE_FRAMES = np.arange(10, 286)
SAMPLE = TARGET_FRAMES - 10
OFFSET = np.abs(np.subtract.outer(np.arange(50), np.arange(50)))
FORBIDDEN = re.compile(r'E04|S(?:3[1-9]|40)(?![0-9])|env_lag4|csi_cache', re.I)
MAT = re.compile(r'frame(?:00[1-9]|0[1-9]\d|1\d{2}|2[0-8]\d|29[0-7])\.mat')


def guard(path):
    p = Path(path)
    scope = p.parent if MAT.fullmatch(p.name) else p
    if FORBIDDEN.search(scope.as_posix()) or '..' in p.parts:
        raise RuntimeError(f'Forbidden path: {p}')
    return p


def canonical(path, exists=True):
    p = guard(Path(path).absolute())
    if guard(p.resolve(strict=exists)) != p:
        raise RuntimeError(f'Redirected path: {p}')
    return p


def subjects(room):
    first = 10 * ROOMS.index(room) + 1
    return tuple(f'S{i:02}' for i in range(first, first+10))


def legal_key(key):
    r, s, a = key
    if r not in ROOMS or s not in subjects(r) or a not in ACTIONS:
        raise RuntimeError(f'Out-of-scope clip: {key}')
    return r, s, a


def keys(smoke):
    return tuple((r, s, a) for r in ROOMS for s in subjects(r)[:1 if smoke else 10] for a in ACTIONS)


def raw_path(key, name, *, resolve=True):
    root = DATA.joinpath(*legal_key(key))
    if name == 'ground_truth.npy':
        p = root / name
    elif MAT.fullmatch(name):
        p = root / 'wifi-csi' / name
    else:
        raise ValueError(f'Unexpected file: {name}')
    return canonical(p) if resolve else p


class ReadBoundary:
    """Check Python filesystem operations before access and count original data reads."""
    def __init__(self):
        self.allowed = set()
        self.opened = Counter()
        self.lock = Lock()

    def permit(self, clips):
        for key in clips:
            self.allowed.add(raw_path(key, 'ground_truth.npy', resolve=False))
            self.allowed.update(raw_path(key, f'frame{i:03}.mat', resolve=False) for i in range(1, 298))

    def __call__(self, event, args):
        readonly = ('open', 'os.listdir', 'os.scandir')
        if event not in (*readonly, 'os.mkdir', 'os.rename', 'os.remove', 'os.rmdir',
                         'os.symlink', 'os.link', 'os.chmod', 'os.utime', 'os.truncate'):
            return
        for arg in args[:2 if event in ('os.rename', 'os.link', 'os.symlink') else 1]:
            if not isinstance(arg, (str, bytes, os.PathLike)):
                continue
            p = guard(Path(os.fsdecode(arg)).absolute())
            mutate = event not in readonly or (event == 'open' and args[2] &
                     (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if mutate and (p.is_relative_to(BENCH) or p.is_relative_to(DATA)):
                if not p.is_relative_to(OUT) or not p.resolve().is_relative_to(OUT):
                    raise RuntimeError(f'Write outside Stage 2B: {p}')
            if p.is_relative_to(DATA):
                if mutate or event != 'open' or p not in self.allowed:
                    raise RuntimeError(f'Unauthorized raw access: {p}')
                with self.lock:
                    if self.opened[p]:
                        raise RuntimeError(f'Repeated raw access: {p}')
                    self.opened[p] += 1


def window_indices(frames, lag, width):
    if lag not in (-4, 0) or width < 2 or width % 2:
        raise ValueError('Invalid lag or window width')
    indices = 10 * (np.asarray(frames)[:, None] - lag) + 5 + np.arange(width) - width//2
    if indices.min() < 0 or indices.max() >= 2970:
        raise ValueError('Window crosses a recording boundary')
    return indices


def pool_dense(x):
    if x.shape[0] != 276:
        raise ValueError('Expected 276 dense frames')
    return np.stack([x[max(0, t-2):min(276, t+3)].mean(0) for t in SAMPLE])


def folds(clips, held_actions=None):
    # Action IDs enter only for the LOAO exclusion and later reporting.
    for room in ROOMS:
        room_test = np.array([i for i, k in enumerate(clips) if k[0] == room])
        room_train = np.array([i for i, k in enumerate(clips) if k[0] != room])
        if held_actions is None:
            yield room, room_train, room_test
            continue
        for action in held_actions:
            train = np.array([i for i in room_train if clips[i][2] != action])
            test = np.array([i for i in room_test if clips[i][2] == action])
            if not train.size or not test.size:
                raise RuntimeError(f'Empty split: {room}/{action}')
            yield f'{room}_{action}', train, test


def atomic(path, writer, binary=False):
    path = canonical(path, False)
    if not path.is_relative_to(OUT):
        raise RuntimeError(f'Write outside Stage 2B: {path}')
    tmp = canonical(path.with_name(path.name+'.part'), False)
    with tmp.open('wb', **{}) if binary else tmp.open('w', encoding='utf-8', newline='') as dest:
        writer(dest)
    os.replace(tmp, path)


def text(path, contents):
    atomic(path, lambda f: f.write(contents))


def json_out(path, data):
    atomic(path, lambda f: json.dump(data, f, indent=2, allow_nan=False))


def csv_out(path, rows):
    if not rows:
        raise ValueError(f'No rows: {path}')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    def write(f):
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    atomic(path, write)

