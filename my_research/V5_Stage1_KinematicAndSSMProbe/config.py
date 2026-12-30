"""Stage 1 scope, clip identities, and fail-closed file policy."""
import csv
import json
import os
from pathlib import Path
import re
import sys
from threading import Lock

sys.dont_write_bytecode = True
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np

BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH_ROOT / 'gemini'
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT_DIR = GEMINI / 'V5_Stage1_KinematicAndSSMProbe'
H1_DIR = GEMINI / 'V4_H1_LagLinearDynAudit'
ROOMS = ('E01', 'E02', 'E03')
ACTIONS = tuple(f'A{i:02d}' for i in range(1, 28))
STATIC = ('A02', 'A03', 'A07', 'A08', 'A11', 'A13', 'A14', 'A17', 'A18')
PERIODIC = ('A12', 'A16', 'A19', 'A25')
SMOKE_ACTIONS = ('A01', 'A02', 'A07', 'A12', 'A13', 'A16', 'A19', 'A23', 'A25')
TARGET_FRAMES = np.linspace(10, 285, 50, dtype=int)
DENSE_FRAMES = np.arange(10, 286)
LAGS = (0, -4)
ALPHAS = np.array([.1, 1, 10, 100, 1000, 10000])
FORBIDDEN = re.compile(r'E04|S(?:3[1-9]|40)|env_lag4|csi_cache', re.I)
MAT = re.compile(r'frame(?:00[1-9]|0[1-9][0-9]|1[0-9]{2}|2[0-8][0-9]|29[0-7])\.mat')


def keys(mode):
    actions = ACTIONS if mode == 'full' else SMOKE_ACTIONS
    people = 10 if mode == 'full' else 3
    return tuple((room, f'S{10*r+s:02d}', action)
                 for r, room in enumerate(ROOMS) for s in range(1, people+1) for action in actions)


def guard_path(path):
    p = Path(path)
    parts = p.parts[:-1] if MAT.fullmatch(p.name) else p.parts
    if any(FORBIDDEN.search(part) for part in parts) or '..' in p.parts:
        raise RuntimeError(f'Out-of-scope path: {p}')
    return p


def checked_path(path):
    p = guard_path(path)
    resolved = guard_path(p.resolve(strict=True))
    if resolved != p:
        raise RuntimeError(f'Redirected path: {p}')
    return resolved


def window_indices(frames, lag, length):
    if lag not in LAGS or length % 2:
        raise ValueError((lag, length))
    ids = 10*(np.asarray(frames)[:, None]-lag)+5 + np.arange(length)-length//2
    if ids.min() < 0 or ids.max() >= 2970:
        raise ValueError('CSI window out of bounds')
    return ids


class FileAudit:
    def __init__(self, data_root, out, allowed):
        self.root, self.out = data_root, out
        self.allowed = set(allowed)
        self.opens = set()
        self.attempts = 0
        self.violations = []
        self.duplicate_reads = 0
        self.lock = Lock()

    def __call__(self, event, args):
        if event not in ('open', 'os.listdir', 'os.scandir', 'os.rename', 'os.remove', 'os.mkdir', 'os.rmdir'):
            return
        for value in (args[:2] if event == 'os.rename' else args[:1]):
            if not isinstance(value, (str, bytes, os.PathLike)):
                continue
            p = Path(os.path.abspath(os.fsdecode(value)))
            try:
                guard_path(p)
                writing = (event not in ('open', 'os.listdir', 'os.scandir') or
                           event == 'open' and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
                if writing and (p.is_relative_to(BENCH_ROOT) or p.is_relative_to(self.root)):
                    if not p.is_relative_to(self.out) or not p.resolve().is_relative_to(self.out):
                        raise RuntimeError(f'Write outside diagnostic directory: {p}')
                if p.is_relative_to(self.root):
                    if event != 'open' or writing or p not in self.allowed:
                        raise RuntimeError(f'Unexpected data access: {p}')
                    with self.lock:
                        self.attempts += 1
                        if p in self.opens:
                            self.duplicate_reads += 1
                            raise RuntimeError(f'Duplicate read: {p}')
                        self.opens.add(p)
            except RuntimeError as error:
                with self.lock:
                    self.violations.append(str(error))
                raise

    def manifest(self):
        mat = sorted(p.as_posix() for p in self.opens if p.suffix == '.mat')
        gt = sorted(p.as_posix() for p in self.opens if p.suffix == '.npy')
        return dict(mat_unique=len(mat), gt_unique=len(gt), open_attempts=self.attempts,
                    duplicate_reads=self.duplicate_reads, violations=len(self.violations),
                    violation_details=self.violations, complete=self.opens == self.allowed,
                    mat_paths=mat, gt_paths=gt)


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
