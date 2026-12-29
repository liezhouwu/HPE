"""Scope, recording identity, and output policy for Stage 3."""
import json
import os
from pathlib import Path
import re
import sys
import tempfile

sys.dont_write_bytecode = True
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np

BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH_ROOT / 'gemini'
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI / 'V4_Stage3_SpatialCKM_LockIn'
STAGE2B = GEMINI / 'V4_Stage2B_CleanComplexTF_ProtoAudit'
PROBE_F = GEMINI / 'V4_ProbeF_FewShotCKM'
GEOPROTO = GEMINI / 'GeoProtoFreqTime'
ROOMS = ('E01', 'E02', 'E03')
PERSONS = tuple(f'S{s:02d}' for s in range(1, 31))
ACTIONS = tuple(f'A{a:02d}' for a in range(1, 28))
KEYS = np.array([(ROOMS[i//10], s, a) for i, s in enumerate(PERSONS) for a in ACTIONS])
FRAMES = np.linspace(10, 285, 50, dtype=int)
SEED = 42
METRICS = ('abs_mpjpe_mm', 'root_err_mm', 'rel_mpjpe_mm', 'pa_mpjpe_mm')
FORBIDDEN = re.compile(r'(?<![a-z0-9])(?:E04|S(?:3[1-9]|40))(?![a-z0-9])|env_lag4|csi_cache', re.I)


def guard(value):
    if FORBIDDEN.search(str(value)):
        raise ValueError(f'Forbidden Stage 3 input: {value}')
    return Path(value)


def subject(value):
    if not isinstance(value, (int, np.integer)) or not 0 <= value < len(PERSONS):
        raise ValueError(f'Subject outside Stage 3 scope: {value}')
    return int(value)


def output(path):
    path = guard(path)
    if OUT not in path.parents or guard(path.resolve()) != path:
        raise ValueError(f'Invalid Stage 3 output: {path}')
    return path


def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = guard(os.fsdecode(args[0]))
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            resolved = guard(path.resolve())
            if (BENCH_ROOT in resolved.parents or DATA_ROOT in resolved.parents) and OUT not in resolved.parents:
                raise ValueError(f'Write outside Stage 3: {resolved}')
    elif event in ('os.rename', 'os.remove', 'os.mkdir', 'os.rmdir'):
        touched = args[:2] if event == 'os.rename' else args[:1]
        for value in touched:
            if isinstance(value, (str, bytes)):
                resolved = guard(os.fsdecode(value)).resolve()
                if (BENCH_ROOT in resolved.parents or DATA_ROOT in resolved.parents) and resolved != OUT and OUT not in resolved.parents:
                    raise ValueError(f'Mutation outside Stage 3: {resolved}')


def safe(path):
    path = guard(path)
    if guard(path.resolve(strict=True)) != path:
        raise ValueError(f'Redirected input: {path}')
    return path


def atomic(path, writer):
    path = output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer(stream)
            stream.close()
            tmp.replace(path)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def write_text(path, text):
    atomic(path, lambda f: f.write(text.encode('utf8')))


def save(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
