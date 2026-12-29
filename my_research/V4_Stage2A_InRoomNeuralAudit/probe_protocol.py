"""Fixed E01–E03 dataset and evaluation protocol."""
from pathlib import Path
import re

import numpy as np

BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH_ROOT / 'gemini'
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI / 'V4_Stage2A_InRoomNeuralAudit'
ROOMS = ('E01', 'E02', 'E03')
KEYS = np.array([(room, f'S{s:02}', f'A{a:02}') for i, room in enumerate(ROOMS)
                 for s in range(10*i+1, 10*i+11) for a in range(1, 28)])
ROOM, PERSON, ACTION = KEYS.T
LABEL = np.tile(np.arange(27), 30)
FRAMES = np.linspace(10, 285, 50, dtype=int)
SMOKE = np.flatnonzero((np.arange(810)//27)%10 < 3)
ALL = np.arange(810)
METRICS = ('abs_mpjpe_mm', 'root_err_mm', 'rel_mpjpe_mm', 'pa_mpjpe_mm')
ALLOWED = frozenset(map(tuple, KEYS))
FORBIDDEN = re.compile(r'(?<![A-Z0-9])(?:E04|S(?:3[1-9]|40))(?![A-Z0-9])|env_lag4|csi_cache', re.I)


def guard(path):
    if FORBIDDEN.search(str(path)):
        raise ValueError(f'Forbidden path or sample: {path}')
    return Path(path)


def safe_input(path):
    path = guard(path)
    resolved = guard(path.resolve(strict=True))
    if resolved != path:
        raise ValueError(f'Redirected input: {path}')
    return path


def write(path, operation):
    path = guard(path)
    if OUT not in path.parents or path.resolve() != path:
        raise ValueError(f'Unexpected output: {path}')
    temporary = path.with_suffix(path.suffix+'.tmp')
    if temporary.resolve() != temporary:
        raise ValueError(f'Redirected temporary: {temporary}')
    with temporary.open('wb') as stream:
        operation(stream)
    temporary.replace(path)


def split(active, held_room):
    if held_room not in ROOMS or not np.isin(active, ALL).all() or len(np.unique(active)) != len(active):
        raise ValueError('Invalid fold')
    # Require ascending indices to keep cached source/held logits aligned.
    if np.any(np.diff(active) <= 0):
        raise ValueError('Invalid recording order')
    source, held = active[ROOM[active] != held_room], active[ROOM[active] == held_room]
    if set(PERSON[source]) & set(PERSON[held]) or not len(held):
        raise ValueError('Outer split violation')
    inner = []
    for room in ROOMS:
        if room != held_room:
            a, b = source[ROOM[source] != room], source[ROOM[source] == room]
            if not len(a) or not len(b) or set(PERSON[a]) & set(PERSON[b]):
                raise ValueError('Inner split violation')
            inner.append((a, b))
    return source, held, inner



