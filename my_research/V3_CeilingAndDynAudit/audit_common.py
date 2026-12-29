"""Shared paths and frozen E01–E03 interfaces for the V3 audit."""
import importlib.util
import json
from pathlib import Path

import numpy as np

BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH_ROOT / 'gemini'
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI / 'V3_CeilingAndDynAudit'
HISTORY = GEMINI / 'FewShotRoomAnchorCalib' / 'run_room_anchor_calib.py'
ROOMS = ('E01', 'E02', 'E03')
ACTIONS = tuple(f'A{i:02d}' for i in range(1, 28))
KEYS = np.array([(room, f'S{s:02d}', action) for i, room in enumerate(ROOMS)
                 for s in range(10*i+1, 10*i+11) for action in ACTIONS])
ROOM, PERSON, ACTION = KEYS.T
FRAMES = np.linspace(10, 285, 50, dtype=int)
SEED, DRAWS, LIMIT = 42, 10_000, 480


def safe_input(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f'Unexpected input path: {path}')
    return path


def frozen_history():
    spec = importlib.util.spec_from_file_location('frozen_room_anchor_calib', safe_input(HISTORY))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    np.testing.assert_array_equal(module.KEYS, KEYS)
    np.testing.assert_array_equal(module.FRAMES, FRAMES)
    return module


def loro_splits(rooms=ROOM, subjects=PERSON):
    for held in ROOMS:
        train, test = np.flatnonzero(rooms != held), np.flatnonzero(rooms == held)
        if not len(train) or not len(test) or set(subjects[train]) & set(subjects[test]):
            raise ValueError(f'Invalid LORO split for {held}')
        yield held, train, test


def write_text(name, text):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def write_json(name, value):
    write_text(name, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
