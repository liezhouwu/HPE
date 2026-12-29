"""Allowlisted E01-E03 recording folds and prediction archives."""
from __future__ import annotations
import os
import re
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
DATASET_ROOT = BENCH.parents[1] / 'my_dataset'
ROOMS = ('E01', 'E02', 'E03')
ACTIONS = tuple(f'A{i:02d}' for i in range(1, 28))
PEOPLE = {r: tuple(f'S{i:02d}' for i in range(1+10*j, 11+10*j)) for j,r in enumerate(ROOMS)}
KEYS = tuple((r,s,a) for r in ROOMS for s in PEOPLE[r] for a in ACTIONS)
KEY_ARRAY = np.asarray(KEYS)
ALLOWED = frozenset(KEYS)
TARGET_FRAMES = np.linspace(10, 285, 50, dtype=int)
MODES = ('native_abs', 'rel_plus_const_root')
STRATEGIES = ('A_fit_select', 'B_source_fixed')
VERSION = 'baseline-loro-v1'


def guard_path(path):
    p = Path(path)
    for form in (p, Path(os.path.abspath(p)), p.resolve()):
        if any(re.fullmatch(r'E04|S(?:3[1-9]|40)|env_lag4|csi_cache', component, re.I) for component in form.parts):
            raise ValueError(f'Forbidden path: {p}')
    return p


def validate_key(key):
    key = tuple(key)
    if key not in ALLOWED:
        raise ValueError(f'Outside E01-E03 allowlist: {key}')
    return key


def data_path(root, key, *parts):
    root = guard_path(root).resolve()
    p = root.joinpath(*validate_key(key), *parts)
    if guard_path(p).resolve() != p:
        raise ValueError(f'Redirected dataset path: {p}')
    return p


def split_fold(held):
    if held not in ROOMS:
        raise ValueError(held)
    src = [PEOPLE[r] for r in ROOMS if r != held]
    return dict(fit=tuple(s for room in src for s in room[:8]),
                select=tuple(s for room in src for s in room[8:]), held=PEOPLE[held])


def fold_indices(held):
    split = split_fold(held)
    rows = {k: np.flatnonzero(np.isin(KEY_ARRAY[:,1], people)) for k,people in split.items()}
    rows['source'] = np.sort(np.r_[rows['fit'], rows['select']])
    if [len(rows[k]) for k in ('fit','select','source','held')] != [432,108,540,270]:
        raise ValueError('Bad fold counts')
    if len(np.unique(np.r_[rows['fit'],rows['select'],rows['held']])) != len(KEYS):
        raise ValueError('Fold overlap')
    return rows


def read_pose(root,key):
    p = data_path(root,key,'ground_truth.npy')
    x = np.load(p,allow_pickle=False)
    if x.shape != (297,17,3) or x.dtype.kind != 'f' or not np.isfinite(x).all():
        raise ValueError(f'Bad pose: {p}')
    return x.astype(np.float32)


def load_gt(root=DATASET_ROOT):
    return np.stack([read_pose(root,k)[TARGET_FRAMES] for k in KEYS]).astype(np.float64)*1000.


def validate_prediction(record, room=None):
    pred, keys = record['pred'], record['keys']
    if pred.shape != (270,50,17,3) or not np.isfinite(pred).all() or keys.shape != (270,3):
        raise ValueError('Invalid predictions or keys shape')
    room = str(keys[0,0]) if room is None else room
    if not np.array_equal(keys, KEY_ARRAY[fold_indices(room)['held']]):
        raise ValueError('Invalid prediction key order')
    if record['mode'].item() not in MODES or record['strategy'].item() not in STRATEGIES:
        raise ValueError('Invalid prediction protocol')
    if record['version'].item() != VERSION or not np.array_equal(record['target_frames'],TARGET_FRAMES):
        raise ValueError('Invalid version or target frames')
    if record['best_epoch'].item() < 1 or not np.isfinite(record['train_seconds'].item()) or record['train_seconds'].item() < 0:
        raise ValueError('Invalid training metadata')
    if record['mode'].item() == 'rel_plus_const_root' and np.any(pred[:,:,0] != 0):
        raise ValueError('Relative prediction pelvis must be zero')


def save_fold_prediction(path,pred,keys,mode,strategy,best_epoch,train_seconds,**extra):
    path = guard_path(path)
    record = dict(pred=np.asarray(pred,np.float32), keys=np.asarray(keys), mode=np.asarray(mode),
                  strategy=np.asarray(strategy), best_epoch=np.asarray(best_epoch), train_seconds=np.asarray(train_seconds),
                  target_frames=TARGET_FRAMES, version=np.asarray(VERSION), **extra)
    validate_prediction(record)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**record)
    os.replace(tmp,path)


def load_prediction(path,room=None):
    with np.load(guard_path(path),allow_pickle=False) as z:
        record = {k:z[k] for k in z.files}
    validate_prediction(record,room)
    return record
