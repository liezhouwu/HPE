"""Scope, sampling and result I/O. No imports from Stage 1 at runtime."""
from pathlib import Path
from collections import Counter
import csv
import json
import os
import re
import sys
from threading import Lock
from time import perf_counter

import numpy as np

OUT = Path(__file__).resolve().parents[1]
BENCH = OUT.parent.parent
STAGE1 = OUT.parent / 'V5_Stage1_KinematicAndSSMProbe'
DATA = Path('D:/OUC/summer_vocation/dataset/my_dataset')
ROOMS = ('E01','E02','E03')
ACTIONS = tuple(f'A{i:02}' for i in range(1,28))
STATIC = ('A02','A03','A07','A08','A11','A13','A14','A17','A18')
PERIODIC = ('A12','A16','A19','A25')
LARGE = tuple(a for a in ACTIONS if a not in STATIC)
NON_PERIODIC = tuple(a for a in LARGE if a not in PERIODIC)
GROUPS = dict(all_27=ACTIONS,large_18=LARGE,periodic_4=PERIODIC,non_periodic_14=NON_PERIODIC,static_root_9=STATIC)
TARGET_FRAMES = np.linspace(10,285,50,dtype=int)
DENSE_FRAMES = np.arange(10,286)
LAG = -4
SAMPLE = TARGET_FRAMES - DENSE_FRAMES[0]
LAGS = (-4,0)
SEED = 42
REVERSE = np.arange(49,-1,-1)
HALF_ROLL = np.roll(np.arange(50),25)
OFFSET = np.abs(np.subtract.outer(np.arange(50),np.arange(50)))
FORBIDDEN = re.compile(r'E04|(?<![A-Za-z0-9])S(?:3[1-9]|40)(?![0-9])|env_lag4|(?<![A-Za-z0-9])csi_cache',re.I)
MAT_NAME = re.compile(r'frame(?:00[1-9]|0[1-9][0-9]|1[0-9]{2}|2[0-8][0-9]|29[0-7])\.mat')


def guard(path):
    p = Path(path)
    # A valid MAT basename such as frame040.mat is not a room ID.
    scope = p.parent if MAT_NAME.fullmatch(p.name) else p
    if FORBIDDEN.search(scope.as_posix()) or '..' in p.parts:
        raise RuntimeError(f'Forbidden path: {p}')
    return p


def canonical(path, exists=True):
    p = guard(Path(path).absolute())
    if guard(p.resolve(strict=exists)) != p:
        raise RuntimeError(f'Redirected path: {p}')
    return p


def legal_key(key):
    room,subject,action = key
    if room not in ROOMS or action not in ACTIONS or subject not in subjects(room):
        raise RuntimeError(f'Out-of-scope clip: {key}')
    return room,subject,action


def subjects(room):
    r = ROOMS.index(room)
    return tuple(f'S{i:02}' for i in range(10*r+1,10*r+11))


def all_keys():
    return tuple((r,s,a) for r in ROOMS for s in subjects(r) for a in ACTIONS)


def raw_path(key, name):
    key = legal_key(key)
    if name == 'ground_truth.npy':
        path = DATA.joinpath(*key,name)
    elif MAT_NAME.fullmatch(name):
        path = DATA.joinpath(*key,'wifi-csi',name)
    else:
        raise ValueError(f'Unexpected data file: {name}')
    return canonical(path)


class FileBoundary:
    """Deny scoped filesystem mutations and require one authorized raw open per file."""
    def __init__(self):
        self.allowed = set()
        self.opens = Counter()
        self.lock = Lock()

    def permit(self, keys, *, mat=False):
        if mat:
            self.allowed.update(DATA.joinpath(*legal_key(k),'wifi-csi',f'frame{i:03}.mat')
                                for k in keys for i in range(1,298))
        else:
            self.allowed.update(DATA.joinpath(*legal_key(k),'ground_truth.npy') for k in keys)

    def __call__(self,event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.rename','os.remove','os.rmdir','os.symlink','os.link','os.chmod','os.utime'):
            return
        for arg in args[:2] if event in ('os.rename','os.symlink','os.link') else args[:1]:
            if not isinstance(arg,(str,bytes,os.PathLike)):
                continue
            p = guard(Path(os.fsdecode(arg)).absolute())
            writing = (event not in ('open','os.listdir','os.scandir') or (event=='open' and
                       args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)))
            if writing and (p.is_relative_to(BENCH) or p.is_relative_to(DATA)):
                if not p.is_relative_to(OUT) or not p.resolve().is_relative_to(OUT):
                    raise RuntimeError(f'Write outside Stage 2A: {p}')
            if p.is_relative_to(DATA):
                if writing or event!='open' or p not in self.allowed:
                    raise RuntimeError(f'Unexpected data access: {p}')
                with self.lock:
                    if self.opens[p]:
                        raise RuntimeError(f'Repeat raw read: {p}')
                    self.opens[p] += 1


def window_indices(frames,lag,width):
    if lag not in LAGS or width < 2 or width % 2:
        raise ValueError('Invalid lag/window')
    packet = 10*(np.asarray(frames)[:,None]-lag)+5+np.arange(width)-width//2
    if packet.min()<0 or packet.max()>=2970:
        raise ValueError('Window crosses a recording boundary')
    return packet


def pool_speed(v):
    # Five neighboring 10 Hz frames; clip the window (do not duplicate boundary frames).
    return np.stack([v[...,max(0,t-2):min(276,t+3)].mean(-1) for t in SAMPLE],axis=-1)


def permute_ssm(s,p):
    return s[...,p[:,None],p[None,:]]


def pair_mask(frames, gap=10):
    return (OFFSET>=gap)&frames[:,None]&frames[None,:]


def atomic(path, writer, binary=False):
    path = canonical(path,False)
    if not path.is_relative_to(OUT):
        raise RuntimeError(f'Write outside Stage 2A: {path}')
    tmp = canonical(path.with_name(path.name+'.part'),False)
    opts = {} if binary else dict(encoding='utf-8',newline='')
    with tmp.open('wb' if binary else 'w',**opts) as dest:
        writer(dest)
    os.replace(tmp,path)


def text(path,content):
    atomic(path,lambda f:f.write(content))


def json_out(path,data):
    atomic(path,lambda f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False))


def csv_out(path,rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    fields = list(dict.fromkeys(k for r in rows for k in r))
    def write(f):
        w = csv.DictWriter(f,fields)
        w.writeheader(); w.writerows(rows)
    atomic(path,write)


class Deadline:
    def __init__(self, seconds):
        self.start = perf_counter()
        self.end = self.start+seconds

    def elapsed(self):
        return perf_counter()-self.start

    def check(self):
        if perf_counter()>=self.end:
            raise TimeoutError('Stage 2A soft deadline; atomic outputs and completed cache clips retained')
