"""Explicit source-only data contract and local output guard."""
import importlib.util
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np

BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini')
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI / 'V3_DualVQ_TTA_Probe'
CACHE = OUT / 'e01_e03_v3_cache.npz'
VERSION = 'v3-h1-input-v1'
ROOMS = ('E01','E02','E03')
KEYS = np.array([(r,f'S{s:02d}',f'A{a:02d}') for i,r in enumerate(ROOMS)
                 for s in range(i*10+1,i*10+11) for a in range(1,28)])
ROOM_ID = np.repeat(np.arange(3,dtype=np.int64),270)
SUBJ_ID = np.repeat(np.arange(1,31,dtype=np.int64),27)
ACTION_ID = np.tile(np.arange(1,28,dtype=np.int64),30)
FRAMES = np.linspace(10,285,50,dtype=int)


def safe(path):
    if path.resolve(strict=True) != path or set(x.casefold() for x in path.parts) & {'env_lag4','csi_cache','cache_e04','e04'}:
        raise PermissionError(path)
    return path


def source_clip(key):
    r,s,a = key
    if r not in ROOMS or s not in [f'S{i:02d}' for i in range(1,31)] or r != ROOMS[(int(s[1:])-1)//10] or a not in [f'A{i:02d}' for i in range(1,28)]:
        raise PermissionError(key)
    return DATA_ROOT.joinpath(*key)


def historical(path, name):
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name,safe(path))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def split(room_ids,subject_ids,held):
    if held not in (0,1,2): raise ValueError('Non-source room')
    tr,va = np.flatnonzero(room_ids!=held),np.flatnonzero(room_ids==held)
    if len(tr)!=540 or len(va)!=270 or np.intersect1d(room_ids[tr],room_ids[va]).size or np.intersect1d(subject_ids[tr],subject_ids[va]).size:
        raise ValueError('Wrong LORO counts or overlap')
    return tr,va


def validate(z):
    for name, expected in dict(version=VERSION,keys=KEYS,target_frames=FRAMES,room_ids=ROOM_ID,subject_ids=SUBJ_ID,action_ids=ACTION_ID).items():
        np.testing.assert_array_equal(z[name],expected,err_msg=name)
    for name,shape,dtype in [('csi',(810,50,9,114),np.float16),('gt_xyz',(810,50,17,3),np.float32)]:
        x=z[name]
        if x.shape!=shape or x.dtype!=dtype or not np.isfinite(x).all(): raise ValueError(f'{name}: {x.shape}, {x.dtype}, or nonfinite values')


def write_path(path):
    if path.parent not in (OUT,OUT/'smoke') or OUT.resolve()!=OUT or path.resolve()!=path:
        raise PermissionError(path)
    return path


def atomic(path, writer):
    tmp = write_path(path.with_name(path.name+'.tmp')); write_path(path)
    with tmp.open('wb') as handle: writer(handle)
    os.replace(tmp,path)


def text(path, data):
    atomic(path,lambda h:h.write(data.encode('utf-8')))


def dump(path, data):
    text(path,json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def bounded(script,args):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    try:
        return subprocess.run([str(PYTHON),'-B','-u',str(OUT/script),*args],cwd=GEMINI,env=env,timeout=480).returncode
    except subprocess.TimeoutExpired:
        print(f'{script}: 480 s watchdog expired',file=sys.stderr)
        return 124
