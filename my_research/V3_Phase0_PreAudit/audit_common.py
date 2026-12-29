"""Shared paths and process guard for the CPU-only Phase 0 audit."""
import json
import os
from pathlib import Path
import subprocess
import sys

BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini')
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI / 'V3_Phase0_PreAudit'
ROOMS = ('E01', 'E02', 'E03', 'E04')


def launch(stages):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', BLIS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    for file, *args in stages:
        print(f'{file}: 480 s CPU watchdog', flush=True)
        try:
            p = subprocess.run([str(PYTHON), '-B', '-u', str(OUT/file), *args], cwd=OUT, env=env, timeout=480)
        except subprocess.TimeoutExpired:
            print(f'{file}: 480 s timeout, stopped; no completed result for this stage', file=sys.stderr)
            return 124
        if p.returncode:
            return p.returncode
    return 0


def keys_for(rooms):
    return [(room, f'S{s:02d}', f'A{a:02d}') for room in rooms
            for s in range((int(room[1:])-1)*10+1, int(room[1:])*10+1) for a in range(1,28)]


def safe(path):
    if any(x.casefold() in {'env_lag4','csi_cache','cache_e04'} for x in path.parts):
        raise PermissionError(path)
    if path.resolve(strict=True) != path:
        raise PermissionError(f'Redirected input: {path}')
    return path


def frames():
    import numpy as np
    return np.linspace(10,285,50,dtype=int)


def load_gt(keys, selected):
    import numpy as np
    result = []
    for key in keys:
        path = safe(DATA_ROOT.joinpath(*key,'ground_truth.npy'))
        x = np.load(path,allow_pickle=False)
        if x.shape != (297,17,3) or x.dtype.kind != 'f' or not np.isfinite(x).all():
            raise ValueError(f'Invalid GT: {path}')
        result.append(x[selected].astype(float)*1000.)
    return np.stack(result)


def output(name):
    p = OUT/name
    if p.parent != OUT or p.resolve() != p or Path(__file__).resolve().parent != OUT:
        raise PermissionError(p)
    return p


def write(name, text):
    p,tmp = output(name),output(name+'.tmp')
    tmp.write_text(text,encoding='utf-8')
    os.replace(tmp,p)


def dump(name, value):
    write(name,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
