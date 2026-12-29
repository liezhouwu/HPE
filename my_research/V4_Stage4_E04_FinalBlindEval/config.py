"""Fail-closed preregistration and file scope for the E04 diagnostic."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import MappingProxyType

sys.dont_write_bytecode = True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np

BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH_ROOT/'gemini'
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI/'V4_Stage4_E04_FinalBlindEval'
STAGE3 = GEMINI/'V4_Stage3_SpatialCKM_LockIn'
PROBE = GEMINI/'V4_ProbeF_FewShotCKM'
STEP21 = GEMINI/'Step21_E04BlindEval'
STEP22 = GEMINI/'Step22_E04AnchorCalib'
LOCK = OUT/'e04_preregistered_config.json'
SOURCE_EB = OUT/'e04_source_eb.json'
LOCK_SHA = '62b498d309961104fd8fc932851f5f2de093b9972c727c1771832b991afb0328'
SOURCE_EB_SHA = 'a13110b7a819742f9fe0a47bbeb5a892b54576149a32129f047ab79645a0130c'
ROOMS = ('E01','E02','E03','E04')
PERSONS = tuple(f'S{i:02d}' for i in range(1,41))
ACTIONS = tuple(f'A{i:02d}' for i in range(1,28))
KEYS = np.array([(ROOMS[i//10],s,a) for i,s in enumerate(PERSONS) for a in ACTIONS])
FRAMES = np.linspace(10,285,50,dtype=int)
SEED = 42
METRICS = ('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')
FIELDS = (*METRICS,'root_rmse_x_mm','root_rmse_y_mm','root_rmse_z_mm')
BAD = re.compile(r'env_lag4|csi_cache',re.I)
RAW_TARGET = frozenset(map(tuple,KEYS[810:]))
RAW_SOURCE = frozenset(map(tuple,KEYS[:810]))
ARCHIVE = STEP21/'outputs/ours_only/step21_e04_results.json'
TARGET_ASSETS = frozenset((ARCHIVE,STEP21/'predictions/ours_v2_E04.npz',STEP21/'logs/ours_v2_E04_frozen.json',STEP22/'run_e04_anchor_calib.py',
                           *(STEP21/name for name in ('e04_io.py','eval_e04_final.py','stats_exact_n10.py'))))
MAT = re.compile(r'frame(?:00[1-9]|0[1-9][0-9]|[12][0-9]{2})\.mat')
LOCKED = frozenset((LOCK,SOURCE_EB))
TARGET_TOKEN = re.compile(r'(?<![A-Z0-9])(?:E04|S(?:3[1-9]|40))(?![A-Z0-9])',re.I)


def subject(i):
    if not isinstance(i,(int,np.integer)) or not 30<=i<40:
        raise ValueError(f'Subject must be S31–S40 (zero-based index): {i}')
    return int(i)


def safe(path):
    path=Path(path)
    if BAD.search(str(path)) or path.resolve(strict=True)!=path:
        raise ValueError(f'Invalid or redirected input: {path}')
    return path


def immutable(value):
    if isinstance(value,dict):
        return MappingProxyType({k:immutable(v) for k,v in value.items()})
    if isinstance(value,list):
        return tuple(map(immutable,value))
    return value


def frozen():
    raw=safe(LOCK).read_bytes()
    if sha256(raw).hexdigest()!=LOCK_SHA:
        raise ValueError('Preregistered configuration differs from its original bytes')
    cfg=json.loads(raw)
    old=safe(GEMINI/cfg['stage3']['path']).read_bytes()
    if sha256(old).hexdigest()!=cfg['stage3']['sha256']:
        raise ValueError('Stage 3 record changed')
    if cfg['operator']!='T0_Raw' or not cfg['waiver']['authorized'] or cfg['seed']!=SEED:
        raise ValueError('Stage 4 is not authorized')
    np.testing.assert_array_equal(cfg['frames'],FRAMES)
    return immutable(cfg)


class Guard:
    def __init__(self):
        self.released=False

    def unlock(self):
        frozen()
        if sha256(safe(SOURCE_EB).read_bytes()).hexdigest()!=SOURCE_EB_SHA:
            raise ValueError('Freeze source-only EB before accessing target assets')
        self.released=True

    def __call__(self,event,args):
        if event not in ('open','os.rename','os.remove','os.mkdir','os.rmdir'):
            return
        paths=args[:2] if event=='os.rename' else args[:1]
        for entry in paths:
            if not isinstance(entry,(str,bytes,os.PathLike)):
                continue
            path=Path(os.fsdecode(entry)).absolute()
            if BAD.search(str(path)):
                raise PermissionError(f'Forbidden input {path}')
            if not path.is_relative_to(BENCH_ROOT) and not path.is_relative_to(DATA_ROOT):
                continue
            flags=args[2] if event=='open' else 0
            if event!='open' or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
                active=path.resolve()
                if active in LOCKED or not active.is_relative_to(OUT):
                    raise PermissionError(f'Cannot modify historical or frozen artifacts: {path}')
                continue
            if path.is_relative_to(OUT / 'cache') and not self.released:
                raise PermissionError(f'Target cache remains locked: {path}')
            if path.is_relative_to(DATA_ROOT):
                parts=path.relative_to(DATA_ROOT).parts
                key=tuple(parts[:3]); gt=len(parts)==4 and parts[-1]=='ground_truth.npy'
                mat=len(parts)==5 and parts[3]=='wifi-csi' and MAT.fullmatch(parts[4])
                if not ((key in RAW_SOURCE and gt) or (self.released and key in RAW_TARGET and (gt or mat))):
                    raise PermissionError(f'Raw input outside allowed scope: {path}')
                # All raw read callers resolve before opening.
            elif not path.is_relative_to(OUT) and TARGET_TOKEN.search(str(path)):
                if not self.released or path not in TARGET_ASSETS:
                    raise PermissionError(f'Target archive outside allowed scope: {path}')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,safe(path))
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def atomic(path,writer):
    if not path.is_relative_to(OUT) or path.resolve()!=path or path in LOCKED:
        raise ValueError(f'Invalid output {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as file:
        temp=Path(file.name)
        try:
            writer(file); file.close(); temp.replace(path)
        finally:
            file.close(); temp.unlink(missing_ok=True)


def text(path,value):
    atomic(path,lambda f:f.write(value.encode('utf8')))


def save(path,value):
    text(path,json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
