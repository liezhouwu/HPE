"""Restrict every dataset read to named E01–E03 CSI/GT and all writes to this project."""
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading

sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np

BENCH=Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI=BENCH/'gemini'
DATA=Path('D:/OUC/summer_vocation/dataset/my_dataset')
OUT=GEMINI/'V4_H1_LagLinearDynAudit'
PYTHON=Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
ROOMS=('E01','E02','E03')
PEOPLE=tuple(f'S{i:02d}' for i in range(1,31))
ACTIONS=tuple(f'A{i:02d}' for i in range(1,28))
KEYS=np.array([(ROOMS[i//10],s,a) for i,s in enumerate(PEOPLE) for a in ACTIONS])
KEYSET=frozenset(map(tuple,KEYS))
FRAMES=np.linspace(10,285,50,dtype=int)
LAGS=(-6,-5,-4,-3,-2,-1,0,2,4)
SEED=42
BAD=re.compile(r'(?i)(?<![a-z0-9])(?:e04|s(?:3[1-9]|40))(?![a-z0-9])|env_lag4|csi_cache')
MAT=re.compile(r'frame(?:00[1-9]|0[1-9][0-9]|1[0-9]{2}|2[0-8][0-9]|29[0-7])\.mat')


def assert_allowed_path(path):
    path=Path(path)
    if BAD.search(str(path)):
        raise RuntimeError(f'Forbidden path: {path}')
    return path


def safe(path):
    p=assert_allowed_path(path)
    if p.resolve(strict=True)!=p:
        raise RuntimeError(f'Redirected path: {p}')
    return p


class Audit:
    def __init__(self):
        self.opens={}; self.violations=[]; self.lock=threading.Lock()

    def __call__(self,event,args):
        if event not in ('open','os.rename','os.remove','os.mkdir','os.rmdir','os.listdir','os.scandir'):
            return
        for raw in (args[:2] if event=='os.rename' else args[:1]):
            if not isinstance(raw,(str,bytes,os.PathLike)):
                continue
            p=Path(os.path.abspath(os.fsdecode(raw)))
            try:
                assert_allowed_path(p)
                flags=args[2] if event=='open' else 0
                if event not in ('open','os.listdir','os.scandir') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
                    if (p.is_relative_to(BENCH) or p.is_relative_to(DATA)) and not p.resolve().is_relative_to(OUT):
                        raise RuntimeError(f'Write outside project: {p}')
                if event=='open' and p.is_relative_to(GEMINI) and not p.is_relative_to(OUT) and p.suffix.lower() in ('.npz','.npy','.pt','.pth','.pkl','.mat','.h5'):
                    raise RuntimeError(f'Historical binary asset forbidden: {p}')
                if p.is_relative_to(DATA):
                    rel=p.relative_to(DATA).parts
                    if event in ('os.listdir','os.scandir'):
                        if len(rel)!=2 or not any(k[:2]==rel for k in KEYSET):
                            raise RuntimeError(f'Data listing outside scoped subject: {p}')
                        continue
                    key=tuple(rel[:3]); gt=len(rel)==4 and rel[3]=='ground_truth.npy'
                    mat=len(rel)==5 and rel[3]=='wifi-csi' and MAT.fullmatch(rel[4])
                    if event!='open' or not (key in KEYSET and (gt or mat)):
                        raise RuntimeError(f'Data outside allowed raw input: {p}')
                    with self.lock:
                        self.opens[str(p)]=self.opens.get(str(p),0)+1
            except RuntimeError as e:
                with self.lock: self.violations.append(str(e))
                raise

    def manifest(self):
        mat={k:v for k,v in sorted(self.opens.items()) if k.endswith('.mat')}
        gt={k:v for k,v in sorted(self.opens.items()) if k.endswith('.npy')}
        return dict(zero_violations=not self.violations,violations=self.violations,mat_unique=len(mat),mat_open_events=sum(mat.values()),
                    mat_recordings=len({str(Path(p).parents[1]) for p in mat}),gt_recordings=len(gt),mat_paths=list(mat),
                    repeated_mat_opens={k:v for k,v in mat.items() if v>1},gt_paths=list(gt))


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,safe(path)); m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


def write(path,value):
    if not path.resolve().is_relative_to(OUT): raise RuntimeError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp=Path(f.name)
        try:
            f.write(value.encode('utf8')); f.close(); temp.replace(path)
        finally: f.close(); temp.unlink(missing_ok=True)


def save(path,obj):
    write(path,json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def table(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    stream=io.StringIO(newline=''); out=csv.DictWriter(stream,fieldnames=keys)
    out.writeheader(); out.writerows(rows); write(path,stream.getvalue())

