"""Hard-scoped E01–E03 paths and atomic audit writes."""
import json
import os
from pathlib import Path
import re

BENCH_ROOT=Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI=BENCH_ROOT/'gemini'
DATA_ROOT=Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON=Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT=GEMINI/'V4_RawCSISignalAudit'
STAGE=GEMINI/'V4_Stage2A_InRoomNeuralAudit'
ROOMS=('E01','E02','E03')
KEYS=tuple((r,f'S{s:02d}',f'A{a:02d}') for i,r in enumerate(ROOMS) for s in range(10*i+1,10*i+11) for a in range(1,28))
ALLOWED=frozenset(KEYS)
FORBIDDEN=re.compile(r'(?<![A-Z0-9])(?:E04|S(?:3[1-9]|40))(?![A-Z0-9])|env_lag4|csi_cache',re.I)


def guard(path):
    if FORBIDDEN.search(str(path)):
        raise ValueError(f'Forbidden path or subject: {path}')
    return Path(path)


def exact(path):
    path=guard(path)
    if guard(path.resolve(strict=True))!=path:
        raise ValueError(f'Redirected input: {path}')
    return path


def recording(key):
    if tuple(key) not in ALLOWED:
        raise ValueError(f'Invalid recording: {key}')
    return exact(DATA_ROOT.joinpath(*key))


def stage_file(name):
    if name not in ('features.py','neural.py','training.py','episodes.py','report.md'):
        raise ValueError(name)
    return exact(STAGE/name)


def atomic(name, writer):
    path=guard(OUT/name)
    temp=path.with_suffix(path.suffix+'.tmp')
    if path.parent!=OUT or any(guard(p.resolve())!=p for p in (path,temp)):
        raise ValueError(f'Invalid output: {path}')
    with temp.open('wb') as f:
        writer(f)
    temp.replace(path)


def text(name, value):
    atomic(name,lambda f:f.write(value.encode('utf8')))


def save(name,value):
    text(name,json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')


def audit_open(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)):
        return
    p=guard(os.fsdecode(args[0]))
    if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
        resolved=guard(p.resolve())
        if (GEMINI in resolved.parents or DATA_ROOT in resolved.parents) and resolved.parent!=OUT:
            raise ValueError(f'Write outside audit output: {resolved}')
