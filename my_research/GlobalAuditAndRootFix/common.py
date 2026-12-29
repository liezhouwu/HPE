"""Explicit paths, allowlisted keys and immutable input readers."""
import json
import os
import re
from pathlib import Path
import numpy as np

BENCH=Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
G=BENCH/'gemini'
DATA=Path('D:/OUC/summer_vocation/dataset/my_dataset')
PY=Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
WORK=G/'GlobalAuditAndRootFix'
OUT=WORK/'outputs'
ROOMS=('E01','E02','E03')
ACTIONS=tuple(f'A{i:02d}' for i in range(1,28))
KEYS=np.array([(r,f'S{s:02d}',a) for i,r in enumerate(ROOMS) for s in range(i*10+1,i*10+11) for a in ACTIONS])
ROOM,PERSON,ACTION=KEYS.T
FRAMES=np.linspace(10,285,50,dtype=int)
MODELS=('metafipp','hpeli','graphposefi','dtpose','xfi')
OURS=('v1','freqtime_mix','geo_softce','geo_proto_e2e')
BL=G/'BaselineLOROBenchmark'; V1=G/'UnifiedDualHeadRouter'; C1=G/'FreqTimeSpecNet'; C2=G/'GeoProtoFreqTime'; GRA=G/'GlobalRootAudit'
OLD=GRA/'step18b_logits_E01_E03.npz'
LEDGER=BL/'baseline_loro_comparison_E01_E03.json'
GUARD=re.compile(r'(?i)(?<![a-z0-9])(E04|S3[1-9]|S40|env_lag4|csi_cache)(?![a-z0-9])')


def guard(path):
    path=Path(path)
    assert not GUARD.search(str(path)),str(path)
    resolved=path.resolve(strict=True)
    assert resolved==path and not GUARD.search(str(resolved)),str(path)
    return path


def check_keys(keys, expected):
    keys=np.asarray(keys)
    assert keys.ndim==2 and keys.shape[1]==3
    assert np.isin(keys[:,0],ROOMS).all()
    assert all(re.fullmatch(r'S\d{2}',s) and 1<=int(s[1:])<=30 for s in keys[:,1])
    np.testing.assert_array_equal(keys,expected)


def fold(room):
    assert room in ROOMS
    h=np.flatnonzero(ROOM==room); s=np.flatnonzero(ROOM!=room)
    return s[(s//27)%10<8],s,h


def archive(path):
    return np.load(guard(path),allow_pickle=False)


def read_json(path):
    return json.loads(guard(path).read_text(encoding='utf-8'))


def baseline_path(m,r):
    assert m in MODELS and r in ROOMS
    return BL/'predictions'/f'{m}_{r}_seed42.npz'


def arm_path(m,r):
    assert m in OURS[1:] and r in ROOMS
    return (C1 if m=='freqtime_mix' else C2)/'predictions'/f'{m}_{r}.npz'


def gt():
    rows=[]
    for key in KEYS:
        x=np.load(guard(DATA.joinpath(*key,'ground_truth.npy')),allow_pickle=False)
        assert x.shape==(297,17,3) and x.dtype.kind=='f' and np.isfinite(x).all()
        rows.append(x[FRAMES].astype(float)*1000)
    return np.stack(rows)


def write(name,data):
    assert Path(name).name==name and OUT.resolve()==OUT
    OUT.mkdir(exist_ok=True)
    p=OUT/name; tmp=p.with_name(p.name+'.tmp')
    assert p.resolve()==p and tmp.resolve()==tmp
    tmp.write_text(data,encoding='utf-8'); os.replace(tmp,p)


def dump(name,obj):
    write(name,json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
