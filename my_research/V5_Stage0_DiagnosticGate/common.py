"""Shared scoped cache access, geometry, and subject-equal reductions."""
import importlib
import json
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np

assets=importlib.import_module('00_inspect_assets')
ROOT,G,CACHE,KEYS,ROOMS,TARGET=assets.ROOT,assets.G,assets.CACHE,assets.KEYS,assets.ROOMS,assets.TARGET
REPORT=ROOT/'reports'
ACTIONS=tuple(f'A{i:02}' for i in range(1,28))
STATIC=('A02','A03','A07','A08','A11','A13','A14','A17','A18')
PERIODIC=('A12','A16','A19','A25')
LARGE=tuple(a for a in ACTIONS if a not in STATIC)
GROUPS=dict(all_27=ACTIONS,large_18=LARGE,static_root_9=STATIC,periodic_4=PERIODIC,
            non_periodic_14=tuple(a for a in LARGE if a not in PERIODIC))
ACTION=np.array([k[2] for k in KEYS]); ROOM=np.array([k[0] for k in KEYS]); PERSON=np.array([k[1] for k in KEYS])
LEFT=(4,5,6,11,12,13); RIGHT=(1,2,3,14,15,16)
SWAP=np.arange(17); SWAP[list(LEFT)]=RIGHT; SWAP[list(RIGHT)]=LEFT
PARENTS=(0,1,2,0,4,5,0,7,8,9,8,11,12,8,14,15)

# Load only the pure numerical functions from the audited Stage 2B snapshot.
import ast
source=G/'V5_Stage2B_TopoDynDecoder'/'scripts'/'frozen_math.py'
module=ast.parse(source.read_text(encoding='utf-8-sig'))
namespace={'np':np}
names=('geomed','align_pose','paired','holm')
exec(compile(ast.Module(body=[n for n in module.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(source),'exec'),namespace)
geomed,align_pose,paired,holm=(namespace[k] for k in names)


def write(name,value):
    path=REPORT/name
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(value if isinstance(value,str) else json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)


def centers(poses):
    return np.concatenate([geomed(poses[i:i+32].transpose(1,0,2,3)) for i in range(0,len(poses),32)])


def chiral(poses, reference=None):
    x=np.asarray(poses,dtype=float)
    mean=np.asarray(x if reference is None else reference,dtype=float).mean(-3)
    axis=mean[...,11,:]-mean[...,14,:]+mean[...,4,:]-mean[...,1,:]
    axis[...,1]=0
    norm=np.linalg.norm(axis,axis=-1,keepdims=True)
    if np.any(norm<1e-8):
        raise ValueError('Undefined horizontal anatomical axis')
    unit=axis/norm
    unit=unit[...,None,None,:]
    return (x-2*(x*unit).sum(-1,keepdims=True)*unit)[...,SWAP,:]


def rms(x):
    return np.sqrt((x*x).sum(-1).mean(-2))


def subject_values(x, actions=ACTIONS, indices=None):
    a=np.arange(len(KEYS)) if indices is None else np.asarray(indices)
    ok=np.isin(ACTION[a],actions)
    src=PERSON[a]
    return np.stack([np.mean(x[(src==p)&ok],axis=0) for p in np.unique(src[ok])])


def subject_mean(x, actions=ACTIONS, indices=None):
    return subject_values(np.asarray(x),actions,indices).mean(0).tolist()


def errors(pred,gt,components=False):
    gt=np.asarray(gt,dtype=float); pred=np.broadcast_to(pred,gt.shape).astype(float,copy=False)
    def mpjpe(p):
        return np.linalg.norm(p-gt,axis=-1).mean((-2,-1))
    values=[mpjpe(pred),mpjpe(align_pose(pred,gt)),mpjpe(align_pose(pred,gt,False))]
    if components:
        pc,gc=centers(pred),centers(gt)
        values.extend((np.linalg.norm(pc-gc,axis=-1).mean(-1),
                       np.linalg.norm((pred-pc[:,None])-(gt-gc[:,None]),axis=-1).mean((-2,-1))))
    return np.stack(values,axis=-1)


def guarded_runs():
    pattern=re.compile(r'(?i)E04|(?:^|[/_\\])S(?:3[1-9]|40)(?!\d)|env_lag4|csi_cache')
    def audit(event,args):
        if event not in ('open','os.listdir','os.scandir','os.mkdir','os.rename','os.remove','os.rmdir'):
            return
        for value in args[:2 if event=='os.rename' else 1]:
            if not isinstance(value,(str,bytes,os.PathLike)):
                continue
            p=Path(os.fsdecode(value)).absolute()
            if p.suffix.casefold()=='.'+'mat' or pattern.search(p.as_posix()):
                raise RuntimeError(f'Forbidden access: {p}')
            mutation=event not in ('open','os.listdir','os.scandir') or (event=='open' and args[2] & (os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND))
            if p.is_relative_to(G.parent) and mutation and not p.resolve().is_relative_to(ROOT):
                raise RuntimeError(f'Historical write: {p}')
            if p.is_relative_to(G.parent.parent.parent/'my_dataset'):
                raise RuntimeError(f'Unexpected dataset read: {p}')
    sys.addaudithook(audit)
