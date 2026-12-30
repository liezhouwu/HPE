"""Scoped cache access and shared Stage 0 geometry."""
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parent
GEMINI = ROOT.parent
STAGE2B = GEMINI / 'V5_Stage2B_TopoDynDecoder'
CACHE = STAGE2B / 'cache_s2b_rawmat'
ARCHIVE = GEMINI / 'UnsupervisedGTProtoAblation' / 'predictions'
ROOMS = ('E01', 'E02', 'E03')
ACTIONS = tuple(f'A{i:02}' for i in range(1, 28))
KEYS = tuple((room, f'S{s:02}', a) for i, room in enumerate(ROOMS)
             for s in range(10*i+1, 10*i+11) for a in ACTIONS)
ROOM, SUBJECT, ACTION = np.array(KEYS).T
TARGET = np.linspace(10, 285, 50, dtype=int)
STATIC = ('A02','A03','A07','A08','A11','A13','A14','A17','A18')
PERIODIC = ('A12','A16','A19','A25')
LARGE = tuple(a for a in ACTIONS if a not in STATIC)
PAIRS = tuple(tuple(f'A{i:02}' for i in pair) for pair in
              ((4,5),(7,8),(9,10),(13,14),(15,16),(17,18),(20,21),(22,23),(24,25)))
CHIRAL = sum(PAIRS, ())
BILATERAL = tuple(a for a in ACTIONS if a not in CHIRAL)
GROUPS = dict(all_27=ACTIONS, large_18=LARGE, static_root_9=STATIC, periodic_4=PERIODIC,
              non_periodic_14=tuple(a for a in LARGE if a not in PERIODIC),
              chiral_18=CHIRAL, bilateral_9=BILATERAL)
REGIONS = {'Torso': (0,7,8,9,10), 'L-Arm': (11,12,13), 'R-Arm': (14,15,16),
           'Upper-Limbs': (11,12,13,14,15,16), 'L-Leg': (4,5,6), 'R-Leg': (1,2,3)}
PARENTS = (0,1,2,0,4,5,0,7,8,9,8,11,12,8,14,15)
SWAP = np.array((0,4,5,6,1,2,3,7,8,9,10,14,15,16,11,12,13))
SOURCES = tuple(STAGE2B/'scripts'/n for n in ('features.py','core.py','frozen_math.py'))
GEOMETRY = GEMINI/'V5_Stage0_DiagnosticGate'/'common.py'
P2_IO = ARCHIVE.parent/'p2_io.py'
FORBIDDEN = re.compile(r'(?i)E04|(?:^|[/_\\])S(?:3[1-9]|40)(?!\d)|env_lag4|csi_cache')


def guarded_runs():
    allowed = {CACHE/'manifest.json', GEOMETRY, P2_IO, *SOURCES,
               *(CACHE/('_'.join(key)+'.npz') for key in KEYS),
               *(ARCHIVE/f'unsup_geo_proto_{room}.npz' for room in ROOMS)}
    raw = GEMINI.parents[2]/'my_dataset'
    def audit(event, args):
        readonly = ('open','os.listdir','os.scandir')
        if event not in (*readonly,'os.mkdir','os.rename','os.remove','os.rmdir','os.symlink','os.link','os.chmod','os.utime','os.truncate'):
            return
        for value in args[:2 if event in ('os.rename','os.symlink','os.link') else 1]:
            if not isinstance(value,(str,bytes,os.PathLike)):
                continue
            path = Path(os.fsdecode(value)).absolute()
            if '..' in path.parts or FORBIDDEN.search(path.as_posix()) or path.suffix.lower()=='.'+'mat' or path.is_relative_to(raw):
                raise RuntimeError(f'Forbidden access: {path}')
            if not path.is_relative_to(GEMINI.parent):
                continue
            write = event not in readonly or (event=='open' and args[2] &
                    (os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND))
            if path.is_relative_to(ROOT):
                if not path.resolve().is_relative_to(ROOT):
                    raise RuntimeError(f'Redirected stage path: {path}')
            elif write or not (event=='open' and path in allowed or event in readonly[1:] and path==CACHE):
                raise RuntimeError(f'Access outside Stage 0B scope: {path}')
    sys.addaudithook(audit)


def definitions(path,names):
    if path.resolve(strict=True)!=path:
        raise ValueError(f'Redirected source: {path}')
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    scope = dict(np=np,SWAP=SWAP)
    code = ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names], type_ignores=[])
    exec(compile(code,str(path),'exec'),scope)
    return tuple(scope[n] for n in names)

geomed, align_pose, paired, holm = definitions(SOURCES[-1],('geomed','align_pose','paired','holm'))
centers, chiral = definitions(GEOMETRY,('centers','chiral'))
centers.__globals__['geomed'] = geomed


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(value if isinstance(value,str) else json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def save(path, **arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.npz.tmp')
    with tmp.open('wb') as file:
        np.savez_compressed(file,**arrays)
    tmp.replace(path)


def subjects(values, rows):
    people = SUBJECT[rows]
    return np.stack([values[people==p].mean(0) for p in sorted(set(people))])


def pose_errors(pred,gt):
    pred = np.asarray(pred,dtype=np.float64)
    gt = np.asarray(gt,dtype=np.float64)
    return np.stack([np.linalg.norm(y-gt,axis=-1).mean((-2,-1))
                     for y in (pred,align_pose(pred,gt),align_pose(pred,gt,False))],axis=-1)


def outer_folds(loao=False, smoke=False):
    groups = tuple(pair+(a,) for pair,a in zip(PAIRS,BILATERAL,strict=True))
    for room in (ROOMS[:1] if smoke else ROOMS):
        for i, group in enumerate(groups if loao else ((),), 1):
            held = np.isin(ACTION,group)
            train = np.flatnonzero((ROOM!=room)&~held)
            test = np.flatnonzero((ROOM==room)&(held if loao else True))
            yield f'{room}_pair{i:02}' if loao else room,train,test


def load_cache():
    shapes = {**dict.fromkeys(('spec_32_amp_m4','spec_128_amp_m4','spec_32_conj_m4','spec_128_conj_m4'),(50,18)),
              'S_dyn_cir_m4':(50,50),'gt_rel_50':(50,17,3)}
    path = CACHE/'manifest.json'
    if path.resolve()!=path:
        raise ValueError('Redirected manifest')
    meta = json.loads(path.read_text(encoding='utf-8'))
    fingerprint = hashlib.sha256(b''.join(p.read_bytes() for p in SOURCES)).hexdigest()
    if (meta['schema']!=1 or meta['stage']!='Stage2B' or Path(meta['owner'])!=CACHE or meta['dtype']!='float32'
        or meta['source_hash']!=fingerprint or meta['targets']!=TARGET.tolist() or meta['lags']!=[-4,0]
        or any(meta['shape'].get(k)!=list(s) for k,s in shapes.items())):
        raise ValueError('Cache manifest mismatch')
    filenames = ['_'.join(key)+'.npz' for key in KEYS]
    if {p.name for p in CACHE.glob('*.npz')}!=set(filenames):
        raise ValueError('Cache clip inventory mismatch')
    data = {name:np.empty((len(KEYS),*shape),dtype=np.float32) for name,shape in shapes.items()}
    for i, name in enumerate(filenames):
        path = CACHE/name
        if path.resolve()!=path:
            raise ValueError(f'Redirected cache clip: {name}')
        with np.load(path,allow_pickle=False) as pack:
            if set(pack.files)!=meta['shape'].keys():
                raise ValueError(f'Cache keys mismatch: {name}')
            for field,shape in meta['shape'].items():
                value = pack[field]
                if value.shape!=tuple(shape) or value.dtype!=np.float32 or not np.isfinite(value).all():
                    raise ValueError(f'Invalid cache array: {name}/{field}')
                if field in data:
                    data[field][i] = value
    if np.count_nonzero(data['gt_rel_50'][:,:,0]):
        raise ValueError('Nonzero GT pelvis')
    return data, meta
