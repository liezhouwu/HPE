"""Read-only cache perimeter, data splits and atomic output for DetLimit."""
import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1]
BENCH = OUT.parent.parent
STAGE = OUT.parent / 'V5_Stage2B_TopoDynDecoder'
CACHE = STAGE / 'cache_s2b_rawmat'
RAW = BENCH.parent.parent / 'my_dataset'
SOURCES = tuple(STAGE/'scripts'/name for name in ('features.py','core.py','frozen_math.py'))
ROOMS = ('E01','E02','E03')
ACTIONS = tuple(f'A{i:02}' for i in range(1,28))
STATIC = ('A02','A03','A07','A08','A11','A13','A14','A17','A18')
PERIODIC = ('A12','A16','A19','A25')
LARGE = tuple(a for a in ACTIONS if a not in STATIC)
GROUPS = dict(all_27=ACTIONS, large_18=LARGE, periodic_4=PERIODIC,
              non_periodic_14=tuple(a for a in LARGE if a not in PERIODIC), static_root_9=STATIC)
TARGET = np.linspace(10,285,50,dtype=int)
OFFSET = np.abs(np.subtract.outer(np.arange(50),np.arange(50)))
SPEC = ('spec_32_conj_m4','spec_128_conj_m4','spec_32_amp_m4','spec_128_amp_m4')
SSM = ('S_dyn_cir_m4','S_unit_full_m4','S_amp_db_m4')
REQUIRED = {**dict.fromkeys(SPEC,(50,18)),**dict.fromkeys(SSM,(50,50)),'gt_rel_50':(50,17,3)}
OPTIONAL = {'gt_v_50':(50,),**dict.fromkeys(('spec_32_conj_0','spec_128_conj_0'),(50,18)),
            **dict.fromkeys(('S_dyn_cir_0','S_unit_full_0'),(50,50))}
FORBIDDEN = re.compile(r'E04|S(?:3[1-9]|40)(?!\d)|env_lag4|csi_cache',re.I)


def path_guard(path):
    p = Path(path).absolute()
    if '..' in p.parts or FORBIDDEN.search(p.as_posix()) or p.suffix.lower() == '.mat':
        raise RuntimeError(f'Forbidden path: {p}')
    return p


def canonical(path, exists=True):
    p = path_guard(path)
    if p != path_guard(p.resolve(strict=exists)):
        raise RuntimeError(f'Redirected path: {p}')
    return p


def inventory(smoke=False):
    return tuple((room,f'S{s:02}',a) for i,room in enumerate(ROOMS)
                 for s in range(i*10+1,i*10+(2 if smoke else 11)) for a in ACTIONS)


def pack_path(key):
    return CACHE/('_'.join(key)+'.npz')


class Boundary:
    """Runtime filesystem audit: no raw reads, no historical writes or sidecar reads."""
    def __init__(self):
        self.allowed = {pack_path(k) for k in inventory()} | {CACHE/'manifest.json',*SOURCES}
        self.packs_read = set()
        self.opened_mat_count = 0

    def __call__(self,event,args):
        readonly = ('open','os.listdir','os.scandir')
        if event not in (*readonly,'os.mkdir','os.rename','os.remove','os.rmdir','os.symlink',
                         'os.link','os.chmod','os.utime','os.truncate'):
            return
        for arg in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
            if not isinstance(arg,(str,bytes,os.PathLike)):
                continue
            p = path_guard(os.fsdecode(arg))
            writing = (event not in readonly or (event == 'open' and args[2] &
                       (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
            if p.is_relative_to(RAW):
                raise RuntimeError(f'Raw dataset access denied: {p}')
            if not p.is_relative_to(BENCH):
                continue
            if p.is_relative_to(OUT):
                if writing and not p.resolve().is_relative_to(OUT):
                    raise RuntimeError(f'Redirected output: {p}')
                continue
            if writing or not (p in self.allowed and event == 'open' or p == CACHE and event in readonly[1:]):
                raise RuntimeError(f'Access outside DetLimit allowed inputs: {p}')
            if p.suffix == '.npz':
                if p in self.packs_read:
                    raise RuntimeError(f'Repeat pack read: {p}')
                self.packs_read.add(p)


def manifest_shapes(meta, owner, source_hash):
    members = {**REQUIRED,**OPTIONAL}
    fields = meta.get('shape')
    if (meta.get('schema') != 1 or meta.get('stage') != 'Stage2B' or meta.get('dtype') != 'float32'
        or Path(meta.get('owner','')) != owner or meta.get('source_hash') != source_hash
        or meta.get('targets') != TARGET.tolist() or meta.get('dense') != list(range(10,286))
        or meta.get('lags') != [-4,0] or Path(meta.get('raw_root','')) != RAW
        or meta.get('pooling') != 'clipped ±2 mean of log1p band power / GT velocity'
        or not isinstance(fields,dict) or not REQUIRED.keys() <= fields.keys()
        or any(k not in members or shape != list(members[k]) for k,shape in fields.items())):
        raise ValueError('Invalid manifest: provenance, sampling, dtype or required shapes differ')
    return {k:tuple(s) for k,s in fields.items()}


def read_pack(file, shapes, retain=False):
    result = {}
    with np.load(file,allow_pickle=False) as pack:
        if not isinstance(pack,np.lib.npyio.NpzFile) or sorted(pack.files) != sorted(shapes):
            raise ValueError('NPZ keys do not match the manifest')
        for name,shape in shapes.items():
            arr = pack[name]  # Reads all bytes (zip CRC), even for non-training clips.
            if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError(f'Invalid shape, type or nonfinite value in {name}')
            if name == 'gt_rel_50' and np.count_nonzero(arr[:,0]):
                raise ValueError('Nonzero GT pelvis')
            if retain and name in REQUIRED:
                result[name] = arr
    return result


def verify_cache(selected,check):
    src_hash = hashlib.sha256(b''.join(canonical(p).read_bytes() for p in SOURCES)).hexdigest()
    meta = json.loads(canonical(CACHE/'manifest.json').read_text(encoding='utf-8'))
    try:
        shape = manifest_shapes(meta,canonical(CACHE),src_hash)
    except ValueError as exc:
        raise ValueError(f'{CACHE / "manifest.json"}: {exc}; actual keys: {list(meta.get("shape",{}))}') from exc
    all_clips = inventory()
    expected = {pack_path(k).name for k in all_clips}
    # Inspect names only; Stage 2B .meta.json sidecars are not opened.
    actual = {entry.name for entry in canonical(CACHE).iterdir() if entry.suffix.lower()=='.npz'}
    missing,extra = expected-actual,actual-expected
    if missing or extra:
        raise RuntimeError(f'Invalid cache inventory: {len(missing)} missing {sorted(missing)[:3]}, {len(extra)} extra {sorted(extra)[:3]}')
    keep = set(selected)
    packs = {}
    for key in all_clips:
        check()
        p = canonical(pack_path(key))
        try:
            with p.open('rb') as f:
                values = read_pack(f,shape,retain=key in keep)
        except Exception as exc:
            raise ValueError(f'Invalid pack {p}: {exc}') from exc
        if values:
            packs[key] = values
    return [packs[k] for k in selected], shape


def folds(room_ids):
    room_ids = np.asarray(room_ids)
    for room in ROOMS:
        train,test = np.flatnonzero(room_ids!=room),np.flatnonzero(room_ids==room)
        if not train.size or not test.size:
            raise ValueError(f'Empty LORO split: {room}')
        yield room,train,test


def atomic(path, writer):
    path = canonical(path,False)
    if not path.is_relative_to(OUT):
        raise RuntimeError(f'Output outside DetLimit: {path}')
    temp = canonical(path.with_name(path.name+'.part'),False)
    with temp.open('w',encoding='utf-8',newline='') as f:
        writer(f)
    os.replace(temp,path)


def text(path,content):
    atomic(path,lambda f:f.write(content))


def csv_out(path,rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    def save(f):
        w=csv.DictWriter(f,fields)
        w.writeheader(); w.writerows(rows)
    atomic(path,save)
