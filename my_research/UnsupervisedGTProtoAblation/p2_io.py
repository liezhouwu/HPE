"""Allowlisted inputs and output helpers. Storage keys are not model labels."""
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

sys.dont_write_bytecode = True
WORK = Path(__file__).resolve().parent
G = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini')
DATA = Path('D:/OUC/summer_vocation/dataset/my_dataset')
V1 = G/'UnifiedDualHeadRouter'
BL = G/'BaselineLOROBenchmark'
P1 = G/'GlobalAuditAndRootFix'/'outputs'
SPEC = G/'SpecCNNProtoProbe'/'spec2d_E01_E03.npz'
TF = G/'TimeFreqProtoProbe'/'tf_features_E01_E03.npz'
BACKBONE = G/'FreqTimeSpecNet'/'models.py'
EVAL = V1/'eval_harness.py'
ROOMS = ('E01','E02','E03')
BASELINES = ('xfi','metafipp','hpeli','dtpose','graphposefi')
FRAMES = np.linspace(10,285,50,dtype=int)
VERSION = 'unsup-gt-proto-v1'
K = 27
N = 810
ALL = np.arange(N)
ROOM_ID = ALL//270
SUBJECT = ALL//27+1
SLOT = ALL%27+1  # Position in the historical storage layout, not a fitting input.
BAD = re.compile(r'(?i)(?<![a-z0-9])(E04|S3[1-9]|S40|env_lag4|csi_cache)(?![a-z0-9])')
assert WORK == G/'UnsupervisedGTProtoAblation'


def check_subject_room(room, subject):
    assert room in ROOMS and isinstance(subject,(int,np.integer)) and 1 <= subject <= 30
    assert ROOMS[(subject-1)//10] == room


def checked_rows(rows):
    a = np.asarray(rows)
    assert a.ndim == 1 and a.dtype.kind in 'iu' and len(a)>0
    assert (a>=0).all() and (a<N).all() and len(np.unique(a))==len(a)
    for rid, person in set(zip(ROOM_ID[a], SUBJECT[a])): check_subject_room(ROOMS[rid], person)
    return a


def fold(room):
    assert room in ROOMS
    return tuple(checked_rows(ALL[mask]) for mask in (ROOM_ID!=ROOMS.index(room), ROOM_ID==ROOMS.index(room)))


def _location(row):
    """Format the three on-disk address components; no semantic label is returned to fitting code."""
    room, person = ROOMS[ROOM_ID[row]], SUBJECT[row]
    check_subject_room(room,person)
    return (room, f'S{person:02d}', f'A{SLOT[row]:02d}')


def guarded(path):
    p = Path(path)
    assert p.is_absolute() and not BAD.search(str(p)) and p.resolve(strict=True)==p, p
    return p


def ground_truth(rows):
    result = []
    for idx in checked_rows(rows):
        p = guarded(DATA.joinpath(*_location(idx),'ground_truth.npy'))
        g = np.load(p,allow_pickle=False)
        assert g.shape==(297,17,3) and g.dtype.kind=='f' and np.isfinite(g).all()
        result.append(g[FRAMES].astype(np.float64)*1000.)
    return np.stack(result)


def verify_order(path, rows):
    """Validate the raw key payload against storage addresses without decoding a label array."""
    rows = checked_rows(rows)
    with ZipFile(guarded(path)) as z, z.open('keys.npy') as f:
        data = io.BytesIO(f.read())
    fmt = np.lib.format
    ver = fmt.read_magic(data)
    header = { (1,0):fmt.read_array_header_1_0, (2,0):fmt.read_array_header_2_0 }[ver]
    shape, fortran, dtype = header(data)
    assert shape==(len(rows),3) and dtype.kind in 'US'
    order = 'F' if fortran else 'C'
    addresses = np.array([_location(i) for i in rows],dtype=dtype)
    assert hashlib.sha256(data.read()).digest()==hashlib.sha256(addresses.tobytes(order=order)).digest(), path


def feature_inputs():
    vals=[]
    for path, version, shape in ((SPEC,'spec2d-v1',(N,5,24,50)),(TF,'timefreq-v1',(N,105))):
        verify_order(path,ALL)
        with np.load(guarded(path),allow_pickle=False) as z:
            assert z['version'].item()==version
            done=z['done']; assert done.shape==(N,) and done.dtype==bool and done.all()
            if path==TF: np.testing.assert_array_equal(z['dims'],(54,25,26,105))
            x=z['features']
        assert x.shape==shape and x.dtype.kind=='f' and np.isfinite(x).all()
        if path==SPEC: assert x.dtype==np.float32
        vals.append(x if path==SPEC else x.astype(np.float64))
    return tuple(vals)


def historical_module(name, path):
    assert path in (BACKBONE,EVAL)
    spec=importlib.util.spec_from_file_location(name,guarded(path))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def outpath(path):
    path=Path(path)
    assert path.is_relative_to(WORK) and not BAD.search(str(path)) and path.resolve()==path, path
    return path


def atomic(path, writer):
    path=outpath(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=outpath(Path(f.name))
        try:
            writer(f); f.flush(); os.fsync(f.fileno()); f.close(); os.replace(tmp,path)
        finally:
            if not f.closed: f.close()
            tmp.unlink(missing_ok=True)


def text(path,value): atomic(path,lambda f:f.write(value.encode('utf-8')))
def write_json(path,value): text(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def read_json(path): return json.loads(guarded(path).read_text(encoding='utf-8'))


def mode_dir(smoke): return WORK/'smoke' if smoke else WORK


def posepath(room,smoke):
    assert room in ROOMS
    return outpath(mode_dir(smoke)/'predictions'/f'unsup_geo_proto_{room}.npz')


@contextmanager
def run_lock(directory):
    import msvcrt
    path=outpath(directory/'run.lock'); path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with path.open('xb') as f: f.write(b'0')
    except FileExistsError: pass
    with path.open('r+b') as f:
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try: yield
        finally:
            f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def permutation():
    p=np.random.default_rng(42).permutation(270)
    value=int(np.arange(1,271)@(p+1))
    assert value==4923349 and not np.array_equal(p,np.arange(270))
    return p,value
