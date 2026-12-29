"""Explicit input allowlist and atomic output operations for Step 20c-2."""
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini')
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
OUT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini/GeoProtoFreqTime')
C1 = GEMINI/'FreqTimeSpecNet'
V1 = GEMINI/'UnifiedDualHeadRouter'
SPEC = GEMINI/'SpecCNNProtoProbe/spec2d_E01_E03.npz'
LOGITS = GEMINI/'GlobalRootAudit/step18b_logits_E01_E03.npz'
ROOMS = ('E01','E02','E03')
ACTIONS = tuple(f'A{i:02d}' for i in range(1,28))
KEYS = np.array([(r,f'S{s:02d}',a) for i,r in enumerate(ROOMS) for s in range(10*i+1,10*i+11) for a in ACTIONS])
ROOM, PERSON, ACTION = KEYS.T
LABEL = np.tile(np.arange(27),30)
ROOM_ID = np.repeat(np.arange(3),270)
TARGET_FRAMES = np.linspace(10,285,50,dtype=int)
POSES = tuple(DATA_ROOT.joinpath(*key,'ground_truth.npy') for key in KEYS)
C1_PREDS = {r:C1/'predictions'/f'freqtime_mix_{r}.npz' for r in ROOMS}
INPUTS = frozenset((*POSES,*C1_PREDS.values(),SPEC,LOGITS,C1/'models.py',C1/'step20c1_E01_E03.json',
                    V1/'eval_harness.py',V1/'unified_dual_head_E01_E03.json'))
VERSION = 'step20c2-v1'
ARMS = ('geo_softce','geo_proto_e2e')
SEEDS = (42,43,44)


def allowed(p):
    if p not in INPUTS or p.resolve(strict=True)!=p:
        raise ValueError(f'Input outside allowlist or redirected: {p}')
    return p


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, allowed(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def destination(path):
    if not path.is_relative_to(OUT) or path.resolve()!=path:
        raise ValueError(f'Redirected output: {path}')
    return path


def atomic(path, writer):
    destination(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+'.', suffix='.tmp', delete=False) as f:
        tmp = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            if not f.closed:
                f.close()
            tmp.unlink(missing_ok=True)


def write_json(path, data):
    payload = json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    atomic(path,lambda f:f.write(payload.encode('utf-8')))


def fold(room):
    if room not in ROOMS:
        raise ValueError(room)
    source = np.flatnonzero(ROOM!=room)
    fit = source[(source//27)%10<8]
    select = source[(source//27)%10>=8]
    held = np.flatnonzero(ROOM==room)
    return fit,select,source,held


def features():
    with np.load(allowed(SPEC),allow_pickle=False) as z:
        np.testing.assert_array_equal(z['keys'],KEYS)
        assert z['version'].item()=='spec2d-v1' and z['done'].dtype==bool and z['done'].shape==(810,) and z['done'].all()
        x = z['features']
    assert x.shape==(810,5,24,50) and x.dtype==np.float32 and np.isfinite(x).all()
    return x


def ground_truth():
    gt = []
    for path in POSES:
        v = np.load(allowed(path),allow_pickle=False)
        assert v.shape==(297,17,3) and v.dtype.kind=='f' and np.isfinite(v).all()
        gt.append(v[TARGET_FRAMES].astype(np.float64)*1000)
    return np.stack(gt)


def history():
    with np.load(allowed(LOGITS),allow_pickle=False) as z:
        np.testing.assert_array_equal(z['keys'],KEYS)
        assert z['version'].item()=='global-root-v2'
        meta = json.loads(z['meta'].item())
        tf = {}
        for r in ROOMS:
            fit,sel,src,held = fold(r)
            for k,v in zip(('fit','select','source','held'),(fit,sel,src,held)):
                np.testing.assert_array_equal(meta[r][k],v)
            t = meta[r]['params']['tf105']['T']
            assert np.isfinite(t) and t>0
            tf[r] = tuple(z[f'{p}_tf_{r}'][rows]*t for p,rows in (('oof',src),('held',held)))
            assert all(a.shape==(n,27) and np.isfinite(a).all() for a,n in zip(tf[r],(540,270)))
    old = json.loads(allowed(V1/'unified_dual_head_E01_E03.json').read_text(encoding='utf-8'))
    c1 = json.loads(allowed(C1/'step20c1_E01_E03.json').read_text(encoding='utf-8'))
    for j in (old,c1):
        np.testing.assert_array_equal(j['protocol']['target_frames'],TARGET_FRAMES)
        assert tuple(j['protocol']['rooms'])==ROOMS
    assert c1['protocol']['version']=='step20c1-v1' and not c1['protocol']['smoke'] and c1['best_arm']=='freqtime_mix'
    return tf, {**{'old_'+k:old['scores'][k] for k in ('const_root_cnn_rel','const_root_tf105_rel','ours_frozen')},
                **{'c1_'+k:c1['scores'][k] for k in ('const_root_cnn_rel_freqtime_mix','ours_freqtime_mix')}}


def c1_logits(room):
    _,_,src,held = fold(room)
    with np.load(allowed(C1_PREDS[room]),allow_pickle=False) as z:
        assert (z['version'].item(),z['arm'].item(),z['room'].item(),z['smoke'].item(),z['epochs'].item())==('step20c1-v1','freqtime_mix',room,False,80)
        for key, expected in (('source_keys',KEYS[src]),('held_keys',KEYS[held]),('target_frames',TARGET_FRAMES),('held_member_seeds',SEEDS)):
            np.testing.assert_array_equal(z[key],expected)
        a,b,m = z['oof_cnn'],z['held_cnn_mean'],z['held_cnn_members']
    assert a.shape==(540,27) and b.shape==(270,27) and m.shape==(3,270,27)
    assert all(np.isfinite(v).all() for v in (a,b,m))
    np.testing.assert_array_equal(m.mean(0),b)
    return a,m
