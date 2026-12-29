"""Stage-scoped MM-Fi data access; no target labels in this module's target API."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from scipy.io import loadmat

sys.dont_write_bytecode = True
WORK = Path(__file__).resolve().parent
GEMINI = WORK.parent
BENCH = GEMINI.parent
DATA = GEMINI.parents[2] / 'my_dataset'
BL = GEMINI / 'BaselineLOROBenchmark'
GEO = GEMINI / 'GeoProtoFreqTime'
SOURCE_ROOMS = ('E01','E02','E03')
ROOMS = (*SOURCE_ROOMS,'E04')
ACTIONS = tuple(f'A{a:02d}' for a in range(1,28))
KEYS = np.array([(r,f'S{s:02d}',a) for i,r in enumerate(ROOMS) for s in range(i*10+1,i*10+11) for a in ACTIONS])
SOURCE, HELD = np.arange(810), np.arange(810,1080)
ROOM, PERSON, ACTION = KEYS.T
LABEL = np.tile(np.arange(27),40)
ROOM_ID = np.repeat(np.arange(4),270)
FRAMES = np.linspace(10,285,50,dtype=int)
FIT = SOURCE[(SOURCE//27)%10<8]
SELECT = SOURCE[(SOURCE//27)%10>=8]
MODELS = ('xfi','metafipp','hpeli','dtpose','graphposefi')
SEEDS = (42,43,44)
VERSION = 'step21-v2-candidate-r5-v1'
FRAME_SHAPE = (3,114,10)
BLOCKED = re.compile(r'^(?:env_lag4|csi_cache)$',re.I)
TARGET_NAMES = {'e04', *(f's{i:02d}' for i in range(31,41))}


@dataclass
class Access:
    mode: str
    phase: str = 'source'

    def __post_init__(self):
        assert self.mode in ('full','smoke') and self.phase in ('source','inference','evaluation')

    @property
    def smoke(self): return self.mode=='smoke'

    @property
    def out(self): return WORK/'outputs'/'smoke' if self.smoke else WORK

    def frozen(self, tag):
        assert self.phase=='source'
        packet = output(self.out/'logs'/f'{tag}_frozen.json')
        schema=json.loads(packet.read_text(encoding='utf-8'))
        if (schema.get('status'),schema.get('version'),schema.get('mode'),schema.get('tag'))!=('source_frozen',VERSION,self.mode,tag):
            raise ValueError(f'Invalid source freeze marker: {packet}')
        self.phase='inference'


def guarded(path):
    p=Path(path)
    if not p.is_absolute() or p.resolve()!=p or any(BLOCKED.fullmatch(c) for c in p.parts):
        raise ValueError(f'Unapproved or redirected path: {p}')
    return p


def output(path):
    p=guarded(path)
    if not p.is_relative_to(WORK): raise ValueError(f'Output outside Step21: {p}')
    return p


def atomic(path, write):
    p=output(path); p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            write(f); f.flush(); os.fsync(f.fileno()); f.close(); os.replace(tmp,p)
        finally:
            if not f.closed: f.close()
            tmp.unlink(missing_ok=True)


def write_text(path,s): atomic(path,lambda f:f.write(s.encode('utf-8')))
def write_json(path,obj): write_text(path,json.dumps(obj,allow_nan=False,indent=2)+'\n')
def save_npz(path,**values): atomic(path,lambda f:np.savez_compressed(f,**values))


@contextmanager
def run_lock(directory,tag):
    import msvcrt
    p=output(directory/'locks'/f'{tag}.lock'); p.parent.mkdir(parents=True,exist_ok=True)
    try:
        with p.open('xb') as f: f.write(b'0')
    except FileExistsError: pass
    with p.open('r+b') as f:
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e: raise RuntimeError(f'Another {tag} run is active') from e
        try: yield
        finally: f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def install_data_guard(access):
    """Defense in depth: reject accidental target/GT file access in any imported adapter."""
    data_root=os.path.normcase(str(DATA))
    cas=os.path.normcase(str(WORK))
    def hook(event,args):
        if event not in ('open','os.listdir','os.scandir') or not args or not isinstance(args[0],(str,bytes,os.PathLike)): return
        name=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        parts=Path(name).parts
        if any(BLOCKED.fullmatch(p) for p in parts): raise PermissionError('Deprecated cache blocked')
        if name==data_root or name.startswith(data_root+os.sep):
            if access.smoke: raise PermissionError('Smoke must never access the real dataset')
            rel=Path(name).relative_to(data_root).parts
            if not rel or rel[0] not in {r.lower() for r in ROOMS}: raise PermissionError('Dataset scope blocked')
            held=rel[0]=='e04' or any(c in TARGET_NAMES for c in rel)
            if held and (access.phase=='source' or (access.phase!='evaluation' and 'wifi-csi' not in rel)):
                raise PermissionError('Target data is closed in this stage')
        if name.startswith(cas+os.sep) and 'cache_e04' in parts and (access.smoke or access.phase=='source'):
            raise PermissionError('Target cache is closed in this stage')
    sys.addaudithook(hook)


def data_dir(row,access,kind):
    if not isinstance(row,(int,np.integer)) or not 0<=row<len(KEYS): raise ValueError('Invalid row')
    if access.smoke: raise PermissionError('Smoke uses synthetic data')
    if row>=810 and not (kind=='wifi-csi' and access.phase=='inference' or access.phase=='evaluation'):
        raise PermissionError('Target data closed')
    if kind not in ('wifi-csi','ground_truth.npy'): raise ValueError(kind)
    return guarded(DATA.joinpath(*KEYS[row],kind))


def source_pose(row,access):
    if not 0<=row<810 or access.phase!='source': raise PermissionError('Source pose loader is source-only')
    if access.smoke: return synthetic_pose(row)
    p=data_dir(row,access,'ground_truth.npy')
    return check_pose(np.load(p,allow_pickle=False),p)


def check_pose(g,path):
    if g.shape!=(297,17,3) or g.dtype.kind!='f' or not np.isfinite(g).all(): raise ValueError(f'Invalid pose: {path}')
    return g


def synthetic_pose(row):
    action=int(LABEL[row]); s=row//27; room=int(ROOM_ID[row]); rng=np.random.default_rng(600+action)
    shape=rng.normal(0,.075,(17,3))+np.linspace(0,.75,17)[:,None]*[0,1,0]; shape[0]=0
    t=np.arange(297)[:,None,None]
    dynamic=np.sin(.075*t+action*.2)*np.linspace(0,.018,17)[None,:,None]*np.array([1.,.6,.2])
    root=np.array([.25*room+.007*(s%10)+.003*np.sin(action),.8+.07*np.sin(action)+.01*room,.9+.12*np.cos(action)+.008*room])
    root_t=root+np.sin(t[:,0]/23)*[.004,.007,.009]
    return np.asarray(shape[None]+dynamic+root_t[:,None],np.float32)


def _feature_cache(path,version,shape,dims=None):
    with np.load(guarded(path),allow_pickle=False) as z:
        np.testing.assert_array_equal(z['keys'],KEYS[SOURCE]); done=z['done']; assert done.dtype==bool and done.shape==(810,) and done.all()
        if z['version'].item()!=version: raise ValueError(f'Invalid cache version: {path}')
        if dims is not None: np.testing.assert_array_equal(z['dims'],dims)
        x=z['features']
    assert x.shape==shape and x.dtype.kind=='f' and np.isfinite(x).all()
    return x


def synthetic_features(row):
    rng=np.random.default_rng(40000+int(row)); a=int(LABEL[row]); room=int(ROOM_ID[row])
    tf=rng.normal(0,.3,105); tf[a]+=3; tf[a+27]+=2
    x=rng.normal(0,.07,(5,24,50)).astype(np.float32)
    x[a%5,a%24,:]+=np.sin(np.linspace(0,4+(a%9),50))+.08*room
    return x,tf


def source_features(access):
    assert access.phase=='source'
    if access.smoke:
        a,b=zip(*(synthetic_features(r) for r in SOURCE)); return np.stack(a),np.stack(b)
    x=_feature_cache(GEMINI/'SpecCNNProtoProbe'/'spec2d_E01_E03.npz','spec2d-v1',(810,5,24,50))
    t=_feature_cache(GEMINI/'TimeFreqProtoProbe'/'tf_features_E01_E03.npz','timefreq-v1',(810,105),(54,25,26,105))
    assert x.dtype==np.float32
    return x,t.astype(float)


def historic(name,path):
    p=guarded(path)
    assert p.is_relative_to(GEMINI) and not p.is_relative_to(WORK)
    spec=importlib.util.spec_from_file_location(name,p); mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod; spec.loader.exec_module(mod); return mod


def spectrum_ops():
    sys.path.insert(0,str(BENCH))
    import my_method
    my_method.__path__=[str(GEMINI),*my_method.__path__]
    from my_method.SpecCNNProtoProbe import run_probe as spec
    return spec, spec.tf


def tf_and_spectrum(read,ops):
    spec,tf=ops; raw=tf.raw
    a=np.empty((3,114,2970),np.float32); h=np.empty(a.shape,np.complex64); c=np.empty_like(h)
    for t in range(297):
        amp,phase=read(t); phase=np.asarray(phase,np.float32); valid=np.isfinite(phase); phase=np.where(valid,phase,0.)
        amp,conj=raw.frame_signals(amp,phase); sl=slice(t*10,(t+1)*10)
        a[...,sl]=amp; h[...,sl]=np.where(valid,amp*np.exp(np.complex64(1j)*phase),0.)
        c[...,sl]=np.stack([np.where(valid[i]&valid[j],z,0.) for (i,j),z in zip(raw.PAIRS,conj)])
    env,rhythm=tf.envelope_rhythm(a)
    return spec.spectrogram(a,h,c),np.r_[tf.folded_doppler(h),tf.folded_doppler(c),env,rhythm]


def target_features(access):
    if access.phase!='inference': raise PermissionError('Freeze source before target features')
    if access.smoke:
        for row in HELD: yield synthetic_features(row)
        return
    ops=spectrum_ops()
    def one(row):
        folder=data_dir(row,access,'wifi-csi'); p=output(WORK/'cache_e04'/'spectrum_tf105'/f'{KEYS[row,1]}_{KEYS[row,2]}.npz')
        if p.exists():
            with np.load(p,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['key'],KEYS[row]); assert z['version'].item()==VERSION
                x,tf=z['spectrum'],z['tf105']
        else:
            def read(t):
                m=loadmat(guarded(folder/f'frame{t+1:03d}.mat'),variable_names=('CSIamp','CSIphase'))
                return m['CSIamp'],m['CSIphase']
            x,tf=tf_and_spectrum(read,ops)
            save_npz(p,version=VERSION,key=KEYS[row],spectrum=x,tf105=tf)
        assert x.shape==(5,24,50) and x.dtype==np.float32 and tf.shape==(105,) and np.isfinite(x).all() and np.isfinite(tf).all()
        return x,tf
    # Bounded, ordered prefetch; feature extraction is recording-local.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0,len(HELD),8): yield from pool.map(one,HELD[i:i+8])


class FrameStore:
    def __init__(self,access,normalize):
        self.access,self.normalize=access,normalize; self.maps=OrderedDict()
    def _cache(self,row):
        r,s,a=KEYS[row]
        return output(WORK/('cache_e04' if row>=810 else 'cache_source')/'wifi_frame_v1'/r/s/(a+'.npy'))
    def _source_historical(self,row):
        r,s,a=KEYS[row]; p=guarded(BL/'wifi_frame_v1'/r/s/(a+'.npy'))
        return p if p.is_file() else None
    def _prepare(self,row):
        if row>=810 and self.access.phase!='inference' or row<810 and self.access.phase!='source': raise PermissionError('Wrong frame stage')
        if self.access.smoke: return
        path=(self._source_historical(row) if row<810 else None) or self._cache(row)
        need=(FRAMES if row>=810 else range(297))
        if path.exists():
            a=np.load(path,mmap_mode='r',allow_pickle=False)
            if a.shape!=(len(need),*FRAME_SHAPE) or a.dtype!=np.float32: raise ValueError(f'Invalid frame cache: {path}')
            return
        folder=data_dir(row,self.access,'wifi-csi'); a=np.empty((len(need),*FRAME_SHAPE),np.float32)
        for j,i in enumerate(need):
            f=guarded(folder/f'frame{i+1:03d}.npy')
            x=np.load(f,allow_pickle=False) if f.is_file() else loadmat(guarded(f.with_suffix('.mat')),variable_names=['CSIamp'])['CSIamp']
            if x.shape!=FRAME_SHAPE: raise ValueError(f'Wrong frame shape: {f}')
            a[j]=x
        a=self.normalize(a); assert np.isfinite(a).all()
        atomic(path,lambda f:np.save(f,a,allow_pickle=False))
    def prepare(self,rows):
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i,_ in enumerate(pool.map(self._prepare,rows),1):
                if i%100==0: print(f'WiFi frames cached/verified: {i}/{len(rows)}',flush=True)
    def frame(self,row,frame):
        if row>=810 and self.access.phase!='inference' or row<810 and self.access.phase!='source': raise PermissionError('Wrong frame stage')
        if self.access.smoke:
            rng=np.random.default_rng(80000+int(row)*297+int(frame)); x=rng.random(FRAME_SHAPE,dtype=np.float32)
            return self.normalize(x[None])[0]
        a=self.maps.pop(row,None)
        if a is None:
            p=(self._source_historical(row) if row<810 else None) or self._cache(row)
            a=np.load(p,mmap_mode='r',allow_pickle=False)
        self.maps[row]=a
        if len(self.maps)>500: self.maps.popitem(last=False)
        j=int(np.searchsorted(FRAMES,frame)) if row>=810 else frame
        if row>=810 and (j>=len(FRAMES) or FRAMES[j]!=frame): raise ValueError('Target frame outside frozen grid')
        return np.array(a[j],copy=True)


def prediction_path(access,tag): return output(access.out/'predictions'/f'{tag}.npz')


def load_prediction(access,tag,seeds):
    path=prediction_path(access,tag)
    marker=output(access.out/'logs'/f'{tag}_frozen.json')
    meta=json.loads(marker.read_text(encoding='utf-8'))
    if (meta.get('version'),meta.get('mode'),meta.get('tag'),meta.get('status'))!=(VERSION,access.mode,tag,'source_frozen'):
        raise ValueError(f'Source freeze marker mismatch: {marker}')
    with np.load(path,allow_pickle=False) as z:
        for k,v in dict(version=VERSION,mode=access.mode,tag=tag,seeds=seeds,keys=KEYS[HELD],target_frames=FRAMES).items():
            np.testing.assert_array_equal(z[k],v)
        names=('pred','const_sentinel','const_root_fused_rel','pred_members') if tag=='ours_v2_E04' else ('pred',)
        res={k:z[k] for k in names}
    for name,a in res.items():
        expected=(270,50,17,3) if name!='pred_members' else (len(seeds),270,50,17,3)
        if a.shape!=expected or a.dtype.kind!='f' or not np.isfinite(a).all(): raise ValueError(f'Invalid {name}: {path}')
    return res
