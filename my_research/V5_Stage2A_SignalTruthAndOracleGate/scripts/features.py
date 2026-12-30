"""Fresh raw MAT extraction, compact local cache and the Stage 1 read-only audit."""
import ast
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat

from core import (OUT, DATA, STAGE1, GROUPS, SAMPLE, TARGET_FRAMES, DENSE_FRAMES, LAGS,
                  atomic, canonical, json_out, legal_key, raw_path, text, window_indices)
from frozen_math import decode, conjugates, real_features, cir_sequences, similarity, _dense_bands, geomed

ARMS = ('unit_full','dyn_cir','amp_db')
SHAPES = {f'S_{arm}{suffix}':(50,50) for arm in ARMS for suffix in ('','_lag0')}
SHAPES.update(v_32_conj=(276,),v_128_conj=(276,),v_32_amp_db=(276,),gt_rel_50=(50,17,3),
              gt_v_dense=(276,),energy=(50,),energy_lag0=(50,))


@dataclass
class Ground:
    rel: np.ndarray
    velocity: np.ndarray          # Stage 1 inst_limb_speed_log
    med: np.ndarray
    d_init: np.ndarray


def load_gt(key):
    with raw_path(key,'ground_truth.npy').open('rb') as f:
        y = np.load(f,allow_pickle=False).astype(np.float64)*1000.
    if y.shape!=(297,17,3) or not np.isfinite(y).all():
        raise ValueError(f'Unexpected GT: {key}')
    y = y[DENSE_FRAMES]
    dense = y-y[:,0:1]
    limb = np.linalg.norm(np.gradient(dense,.1,axis=0),axis=-1)
    velocity = np.log1p(np.sqrt(np.mean(limb[:,1:]**2,axis=1)))
    rel = dense[SAMPLE]
    init = geomed(rel[:3])
    return Ground(rel,velocity,geomed(rel),np.linalg.norm(rel-init,axis=-1).mean(axis=-1))


def ssm(legacy,unit,log,lag):
    idx = window_indices(TARGET_FRAMES,lag,10)
    db = legacy[idx].mean(1)
    dyn = cir_sequences(log,TARGET_FRAMES,lag)[1]
    return (similarity(real_features(unit[idx].mean(1))),similarity(dyn),similarity(db)), (db**2).mean(axis=(1,2))


def velocity_trace(signal,width):
    bands,_ = _dense_bands(signal,DENSE_FRAMES+4,width)
    # Stage 1 stores 18 inputs, not a learned or scalar CSI speed. Use the fixed
    # equal-weight average of the 18 log1p bands, with no gain normalization.
    return np.log1p(bands).mean(axis=-1)


def fresh(key, gt, *, flip=False):
    t0 = perf_counter()
    amp,phase = np.empty((2,297,10,3,114),dtype=np.float64)
    for i in range(297):
        with raw_path(key,f'frame{i+1:03}.mat').open('rb') as f:
            mat = loadmat(f,variable_names=('CSIamp','CSIphase'))
        if any(mat[n].shape!=(3,114,10) for n in ('CSIamp','CSIphase')):
            raise ValueError(f'Unexpected MAT shape: {key}/{i+1}')
        amp[i],phase[i] = (mat[n].transpose(2,0,1) for n in ('CSIamp','CSIphase'))
    invalid = ~np.isfinite(amp)
    legacy,h,_ = decode(amp.reshape(2970,3,114),phase.reshape(2970,3,114))
    unit,log = conjugates(h)
    arrays = dict(gt_rel_50=gt.rel,gt_v_dense=gt.velocity)
    for lag in LAGS:
        values, energy = ssm(legacy,unit,log,lag)
        suffix = '_lag0' if lag==0 else ''
        arrays.update({f'S_{arm}{suffix}':v for arm,v in zip(ARMS,values)})
        arrays['energy'+suffix] = energy
    arrays.update(v_32_conj=velocity_trace(log,32),v_128_conj=velocity_trace(log,128),v_32_amp_db=velocity_trace(legacy,32))
    flip_err = None
    if flip:
        values,_ = ssm(legacy,unit.conj(),log.conj(),-4)
        flip_err = max([float(np.max(np.abs(v-arrays['S_'+arm]))) for arm,v in zip(ARMS,values)]+
                       [float(np.max(np.abs(velocity_trace(log.conj(),w)-arrays[f'v_{w}_conj']))) for w in (32,128)])
        if flip_err>1e-12:
            raise RuntimeError(f'Doppler flip invariance: {flip_err:.3g} > 1e-12 for {key}')
    arrays = {k:np.asarray(v,dtype=np.float32) for k,v in arrays.items()}
    return arrays,dict(extract_wall_s=perf_counter()-t0,flip_max_abs=flip_err,
                       invalid_amp=int(invalid.sum()),nonzero_phase_on_invalid=int(np.count_nonzero(phase[invalid])))


class Cache:
    def __init__(self, root):
        self.root = canonical(root,False)
        if not self.root.is_relative_to(OUT):
            raise RuntimeError('External cache rejected')
        self.root.mkdir(parents=True,exist_ok=True)
        impl = hashlib.sha256(b''.join((Path(__file__).parent/f).read_bytes()
                                       for f in ('features.py','core.py','frozen_math.py'))).hexdigest()
        self.manifest = dict(schema=1,owner=self.root.as_posix(),raw_root=DATA.as_posix(),impl=impl,
                             lags=list(LAGS),target_frames=TARGET_FRAMES.tolist(),dense_frames=DENSE_FRAMES.tolist(),
                             array_shapes={k:list(v) for k,v in SHAPES.items()},dtype='float32',speed_pool='mean_log1p_18_bands')
        meta = canonical(self.root/'manifest.json',False)
        if meta.exists():
            if json.loads(meta.read_text(encoding='utf-8'))!=self.manifest:
                raise RuntimeError(f'Cache manifest mismatch: {meta}')
        else:
            if any(self.root.iterdir()):
                raise RuntimeError(f'Nonempty cache has no owner manifest: {self.root}')
            json_out(meta,self.manifest)

    def paths(self,key):
        stem = '_'.join(legal_key(key))
        return tuple(canonical(self.root/(stem+s),False) for s in ('.npz','.meta.json'))

    @staticmethod
    def validate(arrays):
        if arrays.keys()!=SHAPES.keys() or any(arrays[k].shape!=v or arrays[k].dtype!=np.float32 or
                                             not np.isfinite(arrays[k]).all() for k,v in SHAPES.items()):
            raise RuntimeError('Invalid cache schema, shape, dtype or nonfinite array')

    def save(self,key,arrays,meta):
        self.validate(arrays)
        path,tag = self.paths(key)
        stream = io.BytesIO(); np.savez_compressed(stream,**arrays)
        blob = stream.getvalue()
        atomic(path,lambda f:f.write(blob),binary=True)
        json_out(tag,dict(key=list(key),owner=self.root.as_posix(),impl=self.manifest['impl'],
                          sha256=hashlib.sha256(blob).hexdigest(),**meta))

    def load(self,key):
        path,tag = self.paths(key)
        if not tag.exists():
            return None  # No commit record; resume extracts and replaces this incomplete clip.
        meta = json.loads(tag.read_text(encoding='utf-8'))
        if (meta.get('owner'),meta.get('key'),meta.get('impl'))!=(self.root.as_posix(),list(key),self.manifest['impl']):
            raise RuntimeError(f'Unmatched cache clip manifest: {tag}')
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest()!=meta.get('sha256'):
            raise RuntimeError(f'Cache content digest mismatch: {path}')
        with np.load(io.BytesIO(blob),allow_pickle=False) as archive:
            arrays = {k:archive[k] for k in archive.files}
        self.validate(arrays)
        return arrays,meta


def stage1_audit(out):
    root = canonical(STAGE1)
    src = {'io_and_csi.py':('decode','conjugates','real_features','cir_sequences','_dense_bands','similarity'),
           'stats_utils.py':('geomed','align_pose','corr','paired','holm')}
    def defs(path):
        return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8-sig')).body
                if isinstance(n,ast.FunctionDef)}
    ours = defs(Path(__file__).parent/'frozen_math.py')
    for name, functions in src.items():
        other = defs(canonical(root/name))
        if any(other[f]!=ours[f] for f in functions):
            raise RuntimeError(f'Frozen Stage 1 formula mismatch: {name}')
    const = {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse((root/'config.py').read_text(encoding='utf-8')).body
             if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('STATIC','PERIODIC')}
    if tuple(const['STATIC'])!=GROUPS['static_root_9'] or tuple(const['PERIODIC'])!=GROUPS['periodic_4']:
        raise RuntimeError('Stage 1 action groups differ')
    gt_source = (root/'gt_kinematics.py').read_text(encoding='utf-8')
    io_source = (root/'io_and_csi.py').read_text(encoding='utf-8')
    c_source = (root/'config.py').read_text(encoding='utf-8')
    assert all(x in gt_source for x in ('np.gradient(rel,.1,axis=0)','rms(limb[:,1:],axis=1)','np.log1p(speed)'))
    assert all(x in io_source for x in ('legacy[idx].mean(1)','cir_sequences(log,TARGET_FRAMES,lag)',
               'real_features(unit[idx].mean(1))','np.log1p(short[0]),np.log1p(long_conj[0])'))
    assert all(x in c_source for x in ('np.linspace(10, 285, 50, dtype=int)','np.arange(10, 286)'))
    full_files = sorted(p.name for p in canonical(root/'full').iterdir() if p.is_file())
    seq = [name for name in full_files if Path(name).suffix.lower() in ('.npz','.npy','.h5','.hdf5','.mat','.parquet','.zarr')]
    has_frame_array_csv = False
    for name in (n for n in full_files if n.endswith('.csv')):
        with canonical(root/'full'/name).open(encoding='utf-8-sig') as src_file:
            header = set(src_file.readline().strip().split(','))
        has_frame_array_csv |= bool(header & {'frame','frame_idx','frame_t','matrix_i','matrix_j','gt_v_dense','S_unit_full','samples','sequence'})
    testsrc = (root/'tests/test_stage1.py').read_text(encoding='utf-8')
    tests = ('test_dense_lag_windows_share_exact_band_extraction','test_pose_main_errors_use_all_50_target_frames')
    assert all(t in testsrc for t in tests)
    candidate_logs = [p for folder in (root,root/'tests',root/'smoke',root/'full') for p in canonical(folder).iterdir()
                      if p.is_file() and (p.suffix=='.log' or (p.suffix=='.txt' and ('test' in p.name or 'log' in p.name)))]
    matching_logs = [p.relative_to(root).as_posix() for p in candidate_logs
                     if all(t in canonical(p).read_text(encoding='utf-8',errors='replace') for t in (*tests,'Ran 10 tests'))]
    lines = ['Stage 1 audit (read-only)', 'full/ files: '+', '.join(full_files),
             'Per-clip 50x50 SSM / 276-frame arrays: '+('candidates require verification: '+str(seq) if seq or has_frame_array_csv else 'MISSING (CSV headers also checked; frame_dyn CSV is clip-level metrics)'),
             'Stage 1 added test source: FOUND: '+', '.join(tests),
             'Stage 1 persisted 10-test log: '+(', '.join(matching_logs) if matching_logs else 'MISSING'),
             'AST-checked frozen Stage 1 decoder, conjugate/CIR/Doppler/cosine and geometry/statistics primitives.',
             'Invalid amp => phase set to zero, linear amplitude and legacy dB set to zero; valid amplitude uses 10^(dB/20), valid legacy dB is max(dB,0).',
             'SSM: 10-packet means; unit conjugate normalized by |cross|+1e-12; log1p(|cross|)*unit => Hann(114) IFFT => temporal centering; cosine after real/imag packing. Amp SSM: cosine of nonnegative legacy dB envelopes.',
             '32_conj/128_conj are Stage 1 18 log1p folded-power channels, not archived per-frame scalar curves. S2A uses their fixed channel mean; GT is log1p(RMS(nonpelvis root-relative joint speeds, gradient dt=.1)). Pooling uses clipped +/-2 dense-frame mean for both modalities.',
             'lag=-4 uses CSI[t+4], center 10*(t+4)+5; no cross-clip windows.',
             'GT only oracle reads the complete scoped 810 GT files; WiFi smoke always freshly extracts raw MAT. No external cache is read.',
             *(f'{k}: {",".join(v)}' for k,v in GROUPS.items())]
    text(out/'stage1_audit.txt','\n'.join(lines)+'\n')
    return matching_logs, bool(seq or has_frame_array_csv)
