"""Stage 1 physical primitives, Stage 2A sampling, and Stage 2B owned packs."""
import ast
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat

from core import (DATA, DENSE_FRAMES, OUT, SAMPLE, STAGE1, STAGE2A, TARGET_FRAMES,
                  atomic, canonical, json_out, legal_key, pool_dense, raw_path, window_indices)
from frozen_math import _dense_bands, cir_sequences, conjugates, decode, real_features, similarity

SPEC = ('spec_32_conj_m4', 'spec_128_conj_m4', 'spec_32_amp_m4', 'spec_128_amp_m4',
        'spec_32_conj_0', 'spec_128_conj_0')
SSM = ('S_dyn_cir_m4', 'S_unit_full_m4', 'S_amp_db_m4', 'S_dyn_cir_0', 'S_unit_full_0')
SHAPES = {**dict.fromkeys(SPEC, (50, 18)), **dict.fromkeys(SSM, (50, 50)),
          'gt_rel_50': (50, 17, 3), 'gt_v_50': (50,)}
CACHE = OUT / 'cache_s2b_rawmat'
REFERENCE = STAGE2A / 'cache_s2a_rawmat'
SAMPLE_KEYS = tuple((f'E{i:02}', f'S{s:02}', 'A01') for i, s in enumerate((1, 11, 21), 1))


def ground(y):
    y = np.asarray(y, dtype=np.float64) * 1000.0
    if y.shape != (297, 17, 3) or not np.isfinite(y).all():
        raise ValueError('Expected finite GT (297,17,3)')
    dense = y[DENSE_FRAMES] - y[DENSE_FRAMES, :1]
    speed = np.linalg.norm(np.gradient(dense, .1, axis=0), axis=-1)
    return dict(gt_rel_50=dense[SAMPLE], gt_v_50=pool_dense(np.log1p(np.sqrt(np.mean(speed[:, 1:]**2, axis=1)))))


def topology(db, unit, log, lag):
    idx = window_indices(TARGET_FRAMES, lag, 10)
    dyn = cir_sequences(log, TARGET_FRAMES, lag)[1]
    result = dict(S_dyn_cir=similarity(dyn), S_unit_full=similarity(real_features(unit[idx].mean(1))))
    if db is not None:
        result['S_amp_db'] = similarity(db[idx].mean(1))
    return result


def wifi_features(db, unit, log):
    out = {}
    for lag, suffix in ((-4, '_m4'), (0, '_0')):
        out.update({name+suffix: value for name, value in topology(db if lag == -4 else None, unit, log, lag).items()})
    # Physical centers 10..289 contain the exact four-frame offset and 272 shared windows.
    for width in (32, 128):
        conj = np.log1p(_dense_bands(log, np.arange(10, 290), width)[0])
        out[f'spec_{width}_conj_m4'] = pool_dense(conj[4:])
        out[f'spec_{width}_conj_0'] = pool_dense(conj[:-4])
        out[f'spec_{width}_amp_m4'] = pool_dense(np.log1p(_dense_bands(db, DENSE_FRAMES+4, width)[0]))
    return out


def extract(key, check):
    start = perf_counter()
    with raw_path(key, 'ground_truth.npy').open('rb') as f:
        gt = np.load(f, allow_pickle=False)
    amp, phase = np.empty((2, 297, 10, 3, 114), dtype=np.float64)
    for i in range(297):
        if i % 32 == 0:
            check()
        with raw_path(key, f'frame{i+1:03}.mat').open('rb') as f:
            mat = loadmat(f, variable_names=('CSIamp', 'CSIphase'))
        if any(mat[k].shape != (3, 114, 10) for k in ('CSIamp', 'CSIphase')):
            raise ValueError(f'Unexpected MAT shape: {key}/{i+1}')
        amp[i], phase[i] = (mat[k].transpose(2, 0, 1) for k in ('CSIamp', 'CSIphase'))
    t = perf_counter()
    db, h, _ = decode(amp.reshape(2970, 3, 114), phase.reshape(2970, 3, 114))
    unit, log = conjugates(h)
    values = {**wifi_features(db, unit, log), **ground(gt)}
    pack = validate({k: np.asarray(v, dtype=np.float32) for k, v in values.items()})
    return pack, (t-start, perf_counter()-t)


def validate(pack):
    if pack.keys() != SHAPES.keys():
        raise ValueError('Pack fields do not match manifest')
    for name, arr in pack.items():
        if arr.shape != SHAPES[name] or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f'Invalid pack array: {name}')
    if np.count_nonzero(pack['gt_rel_50'][:, 0]):
        raise ValueError('Nonzero GT pelvis')
    return pack


class Cache:
    def __init__(self, path=CACHE):
        self.root = canonical(path, False)
        if not self.root.is_relative_to(CACHE):
            raise RuntimeError(f'External cache rejected: {path}')
        self.root.mkdir(parents=True, exist_ok=True)
        src = Path(__file__).parent
        impl = hashlib.sha256(b''.join((src/n).read_bytes() for n in ('features.py', 'core.py', 'frozen_math.py'))).hexdigest()
        self.manifest = dict(schema=1, stage='Stage2B', owner=self.root.as_posix(), raw_root=DATA.as_posix(),
                             source_hash=impl, dense=DENSE_FRAMES.tolist(), targets=TARGET_FRAMES.tolist(),
                             lags=[-4, 0], pooling='clipped ±2 mean of log1p band power / GT velocity',
                             shape={k:list(v) for k,v in SHAPES.items()}, dtype='float32')
        path = canonical(self.root/'manifest.json', False)
        if path.exists():
            if json.loads(path.read_text(encoding='utf-8')) != self.manifest:
                raise ValueError(f'Cache manifest mismatch: {path}')
        else:
            if any(self.root.iterdir()):
                raise ValueError(f'Cache missing manifest but nonempty: {self.root}')
            json_out(path, self.manifest)

    def paths(self, key):
        stem = '_'.join(legal_key(key))
        return tuple(canonical(self.root/(stem+x), False) for x in ('.npz', '.meta.json'))

    def read(self, key):
        pack, marker = self.paths(key)
        if not marker.exists():
            return None
        metadata = json.loads(marker.read_text(encoding='utf-8'))
        contents = pack.read_bytes()
        expected = dict(clip=list(key), source_hash=self.manifest['source_hash'],
                        owner=self.root.as_posix(), sha256=hashlib.sha256(contents).hexdigest())
        if metadata != expected:
            raise ValueError(f'Cache integrity or provenance mismatch: {pack}')
        with np.load(io.BytesIO(contents), allow_pickle=False) as f:
            return validate({k: f[k] for k in f.files})

    def write(self, key, pack):
        pack_path, marker = self.paths(key)
        buf = io.BytesIO()
        np.savez(buf, **validate(pack))
        contents = buf.getvalue()
        # The metadata is the commit marker; an interrupted first write can be resumed.
        atomic(pack_path, lambda f: f.write(contents), binary=True)
        json_out(marker, dict(clip=list(key), source_hash=self.manifest['source_hash'],
                              owner=self.root.as_posix(), sha256=hashlib.sha256(contents).hexdigest()))


def reference_check(get_fresh):
    if not canonical(REFERENCE, False).exists():
        return []
    paths = [canonical(REFERENCE / ('_'.join(k)+'.npz'), False) for k in SAMPLE_KEYS]
    if not any(paths[i].exists() for i in range(len(paths))):
        if any(REFERENCE.glob('*.npz')):
            raise ValueError('Stage 2A cache exists, but no registered audit clips were found')
        return []
    mapping = dict(S_dyn_cir_m4='S_dyn_cir', S_unit_full_m4='S_unit_full', S_amp_db_m4='S_amp_db', gt_rel_50='gt_rel_50')
    results = []
    for key, path in zip(SAMPLE_KEYS, paths):
        pack = get_fresh(key)
        with np.load(canonical(path), allow_pickle=False) as old:
            errors = {}
            for name, source in mapping.items():
                reference = old[source]
                if reference.shape != SHAPES[name] or not np.isfinite(reference).all():
                    raise ValueError(f'Invalid Stage 2A reference: {path}/{source}')
                errors[name] = float(np.max(np.abs(pack[name].astype(float)-reference)))
        if max(errors.values()) > 1e-5:
            raise AssertionError(f'Stage 2A mismatch for {key}: {errors}')
        results.append(dict(clip='/'.join(key), errors=errors))
    return results


def verify_sources():
    def functions(p):
        return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(
            canonical(p).read_text(encoding='utf-8-sig')).body if isinstance(n, ast.FunctionDef)}
    here = canonical(Path(__file__).with_name('frozen_math.py'))
    if here.read_bytes() != canonical(STAGE2A/'scripts/frozen_math.py').read_bytes():
        raise AssertionError('Stage 2A primitive snapshot differs')
    ours = functions(here)
    stage1 = functions(STAGE1/'io_and_csi.py') | functions(STAGE1/'stats_utils.py')
    names = ('decode', 'conjugates', 'real_features', 'cir_sequences', 'folded', '_dense_bands',
             'similarity', 'geomed', 'align_pose')
    for name in names:
        if ours[name] != stage1[name]:
            raise AssertionError(f'Stage 1 formula differs: {name}')
    return names
