"""Data allowlist and independent Step 20a routing adapters."""
from pathlib import Path
import json

import numpy as np

BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH_ROOT / 'gemini'
OUT = GEMINI / 'FreqTimeSpecNet'
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
ROOMS = ('E01', 'E02', 'E03')
ACTIONS = tuple(f'A{i:02d}' for i in range(1, 28))
KEYS = np.array([(room, f'S{10*r+i:02d}', action) for r, room in enumerate(ROOMS)
                 for i in range(1, 11) for action in ACTIONS])
ROOM, PERSON, ACTION = KEYS.T
LABEL = np.tile(np.arange(27), 30)
ROOM_ID = np.repeat(np.arange(3), 270)
TARGET_FRAMES = np.linspace(10, 285, 50, dtype=int)
POSE_PATHS = tuple(DATA_ROOT.joinpath(*key, 'ground_truth.npy') for key in KEYS)


def allowed_file(root, relative):
    path = root / relative
    if path.resolve(strict=True) != path:
        raise ValueError(f'Redirected input: {path}')
    return path


def cache(relative, version):
    path = allowed_file(GEMINI, relative)
    with np.load(path, allow_pickle=False) as archive:
        if archive['version'].item() != version or not np.array_equal(archive['keys'], KEYS):
            raise ValueError(f'Bad version or recording key order in {path}')
        return {k: archive[k] for k in archive.files if k != 'keys'}


def features():
    z = cache('SpecCNNProtoProbe/spec2d_E01_E03.npz', 'spec2d-v1')
    x = z['features']
    if x.shape != (810, 5, 24, 50) or x.dtype != np.float32 or not np.isfinite(x).all() or not z['done'].all():
        raise ValueError('Bad spectrum tensor or incomplete cache')
    return x


def fold_indices(room):
    if room not in ROOMS:
        raise ValueError(room)
    held, = np.where(ROOM == room)
    source, = np.where(ROOM != room)
    fit = source[(source//27) % 10 < 8]
    select = source[(source//27) % 10 >= 8]
    return fit, select, source, held


def ground_truth():
    a = []
    for path in POSE_PATHS:
        v = np.load(allowed_file(DATA_ROOT, path.relative_to(DATA_ROOT)), allow_pickle=False)
        if v.shape != (297, 17, 3) or v.dtype.kind != 'f' or not np.isfinite(v).all():
            raise ValueError(f'Invalid GT: {path}')
        a.append(v[TARGET_FRAMES].astype(np.float64)*1000)
    return np.stack(a)


def historical():
    z = cache('GlobalRootAudit/step18b_logits_E01_E03.npz', 'global-root-v2')
    meta = json.loads(z['meta'].item())
    for room in ROOMS:
        for name, rows in zip(('fit', 'select', 'source', 'held'), fold_indices(room)):
            np.testing.assert_array_equal(meta[room][name], rows)
        for part, rows in zip(('oof', 'held'), fold_indices(room)[2:]):
            for arm in ('tf', 'cnn', 'fused'):
                a = z[f'{part}_{arm}_{room}']
                if a.shape != (810, 27) or not np.isfinite(a[rows]).all() or not np.isnan(np.delete(a, rows, axis=0)).all():
                    raise ValueError(f'Bad {part}/{arm}/{room} logits')
    history = json.loads(allowed_file(GEMINI, 'UnifiedDualHeadRouter/unified_dual_head_E01_E03.json').read_text(encoding='utf-8'))
    np.testing.assert_array_equal(history['protocol']['target_frames'], TARGET_FRAMES)
    return z, meta, history
