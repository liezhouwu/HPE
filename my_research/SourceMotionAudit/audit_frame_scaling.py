'''Test information removed by framewise min-max scaling on the source split.'''

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from my_method.SourceMotionAudit import fit_real_motion as audit


class ScaleEncoder(audit.MotionEncoder):
    def __init__(self):
        super().__init__()
        self.net[-1] = nn.Linear(258, 51)
        # Explicit metadata bypasses the encoder's group normalization.
        self.mix = nn.Sequential(nn.Linear(258, 258), nn.GELU())

    def forward(self, packed):
        csi = packed[:, :3].contiguous()
        metadata = packed[:, 3, :2, 0]
        hidden = self.net[:-1](csi)
        hidden = torch.cat((hidden, metadata), dim=1)
        pose = self.net[-1](hidden + self.mix(hidden)).reshape(-1, 17, 3)
        return pose - pose.mean(1, keepdim=True)


def recover_factors(frames):
    # Same imputation as csi_cache: per-packet mean over receivers/subcarriers.
    finite = np.isfinite(frames)
    cleaned = np.where(finite, frames, 0)
    count = finite.sum(axis=(1, 2), keepdims=True).clip(min=1)
    mean = cleaned.sum(axis=(1, 2), keepdims=True, dtype=np.float64) / count
    filled = np.where(finite, frames, mean.astype(np.float32))
    low = filled.min(axis=(1, 2, 3))
    span = filled.max(axis=(1, 2, 3)) - low
    normal = (filled - low[:, None, None, None]) / np.where(span > 0, span, 1)[:, None, None, None]
    return normal, np.stack((low, span), axis=-1)


def load_factors(args, data, frames):
    csi, _, keys = data
    factors = []
    max_cache_error = 0.0
    for i, key in enumerate(keys):
        folder = args.dataset_root.joinpath(*key, 'wifi-csi')
        raw = []
        for index in frames:
            frame = folder / f'frame{index + 1:03d}'
            npy, mat = frame.with_suffix('.npy'), frame.with_suffix('.mat')
            raw.append(np.load(npy, allow_pickle=False) if npy.is_file() else loadmat(mat)['CSIamp'])
        raw = np.asarray(raw, dtype=np.float32)
        if raw.shape != (len(frames), 3, 114, 10):
            raise ValueError(f'wrong raw CSI shape {raw.shape}: {key}')
        norm, stat = recover_factors(raw)
        cached = csi[i].cpu().numpy().astype(np.float32)
        error = float(np.max(np.abs(norm-cached)))
        if not np.isfinite(stat).all() or not np.isfinite(error) or error > 1e-3:
            raise ValueError(f'raw/cache mismatch {error:.6g}: {key}')
        max_cache_error = max(max_cache_error, error)
        factors.append(stat)
    return np.stack(factors), max_cache_error


def pack(data, metadata):
    x, y, keys = data
    packed = x.new_zeros((*x.shape[:2], 4, *x.shape[-2:]))
    packed[:, :, :3] = x
    if metadata is not None:
        packed[:, :, 3, :2, 0] = torch.as_tensor(metadata, device=x.device)
    return packed, y, keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=(42, 43))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cache-root', type=Path, default=audit.base.ROOT / 'csi_cache')
    parser.add_argument('--dataset-root', type=Path, default=audit.base.ROOT.parents[1] / 'my_dataset')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists')
    args.room = 'E02'
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    manifest_path = Path(__file__).with_name(f'real_motion_E02_{args.seed}.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    groups = manifest['groups']
    frames = manifest['frames']
    if any(audit.base.room_of(s) == 'E02' for s in groups['train']):
        raise ValueError('held room in training split')
    datasets, factors, errors = {}, {}, {}
    for name, subjects in groups.items():
        indices = np.asarray(frames[name])
        data = datasets[name] = audit.base.load_split(args, subjects, indices)
        factors[name], errors[name] = load_factors(args, data, indices)
        print(f'{args.seed} {name}: {len(data[2])} clips, max cache discrepancy {errors[name]:.6f}', flush=True)
    train = factors['train'].reshape(-1, 2).astype(np.float64)
    mean = train.mean(0)
    std = np.maximum(train.std(0), 1e-6)
    metadata = {name: np.clip((values - mean) / std, -12, 12).astype(np.float32)
                for name, values in factors.items()}
    report = dict(seed=args.seed, held_room=args.room, groups=groups, frames=frames,
                  epochs=audit.EPOCHS, batch=audit.BATCH, torch=str(torch.__version__), device=args.device,
                  fit_mean=mean.tolist(), fit_std=std.tolist(), max_cache_error=errors, arms={})
    for arm in ('normalized', 'aligned_scale', 'shifted_scale'):
        current = {name: pack(data, None if arm == 'normalized' else
                              np.roll(metadata[name], metadata[name].shape[1] // 3, axis=1)
                              if arm == 'shifted_scale' else metadata[name])
                   for name, data in datasets.items()}
        record = report['arms'][arm] = audit.fit(args, current, 'aligned', build_model=ScaleEncoder)
        print(arm, {p: round(m['skill_pct'], 3) for p,m in record['partitions'].items()}, flush=True)
        del current
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(args.out)


if __name__ == '__main__':
    main()
