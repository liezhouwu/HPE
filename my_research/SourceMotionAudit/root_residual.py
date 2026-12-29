'''Source-only test of a nonlinear root-residual readout from GraphPose-Fi embeddings.'''

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from graph_audit import load_graph, graph
from run import FRAMES, ROOMS, ROOT, score

DEVICE = torch.device('cuda')


class ResidualMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(),
                                 nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 3))

    def forward(self, x):
        return self.net(x)


@torch.inference_mode()
def extract(model, subjects):
    ds = graph.MMFiFrames(ROOT.parents[1] / 'my_dataset', ROOT / 'csi_cache', subjects, labels=True)
    ids, features, predictions, truths = [], [], [], []
    for i, (room, subject, action) in enumerate(ds.sequences):
        batch, targets = zip(*(ds[i * ds.frame_count + f] for f in FRAMES))
        x = torch.from_numpy(np.stack(batch)).to(DEVICE)
        ps, zs = [], []
        for b in x.split(32):
            p, z = model(b.unsqueeze(-1))
            ps.append(p.cpu().numpy().astype(np.float64))
            zs.append(z.cpu().numpy().astype(np.float64))
        p, z = np.concatenate(ps), np.concatenate(zs)
        c = p.mean(axis=1)
        base = c.mean(axis=0)
        d = c - base
        f = np.concatenate((z.mean(axis=(0, 1)), base, d.std(axis=0),
                            np.asarray([np.linalg.norm(d, axis=-1).mean()])), axis=-1).reshape(-1)
        # z.mean(axis=(0,1)) is 256-D; no frame axis remains after this line.
        if f.ndim != 1 or f.size < 4:
            raise ValueError(f'unexpected root feature shape {f.shape}')
        ids.append((room, subject, action)); features.append(f); predictions.append(p)
        truths.append(np.asarray(targets, dtype=np.float64))
        if (i + 1) % 162 == 0:
            print(f'extracted {i + 1}/{len(ds.sequences)} clips', flush=True)
    return np.asarray(ids), np.stack(features), np.stack(predictions), np.stack(truths)


def evaluate(ids, features, predictions, truths, held_room, train_subjects):
    test = (ids[:, 0] == held_room) & ~np.asarray([s in train_subjects for s in ids[:, 1]])
    fit = ~test & np.asarray([s in train_subjects for s in ids[:, 1]])
    if not test.any() or not fit.any():
        raise ValueError('empty root-residual split')
    mean = features[fit].mean(0); scale = features[fit].std(0).clip(min=1e-6)
    x_fit = torch.as_tensor((features[fit] - mean) / scale, device=DEVICE, dtype=torch.float32)
    x_test = torch.as_tensor((features[test] - mean) / scale, device=DEVICE, dtype=torch.float32)
    pred_c = predictions.mean(axis=2)
    target = truths.mean(axis=2)
    residual = target[fit].mean(axis=1) - pred_c[fit].mean(axis=1)
    model = ResidualMLP(features.shape[-1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    y_fit = torch.as_tensor(residual, device=DEVICE, dtype=torch.float32)
    # One feature vector per recording; train at recording granularity rather
    # than accidentally treating the 50 sampled frames as independent rows.
    x_fit_record = x_fit
    for _ in range(80):
        order = torch.randperm(len(x_fit_record), device=DEVICE)
        for part in order.split(128):
            loss = (model(x_fit_record[part]) - y_fit[part]).square().mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.inference_mode():
        correction = model(x_test).cpu().numpy()
    p = predictions[test]; y = truths[test]
    c = p.mean(axis=2); base = c.mean(axis=1, keepdims=True); shape = p - c[:, :, None, :]
    source_mean = residual.mean(axis=0)
    methods = {'original': p, 'constant_centroid': shape + base[:, :, None, :],
               'source_constant_residual': shape + (base + source_mean)[:, :, None, :],
               'learned_residual': shape + (base + correction[:, None, :])[:, :, None, :]}
    scores = {}
    for name, value in methods.items():
        scores[name] = score(value.reshape(-1, 17, 3), y.reshape(-1, 17, 3))
    return dict(held_room=held_room, fit_clips=int(fit.sum()), test_clips=int(test.sum()),
                fit_subjects=sorted(set(ids[fit, 1])), test_subjects=sorted(set(ids[test, 1])),
                scores={k: {'mpjpe_mm': v['mpjpe_mm'], 'pa_mpjpe_mm': v['pa_mpjpe_mm']} for k, v in scores.items()},
                correction_rms_mm=float(np.linalg.norm(correction, axis=-1).mean() * 1000),
                residual_rms_mm=float(np.linalg.norm(residual, axis=-1).mean() * 1000))


def main():
    parser = __import__('argparse').ArgumentParser()
    parser.add_argument('--seed', type=int, choices=(42, 43, 44), default=42)
    args = parser.parse_args()
    model, val, info = load_graph(args.seed, DEVICE)
    manifest = json.loads((ROOT / info['manifest']).read_text(encoding='utf-8'))
    subjects = tuple(manifest['train_subjects'] + manifest['validation_subjects'])
    ids, features, predictions, truths = extract(model, subjects)
    train_subjects = set(manifest['train_subjects'])
    result = dict(seed=args.seed, checkpoint=info, folds={})
    for room in ROOMS:
        result['folds'][room] = evaluate(ids, features, predictions, truths, room, train_subjects)
        print(room, result['folds'][room]['scores'], flush=True)
    Path(__file__).with_name(f'root_residual_{args.seed}.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
