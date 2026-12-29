'''Frozen GraphPose-Fi diagnostic: learn a source-only gate for centroid dynamics.'''

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from graph_audit import load_graph, graph
from run import FRAMES, ROOMS, ROOT, score

DEVICE = torch.device('cuda')
EPOCHS = 20
LR = 2e-3


class Gate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64), nn.GELU(),
                                 nn.Linear(64, 1), nn.Sigmoid())

    def forward(self, x):
        return self.net(x).squeeze(-1)


def oracle_gain(pred, truth):
    # Clip-wise target for centroid residual: what fraction of the model's
    # predicted time-varying centroid should be retained?
    base = pred.mean(axis=0)
    d = pred - base
    y = truth - base
    return np.clip(np.sum(d*y, axis=(-1, -2)) / np.maximum(np.sum(d*d, axis=(-1, -2)), 1e-12), 0, 1)


@torch.inference_mode()
def extract(model, subjects):
    ds = graph.MMFiFrames(ROOT.parents[1] / 'my_dataset', ROOT / 'csi_cache', subjects, labels=True)
    ids, feats, preds, truth = [], [], [], []
    for i, (room, subject, action) in enumerate(ds.sequences):
        batch, targets = zip(*(ds[i*ds.frame_count + f] for f in FRAMES))
        x = torch.from_numpy(np.stack(batch)).to(DEVICE)
        outputs, embeddings = [], []
        for b in x.split(32):
            # The shared forward helper intentionally returns only pose; this
            # diagnostic needs the model's pre-graph embedding as well.
            p, z = model(b.to(DEVICE).unsqueeze(-1))
            outputs.append(p.cpu().numpy().astype(np.float64))
            embeddings.append(z.cpu().numpy().astype(np.float64))
        p = np.concatenate(outputs)
        z = np.concatenate(embeddings)
        # Global per-frame embedding plus the predicted centroid and dynamic magnitude.
        c = p.mean(axis=1)
        base = c.mean(axis=0)
        d = c - base
        f = np.concatenate((z.mean(axis=1), c, d, np.linalg.norm(d, axis=-1, keepdims=True)), axis=-1)
        ids.append((room, subject, action))
        feats.append(f)
        preds.append(p)
        truth.append(np.asarray(targets, dtype=np.float64))
        if (i + 1) % 162 == 0:
            print(f'extracted {i + 1}/{len(ds.sequences)} clips', flush=True)
    return np.asarray(ids), np.stack(feats), np.stack(preds), np.stack(truth)


def normalize(x, fit):
    mean = x[fit].reshape(-1, x.shape[-1]).mean(0)
    scale = x[fit].reshape(-1, x.shape[-1]).std(0)
    return (x - mean) / np.maximum(scale, 1e-6), mean, scale


def score_gate(ids, features, pred, truth, train_mask, test_mask, seed):
    x, mean, scale = normalize(features, train_mask)
    model = Gate(x.shape[-1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    tx = torch.as_tensor(x[train_mask].reshape(-1, x.shape[-1]), device=DEVICE, dtype=torch.float32)
    target = torch.as_tensor(np.concatenate([oracle_gain(p, y) for p, y in zip(pred[train_mask], truth[train_mask])]),
                             device=DEVICE, dtype=torch.float32)
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(tx), device=DEVICE)
        for part in order.split(2048):
            loss = (model(tx[part]) - target[part]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        gate = model(torch.as_tensor(x[test_mask].reshape(-1, x.shape[-1]), device=DEVICE,
                                     dtype=torch.float32)).cpu().numpy().reshape(test_mask.sum(), -1)
    p, y = pred[test_mask], truth[test_mask]
    c = p.mean(axis=2)
    base = c.mean(axis=1, keepdims=True)
    dynamic = c - base
    shape = p - c[:, :, None, :]
    gated = shape + (base + gate[..., None] * dynamic)[:, :, None, :]
    global_target = np.concatenate([oracle_gain(a, b) for a, b in zip(pred[train_mask], truth[train_mask])])
    fixed = float(global_target.mean())
    methods = {'original': p, 'constant_centroid': shape + base[:, :, None, :],
               'fixed_source_gain': shape + (base + fixed * dynamic)[:, :, None, :], 'learned_gate': gated}
    # Oracle only documents remaining headroom and must not be treated as a method.
    oracle = np.concatenate([oracle_gain(a, b) for a, b in zip(p, y)]).reshape(len(p), -1)
    oracle_pose = shape + (base + oracle[..., None] * dynamic)[:, :, None, :]
    methods['oracle_frame_gate_diagnostic'] = oracle_pose

    def evaluate(mask):
        mask = np.asarray(mask, dtype=bool)
        if not np.any(mask):
            return None
        result = {}
        for name, value in methods.items():
            metrics = score(value[mask].reshape(-1, 17, 3), y[mask].reshape(-1, 17, 3))
            mp, pa = metrics['mpjpe_mm'], metrics['pa_mpjpe_mm']
            result[name] = dict(mpjpe_mm=float(mp), pa_mpjpe_mm=float(pa))
        return result

    return dict(train_subjects=sorted(set(ids[train_mask, 1])), test_subjects=sorted(set(ids[test_mask, 1])),
                clips=int(test_mask.sum()), fixed_source_gain=fixed, gate_mean=float(gate.mean()),
                gate_std=float(gate.std()), gate_source_oracle_corr=float(np.corrcoef(
                    gate.reshape(-1), np.concatenate([oracle_gain(a, b) for a, b in zip(p, y)]))[0, 1]),
                pooled=evaluate(np.ones(len(y), dtype=bool)),
                by_room={r: evaluate(np.asarray(ids[test_mask, 0]) == r) for r in ROOMS})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, choices=(42, 43, 44), default=42)
    args = parser.parse_args()
    model, val, info = load_graph(args.seed, DEVICE)
    manifest = json.loads((ROOT / info['manifest']).read_text(encoding='utf-8'))
    subjects = tuple(manifest['train_subjects'] + manifest['validation_subjects'])
    ids, features, pred, truth = extract(model, subjects)
    train_subjects = set(manifest['train_subjects'])
    results = {}
    for room in ROOMS:
        # Only use source-training subjects and source validation subjects in the other rooms
        # to fit the gate. The held-out room's validation subjects are never used to fit it.
        test = (ids[:, 0] == room) & np.asarray([s in val for s in ids[:, 1]])
        fit = ~test & np.asarray([s in train_subjects or s in val for s in ids[:, 1]])
        results[room] = score_gate(ids, features, pred, truth, fit, test, args.seed)
    info['confidence_gate'] = results
    out = Path(__file__).with_name(f'confidence_gate_{args.seed}.json')
    out.write_text(json.dumps(info, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for r, result in results.items():
        print(r, result['pooled'], flush=True)


if __name__ == '__main__':
    main()
