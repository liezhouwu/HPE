'''Fit signed pose motion from single-frame source CSI; separate fitting and transfer.'''

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from my_method.SharedReferencePose import screen as base


TRAIN = np.arange(0, 288, 4)
INTERLEAVED = TRAIN + 2
EPOCHS = 20
BATCH = 64


class MotionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, (5, 3), stride=(2, 1), padding=(2, 1)),
            nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=2, padding=1),
            nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv2d(96, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 2)), nn.Flatten(),
            nn.Linear(2048, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 51),
        )

    def forward(self, x):
        p = self.net(x).reshape(-1, 17, 3)
        return p - p.mean(dim=1, keepdim=True)


def target(p):
    p = p - p.mean(dim=2, keepdim=True)
    return p - p.mean(dim=1, keepdim=True)


def metrics(pred, y):
    pred, y = base.center(pred.astype(np.float64), 1), y.astype(np.float64)
    zero = np.square(y).sum(-1).mean()
    fit = np.square(pred-y).sum(-1).mean()
    shifted = np.mean([np.square(np.roll(pred, k, axis=1)-y).sum(-1).mean()
                       for k in (7, 17, 29, 41)])
    return dict(skill_pct=float(100*(zero-fit)/zero), alignment_pct=float(100*(shifted-fit)/zero),
                target_rms_mm=float(1000*np.sqrt(zero)), residual_rms_mm=float(1000*np.sqrt(fit)))


@torch.inference_mode()
def predict(model, data):
    x, y, _ = data
    model.eval()
    p = torch.cat([model(b.float()) for b in x.flatten(0, 1).split(BATCH)])
    return p.reshape_as(y).cpu().numpy(), target(y).cpu().numpy()


def score(model, data):
    p, y = predict(model, data)
    subjects = np.array([s for _, s, _ in data[2]])
    return dict(**metrics(p, y), by_subject={s: metrics(p[subjects == s], y[subjects == s])
                                            for s in sorted(set(subjects))})


def fit(args, data, arm, build_model=MotionEncoder):
    base.seed_everything(args.seed)
    model = build_model().to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y, _ = data['train']
    y = target(y)
    if arm == 'shuffled':
        # Independent clip-specific permutations preserve the static pose and dynamic marginal.
        rng = np.random.default_rng(args.seed)
        permutations = torch.from_numpy(np.stack([rng.permutation(y.shape[1]) for _ in y])).to(y.device)
        y = y.gather(1, permutations[..., None, None].expand_as(y))
    original_shape = y.shape
    x, y = x.flatten(0, 1), y.flatten(0, 1)
    rng = torch.Generator(device=x.device).manual_seed(args.seed)
    history = []
    for epoch in range(1, EPOCHS+1):
        model.train()
        total = torch.zeros((), device=x.device)
        for idx in torch.randperm(len(x), device=x.device, generator=rng).split(BATCH):
            optim.zero_grad(set_to_none=True)
            loss = (model(x[idx].float())-y[idx]).square().sum(-1).mean()
            loss.backward()
            optim.step()
            total += loss.detach() * len(idx)
        train_rms = 1000*(total.item()/len(x))**0.5
        if not np.isfinite(train_rms):
            raise FloatingPointError(f'non-finite training error at epoch {epoch}')
        history.append(dict(epoch=epoch, train_rms_mm=train_rms))
        if epoch in (1, 5, 10, 15, EPOCHS):
            print(f'seed={args.seed} room={args.room} {arm} {epoch}/{EPOCHS}: {train_rms:.2f} mm', flush=True)
    result = {name: score(model, d) for name, d in data.items()}
    p, _ = predict(model, data['train'])
    return dict(partitions=result, training_label_fit=metrics(p, y.reshape(original_shape).cpu().numpy()),
                parameters=sum(v.numel() for v in model.parameters()), history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=(42, 43))
    parser.add_argument('--room', required=True, choices=base.ROOMS)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cache-root', type=Path, default=base.ROOT / 'csi_cache')
    parser.add_argument('--dataset-root', type=Path, default=base.ROOT.parents[1] / 'my_dataset')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    split = base.split_fold(args.seed, args.room)
    fit_subjects = tuple(s for r in base.ROOMS if r != args.room
                         for s in tuple(s for s in split['fit'] if base.room_of(s) == r)[:2])
    if len(fit_subjects) != 4 or set(fit_subjects) & (set(split['select']) | set(split['held'])):
        raise ValueError('expected four fit subjects disjoint from both validation partitions')
    groups = dict(train=fit_subjects, interleaved=fit_subjects,
                  seen_room_new_person=split['select'], held_room=split['held'])
    frames = dict(train=TRAIN, interleaved=INTERLEAVED,
                  seen_room_new_person=base.EVAL_FRAMES, held_room=base.EVAL_FRAMES)
    data = {k: base.load_split(args, v, frames[k]) for k,v in groups.items()}
    report = dict(seed=args.seed, held_room=args.room, groups=groups, frames={k:v.tolist() for k,v in frames.items()},
                  epochs=EPOCHS, batch=BATCH, torch=str(torch.__version__), device=args.device, arms={})
    for arm in ('aligned', 'shuffled'):
        report['arms'][arm] = fit(args, data, arm)
        print({k: round(v['skill_pct'], 3) for k,v in report['arms'][arm]['partitions'].items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(args.out)


if __name__ == '__main__':
    main()
