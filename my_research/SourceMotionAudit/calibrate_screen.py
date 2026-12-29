'''Calibrate the end-to-end source screen and contrast supervision timing.'''

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from my_method.SharedReferencePose import screen as base


def centered(x):
    return x - x.mean(dim=-2, keepdim=True)


def paired_loss(p, y, dy, arm):
    absolute = (p-y).norm(dim=-1).mean()
    dp = centered(p[:, 1] - p[:, 0])
    return absolute if arm == 'frame' else absolute + (dp-dy).norm(dim=-1).mean()


def synthetic_control(data, seed, stamp):
    # Draw the carrier independently of CSI and real pose, separately for each split.
    csi, y, keys = data
    generator = torch.Generator().manual_seed(seed)
    phase = torch.rand(len(keys), 1, generator=generator) * (2*torch.pi)
    time = torch.linspace(0, 4*torch.pi, csi.shape[1])
    carrier = (phase + time).sin().to(csi.device)
    pattern = torch.zeros_like(y[0, 0])
    pattern[1:9, 0] = 0.10
    pattern[9:, 0] = -0.10
    target = carrier[..., None, None] * pattern
    if stamp:
        csi = csi.clone()
        csi[:, :, 0, :18, :] = ((carrier + 1) / 2)[..., None, None]
        csi[:, :, 0, 18:36, :] = ((1-carrier) / 2)[..., None, None]
    return csi, target, keys


def fit(seed, data, select, arm):
    base.seed_everything(seed)
    x, y, _ = data
    pairs = y.reshape(len(y), -1, 2, 17, 3)
    true_dy = centered(pairs[:, :, 1] - pairs[:, :, 0])
    if arm == 'shift':
        true_dy = true_dy.roll(5, dims=1)
    dy = true_dy.flatten(0, 1)
    x, y = (v.reshape(-1, 2, *v.shape[2:]) for v in (x, y))
    model = base.SharedReferencePose('plain').to(x.device)
    model.mean_pose.copy_(y.mean((0, 1)))
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    history, best, best_value, best_epoch = [], None, float('inf'), 0
    for epoch in range(1, base.EPOCHS + 1):
        model.train()
        train = torch.zeros((), device=x.device)
        for idx in torch.randperm(len(x), device=x.device, generator=rng).split(base.BATCH//2):
            optim.zero_grad(set_to_none=True)
            p = model(x[idx].flatten(0, 1).float()).reshape_as(y[idx])
            loss = paired_loss(p, y[idx], dy[idx], arm)
            loss.backward()
            optim.step()
            train += (p.detach()-y[idx]).norm(dim=-1).mean() * len(idx)
        val = ((base.predict(model, select)-select[1]).norm(dim=-1).mean()*1000).item()
        train_mm = (train * (1000/len(x))).item()
        if not np.isfinite([train_mm, val]).all():
            raise FloatingPointError(f'non-finite metrics at epoch {epoch}')
        if val < best_value:
            best = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_value, best_epoch = val, epoch
        history.append(dict(epoch=epoch, train_mm=train_mm, select_mm=val))
    return model, best, dict(best_epoch=best_epoch, history=history)


def run_arm(seed, data, arm):
    fit_data, select, held = data
    model, best, result = fit(seed, fit_data, select, arm)
    result['parameters'] = sum(v.numel() for v in model.parameters())
    result['final_train'] = score(model, fit_data, short=True)
    result['final_select'] = score(model, select)
    model.load_state_dict(best)
    result['selected_fit'] = score(model, fit_data, short=True)
    result['selected_select'] = score(model, select)
    result['held'] = score(model, held)
    pred, truth = prediction(model, held)
    result['held_by_subject'] = {}
    for subject in sorted({s for _,s,_ in held[2]}):
        mask = [s == subject for _,s,_ in held[2]]
        result['held_by_subject'][subject] = base.metrics(pred[mask], truth[mask])
    return result


def prediction(model, dataset):
    return base.predict(model, dataset).cpu().numpy(), dataset[1].cpu().numpy()


def score(model, dataset, short=False):
    p, y = prediction(model, dataset)
    if short:  # Avoid repeated Procrustes fits on train while retaining geometry diagnostics.
        pc = base.center(base.center(p, 2), 1)
        yc = base.center(base.center(y, 2), 1)
        baseline = np.square(yc).sum(-1).mean()
        return dict(articulation_skill_pct=float(100*(1-np.square(pc-yc).sum(-1).mean()/baseline)),
                    mpjpe_mm=float(1000*np.linalg.norm(p-y, axis=-1).mean()))
    return base.metrics(p, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', choices=(42, 43), type=int, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cache-root', type=Path, default=base.ROOT / 'csi_cache')
    parser.add_argument('--dataset-root', type=Path, default=base.ROOT.parents[1] / 'my_dataset')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    if args.out.exists():
        parser.error('output exists; use a different path')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    report = dict(seed=args.seed, train_frames=base.TRAIN_FRAMES.tolist(), epochs=base.EPOCHS,
                  device=args.device, torch=str(torch.__version__), batch=base.BATCH,
                  eval_frames=base.EVAL_FRAMES.tolist(), folds={})
    for room_num, room in enumerate(base.ROOMS):
        groups = base.split_fold(args.seed, room)
        data = [base.load_split(args, subjects, frames) for subjects, frames in zip(
            groups.values(), (base.TRAIN_FRAMES, base.EVAL_FRAMES, base.EVAL_FRAMES))]
        fold = report['folds'][room] = dict(subjects=groups)
        for stamp in (True, False):
            control = [synthetic_control(d, 100*args.seed+10*room_num+i, stamp)
                       for i,d in enumerate(data)]
            name = 'synthetic_present' if stamp else 'synthetic_absent'
            fold[name] = run_arm(args.seed, control, 'frame')
            del control
            print(args.seed, room, name, fold[name]['held'], flush=True)
        for arm in ('frame', 'aligned', 'shift'):
            fold[arm] = run_arm(args.seed, data, arm)
            print(args.seed, room, arm, fold[arm]['held'], flush=True)
        del data
        temp = args.out.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        temp.replace(args.out)


if __name__ == '__main__':
    main()
