'''Source-only intervention on exact branch contributions to absolute MPJPE.'''

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from my_method.MatchedMomentPose import screen as ref


base = ref.base


def merge(gp, gq, protect):
    pp, qq, pq = gp.dot(gp), gq.dot(gq), gp.dot(gq)
    total = gp + gq
    if protect:
        projected = total - pq.clamp(max=0) / qq.clamp_min(1e-20) * gq
        total = projected * (total.norm() / projected.norm().clamp_min(1e-10))
    return total, torch.stack((pq / (pp*qq).sqrt().clamp_min(1e-20), pp.sqrt(), qq.sqrt(),
                               (pq < 0).float(), (pq + qq < 0).float()))


def step(model, x, y, opt, protect):
    stem = tuple(model.stem.parameters())
    ph = tuple(model.position.parameters())
    qh = tuple(model.configuration.parameters())
    f = model.stem(x)
    p = model.position(f)[:, None]
    q = model.configuration(f).reshape(-1, 17, 3)
    q = q - q.mean(1, keepdim=True)
    loss = (model.mean_pose + p + q - y).norm(dim=-1).mean()
    dp, dq = torch.autograd.grad(loss, (p, q))
    pg = torch.autograd.grad(p, stem + ph, dp, retain_graph=True)
    qg = torch.autograd.grad(q, stem + qh, dq)
    gp, gq = [torch.cat([v.reshape(-1) for v in g[:len(stem)]]) for g in (pg, qg)]
    gradient, info = merge(gp, gq, protect)
    for param, grad in zip(stem, gradient.split([v.numel() for v in stem])):
        param.grad = grad.reshape_as(param)
    for param, grad in zip(ph + qh, pg[len(stem):] + qg[len(stem):]):
        param.grad = grad
    opt.step()
    return torch.cat((loss.detach().reshape(1), info))


def summarize(data):
    return dict(zip(('train_mm', 'cosine', 'position_l2', 'shape_l2', 'conflict_fraction',
                     'shape_ascending_fraction'), data.mean(0).tolist()))


def fit(seed, train, select, schedule, arm):
    base.seed_everything(seed)
    x, y = [v.flatten(0, 1) for v in train[:2]]
    model = ref.MatchedMomentPose().to(x.device)
    model.mean_pose.copy_(y.mean(0))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history, best, best_val = [], None, float('inf')
    for epoch, batches in enumerate(schedule, 1):
        model.train()
        stats = []
        for indices, _ in batches:
            opt.zero_grad(set_to_none=True)
            indices = torch.as_tensor(indices, device=x.device)
            stats.append(step(model, x[indices].float(), y[indices], opt, arm == 'protect_shape'))
        val = 1000*(base.predict(model, select)-select[1]).norm(dim=-1).mean().item()
        summary = summarize(torch.stack(stats))
        summary['train_mm'] *= 1000
        if not np.isfinite([val, *summary.values()]).all():
            raise ValueError('nonfinite result')
        history.append(dict(epoch=epoch, select_mm=val, **summary))
        if val < best_val:
            best = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
            best_val, best_epoch = val, epoch
    model.load_state_dict(best)
    return model, dict(parameters=sum(p.numel() for p in model.parameters()),
                       selected_epoch=best_epoch, history=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(42, 43), required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, default=base.ROOT / 'csi_cache')
    parser.add_argument('--dataset-root', type=Path, default=base.ROOT.parents[1] / 'my_dataset')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    report = dict(seed=args.seed, device=args.device, torch=str(torch.__version__), epochs=ref.EPOCHS,
                  batch=2*ref.HALF, train_frames=base.TRAIN_FRAMES.tolist(),
                  eval_frames=base.EVAL_FRAMES.tolist(), folds={})
    for held in base.ROOMS:
        groups = base.split_fold(args.seed, held)
        train = base.load_split(args, groups['fit'], base.TRAIN_FRAMES)
        select = base.load_split(args, groups['select'], base.EVAL_FRAMES)
        test = base.load_split(args, groups['held'], base.EVAL_FRAMES)
        schedule, _ = ref.make_schedule(train, args.seed)
        fold = report['folds'][held] = dict(groups=groups, steps_per_epoch=len(schedule[0]), arms={})
        for arm in ('ordinary', 'protect_shape'):
            model, info = fit(args.seed, train, select, schedule, arm)
            for name, data in [('select', select), ('held', test)]:
                y = data[1].cpu().numpy()
                p = base.predict(model, data).cpu().numpy()
                subjects = np.array([s for _,s,_ in data[2]])
                info[name] = base.metrics(p, y)
                if name == 'held':
                    info['held_by_subject'] = {s: base.metrics(p[subjects == s], y[subjects == s])
                                               for s in sorted(set(subjects))}
            fold['arms'][arm] = info
            print(args.seed, held, arm, info['held'], flush=True)
        tmp = args.out.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        tmp.replace(args.out)


if __name__ == '__main__':
    main()
