"""Distill a real-CSI centroid-motion positive control without target access."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from graph_audit import FRAMES, ROOMS, SHIFTS, graph, load_graph
from my_method.ClipMomentPose.screen import ClipMomentPose, base

CHECKPOINT_EPOCHS = (10, 20)
BATCH = 128
ARMS = ('teacher', 'teacher_shift', 'true')


def centered(x):
    return x - x.mean(1, keepdim=True)


@torch.inference_mode()
def teacher_motion(model, x):
    pred = torch.cat([graph.forward(model, csi.float(), x.device).mean(-2)
                      for csi in x.flatten(0, 1).split(32)])
    return centered(pred.reshape(*x.shape[:2], 3))


@torch.inference_mode()
def predict(model, x):
    model.eval()
    pred = torch.cat([model(batch.float()) for batch in x.flatten(0, 1).split(BATCH)])
    return pred.reshape(*x.shape[:2], 3)


def metric(p, y):
    p, y = centered(p.double()), centered(y.double())

    def energy(x):
        return x.square().sum(-1).mean().item()

    unit = energy(y)
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError('calibration target must contain finite nonzero dynamic energy')
    error = energy(p-y)
    wrong = sum(energy(p.roll(shift, dims=1)-y) for shift in SHIFTS) / len(SHIFTS)
    return dict(skill_pct=100*(1-error/unit), alignment_pp=100*(wrong-error)/unit,
                rms_ratio_pct=100*(energy(p)/unit)**0.5, target_rms_mm=1000*unit**0.5)


def summarize(p, teacher, truth, keys):
    subjects = np.array([subject for _, subject, _ in keys])
    rooms = np.array([room for room, _, _ in keys])

    def score(mask):
        subset = torch.as_tensor(mask, device=p.device)
        return dict(teacher=metric(p[subset], teacher[subset]), true=metric(p[subset], truth[subset]))

    return dict(pooled=score(np.ones(len(keys), dtype=bool)),
                by_room={r: score(rooms == r) for r in ROOMS if r in rooms},
                by_subject={s: score(subjects == s) for s in sorted(set(subjects))})


def fit_student(seed, fit_data, val_data, arm, train_teacher, val_teacher):
    base.seed_everything(seed)
    train_x, train_pose, train_keys = fit_data
    val_x, val_pose, val_keys = val_data
    train_truth, val_truth = [centered(poses.mean(-2)) for poses in (train_pose, val_pose)]
    target = train_teacher
    if arm == 'teacher_shift':
        rng = np.random.default_rng(seed+100_000)
        offset = rng.integers(1, train_x.shape[1], size=(len(train_x), 1))
        index = (np.arange(train_x.shape[1])[None] + offset) % train_x.shape[1]
        index = torch.as_tensor(index, device=train_x.device)
        target = train_teacher.gather(1, index[..., None].expand_as(train_teacher))
    elif arm == 'true':
        target = train_truth
    x, y = train_x.flatten(0, 1), target.flatten(0, 1)
    model = nn.Sequential(ClipMomentPose().encoder, nn.Linear(192, 3)).to(train_x.device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    generator = torch.Generator(device=train_x.device).manual_seed(seed)
    # Normalize both teacher arms equally to compare supervision alignment only.
    scale = (y.square().sum(-1).mean()).sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError('invalid target scale')
    result = dict(parameters=sum(p.numel() for p in model.parameters()), epochs={})
    for epoch in range(1, max(CHECKPOINT_EPOCHS)+1):
        model.train()
        for idx in torch.randperm(len(x), generator=generator, device=x.device).split(BATCH):
            optim.zero_grad(set_to_none=True)
            loss = (model(x[idx].float())-y[idx]/scale).square().mean()
            loss.backward()
            optim.step()
        if epoch in CHECKPOINT_EPOCHS:
            entry = dict(fit=summarize(predict(model, train_x)*scale, train_teacher, train_truth, train_keys),
                         val=summarize(predict(model, val_x)*scale, val_teacher, val_truth, val_keys))
            print(seed, arm, epoch, entry['val']['pooled'], flush=True)
            result['epochs'][str(epoch)] = entry
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True, choices=(42, 43))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--cache-root', type=Path, default=base.ROOT / 'csi_cache')
    parser.add_argument('--dataset-root', type=Path, default=base.ROOT.parents[1] / 'my_dataset')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    teacher, val_subjects, metadata = load_graph(args.seed, torch.device(args.device))
    fit_subjects, p3_val = base.source_split(args.seed)
    if set(val_subjects) != set(p3_val):
        raise ValueError('teacher and student use different P3 splits')
    fit_subjects = tuple(s for room in ROOMS for s in sorted(
        s for s in fit_subjects if base.room_of(s) == room)[:2])
    if len(fit_subjects) != 6 or set(fit_subjects) & set(val_subjects):
        raise ValueError('invalid student split')
    fit_data = base.load_split(args, fit_subjects, np.asarray(FRAMES))
    val_data = base.load_split(args, val_subjects, np.asarray(FRAMES))
    train_teacher = teacher_motion(teacher, fit_data[0])
    val_teacher = teacher_motion(teacher, val_data[0])
    del teacher
    report = dict(seed=args.seed, fit_subjects=fit_subjects, val_subjects=val_subjects,
                  frames=FRAMES, teacher_archive=metadata, batch=BATCH, arms={},
                  teacher_score=summarize(val_teacher, val_teacher,
                                          centered(val_data[1].mean(-2)), val_data[2]))
    print(args.seed, 'frozen teacher', report['teacher_score']['pooled'], flush=True)
    for arm in ARMS:
        report['arms'][arm] = fit_student(args.seed, fit_data, val_data, arm, train_teacher, val_teacher)
        tmp = args.out.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        tmp.replace(args.out)


if __name__ == '__main__':
    main()
