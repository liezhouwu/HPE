"""Source-only LORO training and calibration for H2c Part 2."""
import argparse
import json
import os
import random
import sys
from time import perf_counter

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(variable, '1')
sys.dont_write_bytecode = True

import numpy as np
import torch
from scipy.special import softmax, xlogy
from torch import nn
from torch.nn import functional as F

from build_short_window_spec import BENCH_ROOT, DATA_ROOT, GEMINI, OUT, PYTHON, KEYS, ROOMS, load_cache

sys.path.insert(0, str(GEMINI/'GeoProtoFreqTime'))
sys.path.insert(0, str(GEMINI/'V3_H2c_RouterAlignAudit'))
import audit_common as audit
from losses import geometry, loss_terms
from protocol import features as load_long
from train import BACKBONE, BATCH, EPOCHS, augment, configure

ROOM, PERSON, ACTION = KEYS.T
ROOM_ID = np.repeat(np.arange(3), 270)
LABEL = np.tile(np.arange(27), 30)
TEMPERATURES = (1., .5, .75, 1.5, 2., 3., 5., 8.)
HISTORIES = ('const_sentinel', 'ours_v2', 'SpecCNN-only', 'TF105-only')
LONG_DG = 'Arm1_Long128_LightDG'
SHORT = 'Arm2_Short32'
SHORT_DG = 'Arm2_Short32_LightDG'
FUSIONS = {
    'Arm1_Fused': (LONG_DG, 'TF105'),
    'Arm2_MultiScale_Fused': ('SpecCNN', SHORT, 'TF105'),
    'Arm2_MultiScale_LightDG_Fused': (LONG_DG, SHORT_DG, 'TF105'),
}
EXPERIMENTS = {name: (name,) for name in (LONG_DG, SHORT, SHORT_DG)} | FUSIONS
HIGH_ACTIONS = ('A19', 'A12', 'A10', 'A09', 'A27')


class CrossRoomMixStyle(BACKBONE.MixStyle):
    def forward(self, x, rooms=None):
        if not self.training or len(x) < 2:
            return x
        if rooms is None or rooms.shape != (len(x),):
            raise ValueError('Training requires one source room per recording')
        if random.random() >= self.p or not torch.any(rooms != rooms[0]):
            return x
        other = rooms[:, None] != rooms[None, :]
        partner = torch.rand(other.shape, device=x.device).masked_fill(~other, -1).argmax(1)
        mu = x.mean((2, 3), keepdim=True).detach()
        sd = (x.var((2, 3), correction=0, keepdim=True)+1e-6).sqrt().detach()
        concentration = x.new_full((len(x), 1, 1, 1), self.alpha)
        lam = torch.distributions.Beta(concentration, concentration).sample()
        return (x-mu)/sd * (lam*sd+(1-lam)*sd[partner]) + lam*mu+(1-lam)*mu[partner]


class MultiScaleFreqTimeNet(BACKBONE.FreqTimeNet):
    def __init__(self, dropout, light_dg):
        super().__init__(dropout, mix=True)
        if light_dg:
            # Replace the native style transforms at the original two sites.
            self.style = nn.ModuleList([CrossRoomMixStyle(), CrossRoomMixStyle()])

    def forward(self, x, rooms=None):
        if x.shape[2] == 24:
            return super().forward(x, rooms)
        if x.shape[2] != 16:
            raise ValueError(f'Expected 16 or 24 frequency bins, got {x.shape[2]}')
        freq_pos = F.interpolate(self.freq_pos, size=(16, 1), mode='bilinear', align_corners=False)
        x = self.style[0](self.stage1(self.stem(x) + freq_pos), rooms)
        x = self.style[1](self.stage2(x), rooms)
        # Preserve the shape of the native six-band readout and its parameters.
        # Equivalent to adaptive pooling with a deterministic CUDA backward.
        bins = x.shape[2]
        x = torch.cat([x[:, :, i*bins//6:((i+1)*bins+5)//6].mean(2, keepdim=True)
                       for i in range(6)], dim=2)
        weights = (self.band_score(x) + self.band_bias).softmax(dim=2)
        x = self.freq_project(x.flatten(1, 2)) + (weights * self.value(x)).sum(2)
        x = self.temporal(x)
        w = self.time_score(x).softmax(dim=2)
        mu = (x*w).sum(2)
        sd = (w*(x-mu.unsqueeze(2)).square()).sum(2).add(1e-6).sqrt()
        pyramid = [self.segment(s.mean(2)) for s in x.tensor_split(3, dim=2)]
        return self.head(torch.cat([mu, sd, *pyramid], dim=1))


def light_augment(x, rng):
    b, _, f, t = x.shape
    device = x.device

    def stripe(size, max_width):
        width = torch.randint(1, max_width+1, (b, 1), device=device, generator=rng)
        start = (torch.rand((b, 1), device=device, generator=rng)*(size-width+1)).long()
        coord = torch.arange(size, device=device)[None, :]
        return (coord >= start) & (coord < start+width)

    mask = stripe(f, 3)[:, None, :, None] | stripe(t, 5)[:, None, None, :]
    mask &= torch.rand((b, 1, 1, 1), device=device, generator=rng) < .5
    return torch.where(mask, x.mean(dim=(2, 3), keepdim=True), x)


def split(held_room):
    if held_room not in ROOMS:
        raise ValueError(held_room)
    source, held = np.flatnonzero(ROOM != held_room), np.flatnonzero(ROOM == held_room)
    assert len(source) == 540 and len(held) == 270
    assert not set(PERSON[source]).intersection(PERSON[held])
    inner = [(source[ROOM[source] == room], source[ROOM[source] != room])
             for room in ROOMS if room != held_room]
    for rows, validation in inner:
        assert not set(ROOM[rows]).intersection(ROOM[validation])
        assert not set(PERSON[rows]).intersection(PERSON[validation])
        np.testing.assert_array_equal(np.sort(np.r_[rows, validation]), source)
    return source, held, inner


def fit_predict(features, rows, query, geo, params, seed, epochs, device, dg, batch_limit):
    wd, dropout, weight = params
    random.seed(seed)
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    net = MultiScaleFreqTimeNet(dropout, dg).to(device, memory_format=torch.channels_last)
    training = features[rows]
    mu = training.mean((0, 3), dtype=np.float64)[..., None].astype(np.float32)
    sd = training.std((0, 3), dtype=np.float64)[..., None].clip(min=1e-6).astype(np.float32)

    def tensor(x):
        return torch.as_tensor(x, device=device)

    x, y, room = tensor((training-mu)/sd), tensor(LABEL[rows]), tensor(ROOM_ID[rows])
    q, const, rel, root, gt_rel, gt_yz = [tensor(np.asarray(a, dtype=np.float32)) for a in
        (geo.Q, geo.const_rel, geo.rel_bank, geo.root_bank_yz, geo.target_rel, geo.target_root_yz)]
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=wd)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    augmentation = light_augment if dg else augment
    net.train()
    for _ in range(epochs):
        batches = torch.randperm(len(rows), device=device, generator=rng).split(BATCH)
        for ids in batches[:batch_limit]:
            opt.zero_grad(set_to_none=True)
            z = net(augmentation(x[ids], rng).contiguous(memory_format=torch.channels_last), room[ids])
            c, r, p, _ = loss_terms(z, y[ids], q, const, rel, root, gt_rel[ids], gt_yz[ids])
            loss = c+weight*(10*r+5*p)
            loss.backward()
            opt.step()
        lr.step()
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite training loss')
    net.eval()
    with torch.inference_mode():
        x_query = tensor((features[query]-mu)/sd)
        result = np.concatenate([net(b.contiguous(memory_format=torch.channels_last)).cpu().numpy()
                                 for b in x_query.split(BATCH)]).astype(np.float64)
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite logits')
    return result


def train_fold(data, features, fold, room, seeds, epochs, device, batch_limit):
    source, held, inner = split(room)
    np.testing.assert_array_equal(source, fold['source'])
    np.testing.assert_array_equal(held, fold['held'])
    # These are the source-selected historical geo_proto_e2e choices.
    params = (.01, .4, 3. if room == 'E03' else 1.)
    gt = data['gt']
    inner_geo = [geometry(gt, rows) for rows, _ in inner]
    outer_geo = geometry(gt, source)
    inner_z = dict(fold['inner'])
    held_z = dict(fold['target'])
    for name, bandwidth, dg in ((LONG_DG, 'long', True), (SHORT, 'short', False), (SHORT_DG, 'short', True)):
        start = perf_counter()
        in_room = np.full((len(source), 27), np.nan)
        for (rows, validation), geo in zip(inner, inner_geo):
            members = [fit_predict(features[bandwidth], rows, validation, geo, params, seed,
                                   epochs, device, dg, batch_limit) for seed in seeds]
            in_room[np.searchsorted(source, validation)] = np.mean(members, axis=0)
        if not np.isfinite(in_room).all():
            raise ValueError('Incomplete source OOF')
        members = [fit_predict(features[bandwidth], source, held, outer_geo, params, seed,
                               epochs, device, dg, batch_limit) for seed in seeds]
        # Frozen TF105 / long logits already contain their historical branch temperatures.
        cnn_t = fold['cfg']['cnn']['T']
        inner_z[name] = in_room/cnn_t
        held_z[name] = np.mean(members, axis=0)/cnn_t
        print(f'{room} {name} finished inner/outer {epochs} epochs in {perf_counter()-start:.1f}s', flush=True)
    return inner_z, held_z, params


def candidate_weights(count):
    if count == 1:
        return [(1.,)]
    if count == 2:
        return [(i/4, (4-i)/4) for i in range(1, 4)]
    # Require all branches to contribute in the three-way fusion ablations.
    return [(i/8, j/8, (8-i-j)/8) for i in range(1, 7) for j in range(1, 8-i)]


def combine(branches, names, weights):
    return sum(w*branches[name] for name, w in zip(names, weights))


def route_pose(z, bank, rel_gamma, axis, rel_t):
    const_root, root_bank, const_rel, rel_bank = bank
    probability = softmax(z/rel_t, axis=1)

    def confidence(p):
        return np.clip(1+xlogy(p, p).sum(1)/np.log(27), 0, 1)

    w = (rel_gamma*confidence(probability))[:, None, None]
    pose_rel = 1000*((1-w)*const_rel+w*(probability @ rel_bank.reshape(27, 48)).reshape(-1, 16, 3))
    root = np.broadcast_to(const_root, (len(z), 3)).copy()
    for i, (temperature, gamma) in enumerate(axis):
        if gamma:
            q = softmax(z/temperature, axis=1)
            root[:, i] += gamma*confidence(q)*(q @ root_bank[:, i])
    pose = np.concatenate((root[:, None], root[:, None]+pose_rel), axis=1)
    return np.broadcast_to(pose[:, None], (len(z), 50, 17, 3)), probability


def calibration_groups(gt, source, room):
    history = audit.module(GEMINI/'FewShotRoomAnchorCalib/run_room_anchor_calib.py')
    helper = audit.module(GEMINI/'V3_H2b_DynResidual/h2b_common.py')
    _, _, inner = split(room)
    groups = []
    for rows, validation in inner:
        fit_mask = (rows//27)%10 < 8
        root = history.root_prototypes(gt[rows], fit_mask, PERSON[rows], ACTION[rows])
        rel = audit.relative_bank(gt, rows[fit_mask], helper.legacy_rel_median)
        target = gt[validation]
        groups.append((np.searchsorted(source, validation), (*root, *rel), target,
                       target[:, :, 1:]-target[:, :, :1]))
    return groups


def fit_router(inner, names, groups, rel_gamma, axis):
    def error(z, rel_t, root_axis, endpoint):
        totals = []
        for idx, bank, gt, gt_rel in groups:
            pred, _ = route_pose(z[idx], bank, rel_gamma, root_axis, rel_t)
            if endpoint == 'rel':
                pred_rel = pred[:, :1, 1:] - pred[:, :1, :1]
                value = np.linalg.norm(pred_rel-gt_rel, axis=-1).sum(-1).mean()/17
            else:
                value = np.square(pred[:, :, 0, endpoint]-gt[:, :, 0, endpoint]).mean()
            totals.append(value)
        return float(np.mean(totals))

    # Use the same source-selected weights for fixed and recalibrated temperatures.
    trials = [(error(combine(inner, names, w), 1., axis, 'rel'), w)
              for w in candidate_weights(len(names))]
    fixed_rel, weights = min(trials)
    z = combine(inner, names, weights)
    rel_t = min(TEMPERATURES, key=lambda t: error(z, t, axis, 'rel'))
    tuned_axis = list(axis)
    for k in (1, 2):
        def axis_trial(t):
            trial = list(axis)
            trial[k] = (t, axis[k][1])
            return error(z, 1., trial, k)
        tuned_axis[k] = (min(TEMPERATURES, key=axis_trial), axis[k][1])
    return dict(weights=dict(zip(names, weights)), rel_gamma=rel_gamma,
                fixed=dict(rel_t=1., axis=axis, source_rel_mm=fixed_rel),
                calibrated=dict(rel_t=rel_t, axis=tuned_axis,
                                source_rel_mm=error(z, rel_t, axis, 'rel')))


def packet(rows, z, fold, calibration, mode):
    cfg = calibration[mode]
    pose, p = route_pose(z, fold['bank'], calibration['rel_gamma'], cfg['axis'], cfg['rel_t'])
    return rows, pose, p, z


def score(packets, data):
    output = audit.collect([p[:3] for p in packets], data)
    action = {}
    for label in HIGH_ACTIONS:
        values = []
        for idx, pose, *_ in packets:
            keep = ACTION[idx] == label
            gt = data['gt'][idx[keep]]
            p = pose[keep]
            values.extend((np.linalg.norm((p-p[:, :, :1])-(gt-gt[:, :, :1]), axis=-1)).mean((1, 2)))
        action[label] = float(np.mean(values))
    output['by_action_rel_mm'] = action
    return output


def atomic(path, writer):
    if path.resolve() != path or OUT not in path.parents:
        raise ValueError(f'Unexpected output path {path}')
    temp = path.with_suffix(path.suffix+'.tmp')
    if temp.resolve() != temp:
        raise ValueError(f'Redirected temporary path {temp}')
    with temp.open('wb') as stream:
        writer(stream)
    temp.replace(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--device', default='cuda')
    cli.add_argument('--seeds', default='42,43,44')
    cli.add_argument('--epochs', type=int, default=EPOCHS)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    if args.smoke:
        seeds, epochs, batch_limit = (42,), 2, 4
    else:
        seeds, epochs, batch_limit = tuple(map(int, args.seeds.split(','))), args.epochs, None
    if epochs < 1 or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        cli.error('Require positive epochs and unique nonnegative seeds')
    device = torch.device(args.device)
    configure(device)
    np.testing.assert_array_equal(KEYS, audit.KEYS)
    data = audit.load()
    inputs = dict(long=load_long(), short=load_cache())
    folder = OUT/'smoke' if args.smoke else OUT
    if folder.resolve() != folder:
        raise ValueError(f'Redirected output directory {folder}')
    folder.mkdir(exist_ok=True)
    run_experiment(data, inputs, folder, args.smoke, seeds, epochs, device, batch_limit)


def run_experiment(data, inputs, folder, smoke, seeds, epochs, device, batch_limit):
    packets = {name: [] for name in HISTORIES}
    packets.update({f'{name}/{mode}': [] for name in EXPERIMENTS for mode in ('fixed', 'calibrated')})
    calibrations = {}
    params_by_room = {}
    for room in ROOMS:
        fold = data['folds'][room]
        held = fold['held']
        for name in HISTORIES:
            if name in data['frozen']:
                z = fold['target']['Fused'] if name == 'ours_v2' else None
                packets[name].append((held, data['frozen'][name][held], None if z is None else softmax(z, axis=1), z))
            else:
                branch = name.removesuffix('-only')
                z = fold['target'][branch]
                pose, p = audit.route(z, branch, fold)
                packets[name].append((held, pose, p, z))
        inner_z, held_z, params_by_room[room] = train_fold(data, inputs, fold, room, seeds, epochs, device, batch_limit)
        groups = calibration_groups(data['gt'], fold['source'], room)
        axis = [(a['T'], a['gamma']) for a in fold['axis']]
        calibrations[room] = {}
        for name, branches in EXPERIMENTS.items():
            gamma = fold['cfg']['fusion' if name in FUSIONS else 'cnn']['gamma0']
            cfg = fit_router(inner_z, branches, groups, gamma, axis)
            calibrations[room][name] = cfg
            z = combine(held_z, tuple(cfg['weights']), tuple(cfg['weights'].values()))
            for mode in ('fixed', 'calibrated'):
                packets[f'{name}/{mode}'].append(packet(held, z, fold, cfg, mode))
    finish(data, folder, smoke, seeds, epochs, device, batch_limit, packets, calibrations, params_by_room)


def finish(data, folder, smoke, seeds, epochs, device, batch_limit, packets, calibrations, params_by_room):
    from report_h2c_part2 import render_report

    scores = {name: score(p, data) for name, p in packets.items()}
    # Descriptive overall winner, used for the requested shuffle and downstream artifact.
    winner = min((f'{name}/calibrated' for name in FUSIONS),
                 key=lambda key: (scores[key]['overall']['abs_mpjpe_mm'], key))
    arm, mode = winner.split('/')
    random_shuffle = np.random.default_rng(42)
    control_packets = []
    for room, (rows, _, _, z) in zip(ROOMS, packets[winner]):
        # A common row permutation of all input branches commutes with independent
        # inference, linear logit fusion and the frozen pose router.
        shuffled = z[random_shuffle.permutation(len(rows))]
        control_packets.append(packet(rows, shuffled, data['folds'][room], calibrations[room][arm], mode))
    scores['test_input_shuffle'] = score(control_packets, data)
    baseline = scores['ours_v2']
    for result in scores.values():
        result['static_dividend_percent'] = audit.dividends(result['overall'], baseline['overall'], data['oracle'])
        result['rel_delta_vs_ours_by_action_mm'] = {a: result['by_action_rel_mm'][a]-baseline['by_action_rel_mm'][a]
                                                   for a in HIGH_ACTIONS}
    tests = {}
    families = [(f'{name}/calibrated', 'ours_v2', (*audit.METRICS, 'top1')) for name in FUSIONS]
    families.append((winner, 'const_sentinel', audit.METRICS))
    for i, (left, right, metrics) in enumerate(families, 1):
        rows = data['metric'].paired_holm_tests(scores, [(left, right, metrics)], seed=42, draws=10_000)
        for row in rows:
            row['mean_delta'] = row.pop('mean_delta_mm')
        tests[f'family_{i}'] = rows
    summary = dict(smoke=smoke, seeds=seeds, epochs=epochs, device=str(device), batch_limit=batch_limit,
                   parameter_count=sum(p.numel() for p in MultiScaleFreqTimeNet(.4, False).parameters()),
                   frozen_training_epochs=EPOCHS, baseline_validation=data['validation'],
                   params_by_room=params_by_room, calibrations=calibrations, best=winner, scores=scores,
                   tests=tests, oracle=data['oracle'])
    indices = np.concatenate([p[0] for p in packets[winner]])
    np.testing.assert_array_equal(indices, np.arange(810))
    pose = np.concatenate([p[1] for p in packets[winner]])
    z = np.concatenate([p[3] for p in packets[winner]])
    assert pose.shape == (810, 50, 17, 3) and z.shape == (810, 27)
    atomic(folder/'oof_best_multiscale.npz', lambda f: np.savez_compressed(
        f, pred_xyz=pose, logits=z, keys=KEYS, target_frames=audit.FRAMES,
        route_probabilities=np.concatenate([p[2] for p in packets[winner]]),
        arm=winner, smoke=smoke, epochs=epochs, seeds=seeds))
    atomic(folder/'summary.json', lambda f: f.write(json.dumps(summary, indent=2, allow_nan=False).encode('utf8')))
    atomic(folder/'report.md', lambda f: f.write(render_report(summary).encode('utf8')))
    print(f'{winner}: {scores[winner]["overall"]}', flush=True)
    print(f'Wrote {folder}', flush=True)


if __name__ == '__main__':
    main()

