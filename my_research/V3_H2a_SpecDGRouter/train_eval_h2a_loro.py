"""Train and evaluate fixed-epoch H2a Full and NoDG arms on E01–E03."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import log_softmax
import torch

from model_spec_dg_router import SpecDGRouter, loss

sys.dont_write_bytecode = True
BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH_ROOT / 'gemini'
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI / 'V3_H2a_SpecDGRouter'
SPEC = GEMINI / 'SpecCNNProtoProbe/spec2d_E01_E03.npz'
HISTORY = GEMINI / 'FewShotRoomAnchorCalib/run_room_anchor_calib.py'
CEILING = GEMINI / 'V3_CeilingAndDynAudit/summary.json'
ROOMS = ('E01', 'E02', 'E03')
KEYS = np.array([(room, f'S{s:02d}', f'A{a:02d}') for i, room in enumerate(ROOMS)
                 for s in range(i*10+1, i*10+11) for a in range(1, 28)])
ROOM, PERSON, ACTION = KEYS.T
ROOM_ID = np.repeat(np.arange(3), 270)
LABEL = np.tile(np.arange(27), 30)
FRAMES = np.linspace(10, 285, 50, dtype=int)
EDGES = (0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,22,26,31,38,45,54,64)
TEMPERATURE_GRID = (.35, .5, .75, 1., 1.5, 2., 3., 5., 10.)
FULL, NODG = 'V3-H2a_Full', 'V3-H2a_NoDG'
METRICS = ('abs_mpjpe_mm', 'root_err_mm', 'rel_mpjpe_mm', 'pa_mpjpe_mm')


def safe(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f'Unexpected input path: {path}')
    return path


def history_module():
    spec = importlib.util.spec_from_file_location('h2a_frozen_history', safe(HISTORY))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    np.testing.assert_array_equal(module.KEYS, KEYS)
    np.testing.assert_array_equal(module.FRAMES, FRAMES)
    if module.DATA != DATA_ROOT:
        raise ValueError('Frozen history uses a different dataset root')
    return module


def load_spectrum():
    with np.load(safe(SPEC), allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['keys'], KEYS)
        np.testing.assert_array_equal(cache['edges'], EDGES)
        np.testing.assert_array_equal(cache['done'], np.ones(810, dtype=bool))
        if Path(cache['dataset_root'].item()) != DATA_ROOT or cache['version'].item() != 'spec2d-v1':
            raise ValueError('Unexpected spectrum metadata')
        packed = cache['features']
    if (packed.shape != (810,5,24,50) or packed.dtype != np.float32
            or not np.isfinite(packed).all() or np.any(packed < 0)):
        raise ValueError('Invalid log-power spectrum')
    return packed


def split(room):
    if room not in ROOMS:
        raise ValueError(f'Invalid target room: {room}')
    source, held = np.flatnonzero(ROOM != room), np.flatnonzero(ROOM == room)
    assert not set(ROOM[source]) & set(ROOM[held])
    assert not set(PERSON[source]) & set(PERSON[held])
    return source, held


def geometric_median(points):
    """Modified Weiszfeld with the historical per-joint geometry."""
    center = points.mean(0)
    for _ in range(100):
        delta = points-center
        distance = np.linalg.norm(delta, axis=-1)
        nonzero = distance > 1e-12
        weights = np.divide(1., distance, out=np.zeros_like(distance), where=nonzero)
        total = weights.sum(axis=0)[..., None]
        gradient = (weights[..., None]*delta).sum(axis=0)
        magnitude = np.linalg.norm(gradient, axis=-1)
        coincident = np.divide((~nonzero).sum(axis=0), magnitude, out=np.ones_like(magnitude),
                               where=magnitude > 0)
        step = np.divide(gradient, total, out=np.zeros_like(gradient), where=total > 0)
        step *= (1-coincident.clip(0, 1))[..., None]
        center += step
        if np.max(np.abs(step)) < 1e-6:
            break
    return center


def prototypes(source_gt, source_labels, legacy_x_fit, median_root):
    """Arguments contain only the current training subset and its X reference mask."""
    if set(source_labels) != set(range(27)) or not legacy_x_fit.any():
        raise ValueError('Training prototypes require all 27 actions and a nonempty X reference')
    pelvis = source_gt[:,:,0]
    rel = source_gt-pelvis[:,:,None]
    rel_bank = np.stack([geometric_median(rel[source_labels == a].reshape(-1,17,3)) for a in range(27)])
    yz_bank = np.stack([median_root(pelvis[source_labels == a].mean(1))[1:] for a in range(27)])
    return rel_bank, yz_bank, float(median_root(pelvis[legacy_x_fit].mean(1))[0])


def history_logits(history):
    step = history.read_json(history.STEP20)
    logits = np.empty((len(KEYS),27))
    with np.load(safe(history.TF), allow_pickle=False) as tf:
        meta = json.loads(tf['meta'].item())
        for room in ROOMS:
            _, held = split(room)
            cfg = step['primary'][history.ARM]['folds'][room]['calibration']
            path = history.GEO/'predictions'/f'{history.ARM}_{room}.npz'
            with np.load(safe(path), allow_pickle=False) as cnn:
                np.testing.assert_array_equal(cnn['held_keys'], KEYS[held])
                cnn_logit = (cnn['held_cnn_members']/cfg['cnn']['T']).mean(0)
            tf_raw = tf[f'held_tf_{room}'][held] * meta[room]['params']['tf105']['T']
            alpha = cfg['fusion']['alpha']
            logits[held] = alpha*cnn_logit+(1-alpha)*(tf_raw/cfg['tf']['T'])
    return logits


def batches(labels, room_ids, batch_size, rng):
    """Use each clip once. Cross-room positives are placed adjacently in even batches."""
    rooms = np.unique(room_ids)
    if len(rooms) == 2:
        pairs = []
        for a in range(27):
            group = [rng.permutation(np.flatnonzero((labels == a)&(room_ids == r))) for r in rooms]
            if len(group[0]) != len(group[1]):
                raise ValueError('Unbalanced source action counts')
            pairs.extend(zip(*group))
        order = np.asarray(pairs)[rng.permutation(len(pairs))].reshape(-1)
    else:
        order = rng.permutation(len(labels))
    for start in range(0, len(order), batch_size):
        yield order[start:start+batch_size]


def train(x, gt, labels, room_ids, bank, args, dg, epochs, seed, label):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SpecDGRouter(*bank, dg=dg).to(args.device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                  fused=args.device.type == 'cuda')
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    x, gt = (torch.as_tensor(v, device=args.device, dtype=torch.float32) for v in (x,gt))
    actions, rooms = (torch.as_tensor(v, device=args.device) for v in (labels,room_ids))
    for epoch in range(1, epochs+1):
        batch_losses = []
        for batch, idx in enumerate(batches(labels, room_ids, args.batch_size, rng)):
            if args.smoke and batch == 2:
                break
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device.type, dtype=torch.bfloat16, enabled=args.amp):
                objective = loss(model(x[idx],rooms[idx]), actions[idx], rooms[idx], gt[idx])
            objective.backward()
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .01)
            batch_losses.append(objective.detach())
        scheduler.step()
        mean_loss = torch.stack(batch_losses).mean().item()
        if not np.isfinite(mean_loss):
            raise FloatingPointError(f'{label} epoch {epoch}: nonfinite loss')
        if epoch in (1, epochs) or epoch % 10 == 0:
            print(f'{label} epoch {epoch}/{epochs} loss={mean_loss:.4f}', flush=True)
    return ema


@torch.inference_mode()
def infer(model, x, args):
    logits, embeddings = [], []
    for start in range(0,len(x),args.batch_size):
        spectrum = torch.as_tensor(x[start:start+args.batch_size], device=args.device)
        # Match query and inner-calibration precision. Routing stays FP32.
        with torch.autocast(args.device.type, dtype=torch.bfloat16, enabled=args.amp):
            out = model(spectrum)
        logits.append(out['logits'].cpu().numpy())
        embeddings.append(out['semantic'].cpu().numpy())
    result = np.concatenate(logits), np.concatenate(embeddings)
    if not all(np.isfinite(v).all() for v in result):
        raise FloatingPointError('Nonfinite inference')
    return result


@torch.inference_mode()
def poses(model, logits, args, temperatures):
    tensor = torch.as_tensor(logits, device=args.device)
    return model.route(tensor, temperatures)[0].contiguous().cpu().numpy()


def inner_temperatures(x, gt, labels, room_ids, xfit, median_root, args, dg, seed, label):
    """Each calibration logit and its geometry bank come from the other source room."""
    costs = np.zeros((len(TEMPERATURE_GRID),3))
    for inner, validation_room in enumerate(np.unique(room_ids)):
        valid = room_ids == validation_room
        fit = ~valid
        bank = prototypes(gt[fit], labels[fit], xfit[fit], median_root)
        model = train(x[fit], gt[fit], labels[fit], room_ids[fit], bank, args, dg,
                      args.calibration_epochs, seed+500+inner, f'{label} inner {ROOMS[validation_room]}')
        logits, _ = infer(model, x[valid], args)
        target = gt[valid]
        target_rel = target-target[:,:,:1]
        for i, t in enumerate(TEMPERATURE_GRID):
            result = poses(model, logits, args, (t,t,t))
            axis_err = result[:,:,0,1:]-target[:,:,0,1:]
            rel_err = np.linalg.norm(result-result[:,:,:1]-target_rel, axis=-1)
            costs[i] += [rel_err.mean(), *np.sqrt(np.mean(axis_err**2,axis=(0,1)))]
    chosen = tuple(TEMPERATURE_GRID[i] for i in costs.argmin(axis=0))
    return chosen, (costs/2).tolist()


def score(pred, logits, gt, metric):
    summary, _ = metric.summarize(pred, gt, KEYS)
    if logits is not None:
        order = np.argsort(-logits, axis=1, kind='stable')
        log_p = log_softmax(logits,axis=1)
        entropy = -(np.exp(log_p)*log_p).sum(1)/np.log(27)
        groups = [(summary['overall'], np.ones(810,dtype=bool))]
        groups += [(summary[r],ROOM == r) for r in ROOMS]
        groups += [(summary['by_subject'][s],PERSON == s) for s in np.unique(PERSON)]
        for row, mask in groups:
            row.update(top1=float((order[mask,0] == LABEL[mask]).mean()),
                       top3=float((order[mask,:3] == LABEL[mask,None]).any(1).mean()),
                       entropy_norm=float(entropy[mask].mean()))
    return summary


def run_arm(dg, x, gt, history, historical, args):
    arm = FULL if dg else NODG
    pred = {k: np.empty_like(gt,dtype=np.float32) for k in ('fixed','calibrated','test_input_shuffle')}
    logits = np.empty((810,27),dtype=np.float32)
    shuffle_logits = np.empty_like(logits)
    embedding = np.empty((810,128),dtype=np.float32)
    permuted = np.empty(810,dtype=int)
    folds = {}
    for fold, room in enumerate(ROOMS):
        started = time.monotonic()
        source, held = split(room)
        seed = args.seed+10*fold
        label = f'{arm} held {room}'
        fit = ((source//27)%10) < 8
        sx, sy, sa, sr = x[source], gt[source], LABEL[source], ROOM_ID[source]
        bank = prototypes(sy, sa, fit, history.median_root)
        np.testing.assert_allclose(historical['ours_v2'][held,:,0,0], bank[2], rtol=0, atol=2e-4)
        temperatures, cv = inner_temperatures(sx, sy, sa, sr, fit, history.median_root,
                                              args, dg, seed, label)
        model = train(sx, sy, sa, sr, bank, args, dg, args.epochs, seed, label)
        logits[held], embedding[held] = infer(model, x[held], args)
        pred['fixed'][held] = poses(model, logits[held], args, (1.,1.,1.))
        pred['calibrated'][held] = poses(model, logits[held], args, temperatures)
        rng = np.random.default_rng(args.seed+800+fold)
        permutation = rng.permutation(len(held))
        permuted[held] = held[permutation]
        # An inference-only permutation is identical to rerunning the permuted inputs in eval mode.
        shuffle_logits[held] = logits[held[permutation]]
        pred['test_input_shuffle'][held] = poses(model, shuffle_logits[held], args, temperatures)
        elapsed = time.monotonic()-started
        folds[room] = dict(temperature=dict(zip(('rel','y','z'),temperatures)), inner_errors_mm=cv,
                           parameters=sum(p.numel() for p in model.parameters()), legacy_global_x_mm=bank[2],
                           source_subjects=np.unique(PERSON[source]).tolist(), held_subjects=np.unique(PERSON[held]).tolist(),
                           seconds=elapsed, rel_protos=bank[0].tolist(), root_yz_protos=bank[1].tolist())
        print(f'{label} completed in {elapsed:.1f}s, temperature={temperatures}',flush=True)
    rel_t = np.repeat([folds[r]['temperature']['rel'] for r in ROOMS], 270)[:, None]
    metric = history.history_eval()
    scores = {
        'fixed': score(pred['fixed'], logits, gt, metric),
        'calibrated': score(pred['calibrated'], logits / rel_t, gt, metric),
        'test_input_shuffle': score(pred['test_input_shuffle'], shuffle_logits / rel_t, gt, metric),
    }
    archive = dict(pred_xyz=pred['calibrated'], logits=logits, semantic=embedding, keys=KEYS,
                   target_frames=FRAMES, temperatures=np.array([list(folds[r]['temperature'].values()) for r in ROOMS]),
                   test_input_shuffle_indices=permuted, smoke=args.smoke, seed=args.seed,
                   epochs=args.epochs, version='v3-h2a-v1')
    return dict(folds=folds,scores=scores), archive


def paired(arms, baseline, holdout_harness):
    if FULL not in arms:
        return []
    scores = {'full':arms[FULL]['scores']['calibrated'], **baseline}
    comparisons = [(1,'ours_v2',(*METRICS,'top1')), (3,'const_sentinel',METRICS)]
    if NODG in arms:
        scores['nodg'] = arms[NODG]['scores']['calibrated']
        comparisons.insert(1,(2,'nodg',(*METRICS,'top1')))
    results = []
    for family, other, metrics in comparisons:
        rows = holdout_harness.paired_holm_tests(scores, [('full',other,metrics)],seed=42,draws=10000)
        for row in rows:
            metric = row['metric']
            left, right = scores['full']['by_subject'], scores[other]['by_subject']
            delta = np.array([left[s][metric]-right[s][metric] for s in sorted(left)])
            row.update(family=family, delta=float(delta.mean()),
                       wins=int((delta > 0).sum() if metric == 'top1' else (delta < 0).sum()))
            row.pop('mean_delta_mm')
        results.extend(rows)
    return results


def dividends(summary, baseline, oracle):
    keys = (*METRICS,'root_rmse_y_mm','root_rmse_z_mm')
    def value(row, key):
        return row['root_rmse_xyz_mm'][1 if key == keys[-2] else 2] if key in keys[-2:] else row[key]
    result = {}
    for key in keys:
        base = value(baseline,key)
        potential = base-value(oracle,key)
        result[key] = 100*(base-value(summary,key))/potential if potential > 0 else None
    return result


def atomic(path, writer):
    if not path.is_relative_to(OUT) or path.resolve() != path:
        raise ValueError(f'Invalid output path: {path}')
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        with temp.open('wb') as handle:
            writer(handle)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=int,default=60)
    parser.add_argument('--batch_size',type=int,default=32)
    parser.add_argument('--lr',type=float,default=1e-3)
    parser.add_argument('--weight_decay',type=float,default=1e-2)
    parser.add_argument('--calibration_epochs',type=int,default=8)
    parser.add_argument('--no_dg',action='store_true',help='Run NoDG alone, saving to a separate directory.')
    parser.add_argument('--smoke',action='store_true',help='Two epochs and at most two batches per epoch per fit.')
    args = parser.parse_args()
    if min(args.epochs,args.calibration_epochs,args.batch_size) < 1 or args.lr <= 0 or args.weight_decay < 0:
        parser.error('Expected positive epochs, batch size and learning rate, and nonnegative weight decay.')
    args.device = torch.device(args.device)
    if args.device.type not in ('cpu','cuda') or (args.device.type == 'cuda' and not torch.cuda.is_available()):
        parser.error('Select an available CUDA device or CPU.')
    args.amp = args.device.type == 'cuda' and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    if args.smoke:
        args.epochs = args.calibration_epochs = 2
    history = history_module()
    metric = history.history_eval()
    gt, historical, v3, sources = history.reconstruction()
    _, validation = history.check_zero(metric, gt, historical, v3)
    x = load_spectrum()
    logit = history_logits(history)
    archive_ceiling = json.loads(safe(CEILING).read_text(encoding='utf-8'))['part1']
    baseline = {k:score(v, logit if k == 'ours_v2' else None, gt, metric) for k,v in historical.items()}
    np.testing.assert_allclose(baseline['ours_v2']['overall']['top1'],
                               archive_ceiling['route_diagnostics']['relative']['overall']['top1'], atol=1e-12)
    oracle = archive_ceiling['scores']['action_static_median']['overall']
    arms, archives = {}, {}
    for dg in ((False,) if args.no_dg else (True,False)):
        name = FULL if dg else NODG
        arms[name], archives[name] = run_arm(dg, x, gt, history, historical, args)
        for rows in arms[name]['scores'].values():
            rows['dividend_absorbed_pct'] = dividends(rows['overall'],baseline['const_sentinel']['overall'],oracle)
    settings = {**vars(args),'device':str(args.device)}
    result = dict(settings=settings, zero_shot_validation=validation, historical=baseline, action_static_oracle=oracle,
                  arms=arms, tests=paired(arms, baseline, metric), temperature_grid=TEMPERATURE_GRID,
                  provenance=dict(spectrum=str(SPEC), historical=sources, ceiling=str(CEILING), rooms=ROOMS))
    from report_h2a import render
    report = render(result)
    directory = OUT/'smoke' if args.smoke else OUT
    if args.no_dg:
        directory /= 'nodg'
    directory.mkdir(exist_ok=True,parents=True)
    if FULL in archives:
        atomic(directory/'oof_preds_full.npz',lambda f:np.savez_compressed(f,**archives[FULL]))
    atomic(directory/'summary.json',lambda f:f.write((json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')))
    atomic(directory/'report.md',lambda f:f.write(report.encode('utf-8')))
    for name, arm in arms.items():
        for variant, rows in arm['scores'].items():
            row = rows['overall']
            print(name,variant,{k:round(row[k],4) for k in (*METRICS,'top1')},flush=True)
    print(f'Report {directory / "report.md"}',flush=True)


if __name__ == '__main__':
    main()
