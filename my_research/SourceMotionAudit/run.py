'''Source-only temporal-alignment audit of archived full-data HPE-Li++ models.'''

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / 'HPE-Li++' / 'my_work'
sys.path[:0] = [str(ROOT), str(REF)]
from evaluate.mmfi_evaluation import evaluate_predictions_mm
from reproduce_hpe_li_pp import DSKNetTransMMFI, metafi

ROOMS = ('E01', 'E02', 'E03')
FRAMES = list(range(0, 297, 6))
SHIFTS = (7, 17, 29, 41)


def ms(x):
    return float(np.square(x).sum(axis=-1).mean())


def center_time(x):
    # Exactly constant inputs must not gain or lose from roundoff in a tie.
    d = x - x[:1]
    return d - d.mean(axis=0)


def dynamic(pred, truth):
    p, y = center_time(pred), center_time(truth)
    return dict(pred_ms=ms(p), truth_ms=ms(y), paired_ms=ms(p-y),
                shifted_ms=float(np.mean([ms(np.roll(p, k, axis=0)-y) for k in SHIFTS])))


def score(pred, truth):
    mpjpe, pa = evaluate_predictions_mm(pred, truth)
    pc, yc = pred.mean(axis=1), truth.mean(axis=1)
    return dict(mpjpe_mm=mpjpe, pa_mpjpe_mm=pa,
                constant_mpjpe_mm=float(np.linalg.norm(pred.mean(axis=0)-truth, axis=-1).mean()*1000),
                motion=dict(absolute=dynamic(pred, truth), centroid=dynamic(pc, yc),
                            articulation=dynamic(pred-pc[:, None], truth-yc[:, None])))


def summarize(rows):
    result = {k: float(np.mean([r[k] for r in rows])) for k in
              ('mpjpe_mm', 'pa_mpjpe_mm', 'constant_mpjpe_mm')}
    result['clips'] = len(rows)
    for component in ('absolute', 'centroid', 'articulation'):
        raw = [r['motion'][component] for r in rows]
        p, y, e, s = (float(np.mean([r[k] for r in raw])) for k in
                       ('pred_ms', 'truth_ms', 'paired_ms', 'shifted_ms'))
        result[component] = dict(truth_rms_mm=1000*y**0.5, amplitude_ratio=(p/y)**0.5,
                                 skill_pct=100*(y-e)/y, alignment_pct=100*(s-e)/y,
                                 clips_beating_constant=sum(r['truth_ms'] - r['paired_ms'] > 1e-12 for r in raw))
    result['head'] = {k: float(np.mean([r['head'][k] for r in rows])) for k in rows[0]['head']}
    return result


def load_source(seed):
    run = REF / 'checkpoints' / f'full_seed_{seed}'
    path = run / 'best.pt'
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    manifest = REF / 'manifests' / f'source_full_seed_{seed}.json'
    m = json.loads(manifest.read_text(encoding='utf-8'))
    train, val = metafi.source_split(seed, m['validation_ratio'])
    expected = dict(seed=seed, source_train_shot='full', train_frame_indices=list(range(297)),
                    train_subjects=list(train), validation_subjects=list(val))
    for k, v in expected.items():
        w = list(ckpt[k]) if isinstance(ckpt[k], tuple) else ckpt[k]
        if v != w or v != m[k]:
            raise ValueError(f'{seed}: checkpoint/manifest mismatch for {k}')
    if tuple(m['scenes']) != ROOMS or tuple(m['actions']) != metafi.ALL_ACTIONS or set(train) & set(val):
        raise ValueError('expected disjoint, source-only P3 archive')
    log = run / 'training.csv'
    with log.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    best = min((r for r in rows if np.isfinite(float(r['val_mpjpe']))), key=lambda r: float(r['val_mpjpe']))
    if int(best['epoch']) != ckpt['epoch'] or float(best['val_mpjpe']) != ckpt['val_mpjpe']:
        raise ValueError('checkpoint disagrees with source-validation minimum')
    model = DSKNetTransMMFI()
    model.load_state_dict(ckpt['state_dict'])
    return model.eval().cuda(), val, dict(checkpoint=str(path.relative_to(ROOT)),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), manifest=str(manifest.relative_to(ROOT)),
        log=str(log.relative_to(ROOT)), epochs_logged=len(rows), best_epoch=ckpt['epoch'],
        selection_mpjpe_mm=ckpt['val_mpjpe'])


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    report = dict(frames=FRAMES, circular_shifts_in_sampled_frames=SHIFTS, torch=str(torch.__version__), seeds={})
    output = Path(__file__).with_name('source_full_42_43_44.json')
    for seed in (42, 43, 44):
        model, subjects, details = load_source(seed)
        captured = {}

        def capture(name):
            def hook(_module, _inputs, output):
                captured[name].append(output.cpu().numpy().astype(np.float64))
            return hook

        head = model.regression
        handles = [head.fc1.register_forward_hook(capture('fc1')),
                   head.bn.register_forward_hook(capture('bn'))]
        ds = metafi.MMFiWifiFrames(ROOT.parents[1] / 'my_dataset', ROOMS, subjects,
                                   cache_root=ROOT / 'csi_cache', frame_indices=FRAMES)
        expected = {(s, a) for s in subjects for a in metafi.ALL_ACTIONS}
        if len(ds.sequences) != len(expected) or {(s, a) for _, s, a, _ in ds.sequences} != expected:
            raise ValueError('incomplete source validation clips')
        rows = []
        for room, subject, action, path in ds.sequences:
            captured.update(fc1=[], bn=[])
            csi, truth = metafi._cached_action(str(path), ds.cache_root)
            x = torch.as_tensor(csi[FRAMES], device='cuda', dtype=torch.float32)
            pred = torch.cat([model(b)[0] for b in x.split(32)]).cpu().numpy().astype(np.float64)
            activation = {}
            for name, batches in captured.items():
                pre = np.concatenate(batches)
                post = np.maximum(pre, 0)
                activation.update({f'{name}_pre_rms': float(np.sqrt(np.square(center_time(pre)).mean())),
                                   f'{name}_post_rms': float(np.sqrt(np.square(center_time(post)).mean())),
                                   f'{name}_active_fraction': float((pre > 0).mean())})
            rows.append(dict(room=room, subject=subject, action=action, head=activation,
                             **score(pred, truth[FRAMES].astype(np.float64))))
        for handle in handles:
            handle.remove()
        details.update(pooled=summarize(rows),
                       by_room={r: summarize([x for x in rows if x['room'] == r]) for r in ROOMS},
                       by_subject={s: summarize([x for x in rows if x['subject'] == s]) for s in subjects},
                       observations=rows)
        report['seeds'][str(seed)] = details
        print(seed, json.dumps(details['pooled']), flush=True)
        staged = output.with_suffix('.tmp')
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        staged.replace(output)


if __name__ == '__main__':
    main()
