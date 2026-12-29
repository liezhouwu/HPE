'''Apply unchanged temporal controls to GraphPose-Fi source checkpoints.'''

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from run import FRAMES, ROOMS, ROOT, SHIFTS, score, summarize

REF = ROOT / 'GraphPose-Fi' / 'my_work'
sys.path.insert(0, str(REF))
import reproduce_graphpose_fi as graph


def load_graph(seed, device):
    path = REF / 'checkpoints' / f'seed_{seed}' / 'best.pt'
    checkpoint = graph.load_model_checkpoint(path, 'source')
    manifest = REF / 'manifests' / f'source_seed_{seed}.json'
    m = json.loads(manifest.read_text(encoding='utf-8'))
    fit, val = graph.source_split(seed)
    if (checkpoint['seed'] != m['seed'] or m['seed'] != seed or
            tuple(m['train_subjects']) != fit or tuple(m['validation_subjects']) != val or
            tuple(m['actions']) != graph.ACTIONS or tuple(m['scenes']) != ROOMS or
            m['train_frame_indices'] != list(range(graph.SOURCE_TRAIN_FRAMES))):
        raise ValueError('GraphPose-Fi archive does not match source-only P3 reproduction')
    log = path.with_name('source_validation.csv')
    with log.open(encoding='utf-8-sig', newline='') as f:
        epochs = list(csv.DictReader(f))
    best = min((r for r in epochs if np.isfinite(float(r['val_mpjpe']))), key=lambda r: float(r['val_mpjpe']))
    if int(best['epoch']) != checkpoint['epoch'] or float(best['val_mpjpe']) != checkpoint['val_mpjpe']:
        raise ValueError('GraphPose-Fi archive is not the source-validation minimum')
    model = graph.make_model(device).eval()
    model.load_state_dict(checkpoint['state_dict'])
    return model, val, dict(best_epoch=checkpoint['epoch'], epochs_logged=len(epochs),
        reproduction_train_frames_per_clip=len(m['train_frame_indices']),
        selection_mpjpe_mm=checkpoint['val_mpjpe'], checkpoint=str(path.relative_to(ROOT)),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), manifest=str(manifest.relative_to(ROOT)),
        training_log=str(log.relative_to(ROOT)))


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    device = torch.device('cuda')
    report = dict(frames=FRAMES, shifts=SHIFTS, inference='fp32', seeds={})
    out = Path(__file__).with_name('graph_42_43_44.json')
    for seed in (42, 43, 44):
        model, val, result = load_graph(seed, device)
        ds = graph.MMFiFrames(ROOT.parents[1] / 'my_dataset', ROOT / 'csi_cache', val, labels=True)
        rows = []
        all_predictions, all_truth, all_ids = [], [], []
        for i, (room, subject, action) in enumerate(ds.sequences):
            batch, truths = zip(*(ds[i*ds.frame_count + f] for f in FRAMES))
            inputs = torch.from_numpy(np.stack(batch))
            pred = torch.cat([graph.forward(model, x, device) for x in inputs.split(32)]).cpu().numpy()
            all_predictions.append(pred.astype(np.float32))
            all_truth.append(np.asarray(truths, dtype=np.float32))
            all_ids.append((room, subject, action))
            rows.append(dict(room=room, subject=subject, action=action, head={},
                             **score(pred.astype(np.float64), np.asarray(truths, dtype=np.float64))))
        result.update(pooled=summarize(rows), by_room={r: summarize([x for x in rows if x['room'] == r]) for r in ROOMS},
                      by_subject={s: summarize([x for x in rows if x['subject'] == s]) for s in val}, observations=rows)
        report['seeds'][str(seed)] = result
        np.savez_compressed(Path(__file__).with_name(f'graph_source_{seed}.npz'),
                            predictions=np.stack(all_predictions), truth=np.stack(all_truth),
                            ids=np.asarray(all_ids))
        print(seed, json.dumps(result['pooled']), flush=True)
        stage = out.with_suffix('.tmp')
        stage.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        stage.replace(out)


if __name__ == '__main__':
    main()
