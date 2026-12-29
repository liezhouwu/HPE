"""Source-only packet arrangement intervention with recording-aware scoring.

Version 2 corrects a v1 scoring error: run.score was passed recordings flattened
into one time series. Absolute MPJPE/PA and prediction sensitivity remained valid,
but v1 motion/constant fields and the misnamed relative_to_motion_mm are invalid.
This audit does not establish chronological clock semantics or unseen-room gains.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluate.mmfi_evaluation import evaluate_predictions_mm

FRAMES = list(range(0, 297, 6))
CONTROLS = ('identity', 'reverse', 'shift3', 'random', 'symmetric')


def center_time(a):
    d = a-a[:, :1]
    return d-d.mean(axis=1, keepdims=True)


def _ms(a):
    return float(np.square(a).sum(axis=-1).mean())


def recording_metrics(prediction, truth):
    p, y = (np.asarray(a, dtype=np.float64) for a in (prediction, truth))
    if p.shape != y.shape or p.ndim != 4 or p.shape[-2:] != (17, 3) or not len(p):
        raise ValueError('expected nonempty [recording, time, 17, 3] prediction and truth')
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('nonfinite prediction or truth')
    mpjpe, pa = evaluate_predictions_mm(p.reshape(-1,17,3), y.reshape(-1,17,3))
    pc, yc = p.mean(-2), y.mean(-2)
    components = {'absolute': (p,y), 'centroid': (pc,yc),
                  'articulation': (p-pc[:,:,None], y-yc[:,:,None])}
    motion = {}
    for name, (a,b) in components.items():
        a, b = center_time(a), center_time(b)
        unit, error = _ms(b), _ms(a-b)
        shifted = np.mean([_ms(np.roll(a,k,axis=1)-b) for k in (7,17,29,41)])
        motion[name] = {
            'truth_rms_mm': 1000*np.sqrt(unit), 'pred_rms_mm': 1000*np.sqrt(_ms(a)),
            'error_mse_mm2': 1e6*error,
            'skill_pct': 100*(1-error/unit) if unit > 1e-16 else None,
            'alignment_pp': 100*(shifted-error)/unit if unit > 1e-16 else None,
        }
    return {'mpjpe_mm': mpjpe, 'pa_mpjpe_mm': pa,
            'root_error_mm': 1000*float(np.linalg.norm(p[:,:,0]-y[:,:,0],axis=-1).mean()),
            'centroid_error_mm': 1000*float(np.linalg.norm(pc-yc,axis=-1).mean()),
            'clip_constant_mpjpe_mm': 1000*float(np.linalg.norm(p.mean(1,keepdims=True)-y,axis=-1).mean()),
            'dynamics': motion}


def transform_packets(x, name, random_permutation):
    if name == 'symmetric':
        return np.ascontiguousarray((x+x[...,::-1])*0.5)
    indices = {'identity': np.arange(10), 'reverse': np.arange(9,-1,-1),
               'shift3': np.roll(np.arange(10),3), 'random': random_permutation}
    return np.ascontiguousarray(x[...,indices[name]])


def response_patches(base, changed):
    """Diagnostic swaps of output factors; never a deployable prediction rule."""
    bc, cc = base.mean(-2,keepdims=True), changed.mean(-2,keepdims=True)
    return {
        'changed_centroid_base_shape': cc + base-bc,
        'base_centroid_changed_shape': bc + changed-cc,
        'changed_clip_mean_base_dynamics': changed.mean(1,keepdims=True) + center_time(base),
        'base_clip_mean_changed_dynamics': base.mean(1,keepdims=True) + center_time(changed),
    }


def gather(ds):
    xs, ys = [], []
    for i, key in enumerate(ds.sequences):
        items = [ds[i*ds.frame_count+f] for f in FRAMES]
        xs.append(np.stack([a for a,b in items])); ys.append(np.stack([b for a,b in items]))
    return np.stack(xs), np.stack(ys), list(ds.sequences)


@torch.inference_mode()
def predict(model, x, device, graph):
    if model.training:
        raise ValueError('audit requires frozen eval mode and unchanged BN statistics')
    flat = torch.from_numpy(np.ascontiguousarray(x.reshape(-1,*x.shape[2:])))
    vals = [graph.forward(model,b,device).float().cpu().numpy() for b in flat.split(32)]
    return np.concatenate(vals).reshape(*x.shape[:2],17,3)


def archive_reference(path):
    """Accept relative CLI output paths, and outputs outside the checkout."""
    resolved = Path(path).resolve()
    return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    ap.add_argument('--room',choices=('E01','E02','E03','all'),default='all')
    args = ap.parse_args()
    if args.out.exists():
        ap.error('output exists; choose a new output to retain earlier evidence')
    torch.set_num_threads(4)
    # Disable TF32 for numerical repeatability; identity repeat quantifies tolerance.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(Path(__file__).parent))
    from graph_audit import load_graph, graph
    device = torch.device(args.device)
    model, subjects, provenance = load_graph(args.seed, device)
    before = {k:v.detach().cpu().clone() for k,v in model.named_buffers()}
    report = {'schema_version':2, 'created_at':datetime.now().astimezone().isoformat(),
              'seed':args.seed, 'checkpoint':provenance, 'frames':FRAMES,
              'scope':'seen-source-room P3 validation subjects; NOT leave-room transfer',
              'limits':['source-validation selected checkpoint is not independent model selection evidence',
                        'packet permutation can be out of distribution; sensitivity is not proof of motion recovery',
                        'no packet clock semantics established',
                        'output patches use complete prediction recordings and are diagnostics only'],
              'rooms':{}, 'complete':False}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for room in (('E01','E02','E03') if args.room=='all' else (args.room,)):
        group = [s for s in subjects if f'E{(int(s[1:])-1)//10+1:02d}'==room]
        if not group:
            raise ValueError(f'no validation subjects in {room}')
        ds = graph.MMFiFrames(ROOT.parents[1]/'my_dataset', ROOT/'csi_cache', group, labels=True)
        x,y,keys = gather(ds)
        base = predict(model,x,device,graph)
        permutations = np.random.default_rng(1000+args.seed).permutation(10)
        row = report['rooms'][room] = {'sequences':len(keys),'subjects':group,'baseline':recording_metrics(base,y),'controls':{}}
        archive = {'truth':y,'keys':np.asarray(keys),'frames':np.asarray(FRAMES),'baseline':base}
        for name in CONTROLS:
            start = time.perf_counter()
            changed = predict(model,transform_packets(x,name,permutations),device,graph)
            archive[name] = changed
            delta = changed-base
            row['controls'][name] = {
                'scores':recording_metrics(changed,y),
                'prediction_change_mm':1000*float(np.linalg.norm(delta,axis=-1).mean()),
                'random_permutation':permutations.tolist() if name=='random' else None,
                'by_subject':{s:recording_metrics(changed[np.array([key[1]==s for key in keys])],
                                                y[np.array([key[1]==s for key in keys])]) for s in group},
                'output_factor_patches':{label:recording_metrics(value,y)
                                        for label,value in response_patches(base,changed).items()} if name!='identity' else {},
            }
            atomic_json(args.out,report)
            print(room,name,'mpjpe',round(row['controls'][name]['scores']['mpjpe_mm'],4),
                  'change_mm',round(row['controls'][name]['prediction_change_mm'],4),
                  'seconds',round(time.perf_counter()-start,1),flush=True)
        archive_path = args.out.with_name(args.out.stem+'_'+room+'.npz')
        np.savez_compressed(archive_path,**archive)
        row['prediction_archive'] = archive_reference(archive_path)
        del archive,x,y
    for key,value in model.named_buffers():
        if not torch.equal(value.detach().cpu(),before[key]):
            raise AssertionError(f'eval-mode buffer changed: {key}')
    report['buffers_unchanged'] = True
    report['complete'] = True
    atomic_json(args.out,report)

if __name__ == '__main__':
    main()
