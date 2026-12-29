"""Frozen inputs, constrained residuals, and shared H2b evaluation."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.special import softmax

sys.dont_write_bytecode = True
BENCH_ROOT = Path('D:/OUC/summer_vocation/dataset/try3/benchmark_research')
GEMINI = BENCH_ROOT / 'gemini'
DATA_ROOT = Path('D:/OUC/summer_vocation/dataset/my_dataset')
PYTHON = Path('D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe')
OUT = GEMINI / 'V3_H2b_DynResidual'
AUDIT = GEMINI / 'V3_CeilingAndDynAudit'
ROOMS = ('E01', 'E02', 'E03')
KEYS = np.array([(r, f'S{s:02d}', f'A{a:02d}') for i, r in enumerate(ROOMS)
                 for s in range(10*i+1,10*i+11) for a in range(1,28)])
ROOM, PERSON, ACTION = KEYS.T
FRAMES = np.linspace(10,285,50,dtype=int)
HIGH = ('A19','A12','A15','A03','A16')
BASE = 'ours_v2'
RAW, GATED = 'Arm1_Ridge_Raw','Arm1_Ridge_Gated'
FULL, NOCOND = 'Arm2_TCN_Full','Arm2_TCN_NoCond'
METRICS = ('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')
TEST_METRICS = (METRICS[0],METRICS[2],METRICS[3],'dynamic_cosine')


def load_module(path):
    if path.resolve(strict=True) != path:
        raise ValueError(f'Redirected module {path}')
    spec = importlib.util.spec_from_file_location('h2b_'+path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def center(x):
    shifted = x-x[:, :1]
    return shifted-shifted.mean(axis=1,keepdims=True)


def relative(x):
    return x-x[:,:,:1]


def splits():
    for r in ROOMS:
        source, held = np.flatnonzero(ROOM != r), np.flatnonzero(ROOM == r)
        if set(PERSON[source]) & set(PERSON[held]):
            raise ValueError('Subject overlap')
        yield r, source, held


def context(x):
    idx = (np.arange(50)[:,None]+np.arange(-2,3)).clip(0,49)
    return center(x[:,idx].reshape(len(x),50,600))


def load_inputs():
    sys.path.insert(0, str(AUDIT))
    try:
        audit = load_module(AUDIT/'run_part2_polarity_inv_dyn_probe.py')
        history = load_module(AUDIT/'audit_common.py').frozen_history()
    finally:
        sys.path.remove(str(AUDIT))
    metric = history.history_eval()
    gt, predictions, v3, sources = history.reconstruction()
    _, validation = history.check_zero(metric,gt,predictions,v3)
    np.testing.assert_array_equal(history.KEYS,KEYS)
    np.testing.assert_array_equal(history.FRAMES,FRAMES)
    base = predictions[BASE]
    np.testing.assert_array_equal(base,np.broadcast_to(base[:,:1],base.shape))
    with np.load(history.safe(audit.CACHE),allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache['keys'],KEYS)
        np.testing.assert_array_equal(cache['edges'],audit.EDGES)
        np.testing.assert_array_equal(cache['done'],np.ones(810,bool))
        if cache['version'].item() != 'spec2d-v1' or Path(cache['dataset_root'].item()) != DATA_ROOT:
            raise ValueError('Unexpected spectrum provenance')
        packed = cache['features']
    if packed.shape != (810,5,24,50) or not np.isfinite(packed).all() or (packed < 0).any():
        raise ValueError('Bad spectrum')
    windows = (np.linspace(0,2970-audit.NFFT,50).round()+(audit.NFFT-1)/2)/10
    target = FRAMES+.45
    hi = np.searchsorted(windows,target)
    weight = ((target-windows[hi-1])/(windows[hi]-windows[hi-1]))[None,:,None,None]
    power = np.expm1(packed.transpose(0,3,1,2).astype(float))
    x = center(np.log1p((1-weight)*power[:,hi-1]+weight*power[:,hi]).reshape(810,50,120))
    gt_dyn = center(relative(gt))[:,:,1:]
    banks, probs = frozen_routes(history,gt,base)
    return dict(x=x,gt=gt,target=gt_dyn,base=base,baseline=predictions,metric=metric,
                probs=probs,source_routes=banks,validation=validation,
                sources=[*sources,str(audit.CACHE)])


def legacy_rel_median(points):
    """Step 20c2's per-joint geometric median in metres, with its fixed iteration cap."""
    center = points.mean(0)
    for _ in range(50):
        delta = points-center
        distance = np.linalg.norm(delta,axis=-1)
        mask = distance > np.finfo(float).eps
        weight = np.divide(1.,distance,out=np.zeros_like(distance),where=mask)
        total = weight.sum(0)
        gradient = (weight[...,None]*delta).sum(0)
        norm = np.linalg.norm(gradient,axis=-1)
        factor = 1-np.divide((~mask).sum(0),norm,out=np.ones_like(norm),where=norm>0).clip(0,1)
        move = np.divide(gradient,total[:,None],out=np.zeros_like(gradient),where=total[:,None]>0)
        move *= factor[:,None]
        center += move
        if np.linalg.norm(move,axis=-1).max() <= 1e-6:
            break
    return center.astype(np.float32)


def static_rel(gt, indices, p, gamma):
    points = relative(gt[indices])[:,:,1:]/1000
    median = legacy_rel_median(points.reshape(-1,16,3))
    action_bank = np.stack([legacy_rel_median(points[ACTION[indices] == a].reshape(-1,16,3))
                            for a in sorted(set(ACTION))])
    conf = np.clip(1+(p*np.log(p+1e-12)).sum(1)/np.log(27),0,1)
    conf[np.ptp(p,axis=1)==0] = 0
    g = (conf*gamma)[:,None,None]
    rel = 1000*((1-g)*median+g*(p @ action_bank.reshape(27,48)).reshape(-1,16,3))
    return np.concatenate([np.zeros((len(p),1,3)),rel],axis=1)


def frozen_routes(history, gt, base):
    # A global OOF row for a source recording may have trained on this fold's held room.
    # Training conditions and training static predictions therefore use fold-local OOF logits.
    result = {}
    all_probs = np.empty((810,27))
    step = history.read_json(history.STEP20)
    with np.load(history.safe(history.TF),allow_pickle=False) as tf:
        meta = json.loads(tf['meta'].item())
        for room, source, held in splits():
            cfg = step['primary'][history.ARM]['folds'][room]['calibration']
            fit = np.array(meta[room]['fit'])
            np.testing.assert_array_equal(meta[room]['source'],source)
            np.testing.assert_array_equal(meta[room]['held'],held)
            np.testing.assert_array_equal(fit,source[((source//27)%10)<8])
            with np.load(history.safe(history.GEO/'predictions'/f'{history.ARM}_{room}.npz'),allow_pickle=False) as cnn:
                np.testing.assert_array_equal(cnn['source_keys'],KEYS[source])
                held_cnn = (cnn['held_cnn_members']/cfg['cnn']['T']).mean(0)
                oof_cnn = cnn['oof_cnn']/cfg['cnn']['T']
            scale = meta[room]['params']['tf105']['T']/cfg['tf']['T']
            alpha, gamma = (cfg['fusion'][k] for k in ('alpha','gamma0'))
            held_p = softmax(alpha*held_cnn+(1-alpha)*tf[f'held_tf_{room}'][held]*scale,axis=1)
            p = softmax(alpha*oof_cnn+(1-alpha)*tf[f'oof_tf_{room}'][source]*scale,axis=1)
            all_probs[held] = held_p
            np.testing.assert_allclose(static_rel(gt,fit,held_p,gamma),relative(base[held])[:,0],atol=1e-4,rtol=0)
            train_rel = np.empty((len(source),1,17,3))
            for source_room in np.unique(ROOM[source]):
                query = ROOM[source] == source_room
                train_rel[query,0] = static_rel(gt,source[~query],p[query],gamma)
            result[room] = (train_rel,p)
    if not np.isfinite(all_probs).all():
        raise ValueError('Invalid held routing probabilities')
    return result,all_probs


def add_delta(base, delta):
    result = base.copy()
    result[:,:,1:] += center(np.asarray(delta,dtype=np.float64))
    np.testing.assert_array_equal(result[:,:,0],base[:,:,0])
    np.testing.assert_allclose(result.mean(1),base.mean(1),atol=1e-9,rtol=0)
    return result


def shuffle_frames(delta, seed=42):
    rng = np.random.default_rng(seed)
    perm = np.stack([rng.permutation(delta.shape[1]) for _ in delta])
    return delta[np.arange(len(delta))[:,None],perm]


def derange(n, seed):
    order = np.random.default_rng(seed).permutation(n)
    perm = np.empty(n,dtype=int)
    perm[order] = np.roll(order,1)
    return perm


def evaluate(pred, data):
    gt = data['gt']
    summary, _ = data['metric'].summarize(pred,gt,KEYS)
    pd = center(relative(pred))[:,:,1:].reshape(len(pred),50,48)
    yd = data['target'].reshape(len(pred),50,48)
    norm = np.linalg.norm(pd,axis=-1)*np.linalg.norm(yd,axis=-1)
    cosine = np.divide((pd*yd).sum(-1),norm,out=np.zeros_like(norm),where=norm>1e-12).mean(1)
    sse = ((pd-yd)**2).sum((1,2))
    energy = (yd**2).sum((1,2))
    def fill(row,mask):
        total = energy[mask].sum()
        row.update(dynamic_cosine=float(cosine[mask].mean()),
                   dynamic_r2=float(1-sse[mask].sum()/total) if total else None)
    fill(summary['overall'],np.ones(len(KEYS),bool))
    for room in ROOMS:
        fill(summary[room],ROOM == room)
    for name,column in (('by_subject',PERSON),('by_action',ACTION)):
        for group,row in summary[name].items():
            fill(row,column == group)
    return summary


def paired(scores, family, left, right, metric):
    rows = metric.paired_holm_tests(scores,[(left,right,TEST_METRICS)],seed=42,draws=10000)
    for row in rows:
        key = row['metric']
        a,b = scores[left]['by_subject'],scores[right]['by_subject']
        diff = np.array([a[s][key]-b[s][key] for s in sorted(a)])
        row.update(family=family,delta=float(diff.mean()),
                   wins=int((diff>0).sum() if key=='dynamic_cosine' else (diff<0).sum()))
        row.pop('mean_delta_mm')
    return rows


def write(path, writer):
    if not path.is_relative_to(OUT) or path.resolve() != path:
        raise ValueError(f'Unexpected output {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer(stream)
            stream.close()
            tmp.replace(path)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def write_json(path, obj):
    write(path,lambda f:f.write((json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode('utf8')))

