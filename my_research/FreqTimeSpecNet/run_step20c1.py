"""Step 20c-1. All durable writes stay inside FreqTimeSpecNet."""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from models import ARMS, make_model
from protocol import OUT, KEYS, ROOMS, ROOM, PERSON, LABEL, TARGET_FRAMES, features, fold_indices, ground_truth, historical
from routing import (ENDPOINTS, assemble, calibrate_branch, calibrate_fusion, classification, inner_geometry,
                     paired_holm_tests, permutation, prototypes, relative, roots, sentinel, summarize)
from train import BATCH, EPOCHS, GRID, SEEDS, VERSION, atomic, configure, fit, logits, prepare_output

A_STOP = ('A01','A09','A10','A14','A26')
REL = ('rel_mpjpe_mm','pa_mpjpe_mm')
COMMAND = ("& 'D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe' -B -u "
           "'D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini/FreqTimeSpecNet/run_step20c1.py' --arm all --device cuda")


def write_json(path, obj):
    atomic(path, lambda f: f.write((json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n').encode('utf-8')))


@contextmanager
def run_lock(directory):
    import msvcrt
    prepare_output(directory)
    p = directory/'run.lock'
    if p.resolve()!=p:
        raise ValueError('Redirected lock file')
    with p.open('a+b') as f:
        if f.tell()==0:
            f.write(b'0'); f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            raise RuntimeError(f'Another run is active in {directory}') from e
        try:
            yield
        finally:
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def run_fold(arm, room, x, gt, history, meta, directory, device, smoke):
    fit_rows, _, source, held = fold_indices(room)
    epochs = 2 if smoke else EPOCHS
    groups = inner_geometry(gt, source, held)
    root_proto, root_bank, rel_proto, rel_bank = prototypes(gt, fit_rows, source)
    ck = directory/'checkpoints'/arm/room
    # Each candidate sees only a single source room for optimization in each direction.
    candidates = []
    for i,(wd,drop) in enumerate(GRID):
        z = np.full((len(source),27), np.nan)
        for r in ROOMS:
            if r == room:
                continue
            tr = source[ROOM[source]==r]
            val = ROOM[source]!=r
            model,_ = fit(x,tr,arm,wd,drop,42,epochs,device,ck/f'inner{i}_{r}_42.pt')
            z[val] = logits(model,x[source[val]])
            del model
        err,g,T = calibrate_branch(z, groups)
        candidates.append(((err,g,wd,drop,T),z))
    (err,g,wd,drop,T), oof = min(candidates, key=lambda row:row[0])
    # Cached TF logits are already divided by their historical temperature. Recover
    # their native scale before retuning temperature on the existing fold-local OOF.
    old_T = meta[room]['params']['tf105']['T']
    tf_oof_raw = history[f'oof_tf_{room}'][source]*old_T
    tf_err, tf_gate, tf_T = calibrate_branch(tf_oof_raw, groups)
    cnn_oof, tf_oof = oof/T, tf_oof_raw/tf_T
    fusion, fused_oof = calibrate_fusion(cnn_oof, tf_oof, groups)
    config = dict(cnn=dict(wd=wd, dropout=drop, T=T, gamma0=g, inner_rel_mm=err),
                  tf=dict(T=tf_T, gamma0=tf_gate, inner_rel_mm=tf_err), fusion=fusion,
                  candidates=[dict(inner_rel_mm=e,gamma0=v,wd=w,dropout=d,T=t) for (e,v,w,d,t),_ in candidates])
    print(f'{arm}/{room} source-only selection: {config["cnn"]}; alpha={fusion["alpha"]}', flush=True)
    members=[]
    for seed in SEEDS:
        path = ck/f'refit_{seed}.pt'
        if smoke and seed==42 and not path.exists():
            # Exercise a genuine partial-epoch checkpoint and resume in this smoke.
            partial,_ = fit(x,source,arm,wd,drop,seed,epochs,device,path,stop_after=1)
            del partial
        model,_ = fit(x,source,arm,wd,drop,seed,epochs,device,path)
        members.append(logits(model,x[held]))
        del model
    members = np.stack(members)
    held_avg = members.mean(0)
    cnn = held_avg/T
    tf = history[f'held_tf_{room}'][held]*old_T/tf_T
    alpha = fusion['alpha']
    fused = alpha*cnn+(1-alpha)*tf
    r_cnn = relative(cnn,rel_proto,rel_bank,g)*1000
    r_fused = relative(fused,rel_proto,rel_bank,fusion['gamma0'])*1000
    axis = [(p['T'],p['gamma0']) for p in fusion['axis_Tgrid']]
    global_root = roots(fused,root_proto,root_bank,axis)
    roi = dict(const_root_cnn_rel=assemble(root_proto,r_cnn), const_root_fused_rel=assemble(root_proto,r_fused),
               ours=assemble(global_root,r_fused))
    p = directory/'predictions'/f'{arm}_{room}.npz'
    atomic(p, lambda f: np.savez_compressed(f, version=VERSION, arm=arm, smoke=smoke, epochs=epochs, room=room,
                                          target_frames=TARGET_FRAMES, source_keys=KEYS[source], held_keys=KEYS[held],
                                          held_member_seeds=SEEDS, oof_cnn=oof, oof_cnn_calibrated=cnn_oof,
                                          oof_tf_calibrated=tf_oof, oof_fused=fused_oof, held_cnn_members=members,
                                          held_cnn_mean=held_avg, held_cnn=cnn, held_tf=tf, held_fused=fused,
                                          calibration=json.dumps(config), **roi))
    write_json(directory/'logs'/f'{arm}_{room}.json',dict(status='completed',smoke=smoke,epochs=epochs,calibration=config))
    print(f'Saved {p}', flush=True)


def collect(directory, gt, history, const_check, smoke=False):
    rooms = ('E01',) if smoke else ROOMS
    scores, cls, folds = {}, {}, {}
    all_ours = {}
    old = history['scores']
    refs = ('const_root_cnn_rel','const_root_tf105_rel','ours_frozen')
    for name in refs:
        scores['old_'+name] = old[name]
    pairs = []
    for arm in ARMS:
        logits_by_name, pos, arm_preds, arm_folds = {}, [], {}, {}
        paths = [directory/'predictions'/f'{arm}_{r}.npz' for r in rooms]
        if not all(p.is_file() for p in paths):
            continue
        for room,p in zip(rooms,paths):
            _,_,source,held = fold_indices(room)
            if p.resolve()!=p:
                raise ValueError(f'Redirected prediction {p}')
            with np.load(p,allow_pickle=False) as z:
                if z['version'].item()!=VERSION or z['arm'].item()!=arm or z['room'].item()!=room or z['smoke'].item()!=smoke or z['epochs'].item()!=(2 if smoke else EPOCHS):
                    raise ValueError(f'Wrong prediction protocol: {p}')
                for key, val in [('source_keys',KEYS[source]),('held_keys',KEYS[held]),('target_frames',TARGET_FRAMES),('held_member_seeds',SEEDS)]:
                    np.testing.assert_array_equal(z[key],val)
                np.testing.assert_array_equal(z['held_cnn_members'].mean(0),z['held_cnn_mean'])
                pos.extend(held)
                cfg = json.loads(z['calibration'].item()); arm_folds[room] = cfg
                d = {name:z['held_'+name] for name in ('cnn','tf','fused')}
                d.update({f'cnn_seed{seed}':v/cfg['cnn']['T'] for seed,v in zip(SEEDS,z['held_cnn_members'])})
                for name,v in d.items():
                    if v.shape!=(len(held),27) or not np.isfinite(v).all():
                        raise ValueError(f'Invalid logits in {p}: {name}')
                    logits_by_name.setdefault(name,[]).append(v)
                for name in ('const_root_cnn_rel','const_root_fused_rel','ours'):
                    arm_preds.setdefault(name,[]).append(z[name])
        folds[arm] = arm_folds
        pos = np.asarray(pos)
        cls[arm] = {k:{**{r:classification(v,LABEL[pos][ROOM[pos]==r]) for r,v in zip(rooms,values)},
                        'overall':classification(np.concatenate(values),LABEL[pos])} for k,values in logits_by_name.items()}
        for name,v in arm_preds.items():
            key = f'{name}_{arm}'
            pred = np.concatenate(v)
            scores[key] = summarize(pred,gt[pos],KEYS[pos])[0]
            if name=='ours':
                all_ours[arm] = pred
                pairs.append((key,'old_ours_frozen',ENDPOINTS))
            else:
                pairs.append((key,'old_const_root_cnn_rel',REL))
    if not folds:
        raise RuntimeError('No complete arm to summarize')
    # Best is chosen on mean source OOF fused relative error, not held scores.
    best = min(folds,key=lambda a: (np.mean([r['fusion']['inner_rel_mm'] for r in folds[a].values()]), ARMS.index(a)))
    pred = all_ours[best]
    rows = np.concatenate([fold_indices(r)[3] for r in rooms])
    perm = permutation(270)
    h = int(np.sum((perm+1)*np.arange(1,len(perm)+1)))
    pred_perm = np.concatenate([p[perm] for p in np.split(pred,len(rooms))])
    scores['ours_best_perm'] = summarize(pred_perm,gt[rows],KEYS[rows])[0]
    atomic(directory/'predictions'/'ours_best_perm.npz',lambda f: np.savez_compressed(f,version=VERSION,arm=best,keys=KEYS[rows],pred_abs=pred_perm,perm=perm,perm_hash=h))
    pairs.append((f'ours_{best}','ours_best_perm',ENDPOINTS))
    tests = [] if smoke else paired_holm_tests(scores,pairs,seed=42,draws=10000)
    for t in tests:
        l = scores[t['left']]['by_subject']; r = scores[t['right']]['by_subject']; k = t['metric']
        subjects = sorted(l)
        assert len(subjects)==30 and list(subjects)==sorted(r)==sorted(set(PERSON))
        t['wins'] = sum(l[s][k]<r[s][k]-1e-12 for s in subjects)
    shortfall = {}
    for action in A_STOP:
        shortfall[action] = {}
        for new in (f'const_root_cnn_rel_{best}',f'ours_{best}'):
            shortfall[action][new] = {ref:{k:scores[new]['by_action'][action][k]-scores['old_'+ref]['by_action'][action][k] for k in REL} for ref in refs[:2]}
    result = dict(protocol=dict(version=VERSION,smoke=smoke,completed_arms=list(folds),rooms=rooms,
                                epochs=2 if smoke else EPOCHS,batch=BATCH,seeds=SEEDS,target_frames=TARGET_FRAMES.tolist(),
                                best_rule='Lowest mean source inner-LORO fused relative MPJPE', perm_hash={r:h for r in rooms},
                                parameters={a:sum(p.numel() for p in make_model(a,.2).parameters()) for a in folds}),
                  sentinel=const_check, best_arm=best, folds=folds, classification=cls, scores=scores, paired_tests=tests,
                  shortfall_actions=shortfall if not smoke else {})
    write_json(directory/('smoke_E01.json' if smoke else 'step20c1_E01_E03.json'),result)
    return result


def report(result):
    p = result['protocol']
    lines = ['# Step 20c-1: E01–E03 FreqTimeSpecNet','',
             f"Completed arms: {', '.join(p['completed_arms'])}.",
             f"Source-selected best arm: `{result['best_arm']}`. Incomplete arms are not ranked.",
             'All errors in mm; deltas are new minus reference. One Holm family across reported endpoints.',
             'Historical TF105 logits are unscaled then recalibrated on the existing fold-local source OOF.',
             'Outer relative/root prototypes retain Step 20a fit-only geometry.', '',
             '| Pose arm | abs | pelvis | relative | PA |','|---|---:|---:|---:|---:|']
    for name,s in result['scores'].items():
        lines.append(f'| {name} | '+' | '.join(f"{s['overall'][k]:.3f}" for k in ENDPOINTS)+' |')
    lines.extend(['','| Encoder | Logits | Split | Top-1 % | Top-3 % | Top-5 % | Macro F1 % | NLL | H/log 27 |',
                  '|---|---|---|---:|---:|---:|---:|---:|---:|'])
    for arm,variants in result['classification'].items():
        for name,splits in variants.items():
            for room,s in splits.items():
                line = [s[k]*100 for k in ('top1','top3','top5','macro_f1')]+[s['nll'],s['entropy_norm']]
                lines.append(f'| {arm} | {name} | {room} | '+' | '.join(f'{n:.4f}' for n in line)+' |')
    lines.extend(['','| Contrast | Endpoint | Delta | Wins | Holm p |','|---|---|---:|---:|---:|'])
    for v in result['paired_tests']:
        lines.append(f"| {v['left']} vs {v['right']} | {v['metric']} | {v['mean_delta_mm']:+.3f} | {v['wins']}/30 | {v['p_holm']:.5f} |")
    lines.extend(['','| Action | Arm | Reference | Δ relative | Δ PA |','|---|---|---|---:|---:|'])
    for action, arms in result['shortfall_actions'].items():
        for arm, refs in arms.items():
            for ref, v in refs.items():
                lines.append(f"| {action} | {arm} | {ref} | {v[REL[0]]:+.3f} | {v[REL[1]]:+.3f} |")
    lines.extend(['','Per-fold calibration, action/group metrics and all other results: [JSON](step20c1_E01_E03.json).', ''])
    atomic(OUT/'README_step20c1.md', lambda f: f.write('\n'.join(lines).encode('utf-8')))
    print('\n'.join(lines[lines.index('| Action | Arm | Reference | Δ relative | Δ PA |'):]),flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', choices=(*ARMS,'all'), default='all')
    ap.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    ap.add_argument('--smoke', action='store_true', help='One E01 fold, Arm C by default, two epochs, separate artifacts')
    a = ap.parse_args()
    device = torch.device(a.device); configure(device)
    arms = (ARMS[-1],) if a.smoke and a.arm=='all' else ARMS if a.arm=='all' else (a.arm,)
    directory = OUT/'smoke' if a.smoke else OUT
    with run_lock(directory):
        x=features(); log,meta,history=historical(); gt=ground_truth(); check=sentinel(gt,KEYS)
        for arm in arms:
            for room in (('E01',) if a.smoke else ROOMS):
                run_fold(arm,room,x,gt,log,meta,directory,device,a.smoke)
        result = collect(directory,gt,history,check,a.smoke)
        if not a.smoke:
            report(result)
        else:
            print(f'Smoke complete. Formal run (automatically resumes):\n{COMMAND}',flush=True)


if __name__=='__main__':
    main()
