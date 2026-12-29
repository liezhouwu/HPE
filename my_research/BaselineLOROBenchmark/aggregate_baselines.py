"""Publish only complete LORO models using the shared four-endpoint harness."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from loro_splits import (BENCH,HERE,DATASET_ROOT,ROOMS,KEY_ARRAY,TARGET_FRAMES,fold_indices,
                         guard_path,load_gt,load_prediction)

sys.path.insert(0,str(BENCH/'UnifiedDualHeadRouter'))
from eval_harness import ENDPOINTS,GROUPS,paired_holm_tests,summarize

NAMES={'metafipp':'MetaFi++','hpeli':'HPE-Li++','graphposefi':'GraphPose-Fi','dtpose':'DT-Pose','xfi':'X-Fi'}
BASE='const_root_const_rel'
OURS='ours_frozen'


def geometric_median(x):
    p=x.mean(0)
    for _ in range(100):
        weight=1/np.maximum(np.linalg.norm(x-p,axis=1),1e-12)
        q=np.average(x,axis=0,weights=weight)
        if np.linalg.norm(q-p)<1e-7: return q
        p=q
    return p


def assemble_model(records,gt):
    output=np.empty_like(gt); info={}
    for room in ROOMS:
        rec=records[room]; fold=fold_indices(room); p=rec['pred'].astype(float)
        mode=rec['mode'].item()
        if mode=='rel_plus_const_root':
            const=geometric_median(gt[fold['fit'],:,0].mean(1))
            p+=const
        output[fold['held']]=p
        info[room]={k:rec[k].item() for k in ('mode','strategy','best_epoch','train_seconds')}
    return output,info


def compare(predictions,gt):
    scores={k:summarize(p,gt,KEY_ARRAY)[0] for k,p in predictions.items()}
    models=[m for m in predictions if m not in (OURS,BASE)]
    pairs=[(l,r,ENDPOINTS) for m in models for l,r in ((OURS,m),(m,BASE))]
    return scores,paired_holm_tests(scores,pairs)


def collect(directory,gt,seed):
    predictions={}; metadata={}; statuses={}
    for model in NAMES:
        records={}; status={}
        for room in ROOMS:
            tag=f'{model}_{room}_seed{seed}'
            path=guard_path(directory/'predictions'/f'{tag}.npz')
            try:
                rec=load_prediction(path,room)
                if rec['model'].item()!=model or rec['seed'].item()!=seed or rec['smoke'].item():
                    raise ValueError('Unexpected model, seed or smoke archive')
                records[room]=rec
                status[room]='completed'
            except FileNotFoundError:
                log=directory/'logs'/f'{tag}.json'
                error=directory/'logs'/f'{model}_error.txt'
                if error.is_file() and f'\n{room}, seed {seed}\n' in error.read_text(encoding='utf-8'):
                    status[room]='failed; see error log'
                elif log.is_file():
                    status[room]=json.loads(log.read_text(encoding='utf-8'))['status']+'; prediction pending'
                else: status[room]='pending'
            except (ValueError,KeyError,OSError) as exc:
                status[room]=f'invalid archive: {exc}'
        statuses[model]=status
        if len(records)==3: predictions[model],metadata[model]=assemble_model(records,gt)
    return predictions,metadata,statuses


def write_atomic(path, text):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(text,encoding='utf-8')
    tmp.replace(path)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--dataset',type=Path,default=DATASET_ROOT); args=ap.parse_args()
    gt=load_gt(args.dataset)
    folder=BENCH/'UnifiedDualHeadRouter'
    with np.load(guard_path(folder/'ours_E01_E03_pred.npz'),allow_pickle=False) as z:
        if not np.array_equal(z['keys'],KEY_ARRAY) or z['version'].item()!='frozen-dual-head-v1':
            raise ValueError('Wrong frozen-method archive')
        predictions={OURS:z['pred_abs'], BASE:z['const_pred_abs']}
        frozen=z['frozen_variant'].item()
    summary=json.loads((folder/'unified_dual_head_E01_E03.json').read_text(encoding='utf-8'))
    if summary['frozen_variant']!=frozen or len(summary['sentinels'])!=6:
        raise ValueError('Frozen method has not passed the preregistered checks')
    external,meta,statuses=collect(HERE,gt,args.seed)
    predictions.update(external)
    scores,tests=compare(predictions,gt)
    result=dict(protocol=dict(rooms=ROOMS,seed=args.seed,target_frames=TARGET_FRAMES.tolist(),
                              recordings=810,frozen_variant=frozen,complete_models=list(external)),
                fold_status=statuses,baseline_folds=meta,scores=scores,paired_tests=tests)
    write_atomic(HERE/'baseline_loro_comparison_E01_E03.json',json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    lines=['# E01–E03 WiFi CSI LORO benchmark','','Only models with three validated formal predictions enter the comparison.',
           'Each result is in mm. All folds share the same 50 original frame indices and native 17-joint order.','',
           '| model | E01 | E02 | E03 |','|---|---|---|---|']
    for m,s in statuses.items(): lines.append(f'| {NAMES[m]} | '+ ' | '.join(s[r].replace('|','/') for r in ROOMS)+' |')
    for group in GROUPS:
        lines.extend(['',f'## {group}','','| model | coordinate mode | abs MPJPE | pelvis error | relative MPJPE | PA-MPJPE |',
                      '|---|---|---:|---:|---:|---:|'])
        for m,s in scores.items():
            modes=', '.join(sorted({f['mode'] for f in meta[m].values()})) if m in meta else 'native_abs'
            lines.append(f'| {NAMES.get(m,m)} | {modes} | '+' | '.join(f'{s[group][k]:.3f}' for k in ENDPOINTS)+' |')
    lines.extend(['','## Paired comparisons (30 subjects; one joint Holm correction)',''])
    if not tests: lines.append('No external model has three validated formal folds yet.')
    else:
        lines.extend(['| comparison | endpoint | mean difference (mm) | p | Holm p |','|---|---|---:|---:|---:|'])
        for t in tests:
            lines.append(f"| {t['left']} vs {t['right']} | {t['metric']} | {t['mean_delta_mm']:.3f} | {t['p']:.5f} | {t['p_holm']:.5f} |")
    write_atomic(HERE/'README.md','\n'.join(lines)+'\n')
    print(f'Aggregated formal baselines: {list(external)}',flush=True)

if __name__=='__main__': main()
