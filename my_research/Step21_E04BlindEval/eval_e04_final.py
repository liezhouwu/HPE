"""Score frozen predictions. The only entry point that reads real E04 pose GT."""
import argparse
import csv
import io
import json

import numpy as np
from threadpoolctl import threadpool_limits

from e04_io import (Access, FRAMES, GEMINI, HELD, KEYS, MODELS, SEEDS, VERSION, check_pose, data_dir,
                    historic, install_data_guard, load_prediction, prediction_path, run_lock, synthetic_pose,
                    write_json, write_text)
from stats_exact_n10 import METRICS, SUBJECTS, adjust, families, pair, permutation


def load_eval_pose(access):
    if access.phase!='evaluation': raise PermissionError('Evaluation stage required')
    if access.smoke: return np.stack([synthetic_pose(r)[FRAMES] for r in HELD]).astype(float)*1000
    result=[]
    for row in HELD:
        path=data_dir(row,access,'ground_truth.npy')
        result.append(check_pose(np.load(path,allow_pickle=False),path)[FRAMES].astype(float)*1000.)
    return np.stack(result)


def summarize(harness,pred,gt):
    vals=harness.metric_arrays(pred,gt)
    people=KEYS[HELD,1]
    def group(mask):
        return {**{k:float(vals[k][mask].mean()) for k in METRICS},
                'root_rmse_xyz_mm':np.sqrt(vals['root_mse_xyz_mm2'][mask].mean(0)).tolist()}
    return dict(overall=group(slice(None)),by_subject={s:group(people==s) for s in SUBJECTS})


def aggregate(scores):
    if len(scores)<2: return None
    return {k:dict(mean=float(np.mean([s['overall'][k] for s in scores])),
                   std=float(np.std([s['overall'][k] for s in scores]))) for k in METRICS}


def dynamics(pred,gt):
    def flatten(x):
        rel=x-x[:,:,:1]; return (rel-rel.mean(1,keepdims=True)).reshape(len(x),-1)
    pr,ta=flatten(pred),flatten(gt); den=np.linalg.norm(pr,axis=1)*np.linalg.norm(ta,axis=1)
    cos=np.divide(np.einsum('ni,ni->n',pr,ta),den,where=den>0,out=np.zeros(len(pr)))
    var=pr.var(1)/(ta.var(1)+1e-12)
    rms=np.sqrt((pr**2).mean(1))/np.maximum(np.sqrt((ta**2).mean(1)),1e-12)
    people=KEYS[HELD,1]
    def stats(a): return dict(mean=float(a.mean()),median=float(np.median(a)),std=float(a.std()))
    return {**{k:dict(clips=stats(a),subjects=stats(np.array([a[people==s].mean() for s in SUBJECTS]))) for k,a in
               (('cosine',cos),('variance_ratio',var),('rms_ratio',rms))},'zero_norm_clips':int((den==0).sum())}


def evaluate(access, ours_only=False):
    harness=historic('step21_pose_metrics',GEMINI/'UnifiedDualHeadRouter'/'eval_harness.py')
    seeds=(42,) if access.smoke else SEEDS
    ours=load_prediction(access,'ours_v2_E04',seeds)
    base={m:{} for m in MODELS}
    for m in (() if ours_only else MODELS):
        for seed in SEEDS:
            tag=f'{m}_E04_seed{seed}'
            if prediction_path(access,tag).is_file(): base[m][seed]=load_prediction(access,tag,(seed,))['pred']
    # Validate all available predictions and mandatory Tier 1 before opening GT.
    primary=[m for m in MODELS if 42 in base[m]]
    required=[] if ours_only else ['hpeli'] if access.smoke else list(MODELS)
    missing=[m for m in required if m not in primary]
    if missing: raise RuntimeError(f'GT remains closed: missing seed-42 predictions for {missing}')
    gt=load_eval_pose(access); perm,h=permutation()
    score=lambda p:summarize(harness,p,gt)
    scores={'ours_v2':score(ours['pred']),'const_sentinel':score(ours['const_sentinel']),
            'e04_permuted':score(ours['pred'][perm]),'const_root_fused_rel':score(ours['const_root_fused_rel'])}
    single={str(s):score(p) for s,p in zip(seeds,ours['pred_members'])}
    baseline_seeds={}; audits={}
    for m,available in base.items():
        if not available: continue
        members={str(seed):score(p) for seed,p in available.items()}
        baseline_seeds[m]=dict(seeds=members,mean_std=aggregate(list(members.values())) if set(available)==set(SEEDS) else None)
        if m not in primary: continue
        pred=available[42]; scores[m]=members['42']
        static=score(np.broadcast_to(pred.mean(1,keepdims=True),pred.shape)); key=m+'_static'
        audits[m]=dict(dynamic=dynamics(pred,gt),original=scores[m],static=static,
                       tests=adjust([pair({**scores,key:static},key,m,k) for k in METRICS]))
    source=json.loads((access.out/'logs'/'ours_v2_E04_frozen.json').read_text(encoding='utf-8'))
    result=dict(version=VERSION,mode=access.mode,scope='ours_only' if ours_only else 'benchmark',subjects=SUBJECTS,clips=270,target_frames=FRAMES.tolist(),e04_perm_hash=h,
                scores=scores,ours_single_seed=single,ours_mean_std=aggregate(list(single.values())),baseline_seeds=baseline_seeds,
                statistics=families(scores,primary),staticization=audits,
                source={k:source[k] for k in ('physical','calibration','source_wall_seconds')})
    path=access.out if access.smoke else access.out/'outputs'
    if ours_only: path=path/'ours_only'
    write_json(path/'step21_e04_results.json',result)
    write_text(path/'step21_e04_summary.csv',csv_rows(result))
    write_text(path/'STEP21_E04_FINAL_REPORT.md',render(result))
    print(path/'STEP21_E04_FINAL_REPORT.md',flush=True)


def csv_rows(res):
    f=io.StringIO(); cols=('kind','name','subject',*METRICS,'root_rmse_x','root_rmse_y','root_rmse_z','left','right','metric',
                          'mean_delta_mm','diff_std_mm','win_count','n_subjects','exact_count','exact_p','mc_p','exact_p_holm','mc_p_holm')
    w=csv.DictWriter(f,cols,lineterminator='\n'); w.writeheader()
    def series(kind,model,sc):
        for sub,v in {'overall':sc['overall'],**sc['by_subject']}.items():
            w.writerow(dict(kind=kind,name=model,subject=sub,**{k:v[k] for k in METRICS},
                            **dict(zip(cols[7:10],v['root_rmse_xyz_mm']))))
    for name,sc in res['scores'].items(): series('score',name,sc)
    for seed,sc in res['ours_single_seed'].items(): series('member',f'ours_seed{seed}',sc)
    for m,d in res['baseline_seeds'].items():
        for seed,sc in d['seeds'].items(): series('baseline_seed',f'{m}_seed{seed}',sc)
    for fam in res['statistics']:
        for t in fam['tests']: w.writerow(dict(kind='test',name=fam['name'],**t))
    for m,a in res['staticization'].items():
        series('staticized',m,a['static'])
        for t in a['tests']: w.writerow(dict(kind='static_test',name=m,**t))
    return f.getvalue()


def render(res):
    phi=res['source']['physical']; cfg=res['source']['calibration']; fmt=lambda v:' / '.join(f'{x:.3f}' for x in v)
    lines=['# Step 21 — E04 Blind Final Evaluation','',
           '**Synthetic smoke only (no real data; not a benchmark result).**' if res['mode']=='smoke' else '**Formal E04 blind evaluation.**','',
           'Pre-registered Step 21 candidate: `geo_proto_e2e + V3`, source-only Rule A `R < 5.0`. P1 did not approve its separate `R < 2.0` candidate for freezing.',
           '10 subjects, 270 clips, 17 joints, 50 frames; all pose errors are in mm.',
           ('Candidate and internal controls only. External baselines were not read or scored.' if res.get('scope')=='ours_only'
            else 'Official baselines use WiFi only; seed 42 is primary.'),
           f'Source R (XYZ): {fmt(phi["ratio_xyz"])}; locks: {phi["locked_xyz"]}; root γ: {cfg["gamma_xyz"]}; T_rel={cfg["T_rel"]:g}.',
           f'Within-room permutation hash: **{res["e04_perm_hash"]}**.','',
           '| Model/control | Abs | Root | Rel | PA | Root RMSE XYZ |','|---|---:|---:|---:|---:|---|']
    def score_row(name,v): return f'| {name} | '+' | '.join(f'{v[k]:.3f}' for k in METRICS)+f' | {fmt(v["root_rmse_xyz_mm"])} |'
    lines.extend(score_row(k,s['overall']) for k,s in res['scores'].items())
    lines+=['','## Members and seeds','', '| Member | Abs | Root | Rel | PA | Root RMSE XYZ |','|---|---:|---:|---:|---:|---|']
    lines.extend(score_row(f'ours seed {k}',v['overall']) for k,v in res['ours_single_seed'].items())
    for m,d in res['baseline_seeds'].items():
        lines.extend(score_row(f'{m} seed {k}',v['overall']) for k,v in d['seeds'].items())
    def uncertainty(name,a): return f'- {name} mean ± population SD (Abs / Root / Rel / PA): '+' / '.join(f'{a[k]["mean"]:.3f} ± {a[k]["std"]:.3f}' for k in METRICS)
    if res['ours_mean_std']: lines+=['',uncertainty('Ours',res['ours_mean_std'])]
    lines.extend(uncertainty(m,d['mean_std']) for m,d in res['baseline_seeds'].items() if d['mean_std'])
    lines+=['','## Paired inference','', 'All exact tests enumerate 1024 flips without a +1 correction. MC control uses 10,000 seed-42 draws with +1 correction. Deltas are left − right; lower is better. Seeds are descriptive replicates, not extra subjects.','']
    def test_table(tests):
        items=['| Left | Right | Metric | Δ mm | SD mm | Wins / 10 | Exact count | Raw exact p | Holm exact p | MC p | Holm MC p |',
               '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for t in tests:
            items.append(f'| {t["left"]} | {t["right"]} | {t["metric"]} | {t["mean_delta_mm"]:+.3f} | {t["diff_std_mm"]:.3f} | {t["win_count"]}/10 | {t["exact_count"]}/1024 | {t["exact_p"]:.6f} | {t["exact_p_holm"]:.6f} | {t["mc_p"]:.6f} | {t["mc_p_holm"]:.6f} |')
        return items
    for f in res['statistics']:
        lines+=['',f'### {f["name"]} (m={f["size"]})','']
        if f['status']=='complete': lines+=test_table(f['tests'])
        else: lines+=['Not evaluated: the pre-registered family is incomplete ('+', '.join(f['missing'])+').']
    lines+=['','## Baseline dynamics and staticization','',
            '| Baseline | Mean dynamic cosine | Mean variance ratio | Mean RMS ratio | Static Abs / Root / Rel / PA |',
            '|---|---:|---:|---:|---|']
    for m,a in res['staticization'].items():
        d=a['dynamic']; lines.append(f'| {m} | '+ ' | '.join(f'{d[k]["clips"]["mean"]:.4f}' for k in ('cosine','variance_ratio','rms_ratio'))+f' | {fmt([a["static"]["overall"][k] for k in METRICS])} |')
    for m,a in res['staticization'].items(): lines+=['',f'### {m}: static − original (separate four-endpoint Holm family)','',*test_table(a['tests'])]
    return '\n'.join(lines+['','[Per-subject JSON](step21_e04_results.json) · [Summary CSV](step21_e04_summary.csv)',''])


def main():
    p=argparse.ArgumentParser(description=__doc__); mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true'); mode.add_argument('--full',action='store_true')
    p.add_argument('--ours-only',action='store_true',help='Score the candidate and internal controls; skip all external baselines.')
    args=p.parse_args()
    access=Access('smoke' if args.smoke else 'full','evaluation'); install_data_guard(access)
    with run_lock(access.out,'evaluation'),threadpool_limits(limits=1): evaluate(access,args.ours_only)


if __name__=='__main__': main()

