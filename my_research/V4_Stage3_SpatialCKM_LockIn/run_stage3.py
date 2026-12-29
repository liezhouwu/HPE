"""Spatial CKM lock-in entry point. No wall-clock cutoff is imposed."""
import argparse
import csv
import io
import json
import subprocess
import sys
from time import perf_counter

from config import OUT, PYTHON, FRAMES, KEYS, METRICS, PERSONS, ROOMS, SEED, audit, safe, save, write_text
import numpy as np
import torch

from data_reuse import check, load
from spatial_ckm_eval import BUDGETS, TEMPORAL_BUDGETS, Scores, as_dict, evaluate, predict
from stats_utils import family
from temporal_shrinkage import GRID, Temporal, inner_records, transform


def statistics(by):
    ar = ('abs_mpjpe_mm','root_err_mm')
    def paired(a,b,metric,cols):
        return a,b,metric,*[np.stack([by[name][q][cols] for q in range(30)]) for name in (a,b)]
    pairs = [('3x3/GPR','1x27/GPR'),('6x3/GPR','1x27/GPR'),('3x3/GPR','ours_v2'),
             ('3x3/GPR','Baseline_3D_EB'),('9x3/GPR','Upper_Nystrom_GPR_F3')]
    a = [paired(x,y,ar,[0,1]) for x,y in pairs]
    b = [paired(f'{budget}/{m}',f'{budget}/T0',ar,[0,1]) for budget in TEMPORAL_BUDGETS for m in ('T1','T2','T3')]
    c = [paired('K9_Composite_Oracle','ours_v2',METRICS[2:],[2,3]),
         paired('9x3/T_locked','K9_Composite_Oracle',METRICS,[0,1,2,3])]
    return {name:family(p) for name,p in [('A_spatial',a),('B_temporal',b),('C_oracle',c)]}


def oracle(h, scores, qids, path, mode, device):
    subprocess.run([str(safe(PYTHON)),'-B',str(safe(OUT/'k9_tf105_oracle.py')), '--mode',mode,'--device',str(device)],check=True)
    with np.load(safe(path/'k9_predictions.npz'),allow_pickle=False) as z:
        np.testing.assert_array_equal(z['subjects'],qids)
        np.testing.assert_array_equal(z['keys'],KEYS.reshape(30,27,3)[qids])
        np.testing.assert_array_equal(z['frames'],FRAMES)
        np.testing.assert_allclose(z['gt'],h['gt'][qids].cpu().numpy(),rtol=0,atol=1.e-5)
        z = dict(z)
    if not np.isfinite(z['logits']).all() or not np.isfinite(z['rel']).all():
        raise ValueError('Invalid Oracle outputs')
    cls = {}
    for i,q in enumerate(qids):
        logits = z['logits'][i]
        order = np.argsort(-logits,axis=1,kind='stable')
        a = np.arange(27)
        rel = torch.as_tensor(z['rel'][i:i+1],device=device,dtype=h['gt'].dtype)
        val = h['metric'](h['gt'][q:q+1],h['a3'][q:q+1],rel)[0].cpu().numpy()
        scores.add('K9_Composite_Oracle',q,val)
        cls[PERSONS[q]] = dict(top1=float((order[:,0]==a).mean()),top3=float((order[:,:3]==a[:,None]).any(1).mean()),
                              rel_mpjpe_mm=float(val[2]),pa_mpjpe_mm=float(val[3]))
    def mean(ids):
        rows = [cls[PERSONS[q]] for q in ids]
        return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return dict(overall=mean(qids),rooms={r:mean(ids) for j,r in enumerate(ROOMS) if (ids:=[q for q in qids if q//10==j])},
                by_subject=cls,epochs=int(z['epochs']),params=int(z['params'][0]),seed=SEED,
                seconds=z['seconds'].tolist(),configs=json.loads(z['configs'].item()))


def lock_config(h, temporal, scores, smoke):
    if smoke:
        return dict(status='smoke_only',eligible_for_target_eval=False,reason='No full N=30 evaluation')
    # Refit the recipe on all three development rooms for future use.
    # This is a development fit, never substituted for the nested LORO scores.
    all_source = {}
    for method in GRID:
        best = min((*np.mean([temporal.source_scores[r][b][method,p] for r in ROOMS for b in ('3x9','9x3')],axis=0),p) for p in GRID[method])
        all_source[method]=dict(source_abs_mm=best[0],source_root_mm=best[1],p=best[2])
    op = min(all_source,key=lambda m:(all_source[m]['source_abs_mm'],all_source[m]['source_root_mm'],m))
    gp = [h['folds'][r]['config']['models']['GPR_Gated']['params'] for r in ROOMS]
    gp_selected = max(gp,key=gp.count)
    # Re-audit the actual fixed GPR/temporal recipe, not the room-specific
    # operators that happened to pass the nested LORO check.
    candidates = tuple(dict.fromkeys(('T0',op)))
    metrics = {m:[] for m in candidates}
    tails = {m:[] for m in candidates}
    for (q,budget), rows in temporal.buffer.items():
        if budget!='9x3':
            continue
        for pairs,y,v,eb,_,rank in rows:
            if gp[q//10]==gp_selected:
                device=h['root'].device
                y,v=y.to(device),v.to(device)
            else:
                res=predict(h,q,pairs,gpr_only=True,gp_override=gp_selected)
                y,v=res['GPR'],res['variance']
            for method in candidates:
                vrow=scores.measure(q,transform(y,v,method,all_source[method]['p']))
                metrics[method].append(vrow)
                if q//10==2:
                    tails[method].append(float(vrow[0]-eb[0]))
    checks={m:dict(abs_mm=float(np.mean(metrics[m],axis=0)[0]),
                   E03_abs_gt10=int((np.asarray(tails[m])>10).sum()),
                   E03_worst_delta_abs_mm=max(tails[m])) for m in candidates}
    common=dict(checked_candidates=checks,seed=SEED,frames=FRAMES.tolist(),protocols=BUDGETS)
    safe_candidates = [m for m in candidates if checks[m]['E03_abs_gt10']==0]
    if not safe_candidates:
        return dict(status='no_safe_candidate',eligible_for_target_eval=False,**common)
    method=min(safe_candidates,key=lambda m:(checks[m]['abs_mm'], m))
    return dict(status='locked_on_development_only',eligible_for_target_eval=True,method=f'9x3/{method}',subjects=9,clips_per_subject=3,
                feature='F3 with clip means concatenated',gpr=gp_selected,temporal=dict(method=method,**all_source[method]),
                temporal_all_source=all_source,eb=dict(prior='source subject residual mean',variance='within-room centered source per-subject GT pelvis-mean variance divided by K'),**common)


def render(summary, lock):
    lines = ['# V4 Stage 3 — Spatial CKM Lock-In','',f"模式：**{summary['mode']}**；评估受试者 N={summary['n_subjects']}；总耗时 {summary['wall_seconds']:.1f} s。",
             '仅 E01–E03；原生 104K CNN 输入为 5×24×50 时频谱，非 105 维统计支路。',
             'Abs/Root/Rel/PA（mm）先受试者内聚合，再按受试者等权；分轴 RMSE 对受试者等权的 MSE 开方。',
             '空间秩按支持受试者骨盆中心计算。尾部对照为同一批支持样本的 EB-only 平移。', '']
    if summary['mode']=='smoke':
        lines += ['仅 E01 前两名查询受试者，每预算 R=2、CNN 2 epoch。历史回放覆盖完整三房。无跨房时序选参或正式显著性结论。','']
    lines += ['## 历史回放','','| 项目 | 实测 | 最大误差 (mm) |','|---|---|---:|']
    for name,row in summary['replay'].items():
        lines.append(f"| {name} | {' / '.join(f'{v:.6f}' for v in row['observed'])} | {row['max_delta_mm']:.6f} |")
    lines += ['', '## 空间预算、时序与 K=9 对照','','| 方法 | 范围 | Abs | Root | Rel | PA | RMSE X/Y/Z |','|---|---|---:|---:|---:|---:|---|']
    for name, entry in summary['metrics'].items():
        for room, v in [('Overall',entry['overall']),*entry['rooms'].items()]:
            lines.append(f"| {name} | {room} | " + ' | '.join(f'{v[k]:.3f}' for k in METRICS) + ' | ' + '/'.join(f"{v[f'root_rmse_{k}_mm']:.3f}" for k in 'xyz')+' |')
    lines += ['', '## 尾部安全（总体和分房，逐人见 JSON/CSV）','',
              '| 方法 | 房间 | Abs M / Med / P90 / P95 / Max | Root M / Med / P90 / P95 / Max | Worst Δ Abs/Root vs EB | Abs +10 mm 事件 | 秩 |',
              '|---|---|---|---|---|---:|---|']
    for name, group in summary['safety'].items():
        for room in ('Overall',*ROOMS):
            if room not in group:
                continue
            r=group[room]; dist=lambda k:'/'.join(f"{r[k][z]:.2f}" for z in ('mean','median','p90','p95','max'))
            lines.append(f"| {name} | {room} | {dist('abs')} | {dist('root')} | {r['worst_delta_abs_mm']:.2f}/{r['worst_delta_root_mm']:.2f} | {r['count_abs_gt10']}/{r['n_trials']} | {r['observed_ranks']} |")
    lines += ['', '## 时序选参、对照及锁型','', '正式模式的选参使用外折内部两源房互验重建的轨迹及同房支持；不把其余房的外折指标直接拿来选参。']
    for room, d in summary['temporal'].items():
        lines.append(f"- {room}: source={d['source_rooms']}; σ={d['operators']['T2']['p']}; α={d['operators']['T3']['p']}; 按源域 Abs 优先选 {d['winner']}。")
    lines.append(f"- 9×3 / 源域选时序算子 Abs: {summary['metrics']['9x3/T_locked']['overall']['abs_mpjpe_mm']:.3f} mm（目标：<200 mm）。")
    lines.append(f"- 锁型状态：`{lock['status']}`。帧序对照在应用时序算子后逆置换；T0/T1/T3 与帧置换可交换，另保留 T2 专项对照。")
    if 'checked_candidates' in lock:
        lines.append(f"- 固定迁移配方的 E03 尾部复核：`{lock['checked_candidates']}`。只要任一合法折 Abs 比配对 EB 恶化超过 10 mm，该配方就不能锁型。")
    lines += ['', '| 预算 | 对照 | 范围 | 对应未洗牌方法 | Δ Abs (mm) | Δ Root (mm) |', '|---|---|---|---|---:|---:|']
    for budget in TEMPORAL_BUDGETS:
        for name in ('frame_shuffle','T2_frame_shuffle','clip_label_shuffle'):
            arm = f'{budget}/{name}'
            if arm not in summary['metrics']:
                continue
            ref = f'{budget}/T2' if name=='T2_frame_shuffle' else f'{budget}/T_locked'
            a, b = (summary['metrics'][x] for x in (arm,ref))
            for r in ('Overall',*a['rooms']):
                x,y = (v['overall'] if r=='Overall' else v['rooms'][r] for v in (a,b))
                lines.append(f"| {budget} | {name} | {r} | {ref} | {x[METRICS[0]]-y[METRICS[0]]:+.3f} | {x[METRICS[1]]-y[METRICS[1]]:+.3f} |")
    lines += ['', '## K=9 原生幅值原型分类','', '| 范围 | Top-1 | Top-3 | Rel | PA |','|---|---:|---:|---:|---:|']
    for room,d in [('Overall',summary['oracle']['overall']),*summary['oracle']['rooms'].items()]:
        lines.append(f"| {room} | {d['top1']:.2%} | {d['top3']:.2%} | {d['rel_mpjpe_mm']:.3f} | {d['pa_mpjpe_mm']:.3f} |")
    if summary['oracle_gap'] is not None:
        lines += ['', '逼近率 = (Zero-shot − 9×3 时序) / (Zero-shot − 243 段 Composite Oracle)，不截断；非正分母不定义。',f"`{summary['oracle_gap']}`"]
    for family_name, rows in summary['statistics'].items():
        lines += ['', f'## {family_name}（N=30）','','| 左 | 右 | 指标 | Δ 左−右 | 胜场 | raw p | Holm p |','|---|---|---|---:|---:|---:|---:|']
        for d in rows:
            lines.append(f"| {d['left']} | {d['right']} | {d['metric']} | {d['delta']:+.3f} | {d['wins']}/30 | {d['raw_p']:.5g} | {d['holm_p']:.5g} |")
    return '\n'.join(lines)+'\n'


def csv_save(path, rows):
    csv_text = io.StringIO(newline='')
    writer = csv.DictWriter(csv_text,fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    write_text(path,csv_text.getvalue())


def run(mode,device):
    started = perf_counter()
    torch.set_num_threads(1)
    smoke = mode=='smoke'
    qids = list(range(2 if smoke else 30))
    path = OUT/mode
    stage = perf_counter()
    h = load(device)
    load_seconds = perf_counter()-stage
    stage = perf_counter()
    with torch.inference_mode():
        scores = Scores(h)
        temporal = Temporal(h,scores)
        evaluate(h,qids,scores,temporal,smoke)
        inner = {}
        if not smoke:
            from pose import geometry, history, views
            raw = history.load()
            for held in ROOMS:
                print(f'Temporal inner source-source evaluation for {held}',flush=True)
                _, source = views(raw,np.arange(810),held,device)
                inner[held] = inner_records(h,held,source,geometry)
        cfg = temporal.finish(smoke,inner)
    spatial_seconds = perf_counter()-stage
    stage = perf_counter()
    oracle_result=oracle(h,scores,qids,path,mode,device)
    oracle_seconds=perf_counter()-stage
    by, result = scores.aggregate()
    if not smoke:
        h['replay']['Upper_Nystrom_GPR_F3_Root'] = check('Upper Nyström Root',result['Upper_Nystrom_GPR_F3']['overall']['root_err_mm'],h['historical_upper']['overall']['root_err_mm'])
    safety = scores.safety()
    tests = statistics(by) if not smoke else {}
    lock = lock_config(h,temporal,scores,smoke)
    gap=None
    if not smoke:
        gap={}
        for k in METRICS:
            base, candidate, upper = (result[name]['overall'][k] for name in ('ours_v2','9x3/T_locked','K9_Composite_Oracle'))
            gap[k]=dict(ratio=(base-candidate)/(base-upper) if base-upper>1.e-6 else None,
                        denominator_mm=base-upper,residual_mm=candidate-upper)
    csv_save(path/'per_subject.csv',[dict(method=m,subject=PERSONS[q],room=ROOMS[q//10],**as_dict(v)) for m,people in by.items() for q,v in people.items()])
    csv_save(path/'calibration_trials.csv',scores.trials)
    summary=dict(mode=mode,n_subjects=len(qids),device=str(device),replay=h['replay'],metrics=result,safety=safety,temporal=cfg,
                 oracle=oracle_result,oracle_gap=gap,statistics=tests,wall_seconds=perf_counter()-started,
                 timing=dict(replay_seconds=load_seconds,spatial_seconds=spatial_seconds,oracle_seconds=oracle_seconds))
    save(path/'metrics_summary.json',summary)
    save(path/'frozen_lockin_config.json',lock)
    write_text(path/'report.md',render(summary,lock))
    print(f'{mode} completed: {path} ({summary["wall_seconds"]:.2f}s)',flush=True)


if __name__=='__main__':
    sys.addaudithook(audit)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=('smoke','full'))
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    run(args.mode,torch.device(args.device))
