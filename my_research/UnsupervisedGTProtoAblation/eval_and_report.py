"""Read-only historical comparisons and post-fit P2 diagnostics/reports."""
import argparse
import csv
import io

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

from p2_io import (ALL,BASELINES,BL,EVAL,FRAMES,P1,ROOMS,ROOM_ID,SUBJECT,TF,V1,VERSION,fold,ground_truth,guarded,
                   historical_module,mode_dir,permutation,read_json,text,verify_order,write_json)

HARNESS=historical_module('p2_step20_eval',EVAL)
END=HARNESS.ENDPOINTS
SENTINEL=dict(zip(END,(227.957,183.267,115.357,102.716)))
MAIN='unsupervised_v3'
NAMES=('constant','permuted','supervised_v2_candidate','supervised_v1',*BASELINES)


def summarize(pred,gt):
    """Reuse exact pose metric implementation, grouping only by room/person."""
    metrics=HARNESS.metric_arrays(pred,gt)
    def group(mask):
        return {**{k:float(metrics[k][mask].mean()) for k in END},
                'root_rmse_xyz_mm':np.sqrt(metrics['root_mse_xyz_mm2'][mask].mean(0)).tolist()}
    return dict(overall=group(np.ones(len(ALL),dtype=bool)),
                **{r:group(ROOM_ID==i) for i,r in enumerate(ROOMS)},
                by_subject={f'S{s:02d}':group(SUBJECT==s) for s in range(1,31)})


def frozen_predictions():
    path=V1/'ours_E01_E03_pred.npz'; verify_order(path,ALL)
    with np.load(guarded(path),allow_pickle=False) as z:
        assert z['version'].item()=='frozen-dual-head-v1'
        result=z['const_pred_abs'],z['pred_abs']
    for a in result: assert a.shape==(810,50,17,3) and np.isfinite(a).all()
    return result


def sentinel(gt,pred=None):
    score=summarize(frozen_predictions()[0] if pred is None else pred,gt)
    for k,v in SENTINEL.items(): assert abs(score['overall'][k]-v)<.05,(k,score['overall'][k],v)
    return score


def baseline_scores(gt):
    for model in BASELINES:
        parts=[]
        for room in ROOMS:
            _,held=fold(room); path=BL/'predictions'/f'{model}_{room}_seed42.npz'; verify_order(path,held)
            with np.load(guarded(path),allow_pickle=False) as z:
                assert z['version'].item()=='baseline-loro-v1' and z['mode'].item()=='native_abs'
                assert not z['smoke'].item() and z['model'].item()==model and z['seed'].item()==42
                np.testing.assert_array_equal(z['target_frames'],FRAMES); pred=z['pred']
            assert pred.shape==(270,50,17,3) and np.isfinite(pred).all()
            parts.append(pred)
        yield model,summarize(np.concatenate(parts),gt)


def posthoc_action_diagnostic(source_rows,cluster_ids):
    """Only this function decodes recording action labels, after predictions exist."""
    verify_order(TF,ALL)
    with np.load(guarded(TF),allow_pickle=False) as z:
        action=z['keys'][source_rows,2]
    rng=np.random.default_rng(42); people=SUBJECT[source_rows]
    subject=float(normalized_mutual_info_score(people,cluster_ids)); a=float(normalized_mutual_info_score(action,cluster_ids))
    null=[normalized_mutual_info_score(people,rng.permutation(cluster_ids)) for _ in range(128)]
    p95=float(np.quantile(null,.95)); sizes=np.bincount(cluster_ids,minlength=27)
    return dict(cluster_sizes=sizes.tolist(),size_min=int(sizes.min()),size_median=float(np.median(sizes)),size_max=int(sizes.max()),
                singleton_clusters=np.flatnonzero(sizes==1).tolist(),nmi_subject=subject,nmi_action=a,
                ari_action=float(adjusted_rand_score(action,cluster_ids)),
                ami_subject=float(adjusted_mutual_info_score(people,cluster_ids)),
                subject_null_nmi_mean=float(np.mean(null)),subject_null_nmi_p95=p95,subject_nmi_exceeds_null_p95=subject>p95)


def report(res):
    s=res['scores']; out=['# P2 — 无监督 GT 原型消融','',
        f"**{'Smoke：2 epoch、单种子 42，仅验证管线；不得作为正式对比结论。' if res['smoke'] else '正式：80 epoch，测试成员 42 / 43 / 44。'}**",'',
        '仅 E01–E03、30 人、810 段；17 关节、50 帧、mm。任务为无人工动作标签，**并非无姿态监督**：簇和损失使用源域 3D-GT。',
        '外折两源房共用无监督簇坐标系，因此内折验证源房的 GT 曾参与定义共享簇；内折模型、标准化及 native 几何库仅拟合内折训练房。留出外房 GT 只进入此评估器。',
        '簇缺席内折训练房时，用训练房常量填原型并屏蔽该簇 logits；不借用内折验证房几何。物理方差对不平衡簇使用受试者内正交投影，逐轴阈值 R < 5；L2 联合选 γ，T_rel=1。',
        '监督 v2 为 P1 的 `geo_proto_e2e + V3` 候选，P1 未将其冻结。','',
        '## 1. 姿态误差','', '| 方法 | 分割 | Abs | Root | Rel | PA | Root RMSE X / Y / Z |',
        '|---|---|---:|---:|---:|---:|---|']
    for model,score in s.items():
        for key in ('overall',*ROOMS):
            row=score[key]; metrics=' | '.join(f'{row[k]:.3f}' for k in END); xyz=' / '.join(f'{v:.3f}' for v in row['root_rmse_xyz_mm'])
            out.append(f'| {model} | {key} | {metrics} | {xyz} |')
    out+=['','## 2. 簇与源域根路由','', '| 留出 | 簇大小 min / median / max | NMI 受试者 | 受试者机会 p95 | AMI 受试者 | NMI 动作 | ARI 动作 | R_X / R_Y / R_Z | 锁定轴 | γ_X / γ_Y / γ_Z |',
          '|---|---|---:|---:|---:|---:|---:|---|---|---|']
    for r,d in res['folds'].items():
        phy=d['physical']; diag=d['cluster']; active=', '.join(ax for ax,x in zip('XYZ',phy['locked']) if x) or '无'
        size=f'{diag["size_min"]} / {diag["size_median"]:g} / {diag["size_max"]}'
        nums=' | '.join(f'{diag[k]:.3f}' for k in ('nmi_subject','subject_null_nmi_p95','ami_subject','nmi_action','ari_action'))
        ratio=' / '.join(f'{x:.3f}' for x in phy['ratio']); gamma=' / '.join(f'{x:g}' for x in d['calibration']['root']['gamma_xyz'])
        out.append(f'| {r} | {size} | {nums} | {ratio} | {active} | {gamma} |')
    out+=['','受试者 NMI 的机会水平通过 128 次保留边际频数的簇 ID 打乱估计；不据此调整模型。动作 NMI/ARI 仅事后计算。',
          '', '## 3. 配对符号翻转检验','',f"置换校验 hash：**{res['perm_hash']}**；样本为 30 名受试者、双侧、10,000 次、seed 42。36 项检验共用一个 Holm 家族。数值顺序为 Abs / Root / Rel / PA。",'',
          '| 对照 | P2 − 对照 (mm) | Holm p | 胜出人数 / 30 |','|---|---|---|---|']
    for name in NAMES:
        rows=[x for x in res['tests'] if x['right']==name]
        assert tuple(x['metric'] for x in rows)==END
        out.append('| '+name+' | '+' / '.join(f'{x["mean_delta_mm"]:+.3f}' for x in rows)+' | '+' / '.join(f'{x["p_holm"]:.4f}' for x in rows)+' | '+' / '.join(str(x['wins']) for x in rows)+' |')
    out+=['','## 4. 成员种子','']
    if res['seed_aggregate']:
        out+=['| 统计 | Abs | Root | Rel | PA |','|---|---:|---:|---:|---:|']
        for seed,t in res['single_seed'].items(): out.append(f'| {seed} | '+' | '.join(f'{t["overall"][k]:.3f}' for k in END)+' |')
        out.append('| 均值 ± 总体标准差 | '+' | '.join(f'{res["seed_aggregate"][k]["mean"]:.3f} ± {res["seed_aggregate"][k]["std"]:.3f}' for k in END)+' |')
    else: out.append('Smoke 只有 seed 42；不计算跨种子标准差。')
    return '\n'.join(out+['','[完整 JSON](p2_results.json) · [汇总 CSV](p2_summary.csv)',''])


def csv_report(res):
    ss=io.StringIO(); fields=['kind','model','split','seed',*END,'root_rmse_x','root_rmse_y','root_rmse_z','metric','mean_delta_mm','p','p_holm','wins']
    wr=csv.DictWriter(ss,fields,lineterminator='\n'); wr.writeheader()
    for kind,model,seed,s in [('score',m,'',s) for m,s in res['scores'].items()]+[('seed',MAIN,seed,s) for seed,s in res['single_seed'].items()]:
        for r in ('overall',*ROOMS):
            sc=s[r]; wr.writerow(dict(kind=kind,model=model,split=r,seed=seed,**{k:sc[k] for k in END},
                **dict(zip(('root_rmse_x','root_rmse_y','root_rmse_z'),sc['root_rmse_xyz_mm']))))
    if res['seed_aggregate']:
        for stat in ('mean','std'):
            wr.writerow(dict(kind='seed_'+stat,model=MAIN,split='overall',**{k:res['seed_aggregate'][k][stat] for k in END}))
    for t in res['tests']:
        wr.writerow(dict(kind='paired_test',model=t['right'],**{k:t[k] for k in ('metric','mean_delta_mm','p','p_holm','wins')}))
    return ss.getvalue()


def evaluate(smoke):
    from train_unsup_proto import checked_pack
    directory=mode_dir(smoke); gt=ground_truth(ALL); const,v1=frozen_predictions()
    perm,h=permutation(); scores={'constant':sentinel(gt,const),'supervised_v1':summarize(v1,gt)}
    p1=read_json(P1/'phys_root_router_results.json'); assert p1['perm_hash']==h
    ref=p1['models']['geo_proto_e2e']['V3_ruleA_l2_reuseTrel']['scores']
    scores['supervised_v2_candidate']={k:ref[k] for k in ('overall',*ROOMS,'by_subject')}
    scores.update(baseline_scores(gt))
    parts=[]; rel=[]; single=[]; details={}
    for room in ROOMS:
        src,_=fold(room); pack=checked_pack(room,smoke)
        log=read_json(directory/'logs'/f'train_{room}.json')
        assert log['status']=='completed' and log['held_room']==room and log['epochs']==(2 if smoke else 80)
        diag=posthoc_action_diagnostic(src,pack['source_cluster_ids']); assert diag['cluster_sizes']==log['cluster_sizes']
        diag.update(held_room=room,inertia=log['inertia'],inner_missing_clusters=log['inner_missing_clusters'])
        write_json(directory/'logs'/f'cluster_diag_{room}.json',diag)
        details[room]=dict(cluster=diag,physical=log['physical'],calibration=log['calibration'],device=log['device'],wall_seconds=log['wall_seconds'])
        parts.append(pack['pred_routed']); rel.append(pack['const_root_fused_rel']); single.append(pack['pred_routed_members'])
    scores[MAIN]=summarize(np.concatenate(parts),gt)
    scores['permuted']=summarize(np.concatenate([p[perm] for p in parts]),gt)
    scores['const_root_fused_rel']=summarize(np.concatenate(rel),gt)
    scores={k:scores[k] for k in (MAIN,*NAMES,'const_root_fused_rel')}
    tests=HARNESS.paired_holm_tests(scores,[(MAIN,name,END) for name in NAMES],seed=42,draws=10_000)
    for t in tests:
        a,b=(scores[t[k]]['by_subject'] for k in ('left','right')); k=t['metric']
        assert t['subjects']==30 and set(a)==set(b)
        t['wins']=sum(a[s][k]<b[s][k]-1e-12 for s in a)
    seeds=(42,) if smoke else (42,43,44)
    single_seed={str(s):summarize(np.concatenate([a[i] for a in single]),gt) for i,s in enumerate(seeds)}
    vals=np.array([[v['overall'][k] for k in END] for v in single_seed.values()])
    agg=None if smoke else {k:dict(mean=float(m),std=float(d)) for k,m,d in zip(END,vals.mean(0),vals.std(0))}
    res=dict(version=VERSION,smoke=smoke,rooms=ROOMS,n_clips=810,n_subjects=30,target_frames=FRAMES.tolist(),
             perm_hash=h,folds=details,scores=scores,tests=tests,single_seed=single_seed,seed_aggregate=agg,
             stats=dict(seed=42,draws=10000,two_sided=True,holm_family='9 comparisons x 4 metrics'))
    output=directory/'outputs'
    write_json(output/'p2_results.json',res)
    text(output/'p2_summary.csv',csv_report(res)); text(output/'P2_UNSUP_REPORT.md',report(res))
    print('P2 evaluation saved:',output,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__); mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true'); mode.add_argument('--full',action='store_true')
    with threadpool_limits(limits=1): evaluate(parser.parse_args().smoke)


if __name__=='__main__': main()
