"""Evaluate saved residuals, mirror oracles, and frozen P2 compositions."""
import argparse
import importlib
from common import *
from scipy.stats import rankdata

train = importlib.import_module('01_train_pure_dyn')
PAIR_I, PAIR_J = np.triu_indices(50, k=10)
GAP = rankdata(PAIR_J-PAIR_I)
GAP -= GAP.mean()
GAP_SS = GAP @ GAP
POSE_NAMES = ('Rel','PA','rPA')


def cosine(a,b):
    a,b = a.reshape(len(a),-1),b.reshape(len(b),-1)
    den = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    return np.divide((a*b).sum(1),den,out=np.zeros_like(den),where=den>1e-12).clip(-1,1)


def ranks(x):
    a = rankdata(x,axis=1)
    return a-a.mean(1,keepdims=True)


def topology(x):
    r = ranks(-np.linalg.norm(x[:,PAIR_I]-x[:,PAIR_J],axis=-1).mean(-1))
    return r-((r@GAP)/GAP_SS)[:,None]*GAP


def speed(x):
    return ranks(np.sqrt(np.square(np.diff(x,axis=1)).sum(-1).mean(-1))/(np.diff(TARGET)[None,:]/10))


def error(x,y):
    return np.linalg.norm(x-y,axis=-1).mean((1,2))


def metrics(pred, shuffled, gt, base, baseline):
    # A zero-mean residual has no static shoulder/hip axis. Use the frozen P2 pose.
    mirror = chiral(pred,reference=base)
    direct = cosine(pred,gt)
    best = np.maximum(direct,cosine(mirror,gt))
    den = np.linalg.norm(gt.reshape(len(gt),-1),axis=1)
    num = np.linalg.norm(pred.reshape(len(gt),-1),axis=1)
    ratio = np.divide(num,den,out=np.zeros_like(num),where=den>1e-12)
    residual, zero = error(pred,gt),error(0,gt)
    composed = pose_errors(base+pred,baseline)
    mirrors = np.minimum(composed,pose_errors(base+mirror,baseline))
    controls = {'p2_only':pose_errors(base,baseline),'normal':composed,'chiral_oracle':mirrors,
                'output_time_reverse':pose_errors(base+train.reverse(pred),baseline),
                'input_frame_shuffle':pose_errors(base+shuffled,baseline)}
    values = dict(dyn_res_err=residual,zero_dyn_res_err=zero,dyn_improvement_mm=zero-residual,
                  dyn_cos=direct,chiral_dyn_cos=best,delta_chiral_cos=best-direct,r=ratio,r_over_2=ratio/2,
                  above_l2_break_even=(direct>ratio/2).astype(float),
                  topo_rho=cosine(topology(pred),topology(gt)),speed_rho=cosine(speed(pred),speed(gt)))
    regions = {}
    for label,joints in REGIONS.items():
        p,y,m=pred[:,:,joints],gt[:,:,joints],mirror[:,:,joints]
        d=cosine(p,y)
        regions[label]=dict(dyn_cos=d,chiral_dyn_cos=np.maximum(d,cosine(m,y)),
                            dyn_improvement_mm=error(0,y)-error(p,y),
                            chiral_dyn_improvement_mm=error(0,y)-np.minimum(error(p,y),error(m,y)))
    return values,regions,controls


def summarize(values,regions,controls,rows):
    weak = tuple(a for a in ACTIONS if subjects(values['dyn_cos'][ACTION[rows]==a],rows[ACTION[rows]==a]).mean()<.05)
    def reduce(x,ids):
        v=subjects(x[ids],rows[ids]).mean(0)
        return float(v) if v.ndim==0 else dict(zip(POSE_NAMES,v.tolist()))
    summary={}
    for label,actions in (GROUPS | {a:(a,) for a in ACTIONS} | {'weak_dyn_cos_lt_005':weak}).items():
        ids=np.isin(ACTION[rows],actions)
        if np.any(ids):
            summary[label]=dict(**{k:reduce(v,ids) for k,v in values.items()},
                                regions={r:{k:reduce(v,ids) for k,v in item.items()} for r,item in regions.items()},
                                composition={k:reduce(v,ids) for k,v in controls.items()})
    gates={}
    for label in ('chiral_18','weak_dyn_cos_lt_005'):
        gain=summary[label]['delta_chiral_cos'] if label in summary else None
        gates[label]=dict(gain=gain,reaches_015=None if gain is None else gain>=.15)
    return dict(groups=summary,weak_actions=weak,mirror_gates=gates)


def load(out,job,expected_rows):
    path=out/'preds'/job['prediction_file']
    with np.load(path,allow_pickle=False) as f:
        rows=f['clip_index']
        if (not np.array_equal(rows,expected_rows) or not np.array_equal(f['clip_keys'],np.asarray(KEYS)[rows])
            or not np.array_equal(f['target_frames'],TARGET)):
            raise ValueError(f'Invalid prediction identity: {path.name}')
        keys=('pred_dyn_50','pred_shuffle_50','pred_scaled_50','pred_scaled_shuffle_50')
        arrays=[f[k].astype(float) for k in keys]
        if any(a.shape!=(len(rows),50,17,3) or not np.isfinite(a).all() for a in arrays):
            raise ValueError(f'Invalid prediction arrays: {path.name}')
        return arrays


def evaluate(data,out,*,smoke=False,loao=False):
    jobs=json.loads((out/'training.json').read_text(encoding='utf-8'))['jobs']
    rows=np.sort(np.concatenate([test for _,_,test in outer_folds(loao,smoke)]))
    raw_gt,gt,base=(data[name][rows] for name in ('gt','d_gt','p2'))
    report=dict(n_clips=len(rows),n_subjects=len(set(SUBJECT[rows])),arms={},holm=[],
                reference_loro_d3_rel_mm={'2_chiral_gmed':115.079,'K2':107.418},
                mirror_axis='Frozen P2 static pose supplies a horizontal anatomical axis for zero-mean residuals.',
                weak_group='Actions whose mean dyn_cos across held-out subjects is below 0.05.',
                note=('Dynamic decoder and OOF folds exclude held actions. Frozen historical P2 saw those actions in its source rooms.' if loao else
                      'Chiral scores use held-out GT to select the better orientation for each metric.'))
    tests={'raw':[],'source_oof_scaled':[]}
    for arm in (train.ARMS[-1:] if loao else train.ARMS):
        selected=[job for job in jobs if job['arm']==arm]
        seeds=(42,) if smoke or loao else (42,43,44)
        if tuple(job['seed'] for job in selected)!=seeds:
            raise ValueError(f'Unexpected seeds for {arm}')
        arrays=np.stack([load(out,job,rows) for job in selected])
        aggregate=arrays.mean(0)
        summaries={}
        for mode,j in (('raw',0),('source_oof_scaled',2)):
            values,regional,control=metrics(aggregate[j],aggregate[j+1],gt,base,raw_gt)
            summaries[mode]=summarize(values,regional,control,rows)
            if len(rows)==810:
                for ref in ('p2_only','output_time_reverse','input_frame_shuffle'):
                    delta=subjects(control[ref][:,0]-control['normal'][:,0],rows)
                    row=dict(arm=arm,family=f'{mode}_composition_Rel',comparison=ref,**paired(delta))
                    tests[mode].append(row)
        seed_stats=[]
        for j,seed in enumerate(seeds):
            values,region,control=metrics(arrays[j,0],arrays[j,1],gt,base,raw_gt)
            score={k:float(subjects(v,rows).mean()) for k,v in values.items()}
            score.update({f'comp_{k}':v for k,v in zip(POSE_NAMES,subjects(control['normal'],rows).mean(0).tolist())})
            score['upper_limbs_dyn_cos']=float(subjects(region['Upper-Limbs']['dyn_cos'],rows).mean())
            seed_stats.append(dict(seed=seed,**score))
        across={k:dict(mean=float(np.mean([r[k] for r in seed_stats])),
                       sd=float(np.std([r[k] for r in seed_stats],ddof=1)) if len(seeds)>1 else None)
                for k in seed_stats[0] if k!='seed'}
        report['arms'][arm]=dict(**summaries,individual_seeds=seed_stats,seed_mean_sd=across,
                                 oof_alpha_by_fold={str(job['seed']):{f['fold']:f['alpha'] for f in job['folds']} for job in selected})
    report['holm']=[entry for family in tests.values() for entry in holm(family)]
    return report


def summary(report):
    lines=['# Stage 0B 纯动态与手性审计','',
           '| 划分 | 臂 | 动态误差 mm | dyn_cos | 手性余弦 | 镜像增益 | 双臂余弦 | 叠加 Rel | 叠加 PA | 叠加 rPA | P2 Rel | OOF 收缩后 Rel |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for protocol,data in report['protocols'].items():
        for arm,entry in data['arms'].items():
            row=entry['raw']['groups']['all_27']
            metrics=[row[k] for k in ('dyn_res_err','dyn_cos','chiral_dyn_cos','delta_chiral_cos')]
            metrics += [row['regions']['Upper-Limbs']['dyn_cos'],*row['composition']['normal'].values(),
                        row['composition']['p2_only']['Rel'],entry['source_oof_scaled']['groups']['all_27']['composition']['normal']['Rel']]
            lines.append(f'| {protocol} | {arm} | '+' | '.join(f'{v:.4f}' for v in metrics)+' |')
    lines+=['','镜像轴来自冻结的 P2 静态相对姿态。手性指标按段用真值选择较优方向。','']
    for protocol,data in report['protocols'].items():
        lines.append(f'## {protocol} 手性门禁与配对检验')
        lines.append('')
        for arm,entry in data['arms'].items():
            for group,g in entry['raw']['mirror_gates'].items():
                gain='不可用' if g['gain'] is None else f"{g['gain']:+.4f}"
                passed='不可用' if g['reaches_015'] is None else ('达到' if g['reaches_015'] else '未达到')
                lines.append(f'- {arm} · {group} 的镜像增益为 {gain}，{passed} +0.15 门槛。')
        if data['holm']:
            lines.extend(['','| 臂 | 检验族 | 对照 | Rel 改善 mm | Holm p | 胜场 |','|---|---|---|---:|---:|---:|'])
            for r in data['holm']:
                lines.append(f"| {r['arm']} | {r['family']} | {r['comparison']} | {r['delta']:+.4f} | {r['holm_p']:.6f} | {r['wins']}/{r['n']} |")
        lines+=['',data['note'],'']
    if report['mode']=='smoke':
        lines+=['Smoke 覆盖 E01 的 10 名受试者与 270 段，作为流程验证。N=30 检验随 Full 运行。','']
    return '\n'.join(lines)


def run(data,mode):
    smoke=mode=='smoke'
    out=ROOT/mode
    protocols={'LORO':evaluate(data,out/'loro',smoke=smoke)}
    if not smoke:
        protocols['LORO_x_pair_LOAO']=evaluate(data,out/'loao',loao=True)
    report=dict(mode=mode,protocols=protocols,opened_mat_count=0,
                target='GT minus per-clip jointwise Weiszfeld median. Geometric median centering can leave a nonzero arithmetic mean.',
                lof='Residual ratio r/2 is the squared L2 break-even threshold. MPJPE improvement is reported separately.')
    return report


def publish(report):
    mode=report['mode']; folder=ROOT/'reports'
    text=summary(report)
    write(folder/f'stage0b_{mode}_report.json',report)
    write(folder/f'stage0b_{mode}_summary.md',text)
    write(folder/'stage0b_report.json',report)
    write(folder/'stage0b_summary.md',text)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('smoke','full'),required=True)
    mode=parser.parse_args().mode
    guarded_runs()
    data,_=importlib.import_module('00_verify_p2_and_cache').verify()
    publish(run(data,mode))
