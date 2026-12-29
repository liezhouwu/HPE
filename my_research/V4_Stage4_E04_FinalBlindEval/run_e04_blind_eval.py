"""Stage 4 E04 preregistered T0 diagnostic, no training or tuning."""
import argparse
import csv
import io
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter

from config import (FIELDS, LOCK_SHA, METRICS, OUT, PERSONS, PROBE, PYTHON, SEED, STAGE3, Guard,
                    frozen, module, safe, save, subject, text)
from e04_data_and_f3 import historical, load_f3, source_eb
from exact_stats import family
import numpy as np
import torch

UPPER='Upper_Nystrom_GPR_F3'
SHUFFLE='9x3/clip_label_shuffle'
AXES=FIELDS[4:]
XYZ='root_rmse_xyz_mm'


def engine(cfg):
    for p in (PROBE,STAGE3):
        path=str(safe(p))
        if path not in sys.path:
            sys.path.append(path)
    m=module('s4_stage3_ckm',STAGE3/'spatial_ckm_eval.py')
    if m.BUDGETS!=cfg['budgets'] or m.SEED!=SEED:
        raise ValueError('Stage 3 sampling differs from preregistration')
    if cfg['nystrom']['landmarks']!=600:
        raise ValueError('Stage 3 landmark count differs from preregistration')
    return m


def form_upper(q):
    return np.array([(s,a) for s in range(30,40) if s!=subject(q) for a in range(27)],dtype=int)


def tensor_history(gt,pred,f3,eb,cfg,device):
    def embed(a):
        t=torch.as_tensor(a,dtype=torch.float32,device=device)
        dst=torch.full((40,*t.shape[1:]),float('nan'),dtype=t.dtype,device=device)
        dst[30:]=t
        return dst
    g,r=embed(gt),embed(pred[...,0,:]); x=embed(f3.reshape(10,27,50,168))
    x=torch.cat((x,x.mean(-2,keepdim=True).expand_as(x)),dim=-1)
    p,v=(torch.as_tensor(eb[k],dtype=torch.float32,device=device) for k in ('prior_mm','variance_mm2'))
    f={'prior':p,'variance':v,'config':{'models':{'GPR_Gated':{'params':cfg['gpr']},'Ridge':{'params':cfg['ridge']}}}}
    return dict(gt=g,root=r,f3=x,folds={'E04':f},upper_params={'E04':cfg['nystrom']})


def upper_eb(h,q,pairs):
    ss,aa=pairs.T
    target=h['gt'][ss,aa,...,0,:]
    root=h['root'][ss,aa]
    f=h['folds']['E04']; p,v=f['prior'],f['variance']
    d=(target-root).mean((0,1))-p
    shift=p+(1-(v/9)/(d.square()+1e-12)).clamp(0,1)*d
    center=target.reshape(9,27,50,3).mean((1,2))
    rank=int((torch.linalg.svdvals(center-center.mean(0))>1e-3).sum())
    return h['root'][q]+shift,rank


def as_dict(v):
    return dict(zip(FIELDS,np.r_[v[:4],np.sqrt(v[4:])].tolist())) | {XYZ:np.sqrt(v[4:]).tolist()}


class Scores:
    def __init__(self,h,ours,baseline):
        r=torch.as_tensor(ours[...,0,:],device=h['root'].device,dtype=torch.float64)
        p=torch.as_tensor(ours,device=r.device,dtype=r.dtype)
        g=h['gt'][30:].to(torch.float64)
        self.relative_error=(p-r[...,None,:])-(g-g[...,:1,:])
        self.gt=g[...,0,:]
        self.fixed=baseline['ours_v2'][:,2:4]
        self.rows=defaultdict(lambda:defaultdict(list))
        self.trials=[]

    def measure(self,q,pred):
        i=subject(q)-30
        e=pred.to(torch.float64)-self.gt[i]
        abs_error=(self.relative_error[i]+e[...,None,:]).norm(dim=-1).mean().item()
        return np.r_[abs_error,e.norm(dim=-1).mean().item(),self.fixed[i],e.square().mean((0,1)).cpu().numpy()]

    def add(self,method,q,values,*,pairs=None,rank=None,eb=None):
        q=subject(q)
        if not np.isfinite(values).all() or values.shape!=(7,):
            raise ValueError(f'Invalid metric row: {method}, {q}')
        rows=self.rows[method][PERSONS[q]]; rows.append(values)
        self.trials.append(dict(method=method,subject=PERSONS[q],trial=len(rows),support_clips=0 if pairs is None else len(pairs),
                                rank=rank,support='' if pairs is None else ' '.join(f'{PERSONS[s]}:A{a+1:02d}' for s,a in pairs),
                                delta_abs_vs_eb_mm=None if eb is None else float(values[0]-eb[0]),
                                delta_root_vs_eb_mm=None if eb is None else float(values[1]-eb[1]),**as_dict(values)))

    def aggregate(self,ids):
        by={}; overall={}; counts={}
        for method,entry in self.rows.items():
            if tuple(entry)!=tuple(ids):
                raise ValueError(f'Unaligned subjects for {method}')
            v=np.stack([np.mean(entry[s],axis=0) for s in ids]); overall[method]=as_dict(v.mean(0))
            by[method]={s:as_dict(row) for s,row in zip(ids,v)}
            counts[method]={s:len(entry[s]) for s in ids}
        return overall,by,counts

    def safety(self):
        def dist(values):
            return dict(mean=float(np.mean(values)),median=float(np.median(values)),p90=float(np.percentile(values,90)),
                        p95=float(np.percentile(values,95)),max=float(np.max(values)))
        arms=defaultdict(list)
        for r in self.trials:
            arms[r['method']].append(r)
        result={}
        for method,entries in arms.items():
            a=[r['delta_abs_vs_eb_mm'] for r in entries if r['delta_abs_vs_eb_mm'] is not None]
            b=[r['delta_root_vs_eb_mm'] for r in entries if r['delta_root_vs_eb_mm'] is not None]
            result[method]=dict(abs=dist([r[METRICS[0]] for r in entries]),root=dist([r[METRICS[1]] for r in entries]),
                                n_trials=len(entries),paired_trials=len(a),worst_delta_abs_mm=max(a,default=None),
                                worst_delta_root_mm=max(b,default=None),abs_gt10=sum(x>10 for x in a) if a else None,
                                fraction_abs_gt10=sum(x>10 for x in a)/len(a) if a else None,
                                rank=sorted({r['rank'] for r in entries if r['rank'] is not None}))
        return result


def evaluate(m,h,ours,baseline,cfg,smoke):
    scores=Scores(h,ours,baseline)
    qids=range(30,32 if smoke else 40)
    for q in qids:
        print(f'Evaluating query {PERSONS[q]}',flush=True)
        for name,values in baseline.items():
            scores.add(name,q,values[q-30])
        for budget,(k,n,r) in cfg['budgets'].items():
            for i,pairs in enumerate(m.episodes(q,budget,2 if smoke else None)):
                m.check_support(q,pairs,k,n)
                p=m.predict(h,q,pairs)
                eb=scores.measure(q,p['EB'])
                extra=dict(pairs=pairs,rank=p['rank'],eb=eb)
                for label in ('EB','GPR','Ridge'):
                    scores.add(f'{budget}/{label}',q,eb if label=='EB' else scores.measure(q,p[label]),**extra)
                if budget=='9x3':
                    rng=np.random.default_rng([SEED,q,i,len(pairs),123])
                    perm=m.predict(h,q,pairs,shuffle=rng)
                    np.testing.assert_allclose(perm['EB'].cpu().numpy(),p['EB'].cpu().numpy(),rtol=0,atol=1e-3)
                    scores.add(SHUFFLE,q,scores.measure(q,perm['GPR']),**extra)
        pairs=form_upper(q)
        m.check_upper(q,pairs)
        eb,rank=upper_eb(h,q,pairs)
        scores.add(UPPER,q,scores.measure(q,m.predict(h,q,pairs,upper=True)),pairs=pairs,rank=rank,eb=scores.measure(q,eb))
    ids=tuple(PERSONS[q] for q in qids)
    overall,by,counts=scores.aggregate(ids)
    for method,vals in counts.items():
        exp=1 if method in ('ours_v2','const_sentinel',UPPER) else (2 if smoke else cfg['budgets'][method.split('/')[0]][2])
        if set(vals.values())!={exp}:
            raise ValueError(f'Incomplete trial coverage: {method}')
    return ids,scores,overall,by,counts


def report(s):
    metrics=s['overall']; lines=['# V4 Stage 4 — E04 T0_Raw 预注册诊断','',
          f"模式 **{s['mode']}**；查询受试者 **{', '.join(s['subjects'])}**；总耗时 {s['wall_seconds']:.1f} s。",
          'Stage 3 No-Go 保持原样；本实验按授权豁免 +10 mm 硬门控，不豁免尾部披露。全程复用冻结 Rel；无时序后处理、无 E04 调参。',
          'E04 GT/预测共 270 段用于历史回放。标定指标先受试者内平均，再受试者等权；RMSE 为等权 MSE 开方。','']
    if s['mode']=='smoke':
        lines += ['**仅冒烟：S31–S32 查询，每个随机预算 R=2。** 其余受试者仅作合法支持集；243 段 Upper 和全量回放需覆盖全部 270 段缓存。不执行 N=10 检验，不据此作正式性能结论。','']
    lines += ['## 历史回放与源域先验','','| 方法 | Abs / Root / Rel / PA（mm） | 最大回放偏差（mm） |','|---|---|---:|']
    for name,r in s['replay'].items():
        vals=' / '.join(f'{v:.6f}' for v in r['observed_mm'][:4]); lines.append(f"| {name} | {vals} | {r['max_delta_mm']:.6f} |")
    lines += ['',f"E01–E03 EB：prior（mm）=`{s['source_eb']['prior_mm']}`；房内去中心化受试者级方差（mm²，df=27）=`{s['source_eb']['variance_mm2']}`。",
              '', '## 主表（mm）','','| 方法 | Abs | Root | Rel | PA | Root RMSE X/Y/Z |','|---|---:|---:|---:|---:|---|']
    for m,r in metrics.items():
        cells=' | '.join(f'{r[k]:.3f}' for k in METRICS); axes=' / '.join(f'{r[k]:.3f}' for k in AXES)
        lines.append(f'| {m} | {cells} | {axes} |')
    lines += ['', '## 尾部安全（按标定折，非独立统计样本）','',
              '| 方法 | Abs Mean/Median/P90/P95/Max | Root Mean/Median/P90/P95/Max | Worst Δ Abs / Root vs 同批 EB | Abs > +10 mm | 秩 |',
              '|---|---|---|---|---|---|']
    for m,r in s['tail'].items():
        def dist(k): return ' / '.join(f"{r[k][n]:.2f}" for n in ('mean','median','p90','p95','max'))
        a,b=r['worst_delta_abs_mm'],r['worst_delta_root_mm']
        extra='—' if a is None else f"{a:+.2f} / {b:+.2f}"
        n='—' if r['abs_gt10'] is None else f"{r['abs_gt10']}/{r['paired_trials']} ({r['fraction_abs_gt10']:.1%})"
        lines.append(f"| {m} | {dist('abs')} | {dist('root')} | {extra} | {n} | {r['rank'] or '—'} |")
    lines += ['', '零样本无匹配 EB，记为 —；Upper 对照为同批 243 段的 EB-only 平移。', '', '## 三轴 Root RMSE 归因（mm）','',
              '| 方法 | X | Y | Z |','|---|---:|---:|---:|']
    for name in ('1x27/GPR','3x3/GPR','6x3/GPR','3x9/GPR','9x3/GPR',UPPER):
        lines.append(f"| {name} | "+' | '.join(f'{metrics[name][x]:.3f}' for x in AXES)+' |')
    delta=np.array(metrics['1x27/GPR'][XYZ])-np.array(metrics['9x3/GPR'][XYZ])
    lines += ['', '1×27 → 9×3 改善量（正值为误差下降）：'+' / '.join(f'{d:+.3f}' for d in delta)+' mm（X/Y/Z）。']
    if s['mode']=='full':
        if delta[0]+delta[2]>max(0.,2*delta[1]):
            lines.append('X/Z 合计的误差下降大于 Y 轴下降的两倍；Y 是否基本不变可按分轴差值判断。')
        else:
            lines.append('未观察到 X/Z 合计的误差下降超过 Y 轴下降两倍。')
        lines += ['', '## 27 段逼近 243 段上限','',
                  '(ours_v2 − 9×3/GPR) / (ours_v2 − Upper)，仅正分母有定义，不截断。']
        for k,r in s['approximation'].items():
            val='未定义' if r['ratio'] is None else f"{r['ratio']:.2%}"
            lines.append(f"- {k}：{val}；分母 {r['denominator_mm']:.3f} mm，9×3 − Upper = {r['gap_mm']:+.3f} mm。")
        lines += ['', '## E04_Main：N=10 精确双侧 1024 枚举 + Holm','',
                  '| 左 | 右 | 指标 | Δ 左−右（mm） | 胜场 | exact p | Holm p |','|---|---|---|---:|---:|---:|---:|']
        for r in s['statistics']['E04_Main']:
            lines.append(f"| {r['left']} | {r['right']} | {r['metric']} | {r['delta_mm']:+.3f} | {r['wins']}/10 | {r['exact_p']:.9f} | {r['holm_p']:.9f} |")
        lines += ['', f"9×3 GPR 相对 9×3 EB 的 Abs/Root 差为 {metrics['9x3/GPR'][METRICS[0]]-metrics['9x3/EB'][METRICS[0]]:+.3f} / {metrics['9x3/GPR'][METRICS[1]]-metrics['9x3/EB'][METRICS[1]]:+.3f} mm。对洗牌的对照见同族结果，不预设结论。"]
    return '\n'.join(lines)+'\n'


def csv_out(path,rows):
    b=io.StringIO(newline=''); w=csv.DictWriter(b,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    text(path,b.getvalue())


@contextmanager
def single_full(path):
    path.mkdir(parents=True,exist_ok=True)
    complete=path/'completed.json'
    if complete.exists():
        raise RuntimeError('Formal E04 run already completed; do not overwrite it')
    lock=path/'.active'
    with lock.open('x',encoding='utf8') as f:
        f.write(LOCK_SHA+'\n')
    try:
        yield
        save(complete,{'mode':'full','preregistered_sha256':LOCK_SHA,'status':'completed'})
    finally:
        lock.unlink(missing_ok=True)


def run(mode,device,workers):
    started=perf_counter(); guard=Guard(); sys.addaudithook(guard)
    cfg=frozen(); m=engine(cfg); eb=source_eb(); guard.unlock()
    torch.set_num_threads(1)
    gt,pred,zs,replay=historical(guard)
    f3,f3info=load_f3(guard,gt,workers)
    h=tensor_history(gt,pred['ours_v2'],f3,eb,cfg,device)
    smoke=mode=='smoke'
    with torch.inference_mode():
        ids,scores,overall,by,counts=evaluate(m,h,pred['ours_v2'],zs,cfg,smoke)
    approx={}
    if not smoke:
        for k in METRICS[:2]:
            a,b,c=[overall[name][k] for name in ('ours_v2','9x3/GPR',UPPER)]
            approx[k]=dict(ratio=(a-b)/(a-c) if a>c else None,denominator_mm=a-c,gap_mm=b-c)
    s=dict(mode=mode,operator='T0_Raw',stage3_status='no_safe_candidate',waiver_authorized=True,
           preregistered_sha256=LOCK_SHA,subjects=ids,device=str(device),source_eb=eb,f3=f3info,replay=replay,
           overall=overall,by_subject=by,trial_counts=counts,tail=scores.safety(),approximation=approx,
           statistics={} if smoke else {'E04_Main':family(by,ids)},wall_seconds=perf_counter()-started)
    path=OUT/mode
    frozen()
    csv_out(path/'per_subject_e04.csv',[dict(method=k,subject=i,calibration_trials=counts[k][i],**r) for k,x in by.items() for i,r in x.items()])
    csv_out(path/'calibration_trials_e04.csv',scores.trials)
    save(path/'metrics_summary.json',s); text(path/'report.md',report(s))
    print(f'{mode} completed in {s["wall_seconds"]:.2f}s: {path}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('smoke','full'),required=True)
    p.add_argument('--device',default='cpu')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--smoke-worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.workers<=16 or (a.smoke_worker and a.mode!='smoke'):
        p.error('Invalid worker configuration')
    if a.mode=='smoke' and not a.smoke_worker:
        frozen()
        cmd=[str(safe(PYTHON)),'-B','-u',str(OUT/'run_e04_blind_eval.py'),'--mode','smoke','--device',a.device,'--workers',str(a.workers),'--smoke-worker']
        try:
            subprocess.run(cmd,check=True,timeout=475)
        except subprocess.TimeoutExpired:
            raise SystemExit('Smoke hard timeout; target evaluation aborted') from None
    elif a.mode=='full':
        frozen()
        with single_full(OUT/'full'):
            run(a.mode,torch.device(a.device),a.workers)
    else:
        run(a.mode,torch.device(a.device),a.workers)


if __name__=='__main__':
    main()
