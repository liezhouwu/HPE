"""E01–E03 only. User launches full; Codex smoke executes under a 475 s worker timeout."""
import argparse
from html import escape
import subprocess
import sys
from time import perf_counter
from xml.sax.saxutils import quoteattr
from config import (Audit, FRAMES, GEMINI, KEYS, OUT, PYTHON, ROOMS, SEED, module, safe, save, table, write)
import numpy as np


def figures(path,data):
    curves=data['lag_curve']; dims=[('root_err_mm','Root error (mm)'),('rel_mpjpe_mm','Relative MPJPE (mm)'),
                                   ('amp_root_speed','Amp energy vs Root speed (Spearman)'),('cross_relative_speed','Cross energy vs relative speed (Spearman)')]
    colors=['#116466','#ce542b','#5f38ae']; parts=['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="610" viewBox="0 0 960 610">',
                                              '<rect width="960" height="610" fill="white"/>']
    for i,(key,title) in enumerate(dims):
        x0=62+(i%2)*480; y0=55+(i//2)*295; w=385; h=205; vals=[r[key] for r in curves if r[key] is not None];
        if not vals: continue
        lo,hi=min(vals),max(vals); pad=max((hi-lo)*.08,1e-4); lo-=pad; hi+=pad
        parts.append(f'<text x="{x0}" y="{y0-20}" font-family="sans-serif" font-size="15">{escape(title)}</text>')
        for j in range(5):
            x=x0+j*w/4; y=y0+j*h/4
            parts += [f'<path stroke="#e5e7eb" d="M{x0} {y}h{w} M{x} {y0}v{h}"/>',
                      f'<text text-anchor="end" x="{x0-5}" y="{y+4}" font-size="11">{hi-(hi-lo)*j/4:.2f}</text>',
                      f'<text text-anchor="middle" x="{x}" y="{y0+h+17}" font-size="11">{-8+j*4:+d}</text>']
        for j,r in enumerate(ROOMS):
            a=sorted([(z['lag_native_frames'],z[key]) for z in curves if z['room']==r and z[key] is not None]);
            if not a: continue
            p=' '.join(f'{x0+(d+8)*w/16:.1f},{y0+(hi-v)*h/(hi-lo):.1f}' for d,v in a)
            parts.append(f'<polyline fill="none" stroke="{colors[j]}" stroke-width="2" points={quoteattr(p)}/>')
            parts.append(f'<text x="{x0+140+j*65}" y="{y0+h+35}" fill="{colors[j]}" font-size="12">{r}</text>')
    parts+=['</svg>']; write(path,'\n'.join(parts))


def fmt(z,ks):
    return ' / '.join('NA' if z[k] is None else f'{z[k]:.3f}' for k in ks)


def render_physics(s,lines):
    smoke=s['mode']=='smoke'; a=s['step0']; b=s['rung0']; rows=s['ladder']
    if smoke:
        lines+=['**仅 E01 前三人冒烟，逻辑上无法评估跨房 LORO；不作物理墙或 lag 结论。** 完整三房命令另行触发。']
    else:
        best={}
        for protocol in ('within_person_random5','within_person_block3','within_room_loso','cross_room_loro'):
            candidates=[z for z in rows if z['scope']=='all' and z['protocol']==protocol and z['method'] in ('Ridge','RBF') and z['feature']!='F0_clip_idx']
            best[protocol]=max(candidates,key=lambda r:r['gain_root_vs_reference_mm'])
        within=best['within_room_loso']['gain_root_vs_reference_mm']; cross=best['cross_room_loro']['gain_root_vs_reference_mm']; block=best['within_person_block3']['gain_root_vs_reference_mm']
        if within>0 and cross<=0: observation='同房存在收益、跨房丢失：证据支持本表征的域迁移瓶颈，不支持原始 CSI 完全无信号。'
        elif cross>0: observation='至少一个已测表征在跨房仍有数值正增益；不能宣称物理墙。是否显著看预设 Holm 族。'
        else: observation='当前同房和跨房段级探针均未明确优于常数口径；即使如此也不能证明所有原始物理信号不可观测。'
        best_lags={r:min((z for z in b['lag_curve'] if z['room']==r),key=lambda z:z['root_err_mm'])['lag_native_frames'] for r in ROOMS}
        lines+=['',f'**判定：{observation}**',f'连续动作块最佳 Root 净增益 {block:+.3f} mm，同房跨人 {within:+.3f} mm，跨房 {cross:+.3f} mm；最佳格是描述性排序。',
                f'分房 Root 最小 lag：{best_lags}；仅当跨房与相关曲线共同稳定时才支持固定滞后。MAT 轴和配对校验通过不等于证明无同步缺陷。']
    lines+=['','## Step 0：精确方差恒等式','', '| 范围 | 口径 | 成分 | MSE X/Y/Z (mm²) | RMS X/Y/Z (mm) | mean L2 (mm) |','|---|---|---|---|---|---:|']
    for z in a['variance']:
        v=' / '.join(f"{z[f'mse_{k}_mm2']:.2f}" for k in 'xyz'); rms=' / '.join(f"{z[f'rms_{k}_mm']:.2f}" for k in 'xyz')
        lines.append(f"| {z['scope']} | {z['scheme']} | {z['component']} | {v} | {rms} | {z['mean_l2_mm']:.2f} |")
    lines+=['','`room_centered` 先扣房间均值；`without_room_action` 把动作效应留在段残差内；RMS 与 mean L2 不可相加。',
            f"- 各房同人跨段 SD X/Y/Z (mm)：`{a['within_person_clip_drift_sd_xyz_mm']}`。", f"- 动作 Y 偏差绝对值 Top-10（保留符号）：`{a['action_y_top10']}`。"]
    for room,z in a['segment_boundary'].items():
        lines.append(f"- {room} 动作边界 Root 均值 {z['root_boundary_mean_mm']:.2f} mm，段内相邻原始帧 {z['within_native_root_step_mean_mm']:.2f} mm（{z['boundary_over_within']:.2f}×）。无全局时间戳时不据动作编号断言录像连续。")
    lines+=['','### MAT 字段抽查','']
    for x in a['inspected']: lines.append(f"- `{'/'.join(x['key'])}`：`{x['fields']}`")
    quality=a['nonfinite_by_kind']
    for key in ('CSIamp','CSIphase','amp_neg_inf_paired_phase'):
        lines.append(f"- `{key}`: `{quality[key]}`")
    lines.append('- Paired phase and repair samples are in JSON. A finite or zero phase is consistent with, but does not prove, a zero-power log input.')
    lines+=['','lag=1…5 的四类跨段自相关、相角相干度分位及非有限计数见 JSON。',
            '', '## Rung 0：段内 sanity / 滞后','', '![滞后曲线](lag_curve.svg)',
            '', '| 房间 | 切分 | Abs | Root | Rel | PA |', '|---|---|---:|---:|---:|---:|']
    for z in b['metrics']: lines.append(f"| {z['room']} | {z['method']} | "+' | '.join(f"{z[k]:.3f}" for k in ('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm'))+' |')
    for z in b['frame_shuffle_minus_static_mean']:
        lines.append(f"- {z['room']} shuffle minus static_mean, Abs / Root / Rel / PA (mm): {fmt(z,['abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm'])}.")
    for room in sorted({r['room'] for r in b['lag_curve']}):
        subset=[r for r in b['lag_curve'] if r['room']==room]
        rms=min(subset,key=lambda z:z['root_err_mm']); rel=min(subset,key=lambda z:z['rel_mpjpe_mm'])
        peaks={}
        for k in ('amp_root_speed','amp_relative_speed','cross_root_speed','cross_relative_speed'):
            vals=[r for r in subset if r[k] is not None]
            if vals: peaks[k]=max(vals,key=lambda z:z[k])['lag_native_frames']
        lines.append(f"- {room} Root/Rel 最低误差 lag：{rms['lag_native_frames']} / {rel['lag_native_frames']}；能量与速度正相关峰：`{peaks}`。")
    lines+=['','lag 以原始 10 Hz 帧为单位（1 帧 100 ms），预测用固定 50 个评估锚点。负 lag 表示将 CSI 时间轴向前校正（用较晚采集的 CSI 匹配当前 GT）。',
            '', '## Rung 1/2：嵌套特征阶梯','', '| 协议 | 特征 | 模型 | 帧级 Root | 净增益（正=改善） | clip-mean RMSE X/Y/Z | clip-mean R² X/Y/Z |','|---|---|---|---:|---:|---|---|']
    for z in rows:
        if z['scope']!='all' or z['method'].endswith('shuffle'): continue
        lines.append(f"| {z['protocol']} | {z['feature']} | {z['method']} | {z['root_err_mm']:.3f} | {z['gain_root_vs_reference_mm']:+.3f} | {fmt(z,[f'clip_mean_root_rmse_{k}_mm' for k in 'xyz'])} | {fmt(z,[f'clip_mean_r2_{k}' for k in 'xyz'])} |")
    lines+=['','段均值列衡量静态骨盆可观测性；统一逐帧指标另外写入 CSV/JSON。同人 R² 参考为该人的训练段均值；同房为等权供体均值（无查询人标签的 EB 常数缩退）；跨房为训练房 Root 均值。`action_static` 无训练同类时回退至几何中位。',
            'Action Probe: within_room_loso and cross_room_loro only; within-person held-clip folds are excluded.', '',
            '| Protocol | Feature | Top-1 | Top-3 |','|---|---|---:|---:|']
    for z in s['classification']:
        if z['scope']=='all': lines.append(f"| {z['protocol']} | {z['feature']} | {z['top1']:.2%} | {z['top3']:.2%} |")
    lines+=['','## 特征碰撞：最近 1% / 最远 50% 的 Root L2 比值','',
            '特征按其余同房人拟合标准化，严格排除同人配对。最优特征按同房 OOF 选定，仅作探索性描述，不用于显著性推断。',
            '| 特征 | 距离 | 同动作 | 同动作标签洗牌 |','|---|---|---:|---:|']
    sub=[z for z in s['collision'] if z['scope']=='all' and z['percentile']=='0–1']
    for z in sub:
        if z['pair_type']=='same_action':
            n=next(v for v in sub if v['feature']==z['feature'] and v['distance']==z['distance'] and v['pair_type']=='shuffle_same_action')
            lines.append(f"| {z['feature']} | {z['distance']} | {z['near_over_far_3d']:.3f} | {n['near_over_far_3d']:.3f} |")
    lines+=['','### F7 single-variable contrast','',
            '| Protocol | Model | Root delta (linear - locked, mm) |','|---|---|---:|']
    for z in s['f7_linear_minus_locked']:
        if z['scope']=='all': lines.append(f"| {z['protocol']} | {z['method']} | {z['delta_root_err_mm']:+.3f} |")


def render_rung3(s,lines):
    models=s['rung3']['metrics']
    lines+=['','## Rung 3：类 P1 MetaFi++ 正对照','', '| 方法 | Abs | Root | Rel | PA | RMSE X/Y/Z | R² X/Y/Z |', '|---|---:|---:|---:|---:|---|---|']
    for z in models:
        if z['scope']!='all': continue
        lines.append(f"| {z['method']} | "+' | '.join(f"{z[k]:.3f}" for k in ('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')) +
                     f" | {fmt(z,[f'root_rmse_{k}_mm' for k in 'xyz'])} | {fmt(z,[f'r2_{k}' for k in 'xyz'])} |")
    bench=s['rung3']['bench_one_epoch']
    lines.append(f"- Arms: {s['rung3']['arms']}; {s['rung3']['epochs']} epoch(s), {s['rung3']['batches_per_epoch']} train batches per epoch.")
    if bench: lines.append('- One-epoch throughput measurement only: no formal inference or checkpoints.')
    if s['mode']=='full' and not bench and s['rung3']['arms']=='both':
        arms={v['method']:v['abs_mpjpe_mm'] for v in models if v['scope']=='all'}
        pos=arms['MetaFi++']<min(arms['const_sentinel'],arms['clip_label_shuffle'])
        lines.append(f'- MetaFi++ outperformed both controls (constant and clip-label shuffle) on Abs: {pos}.')
    lines+=['','### Epoch monitoring (fixed epochs, no checkpoint selection)','',
            '| Arm | Epoch | Train MSE (m^2) | Val Abs (mm) | Val Root (mm) | Val Rel (mm) |',
            '|---|---:|---:|---:|---:|---:|']
    for arm,entry in s['rung3']['timing'].items():
        for e in entry['epoch_log']:
            if e['epoch'] in (1,s['rung3']['epochs']) or e['epoch']%5==0:
                lines.append(f"| {arm} | {e['epoch']} | {e['train_loss']:.6f} | {e['val_abs']:.3f} | {e['val_root']:.3f} | {e['val_rel']:.3f} |")
    z=s['rung3']['timing']['MetaFi++']['z_diagnostic']
    lines.append(f"- MetaFi++ pelvis Z: prediction mean {z['pred_mean_mm']:.2f}, GT mean {z['gt_mean_mm']:.2f}, pooled RMSE {z['pred_rmse_mm']:.2f}, zero-Z RMSE {z['zero_rmse_mm']:.2f} mm.")


def render(s):
    lines=['# V4 Signal Death Ladder','',
           f"**{s['mode']} / {s['stage']}** | {s['recordings']} clips, {s['subjects']} subjects | {s['seconds']:.1f} s | E01-E03 only."]
    if 'step0' in s: render_physics(s,lines)
    if 'rung3' in s: render_rung3(s,lines)
    lines+=['',f"Raw MAT opens / unique: {s['manifest_counts']['mat_open_events']} / {s['manifest_counts']['mat_unique']}; violations=0.",
            f"Rung 3 input pack: {s['amp_pack_bytes']/1e9:.3f} GB; raw acquisition: {s['raw_extract_seconds']:.2f}s."]
    for key in ('rung02_seconds','rung3_seconds'):
        if key in s: lines.append(f"- {key}: {s[key]:.2f}s.")
    return '\n'.join(lines)+'\n'


def f7_contrasts(scores):
    keys=('protocol','scope','method')
    fields=('root_err_mm','abs_mpjpe_mm','clip_mean_root_rmse_x_mm','clip_mean_root_rmse_y_mm','clip_mean_root_rmse_z_mm')
    locked={tuple(r[k] for k in keys):r for r in scores if r['feature']=='F7_F3_locked'}
    out=[]
    for r in scores:
        if r['feature']!='F7_linear_fixed' or r['method'] not in ('Ridge','RBF'): continue
        idx=tuple(r[k] for k in keys); ref=locked[idx]
        out.append(dict(zip(keys,idx))|{f'delta_{k}':r[k]-ref[k] for k in fields})
    return out


def physics_stage(rec,gt,rooms,people,actions,harness,path,smoke,status):
    from physics import step0,rung0
    from evaluation import ladder,collision,paired
    x={k:np.stack([r['features'][k] for r in rec]) for k in rec[0]['features']}
    status('step0_and_rung0'); a=step0(rec,gt,rooms,people); b=rung0(rec,harness); figures(path/'lag_curve.svg',b)
    table(path/'variance_decomp.csv',a['variance']); table(path/'lag_curve.csv',b['lag_curve'])
    status('nested_rung1_2'); scores,by,cls,picks=ladder(x,gt,rooms,people,actions,harness)
    st=[] if smoke else paired(by)
    selected=max((z for z in scores if z['protocol']=='within_room_loso' and z['scope']=='all' and z['method'] in ('Ridge','RBF') and z['feature']!='F0_clip_idx'),key=lambda z:z['gain_root_vs_reference_mm'])['feature']
    pairs=collision(x,gt,rooms,people,actions,selected); table(path/'collision_curve.csv',pairs); table(path/'action_probe.csv',cls)
    contrasts=f7_contrasts(scores); table(path/'f7_linear_minus_locked.csv',contrasts)
    rows=[*[dict(rung=0,**r) for r in b['metrics']],*[dict(rung=1 if r['protocol'].startswith('within_person') else 2,**r) for r in scores]]
    return dict(step0=a,rung0=b,ladder=scores,classification=cls,hyperparameter_picks=picks,paired_stats=st,
                collision=pairs,collision_selected=selected,f7_linear_minus_locked=contrasts),rows


def output_dir(mode,stage,arms,bench):
    root=OUT/mode
    if stage=='all': return root
    if stage=='step0_to_2': return root/stage
    return root/stage/('bench_one_epoch' if bench else arms)


def work(mode,device,workers,stage='all',arms='both',bench=False):
    from raw_and_features import acquire,TRAIN_FRAMES
    started=perf_counter(); path=output_dir(mode,stage,arms,bench); path.mkdir(parents=True,exist_ok=True)
    audit=Audit(); sys.addaudithook(audit); current='init'
    def status(msg):
        nonlocal current
        current=msg; save(path/'progress.json',dict(stage=current,seconds=perf_counter()-started,status='running'))
    try:
        smoke=mode=='smoke'; do_physics=stage!='rung3'; do_rung3=stage!='step0_to_2'
        rows=np.arange(81 if smoke else 810); keys=KEYS[rows]; rooms,people,_=keys.T; actions=rows%27
        harness=module('signal_death_harness',GEMINI/'UnifiedDualHeadRouter/eval_harness.py')
        inspect={r*270+i for r in range(1 if smoke else 3) for i in (0,27+9,54+18)} if do_physics else set()
        probe={r*270+s*27+a for r in range(1 if smoke else 3) for s in range(3) for a in (0,9,18)} if do_physics else set()
        split_ids=None
        if do_rung3:
            from positive_control import run,split
            split_ids=split(people)
        status('raw_mat_acquisition'); t=perf_counter()
        rec,packs=acquire(rows,keys,probe,inspect,workers,split_ids,physics=do_physics)
        raw_s=perf_counter()-t
        gt=np.stack([r['gt'] for r in rec]); report_rows=[]
        summary=dict(mode=mode,stage=stage,seed=SEED,recordings=len(rows),subjects=len(set(people)),
                     frames=FRAMES.tolist(),raw_extract_seconds=raw_s,amp_pack_bytes=sum(x.nbytes for x in packs) if packs is not None else 0)
        if do_physics:
            t=perf_counter(); phys,report_rows=physics_stage(rec,gt,rooms,people,actions,harness,path,smoke,status)
            summary.update(phys,rung02_seconds=perf_counter()-t)
        if do_rung3:
            status('rung3_positive_control'); t=perf_counter()
            positive=run(rec,gt,rooms,people,actions,harness,device,smoke,path,split_ids,packs,arms=arms,bench_one_epoch=bench)
            summary.update(rung3=positive,rung3_seconds=perf_counter()-t)
            report_rows.extend(dict(rung=3,**r) for r in positive['metrics'])
        table(path/'rung_tables.csv',report_rows)
        expected=len(rows)*297 if do_physics else len(split_ids[0])*len(TRAIN_FRAMES)+len(split_ids[1])*len(FRAMES)
        manifest=audit.manifest()
        if not (manifest['mat_unique']==manifest['mat_open_events']==expected and manifest['mat_recordings']==len(rows) and manifest['gt_recordings']==len(rows) and manifest['zero_violations']):
            raise RuntimeError('Read manifest violates scope or completeness')
        summary.update(seconds=perf_counter()-started,expected_mat_opens=expected,
                       manifest_counts={k:v for k,v in manifest.items() if not isinstance(v,(dict,list))})
        save(path/'metrics_summary.json',summary); write(path/'report.md',render(summary))
        write(path/'feature_audit.md',safe(OUT/'feature_audit.md').read_text(encoding='utf8'))
        save(path/'progress.json',dict(stage='complete',status='completed',seconds=summary['seconds']))
        print(f'{mode} / {stage} complete in {summary["seconds"]:.2f}s: {path}',flush=True)
    except Exception as e:
        save(path/'progress.json',dict(stage=current,seconds=perf_counter()-started,status='failed',error=str(e))); raise
    finally:
        save(path/'opened_files_manifest.json',audit.manifest())


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mode',choices=('smoke','full'),required=True)
    p.add_argument('--stage',choices=('all','step0_to_2','rung3'),default='all')
    p.add_argument('--rung3-arms',choices=('both','normal_only'))
    p.add_argument('--rung3-bench-one-epoch',action='store_true',help='Time one full normal-arm epoch and validation; no checkpoint')
    p.add_argument('--device',default='cuda'); p.add_argument('--workers',type=int,default=8); p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    if not 1<=a.workers<=12 or (a.worker and a.mode!='smoke'): p.error('Invalid worker arguments')
    if a.stage!='rung3' and (a.rung3_arms or a.rung3_bench_one_epoch): p.error('Rung 3 options require --stage rung3')
    if a.rung3_bench_one_epoch and (a.mode!='full' or a.rung3_arms=='both'):
        p.error('One-epoch benchmark requires --mode full and the normal arm only')
    a.rung3_arms=a.rung3_arms or ('normal_only' if a.rung3_bench_one_epoch else 'both')
    return a


def main():
    a=parse_args()
    if a.mode=='smoke' and not a.worker:
        target=output_dir(a.mode,a.stage,a.rung3_arms,False); target.mkdir(parents=True,exist_ok=True)
        cmd=[str(safe(PYTHON)),'-X','utf8','-B','-u',str(OUT/'run_signal_death_ladder.py'),'--mode','smoke','--worker',
             '--device',a.device,'--workers',str(a.workers),'--stage',a.stage]
        if a.stage=='rung3': cmd.extend(['--rung3-arms',a.rung3_arms])
        with (target/'execution.log').open('w',encoding='utf8') as log:
            try: cp=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=475)
            except subprocess.TimeoutExpired:
                save(target/'timeout.json',dict(status='aborted',worker_timeout_s=475,last_progress='progress.json',log='execution.log')); raise SystemExit('Smoke deadline exceeded; inspect execution.log') from None
        if cp.returncode: raise SystemExit(f'Smoke failed: inspect {target / "execution.log"}')
        print(f'Smoke completed: {target}',flush=True)
    else: work(a.mode,a.device,a.workers,a.stage,a.rung3_arms,a.rung3_bench_one_epoch)


if __name__=='__main__': main()
