"""E01-E03 V4 H1: guarded lag, frozen router, frame-aligned dynamic probe."""
import argparse
import os
import subprocess
import sys
from time import perf_counter
from config import Audit,FRAMES,KEYS,OUT,PYTHON,ROOMS,save,safe,table,write
import numpy as np


def svg(path,title,series,lags):
    colors=('#157167','#b75735','#4057a1','#8247a5','#9a7000','#414141')
    pts=[v for _,a in series for v in a]; lo,hi=min(pts),max(pts)
    pad=max((hi-lo)*.08,.01); lo-=pad; hi+=pad
    x=lambda i:64+i*676/(len(lags)-1); y=lambda a:316-(a-lo)*264/(hi-lo)
    rows=['<svg xmlns="http://www.w3.org/2000/svg" width="820" height="440" viewBox="0 0 820 440">','<rect width="820" height="440" fill="white"/>',
          f'<text x="64" y="30" font-family="sans-serif" font-size="19">{title}</text>']
    for i in range(5):
        v=lo+(hi-lo)*i/4; rows.extend([f'<path stroke="#dddddd" d="M64 {y(v)}h676"/>',f'<text x="60" y="{y(v)+4}" text-anchor="end" font-size="12">{v:.2f}</text>'])
    for i,k in enumerate(lags): rows.append(f'<text x="{x(i)}" y="339" text-anchor="middle" font-size="12">{k}</text>')
    for i,(label,a) in enumerate(series):
        color=colors[i%len(colors)]; xy=' '.join(f'{x(j):.1f},{y(v):.1f}' for j,v in enumerate(a)); xx=66+245*(i%3); yy=375+24*(i//3)
        rows.extend([f'<polyline points="{xy}" fill="none" stroke="{color}" stroke-width="2"/>',
                     f'<text x="{xx}" y="{yy}" fill="{color}" font-size="13" font-family="sans-serif">{label}</text>'])
    rows.append('</svg>'); write(path,'\n'.join(rows))


def export_a(path,a):
    from config import LAGS
    table(path/'partA_lag_sweep.csv',a['curve']); table(path/'partA_per_clip_lag.csv',a['per_clip']); table(path/'partA_per_subject_lag.csv',a['per_subject_lag'])
    series=[]; dist=[]
    for mode in ('legacy_db','linear_amp'):
        for room in ROOMS:
            v={r['lag']:r['d_root_err_mm'] for r in a['curve'] if r['scope']==room and r['mode']==mode and r['window']=='full31' and r['arm']=='ridge'}
            series.append((f'{room} / {mode}',[v[z] for z in LAGS]))
            q=next(r['counts'] for r in a['distribution'] if r['unit']=='clip' and r['mode']==mode and r['window']=='full31' and r['room']==room)
            dist.append((f'{room} / {mode}',[q[z] for z in LAGS]))
    svg(path/'partA_lag_gap16.svg','Part A: train-centered dRoot error (mm) by lag',series,LAGS)
    svg(path/'lag_distribution.svg','Part A: count of clip-optimal lags',dist,LAGS)


def export_scores(path,name,section):
    rows=[dict(arm=a,scope=k,**r) for a,q in section['scores'].items() for k,r in q.items() if k!='subjects']
    table(path/f'{name}_results.csv',rows); table(path/f'{name}_paired_holm.csv',section['tests'])


def render(s):
    lines=['# V4 H1 — Lag and Linear-Amplitude Dynamic Audit','',f"**{s['mode']} / {s['stage']}** · {s['clips']} clips, {s['subjects']} subjects, {s['seconds']:.2f} s."]
    c=s.get('partC'); b=s.get('partB'); a=s.get('partA')
    if s['mode']=='smoke': lines+=['','**Smoke only — six subjects, two epochs; no decision on H1 or historical parity.**']
    elif c: lines+=['',f"**H1: {c['decision']}** (see the preregistered gate below)."]
    else: lines+=['','**H1 gate not evaluated: Part C was not run.**']
    manifest=s['manifest']; lines+=['',f"Raw MAT opens / unique: {manifest['mat_open_events']} / {manifest['mat_unique']}; violations: {len(manifest['violations'])}.",
        f"Seconds by stage: {s['timing']}.",f"Resident float32 spectrograms: {s['feature_bytes']/1e6:.2f} MB."]
    if a:
        lines+=['','## Part A — Guarded within-clip lag scan',
                 f"{len({(z['room'],z['subject'],z['action']) for z in a['per_clip']})} clips; 24/23 anchors; packet overlap={a['packet_overlap']}.",
                 '![Root dRoot lag curve](partA_lag_gap16.svg)','','![Lag distribution](lag_distribution.svg)','',
                 '| Room / mode | Clip lag mode | Median | IQR | Fraction −5 to −3 | Subject median | Root-optimal lag (room mean) | Rel-optimal lag |',
                 '|---|---:|---:|---|---:|---:|---:|---:|']
        for z in a['distribution']:
            if z['unit']!='clip' or z['window']!='full31': continue
            p=next(x for x in a['distribution'] if x['unit']=='subject' and all(x[k]==z[k] for k in ('room','mode','window')))
            q=[r for r in a['curve'] if r['scope']==z['room'] and r['mode']==z['mode'] and r['window']=='full31' and r['arm']=='ridge']
            root=min(q,key=lambda x:x['d_root_err_mm'])['lag']; rel=min(q,key=lambda x:x['rel_mpjpe_mm'])['lag']
            lines.append(f"| {z['room']} / {z['mode']} | {z['mode_lags']} | {z['median']} | {z['iqr']} | {z['frac_minus5_to_minus3']:.1%} | {p['median']} | {root} | {rel} |")
        lines+=['','| Mode / window | Lag 0 dRoot | Lag −4 dRoot | Lag 0 Rel | Lag −4 Rel |','|---|---:|---:|---:|---:|']
        for m in ('legacy_db','linear_amp'):
            for w in ('full31','first15','last15'):
                q={r['lag']:r for r in a['curve'] if r['scope']=='all' and r['mode']==m and r['window']==w and r['arm']=='ridge'}
                lines.append(f"| {m}/{w} | {q[0]['d_root_err_mm']:.3f} | {q[-4]['d_root_err_mm']:.3f} | {q[0]['rel_mpjpe_mm']:.3f} | {q[-4]['rel_mpjpe_mm']:.3f} |")
        lines+=['','| Mode / lag | Arm | dRoot | Rel |','|---|---|---:|---:|']
        for z in a['curve']:
            if z['scope']=='all' and z['window']=='full31' and z['lag'] in (-4,0):
                lines.append(f"| {z['mode']} / {z['lag']} | {z['arm']} | {z['d_root_err_mm']:.3f} | {z['rel_mpjpe_mm']:.3f} |")
        lines+=['','Overall lag scans and per-clip minima are descriptive. Scattered lags or different half-window optima do not establish a fixed hardware delay.']
    def pose_table(acc,name,obj):
        acc+=['',f'## {name}', '| Arm | Abs | Root | Rel | PA | Root RMSE X/Y/Z | Top-1 / Top-3 (%) | dRoot | dRoot RMSE X/Y/Z | dRoot R² X/Y/Z |',
              '|---|---:|---:|---:|---:|---|---|---:|---|---|']
        def seq(v):return ' / '.join('NA' if z is None else f'{z:.3f}' for z in v)
        for k,a in obj['scores'].items():
            if '/' in k:continue
            m=a['all']; base=[m[z] for z in ('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')]; t='—' if 'top1' not in m else seq([m['top1'],m['top3']]); d='—' if 'd_root_err_mm' not in m else f"{m['d_root_err_mm']:.3f}"
            acc.append(f"| {k} | {' | '.join(f'{x:.3f}' for x in base)} | {seq(m['root_rmse_xyz_mm'])} | {t} | {d} | {seq(m.get('d_root_rmse_xyz_mm',[])) or '—'} | {seq(m.get('d_r2_xyz',[])) or '—'} |")
    if b:
        pose_table(lines,'Part B — Historical-grid replay and frame-centered 2×2',b)
        h=b['history_comparison']; lines+=['',f"B0 minus historical 27.90% / 112.111 mm: {h['top1_delta_pp']:+.3f} pp / {h['rel_delta_mm']:+.3f} mm.",
            'B0 uses uniform starts; B0_tf is the aligned legacy zero-lag corner used for all factorial contrasts. B0_tf vs B0 isolates the grid. The TF105 branch is unchanged across the main arms; all historic hyperparameters are fixed.',
            'The historical arm uses three refit members and 80 epochs; seed-42-only is not required to reproduce the ensemble exactly.',
            f"Multi-seed follow-up trigger: {b['recheck_trigger'] if s['mode']=='full' else 'not applied in smoke'}."]
    if c:
        pose_table(lines,'Part C — Framewise 2×2 and controls',c)
        lines+=['','C reuses 128 packets (1.28 s), so very fast motion may be smoothed. Absolute pose uses a frozen source root plus the predicted zero-mean dynamic root. dRoot truth is centered by its own clip mean for scoring only.',
                 'Historical reference rulers (not hard assertions): Clip-Static dRoot 53.510 mm; Action-Static Rel 81.547 mm.',
                 '', '| Arm | dRoot gain vs source geometric median zero-dynamic (mm) |', '|---|---:|']
        for arm in ('C0','C1','C2','C3'): lines.append(f"| {arm} | {c['scores'][arm]['all']['d_root_gain_mm']:+.3f} |")
        lines+=['','## Preregistered H1 gate',
                 'C1 or C3 must improve dRoot or Rel by ≥5.0 mm over C0, with Holm p<0.05, and strictly beat each of its own time_reverse, half_roll and static_input_control on that same endpoint.',
                 '| Arm | Endpoint | Gain vs C0 | Holm p | Gains vs reverse / roll / static | Pass (numeric only in smoke) |','|---|---|---:|---:|---|---|']
        for r in c['gate']:
            lines.append(f"| {r['arm']} | {r['metric']} | {r['improvement_mm']:+.3f} | {r['holm_p']:.5f} | {' / '.join(f'{v:+.3f}' for v in r['control_gains_mm'].values())} | {r['numeric_pass']} |")
        lines+=['',f"Decision: **{c['decision']}**."]
    lines+=['','Per-room/subject metrics and paired tests: JSON and section CSVs. [Source audit](h1_audit.md).']
    return '\n'.join(lines)+'\n'


def work(args,path):
    from features import acquire
    start=perf_counter(); audit=Audit(); sys.addaudithook(audit); phase='init'
    def status(phase): save(path/'progress.json',dict(stage=phase,status='running',seconds=perf_counter()-start))
    smoke=args.mode=='smoke'; do_a=args.stage in ('all','partA'); do_b=args.stage in ('all','partB'); do_c=args.stage in ('all','partC')
    labels=(np.array([int(k[2][1:])-1 for k in KEYS])); p=np.array([int(s[1:]) for s in KEYS[:,1]])
    a_all=smoke or args.a_all
    chosen=((labels+3*((p-1)%10))%9)<3  # three actions per 9-action block; 90 per room
    active=((p-1)%10<2) if smoke else (chosen if args.stage=='partA' and not a_all else np.ones(len(KEYS),bool))
    keys=KEYS[active]; labels=labels[active]; am=np.ones(len(keys),bool) if a_all else chosen[active]
    timing={}; result=dict(mode=args.mode,stage=args.stage,clips=len(keys),subjects=len(set(keys[:,1])),frames=FRAMES.tolist(),timing=timing,feature_bytes=0)
    try:
        if do_b or do_c:
            import torch
            if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
            torch.set_num_threads(1); torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False
            torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.matmul.allow_tf32=False
        phase='raw'; status(phase); t=perf_counter(); rec=acquire(keys,am & do_a,do_b,do_c,args.workers); timing['extract']=perf_counter()-t
        # Raw captures are never retained or persisted. Stack one grid at a time.
        y=np.stack([r['y'] for r in rec]); grid={k:np.stack([r['grid'].pop(k) for r in rec]) for k in tuple(rec[0]['grid'])}
        tf=np.stack([r.pop('tf') for r in rec]) if do_b else None
        result['feature_bytes']=sum(x.nbytes for x in grid.values()); epochs_b=2 if smoke else args.epochs_b; epochs_c=2 if smoke else args.epochs_c
        if do_a:
            from lag_probe import run_a
            phase='partA'; status(phase); t=perf_counter(); result['partA']=run_a(rec,keys); export_a(path,result['partA']); timing[phase]=perf_counter()-t
            print(f'Part A: {timing[phase]:.2f}s',flush=True)
        del rec
        if do_b:
            from neural import run_b
            phase='partB'; status(phase); t=perf_counter(); result['partB']=run_b(grid,tf,y,keys,labels,epochs_b,args.seeds,args.device); export_scores(path,phase,result[phase]); timing[phase]=perf_counter()-t
            print(f'Part B: {timing[phase]:.2f}s',flush=True)
        if do_c:
            from neural import run_c
            phase='partC'; status(phase); t=perf_counter(); result['partC']=run_c(grid,y,keys,labels,epochs_c,smoke,args.device); export_scores(path,phase,result[phase]); timing[phase]=perf_counter()-t
            print(f'Part C: {timing[phase]:.2f}s',flush=True)
        m=audit.manifest(); assert m['mat_unique']==m['mat_open_events']==len(keys)*297 and m['gt_recordings']==len(keys) and m['zero_violations']
        result.update(manifest={k:v for k,v in m.items() if k not in ('mat_paths','gt_paths')},seconds=perf_counter()-start)
        save(path/'metrics_summary.json',result); write(path/'report.md',render(result)); write(path/'h1_audit.md',safe(OUT/'h1_audit.md').read_text(encoding='utf8'))
        save(path/'progress.json',dict(stage='complete',status='completed',seconds=result['seconds'])); print(f'Finished in {result["seconds"]:.2f}s: {path}',flush=True)
    except Exception as e:
        save(path/'progress.json',dict(stage=phase,status='failed',error=str(e),seconds=perf_counter()-start)); raise
    finally: save(path/'opened_files_manifest.json',audit.manifest())


def cli():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mode',choices=('smoke','full'),required=True)
    p.add_argument('--stage',choices=('all','partA','partB','partC'),default='all'); p.add_argument('--workers',type=int,default=8)
    p.add_argument('--seeds',default='42'); p.add_argument('--device',default='cuda'); p.add_argument('--a-all',action='store_true')
    p.add_argument('--epochs-b',type=int,default=80); p.add_argument('--epochs-c',type=int,default=40); p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args(); seed_arg=a.seeds
    try:a.seeds=tuple(map(int,seed_arg.split(',')))
    except ValueError:p.error('--seeds needs comma-separated integers')
    if not a.seeds or len(set(a.seeds))!=len(a.seeds) or min(a.epochs_b,a.epochs_c)<1 or not 1<=a.workers<=12: p.error('invalid training arguments')
    if a.mode=='smoke' and a.seeds!=(42,):p.error('smoke uses seed 42 only')
    path=OUT/a.mode if a.stage=='all' else OUT/a.mode/a.stage
    path.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    if a.mode=='smoke' and not a.worker:
        with (path/'execution.log').open('w',encoding='utf8') as f:
            try:
                proc=subprocess.run([str(safe(PYTHON)),'-X','utf8','-B','-u',str(OUT/'run_h1_audit.py'),*sys.argv[1:],'--worker'],stdout=f,stderr=subprocess.STDOUT,timeout=475)
            except subprocess.TimeoutExpired:
                save(path/'timeout.json',dict(status='aborted',deadline_worker_s=475)); raise SystemExit('Smoke timed out; see execution.log') from None
        if proc.returncode: raise SystemExit(f'Smoke failed: {path / "execution.log"}')
        print(f'Smoke finished: {path}',flush=True)
    else: work(a,path)


if __name__=='__main__':cli()
