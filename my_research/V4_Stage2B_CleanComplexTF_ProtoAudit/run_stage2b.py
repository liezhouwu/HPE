"""Stage 2B CLI; full runs are unlimited unless a watchdog is requested."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

sys.dont_write_bytecode=True
for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[n]='1'
from guard_and_io import OUT,PYTHON,METRICS,ROOMS,atomic,save,safe,open_hook,load_history


def entry(a):
    import numpy as np
    import torch
    from p4_tf_extractor import build
    from model_freqtime import Trainer,CleanComplexFreqTimeNet,FULL_EPOCHS
    from experiment import run
    from stats_utils import summarize,tests,FIELDS
    from report import render
    smoke=a.mode=='smoke'; prefix='smoke_' if smoke else ''; tick=perf_counter()
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    ids=[i for i in range(30) if not smoke or i%10<2]
    def progress(stage,done,total):
        elapsed=perf_counter()-tick
        save(prefix+'progress.json',dict(stage=stage,done=done,total=total,seconds=elapsed))
        print(f'{stage}: {done}/{total} @ {elapsed:.2f}s',flush=True)
    h=load_history(device); replay_sec=perf_counter()-tick; progress('historical replay',4,4)
    x,cache=build(ids,a.workers,progress); tr=Trainer(x,h['gt'],device,2 if smoke else FULL_EPOCHS,a.mode); del x
    book,calibration,rank,stages=run(h,tr,ids,smoke,progress)
    scores,by,anchors=summarize(book,ids)
    tier=[n for n in by if n.startswith(('T1_','T2_')) and 'shuffle' not in n and 'NoBalance' not in n]
    comparison={
        'ZeroShot':[(n,'Z0_ours_v2',METRICS) for n in ('Z1_P4_ZeroShot','Z2_DualFusion_P4_V2')],
        'Oracle':[(n,'Z0_ours_v2',METRICS) for n in ('O1_K9_P4_Proto','O2_K9_Dual_P4_V2_Proto','O3_K9_Composite_Oracle')],
        'FewShot':[(n,b,METRICS) for n in tier for b in ('Z0_ours_v2','Baseline_3D_EB')],
        'Controls':[('Z1_P4_ZeroShot','Z1_P4_ZeroShot/time_block_shuffle',METRICS+('top1',))]+[(n,n+'/calib_label_shuffle',METRICS+('top1',)) for n in tier]+[(f'T2_Transductive_9Subj/{t}',f'T2_Transductive_NoBalance/{t}',METRICS+('top1',)) for t in ('P4','Dual')],
        'Root':[(f'R_Budget27_{k}Subj/{m}',f'R_Budget27_1Subj/{m}',('root_err_mm',)) for k in (3,9) for m in ('Ridge','GPR_Gated')],
    }
    stats=tests(by,comparison); safety={}
    for n in tier:
        vals=anchors[n]; safety[n]={}
        for field in (METRICS[0],METRICS[2]):
            col=FIELDS.index(field); values=np.array([v[col] for v in vals.values()]); ans=dict(mean=float(values.mean()),median=float(np.median(values)),sd=float(values.std()),worst=float(values.max()),worst_id=f'S{list(vals)[values.argmax()]+1:02d}')
            zd={i:float(v[col]-by['Z0_ours_v2'][[ids.index(q) for q in ids if q!=i and q//10==i//10],col].mean()) for i,v in vals.items()}
            ed={i:float(v[col]-anchors['Baseline_3D_EB'][i][col]) for i,v in vals.items()}
            for key,delta in [('v2',zd),('eb',ed)]:
                bad=max(delta,key=delta.get); ans['max_degradation_'+key]=delta[bad]; ans['max_degradation_'+key+'_id']=f'S{bad+1:02d}'
            safety[n][field]=ans
    overall=lambda n,k:scores[n]['overall'][k]
    root_gains={n: scores[f'R_Budget27_1Subj/{n.rsplit("/",1)[-1]}']['rooms']['E03']['root_err_mm']-score['rooms']['E03']['root_err_mm'] for n,score in scores.items() if n.startswith(('R_Budget27_3','R_Budget27_9'))}
    verdict=dict(zero_shot=any(row['metric']==METRICS[2] and row['delta']<=-3 and row['holm_p']<.05 for row in stats['ZeroShot']),
                 oracle=overall('O3_K9_Composite_Oracle',METRICS[2])<98 and overall('O3_K9_Composite_Oracle',METRICS[0])<192,
                 tier=any(overall('Z0_ours_v2',METRICS[2])-overall(n,METRICS[2])>=7 and overall(n,METRICS[2])<105 and safety[n][METRICS[0]]['max_degradation_eb']<=10 and safety[n][METRICS[0]]['max_degradation_v2']<=10 for n in tier),
                 root=max(root_gains.values())>=10)
    sec=perf_counter()-tick; estimate=None
    if smoke:
        measured=sum(v['steps'] for v in tr.log); rate=sum(v['seconds'] for v in tr.log if v['steps'])/max(1,measured)
        # 3 LORO (5x16+20), 30 same-room (3x6+9), 6 source encoders (10).
        steps=(3*(5*16+20)+30*(3*6+9)+6*10)*FULL_EPOCHS
        extract_rate=cache['seconds']/max(1,cache['extracted']) if cache['extracted'] else None
        previous=OUT/'cache_timing.json'
        if extract_rate is not None: save('cache_timing.json',dict(seconds_per_clip=extract_rate))
        elif previous.exists(): extract_rate=json.loads(safe(previous).read_text(encoding='utf8'))['seconds_per_clip']
        estimate=dict(training_steps=steps,training_seconds=steps*rate,remaining_extraction_seconds=(extract_rate or .5)*cache['remaining'],
                      other_seconds=replay_sec+5*max(0.,sec-replay_sec-cache['seconds']-sum(v['seconds'] for v in tr.log)))
        estimate['total_seconds']=sum(v for k,v in estimate.items() if k.endswith('_seconds'))
    summary=dict(mode=a.mode,subjects=len(ids),recordings=len(ids)*27,device=str(device),epochs=tr.epochs,parameters=sum(p.numel() for p in CleanComplexFreqTimeNet().parameters()),
                 replay=h['replay'],scores=scores,calibration=calibration,statistics=stats,safety=safety,rank=rank,
                 decision={'status':'smoke_only'} if smoke else verdict,e03_root_gains_mm=root_gains,
                 timing=dict(wall_seconds=sec,replay_seconds=replay_sec,cache=cache,stages=stages,fits=tr.log,full_estimate=estimate))
    atomic(OUT/(prefix+'per_subject_metrics.npz'),lambda f:np.savez_compressed(f,subject_ids=[f'S{i+1:02d}' for i in ids],arms=list(by),columns=FIELDS,metrics=np.stack(list(by.values()))))
    save(prefix+'summary.json',summary)
    atomic(OUT/(prefix+'report.md'),lambda f:f.write(render(summary).encode('utf8')))
    progress('complete',len(ids)*27,len(ids)*27)
    print(f'{a.mode} completed in {sec:.2f}s; projected full seconds: {estimate}',flush=True)
    print(r'python -B -u V4_Stage2B_CleanComplexTF_ProtoAudit\run_stage2b.py --mode full --device cuda',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mode',choices=('smoke','full'),required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--timeout-sec',type=float,default=None,
                   help='Wall-clock timeout in seconds (0 disables). Default: unlimited for full, 480 for smoke.')
    p.add_argument('--workers',type=int,default=8); p.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.timeout_sec is not None and (not math.isfinite(a.timeout_sec) or a.timeout_sec<0):
        p.error('--timeout-sec must be finite and nonnegative')
    if not 1<=a.workers<=16: p.error('--workers must be between 1 and 16')
    timeout=a.timeout_sec if a.timeout_sec is not None else (480 if a.mode=='smoke' else None)
    if timeout==0: timeout=None
    script=safe(Path(__file__).absolute())
    if a._worker:
        sys.addaudithook(open_hook); entry(a); return 0
    prefix='smoke_' if a.mode=='smoke' else ''; name=prefix+'progress.json'; save(name,dict(stage='startup',done=0))
    try:
        return subprocess.run([str(safe(PYTHON)),'-B','-u',str(script),*sys.argv[1:],'--_worker'],timeout=timeout,env=dict(os.environ,PYTHONUTF8='1')).returncode
    except subprocess.TimeoutExpired:
        state=json.loads(safe(OUT/name).read_text(encoding='utf8')); save(name,dict(state,timed_out=True))
        print(f'Hard timeout; last completed progress: {state}',file=sys.stderr,flush=True); return 124

if __name__=='__main__': raise SystemExit(main())
