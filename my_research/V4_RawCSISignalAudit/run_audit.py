"""End-to-end raw CSI audit with a killable wall-clock watchdog."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

sys.dont_write_bytecode=True
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
from audit_guard import KEYS, OUT, PYTHON, ROOMS, atomic, audit_open, exact, save, text


def worker(mode, workers):
    import numpy as np
    from signal_pipelines import analyze, PIPES
    from gt_and_probes import physical, probes, PROBE_COLS, AXES, LAGS, FRAMES
    from stage2a_forensics import collect
    from stats_utils import finite_mean, paired, sanitize, subjects
    from render import report

    start=perf_counter(); forensics=collect(); prefix='smoke_' if mode=='smoke' else ''
    keys=[k for k in KEYS if mode=='full' or (int(k[1][1:])-1)%10<2]
    rooms,people,_=np.asarray(keys).T
    people_unique,first=np.unique(people,return_index=True); room_by_subject=rooms[first]
    rows=[None]*len(keys); completed=0; timing=[]
    def task(key):
        gt,hw,ps,gain,t=analyze(key)
        tick=perf_counter(); motion,pm=physical(gt,ps,gain)
        t['compute_seconds']+=perf_counter()-tick
        return gt,hw,motion,pm,{p:v['features'] for p,v in ps.items()},t
    def progress(stage):
        elapsed=perf_counter()-start
        info=dict(mode=mode,stage=stage,completed=completed,total=len(keys),elapsed_seconds=elapsed,
                  wall_seconds_per_recording=elapsed/max(1,completed),
                  projected_extraction_seconds=elapsed*len(keys)/max(1,completed),
                  mean_worker_io_seconds=float(np.mean([t['io_seconds'] for t in timing])) if timing else None,
                  mean_worker_compute_seconds=float(np.mean([t['compute_seconds'] for t in timing])) if timing else None)
        save(prefix+'progress.json',info)
        print(f"{mode}: {stage} {completed}/{len(keys)} in {elapsed:.1f}s; wall {info['wall_seconds_per_recording']:.3f}s/clip",flush=True)
    progress('extracting')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(task,k):i for i,k in enumerate(keys)}
        for future in as_completed(jobs):
            i=jobs[future]; row=rows[i]=future.result(); timing.append(row[-1]); completed+=1
            if completed==1 or completed%20==0 or completed==len(keys): progress('extracting')
    extract=perf_counter()-start; progress('linear probes')
    gt=np.stack([row[0][FRAMES] for row in rows]); features={p:{v:np.stack([row[4][p][v] for row in rows]) for v in rows[0][4][p]} for p in PIPES}
    values,cv=probes(features,gt,keys)
    probe_sec=perf_counter()-start-extract
    prefix_values={}; columns={}
    def add(name, matrix, cols):
        prefix_values[name]=subjects(matrix,people); columns[name]=list(cols)
    for j,name in ((1,'hardware'),(2,'motion')):
        cols=list(rows[0][j]); add(name,np.array([[r[j][c] for c in cols] for r in rows]),cols)
    for p in PIPES:
        one=rows[0][3][p]; cols=[k for k,v in one.items() if np.ndim(v)==0]
        add(p,np.array([[r[3][p][c] for c in cols] for r in rows]),cols)
        add(p+'/lag',np.stack([r[3][p]['lag_r'] for r in rows]),LAGS.tolist())
        for control in ('clean','doppler_flip','time_reverse'):
            k='speed_r_'+control
            if k in one:
                add(p+'/'+k,np.stack([r[3][p][k].ravel() for r in rows]),[f'{m}/{a}' for m in ('dai','centroid') for a in AXES])
    for protocol,b in values.items():
        for name,x in b.items(): add(f'{protocol}/{name}',x,PROBE_COLS)
    report_stats={name:{room:dict(zip(columns[name],finite_mean(x if room=='Overall' else x[room_by_subject==room])))
                        for room in (*ROOMS,'Overall')} for name,x in prefix_values.items()}
    def col(n,c): return prefix_values[n][:,columns[n].index(c)]
    families={k:[] for k in ('hardware','signal','kinematics','within','loro','controls')}
    skipped=[]
    def check(f,a,b,c,d=None,better=1):
        d=c if d is None else d; delta=col(a,c)-col(b,d); label=f'{a} − {b}: {c}'
        if not np.isfinite(delta).all(): skipped.append(label); return
        families[f].append((label,delta,better))
    check('hardware','hardware','hardware','r_conj','r_raw')
    for p,b in ((PIPES[1],PIPES[0]),(PIPES[3],PIPES[2]),(PIPES[4],PIPES[2]),(PIPES[5],PIPES[3])):
        check('signal',p,b,'broadband_projection_snr_db' if p==PIPES[4] else 'snr_db','snr_db')
        check('kinematics',p,b,'r_10hz')
        for f in ('within','loro'):
            for c in PROBE_COLS: check(f,f'{f}/{p}/clean',f'{f}/{b}/clean',c,better=1 if c.startswith('top') else -1)
    for p in PIPES:
        check('kinematics',p,p,'r_10hz_matched','r_50')
    for p in PIPES[2:]:
        for control in ('doppler_flip','time_reverse'):
            for protocol in ('within','loro'): check('controls',f'{protocol}/{p}/clean',f'{protocol}/{p}/{control}','top1')
            if control=='time_reverse': check('controls',p,p,'dai_max_abs_r_clean',f'dai_max_abs_r_{control}')
    tests={k:paired(v) for k,v in families.items()}
    x=np.concatenate(list(prefix_values.values()),axis=1); cn=[f'{m}/{c}' for m,cs in columns.items() for c in cs]
    elapsed=perf_counter()-start
    estimate=5*extract+5*probe_sec+max(0,elapsed-extract-probe_sec) if mode=='smoke' else None
    result=sanitize(dict(mode=mode,subjects=len(people_unique),recordings=len(keys),workers=workers,forensics=forensics,
        metrics=report_stats,columns=columns,cv=cv,statistics=tests,skipped_tests=skipped,lags=LAGS,axes=AXES,
        timing=dict(wall_seconds=elapsed,extraction_seconds=extract,probe_seconds=probe_sec,
                    wall_extraction_seconds_per_clip=extract/len(keys),full_estimate_seconds=estimate,
                    mean_io_seconds=np.mean([r[-1]['io_seconds'] for r in rows]),
                    mean_compute_seconds=np.mean([r[-1]['compute_seconds'] for r in rows]),
                    per_recording=[dict(key='/'.join(k),**r[-1]) for k,r in zip(keys,rows)])))
    atomic(prefix+'per_subject_metrics.npz',lambda stream:np.savez_compressed(stream,subject_ids=people_unique,room_ids=room_by_subject,columns=cn,metrics=x))
    save(prefix+'summary.json',result); text(prefix+'report.md',report(result,PIPES))
    progress('complete')
    print(f"{mode} complete in {elapsed:.2f}s. Full projection: {estimate}. Report: {OUT/(prefix+'report.md')}",flush=True)


def main():
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('smoke','full'),required=True)
    p.add_argument('--timeout-sec',type=float,default=480)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 0<a.timeout_sec<=480 or not 1<=a.workers<=16: p.error('timeout: (0,480]; workers: [1,16]')
    exact(Path(__file__).absolute())
    if a.worker:
        sys.addaudithook(audit_open); worker(a.mode,a.workers); return 0
    prefix='smoke_' if a.mode=='smoke' else ''
    save(prefix+'progress.json',dict(mode=a.mode,stage='startup',completed=0,total=162 if a.mode=='smoke' else 810))
    try:
        return subprocess.run([str(exact(PYTHON)),'-B','-u',__file__,*sys.argv[1:],'--worker'],
                              timeout=a.timeout_sec,env=dict(os.environ,PYTHONUTF8='1')).returncode
    except subprocess.TimeoutExpired:
        path=exact(OUT/(prefix+'progress.json'))
        progress=json.loads(path.read_text(encoding='utf8')); progress['timed_out']=True
        save(prefix+'progress.json',progress)
        print(f'Hard timeout after {a.timeout_sec}s. Last committed progress: {progress}',file=sys.stderr,flush=True)
        return 124

if __name__=='__main__': raise SystemExit(main())
