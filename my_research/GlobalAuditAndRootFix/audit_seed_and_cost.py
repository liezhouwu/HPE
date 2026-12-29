"""Single-seed posthoc comparisons and bounded CPU cost profiling."""
import subprocess
from time import monotonic
from verify_phys_root_router import *
from timeout_exec import step

NAMES=(*MODELS,'v1','geo_proto_e2e_x3','geo_proto_e2e_x1')


def run():
    start=monotonic(); y=gt(); ins,refs,ctx,ratios,cfg=compute(y)
    scores={m:summarize(p,y,KEYS)[0] for m,p in baselines()}; pairs=[]; groups={}; rows=[]
    for m in OURS:
        if m=='v1': groups[m]={'status':'N/A_NOT_SAVED'}; continue
        groups[m]={}
        for v in VARIANTS:
            seeds={}
            for i,seed in enumerate((42,43,44)):
                k=f'{m}/{v}/seed{seed}'; p=predictions(ins,ctx,cfg,m,v,i); s=summarize(p,y,KEYS)[0]; scores[k]=s
                seeds[str(seed)]={r:s[r] for r in ('overall',*ROOMS)}; pairs.extend((k,base,ENDPOINTS) for base in MODELS)
                rows.append(dict(kind='seed',model=m,variant=v,seed=seed,**{q:s['overall'][q] for q in ENDPOINTS}))
            arr=np.asarray([[s['overall'][k] for k in ENDPOINTS] for s in seeds.values()]); agg={k:dict(mean=float(a),std=float(b)) for k,a,b in zip(ENDPOINTS,arr.mean(0),arr.std(0))}
            groups[m][v]=dict(seeds=seeds,aggregate=agg)
            rows.append(dict(kind='seed_summary',model=m,variant=v,**{f'{q}_{stat}':x for q,vv in agg.items() for stat,x in vv.items()}))
    paired=tests(scores,pairs)
    res=dict(single_seed=groups,comparison_tests=paired,comparison_holm='Joint family for each seed × variant vs 5 baselines, four endpoints; 900 tests',
             seed_std='Population std over three fixed seeds; not a confidence interval.',complexity={})
    dump('seed_and_cost_audit.json',res)
    for i,name in enumerate(NAMES):
        remain=445-(monotonic()-start)
        limit=min(120.,max(1.,remain/max(1,(len(NAMES)-i)) if remain<320 else remain-12))
        status='completed'
        try:
            if remain<3: raise subprocess.TimeoutExpired(name,0)
            step(['cost_worker.py',name],limit)
        except subprocess.TimeoutExpired: status='timeout_partial'
        except subprocess.CalledProcessError as e: status=f'worker_exit_{e.returncode}'
        p=OUT/f'cost_{name}.json'
        result=read_json(p) if p.is_file() else dict(model=name)
        result['status']=status; result['cuda_latency']='NOT_RUN_CPU_ONLY'
        if name in MODELS:
            paths=[BL/'logs'/f'{name}_{r}_seed42.json' for r in ROOMS]; secs=sum(read_json(p)['train_seconds'] for p in paths)
            result.update(training_hours=secs/3600,training_time_scope='Sum of logged per-fold train_seconds, not end-to-end wall clock',training_source=[str(p.relative_to(G)) for p in paths])
        elif name.startswith('geo_proto_e2e'):
            paths=[C2/'logs'/f'geo_proto_e2e_{r}.json' for r in ROOMS]; hours=sum(read_json(p)['training']['wall_seconds_this_invocation'] for p in paths)/3600
            if name.endswith('x3'): result.update(training_hours=hours,training_time_scope='Three full fold wall durations including source OOF and all 3 refits',training_source=[str(p.relative_to(G)) for p in paths])
            else: result.update(training_hours=None,training_time_scope='Single-member wall time not separated in fold logs (not divided by three)')
        else: result.update(training_hours=None,training_time_scope='Historical model-only wall time not saved in the audited artifacts')
        res['complexity'][name]=result; dump('seed_and_cost_audit.json',res)
        rows.append(dict(kind='complexity',model=name,status=status,parameters=result.get('total_params'),trainable_params=result.get('trainable_params'),
                        flops=result.get('flops_per_clip_counted'),macs=result.get('macs_per_clip_2flop_equivalent'),training_h=result.get('training_hours'),
                        median_ms=result.get('cpu_latency',{}).get('median_ms'),p95_ms=result.get('cpu_latency',{}).get('p95_ms')))
        csv_out('seed_and_cost_table.csv',rows)
    print('Seed and cost audit complete',flush=True)

if __name__=='__main__': run()
