"""Complete reporting from saved audit results and explicit source-refit checkpoints."""
import csv
from common import C2, OUT, ROOMS, dump, fold, guard, np, read_json
from metrics_and_stats import csv_out


def add_checkpoint_times():
    jfile=OUT/'seed_and_cost_audit.json'; cfile=OUT/'seed_and_cost_table.csv'
    if not (jfile.is_file() and cfile.is_file()): return
    results=read_json(jfile)
    retry_file=OUT/'cost_graphposefi_ops_retry.json'
    graph=results['complexity'].get('graphposefi')
    if graph is not None and retry_file.is_file():
        retry=read_json(retry_file)
        assert retry['model']=='graphposefi' and retry['total_params']==graph['total_params']
        keys=('flops_per_clip_counted','macs_per_clip_2flop_equivalent','profiler','primary_profiler_error','fallback_profiler_error')
        if 'flops_per_clip_counted' in retry:
            if 'profiler_error' in graph: graph['initial_profiler_error']=graph.pop('profiler_error')
            graph.update({k:retry[k] for k in keys if k in retry})
            graph['ops_retry']='Eval/no_grad, ops counting only; latency status unchanged.'
        elif 'profiler_error' in retry:
            graph['ops_retry_error']={k:v for k,v in retry.items() if 'profiler_error' in k}
    hpeli=results['complexity'].get('hpeli'); latency_retry=OUT/'cost_hpeli_latency_retry.json'
    if hpeli is not None and latency_retry.is_file():
        retry=read_json(latency_retry)
        assert retry['model']=='hpeli' and retry['total_params']==hpeli['total_params']
        hpeli['latency_retry']=dict(limit_seconds=120,**retry.get('latency_progress',{}))
        if 'cpu_latency' in retry:
            assert retry['cpu_latency']['timed']==100 and retry['cpu_latency']['warmup']==20
            hpeli.update(cpu_latency=retry['cpu_latency'],status='completed_on_retry')
    if 'geo_proto_e2e_x1' not in results['complexity']: return
    import torch
    torch.set_num_threads(1)
    by_seed={}
    for seed in (42,43,44):
        per_room={}
        for room in ROOMS:
            path=C2/'checkpoints'/'geo_proto_e2e'/room/f'refit_{seed}.pt'
            if not path.is_file(): continue
            state=torch.load(guard(path),map_location='cpu',weights_only=True,mmap=True)
            recipe=state['recipe']; _,src,_=fold(room)
            assert recipe['arm']=='geo_proto_e2e' and recipe['seed']==seed
            assert recipe['epochs']==state['done']==80 and recipe['device'].startswith('cuda')
            np.testing.assert_array_equal(recipe['rows'],src)
            sec=float(state['elapsed']); assert np.isfinite(sec) and sec>0
            per_room[room]=dict(seconds=sec,source=str(path.relative_to(C2.parent)))
        if len(per_room)==len(ROOMS):
            by_seed[str(seed)]=dict(hours=sum(v['seconds'] for v in per_room.values())/3600,folds=per_room)
    if '42' not in by_seed: return
    one=results['complexity']['geo_proto_e2e_x1']
    one.update(training_hours=by_seed['42']['hours'],training_source=[v['source'] for v in by_seed['42']['folds'].values()],
               training_wall_hours_by_seed=by_seed,
               training_time_scope='Seed 42: sum of three completed CUDA refit checkpoint elapsed values; source-only refit, excludes inner selection and TF105; seed 43/44 sums also retained.')
    results['seed_calibration_scope']='Held member swapped only; source OOF archive has no separate 42/43/44 member arrays. Fusion, prototypes and router parameters are shared and frozen.'
    dump(jfile.name,results)
    with guard(cfile).open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        if row['kind']!='complexity': continue
        if row['model']=='geo_proto_e2e_x1': row['training_h']=one['training_hours']
        if row['model']=='hpeli' and hpeli is not None:
            lat=hpeli.get('cpu_latency',{})
            row.update(status=hpeli['status'],median_ms=lat.get('median_ms'),p95_ms=lat.get('p95_ms'))
        if row['model']=='graphposefi' and graph is not None:
            row.update(flops=graph.get('flops_per_clip_counted'),macs=graph.get('macs_per_clip_2flop_equivalent'))
    csv_out(cfile.name,rows)


