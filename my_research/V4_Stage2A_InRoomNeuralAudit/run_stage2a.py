"""Stage 2A E01–E03 neural audit. Formal training is started explicitly."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import unittest

sys.dont_write_bytecode = True
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

from probe_protocol import ALL, GEMINI, METRICS, OUT, PYTHON, ROOMS, SMOKE, guard, safe_input, write

LIMIT = 480
PROBE_F = GEMINI / 'V4_ProbeF_FewShotCKM'
EB = 'Baseline_3D_EB'
V2 = 'ours_v2'
UPPER = 'Upper/Nystrom_GPR/F3'
GATED = 'GPR_Gated/F3/B2'
FULL_COMMAND = r'python -B -u V4_Stage2A_InRoomNeuralAudit\run_stage2a.py --mode full --device cuda'


def save_json(name, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    write(OUT/name, lambda stream: stream.write((text+'\n').encode('utf8')))


def restrict_project_io(event, args):
    if event != 'open' or not isinstance(args[0], (str, bytes)):
        return
    path = guard(Path(os.fsdecode(args[0])))
    # Keep inherited historical loaders read-only, including on relative paths.
    flags = args[2]
    if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
        resolved = guard(path.resolve())
        if GEMINI in resolved.parents and OUT not in resolved.parents:
            raise ValueError(f'Write outside the Stage 2A folder: {resolved}')


def run_tests():
    import torch
    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.discover(str(safe_input(OUT/'tests')), pattern='test_stage2a_hygiene.py')
    tests = [test.id().rsplit('.',1)[-1] for group in suite for block in group for test in block]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not tests or not result.wasSuccessful() or result.testsRun != len(tests):
        raise SystemExit(1)
    return tests


def checked_references(scores, historical, ids):
    import numpy as np
    for method, expected in ((UPPER, (207.784,160.880,117.492)),
                             (GATED, (222.490,179.779,112.111))):
        archived = historical[method]
        np.testing.assert_allclose([archived['overall'][m] for m in METRICS[:3]], expected, atol=.05, rtol=0)
        if set(archived['by_subject']) != {f'S{i+1:02d}' for i in range(30)}:
            raise ValueError(f'Historical subject coverage drift: {method}')
        by_subject = {f'S{i+1:02d}': archived['by_subject'][f'S{i+1:02d}'] for i in ids}

        def average(rows):
            return {m:float(np.mean([r[m] for r in rows])) for m in METRICS} | {
                'root_rmse_xyz_mm':np.sqrt(np.mean([np.square(r['root_rmse_xyz_mm']) for r in rows],axis=0)).tolist()}

        scores[method] = dict(overall=average(list(by_subject.values())), by_subject=by_subject,
                              rooms={r:average([by_subject[f'S{i+1:02d}'] for i in ids if i//10==j])
                                     for j,r in enumerate(ROOMS)}, historical_full=archived['overall'])


def safety(scores, arms):
    import numpy as np
    audits = {}
    for arm in arms:
        by_anchor = scores[arm]['by_anchor']
        absolute = {s:r[METRICS[0]] for s,r in by_anchor.items()}
        deltas = {s:v-scores[EB]['by_anchor'][s][METRICS[0]] for s,v in absolute.items()}
        worst = max(absolute,key=absolute.get)
        highest_delta = max(deltas,key=deltas.get)
        values = list(absolute.values())
        audits[arm] = dict(by_anchor_abs_mm=absolute, by_anchor_delta_vs_eb_mm=deltas,
                           mean_mm=float(np.mean(values)), median_mm=float(np.median(values)),
                           sd_mm=float(np.std(values)), worst_subject=worst, worst_abs_mm=absolute[worst],
                           max_degradation_subject=highest_delta, max_degradation_mm=deltas[highest_delta])
    return audits


def timing_projection(timing, extraction, elapsed, fitted, batch):
    from math import ceil
    from training import A_EPOCHS, PRE_EPOCHS, GRID
    train_steps = lambda n: ceil(27*n/batch)
    adaptation_steps = sum(row['config'][1]*train_steps(1) for room in fitted.values() for row in room['arms'].values())*10
    steps = {
        'K9 training': 120*A_EPOCHS*train_steps(9),
        'outer pretraining': 3*PRE_EPOCHS*train_steps(20),
        'inner pretraining': 6*PRE_EPOCHS*train_steps(10),
        'source adaptation': 6*10*2*sum(c[1] for c in GRID)*train_steps(1),
        'K1 adaptation': adaptation_steps,
        'shuffled K1 adaptation': adaptation_steps,
    }
    calls = {'K9 inference':120*3, 'source inference':6*10*9*2*len(GRID), 'K1 inference':3*10*2*9*4}
    breakdown = {phase:timing.seconds[phase]*count/timing.steps[phase] for phase,count in steps.items()}
    breakdown.update({phase:timing.seconds[phase]*count/timing.calls[phase] for phase,count in calls.items()})
    # Checkpoint writes and aggregation are included in uninstrumented overhead.
    breakdown['overhead'] = max(0,elapsed-sum(timing.seconds.values())-extraction['seconds'])*30/9
    breakdown['remaining signed CSI and feature load'] = extraction['full_remaining_seconds']
    return dict(seconds=sum(breakdown.values()), seconds_by_stage=breakdown, full_training_steps=steps,
                estimate_basis='Observed smoke seconds per training step or query. Larger batches and checkpoints may change throughput.')


def single_clip_latency(device):
    import torch
    from neural import DualStream

    model = DualStream().to(device).eval()
    tensors = [torch.zeros(shape, device=device) for shape in
               ((1,50,3,48), (1,50,339), (51,16), (1,50,3), (1,50,17,3))]
    synchronize = (lambda: torch.cuda.synchronize(device)) if device.type=='cuda' else (lambda: None)
    with torch.inference_mode():
        for _ in range(10):
            model(*tensors)
        synchronize()
        start = perf_counter()
        for _ in range(50):
            model(*tensors)
            synchronize()
    return (perf_counter()-start)*1000/50


def run(mode, device_name, workers):
    import numpy as np
    import torch
    from episodes import few_shot, upper
    from features import load
    from neural import DualStream, LowDoF
    from training import A_NAMES, B_NAMES, BATCH, GRID, SubjectFeatures, Timing
    from report import publish

    started = perf_counter()
    tests = run_tests()
    sys.path.append(str(safe_input(PROBE_F)))
    import metrics
    import pose

    smoke = mode=='smoke'
    torch.set_float32_matmul_precision('highest')
    device = torch.device(device_name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in the selected Python environment')
    active = SMOKE if smoke else ALL
    ids = active[::27]//27
    timing = Timing(device)
    dynamics, spatial, extraction = load(active, workers)
    if smoke:
        note = OUT/'cache/smoke_extract.json'
        rate = extraction['seconds']/len(active)
        if note.is_file():
            cached = json.loads(safe_input(note).read_text(encoding='utf8'))
            if cached['extracted']:
                rate = cached['seconds']/cached['extracted']
        if extraction['extracted']:
            rate = extraction['seconds']/extraction['extracted']
            save_json('cache/smoke_extract.json',extraction)
        from features import CACHE
        with np.load(safe_input(CACHE),allow_pickle=False) as cache:
            remaining = int((~cache['done']).sum())
        extraction['full_remaining_seconds'] = rate*remaining+extraction['seconds']*(not extraction['extracted'])
        extraction['signed_recordings_remaining'] = remaining
    dynamics = torch.as_tensor(dynamics.reshape(30,27,50,3,48),device=device)
    spatial = torch.as_tensor(spatial.reshape(30,27,50,339),device=device)
    store = SubjectFeatures(dynamics, spatial, ids)
    print(f'Loading frozen E01–E03 baseline on {device}',flush=True)
    frozen = pose.history.load()
    for key in (V2,'const_sentinel'):
        if frozen['frozen'][key].shape != (810,50,17,3):
            raise ValueError(f'Invalid frozen pose shape: {key}')
    if frozen['gt'].shape != (810,50,17,3):
        raise ValueError('Invalid GT shape')
    historical = json.loads(safe_input(PROBE_F/'summary.json').read_text(encoding='utf8'))['scores']
    reference = {}
    checked_references(reference,historical,ids)
    folder = None if smoke else guard(OUT/'checkpoints')
    if folder is not None:
        if folder.resolve()!=folder:
            raise ValueError('Redirected checkpoints folder')
        folder.mkdir(exist_ok=True)
    results = metrics.Results()
    calibration = {}
    for room in ROOMS:
        view, sources = pose.views(frozen,active,room,device)
        root = view.root
        relative = view.rel[:,:,None].expand(-1,-1,50,-1,-1)
        values = metrics.pose_metrics(view.gt,root,relative)
        results.insert(room,V2,-1,view.ids,values)
        upper(view,store,metrics,results,room,timing,smoke,folder)
        calibration[room] = few_shot(view,sources,store,pose,metrics,results,room,timing,smoke,folder)

    scores = results.summary() | reference
    for name, score in scores.items():
        if set(score['by_subject']) != {f'S{i+1:02d}' for i in ids}:
            raise ValueError(f'Incomplete protocol coverage: {name}')
        if name==EB or name.startswith(B_NAMES):
            if set(score['trials_by_subject'].values())!={len(ids)//3-1}:
                raise ValueError(f'Incorrect number of eligible anchors: {name}')
    if not smoke:
        np.testing.assert_allclose([scores[V2]['overall'][m] for m in METRICS],
                                   [223.848,180.933,112.111,97.943],atol=.05,rtol=0)

    primary_a = (A_NAMES[0],*A_NAMES[2:])
    best_a,best_b = (min(arms,key=lambda a:scores[a]['overall'][METRICS[0]]) for arms in (primary_a,B_NAMES))
    gap = {m:scores[best_b]['overall'][m]-scores[best_a]['overall'][m] for m in METRICS}
    e03 = scores[best_a]['rooms']['E03'][METRICS[0]]
    rel = scores[best_a]['overall'][METRICS[2]]
    status = 'smoke_only'
    if not smoke:
        if e03<=185 and rel<=90:
            status = 'information_sufficient'
        elif e03>195 or rel>100:
            status = 'tested_ceiling'
        else:
            status = 'intermediate'
    decision = dict(status=status,best_a=best_a,best_b=best_b,e03_abs_mm=e03,overall_rel_mm=rel,
                    gap_b_minus_a_mm=gap,gap_cutoff_mm=10.,
                    gap_large=max(gap[METRICS[1]],gap[METRICS[2]])>=10.)
    panels = {
        'A':[(a,r) for a in primary_a for r in (V2,EB,UPPER)],
        'B':[(b,r) for b in B_NAMES for r in (V2,EB,GATED)],
        'C':[(a,a+'/'+c) for a in (best_a,best_b) for c in ('doppler_flip','frame_shuffle','clip_label_shuffle')
             if a+'/'+c in scores],
    }
    comparisons = {family:metrics.compare(frozen['metric'],scores,pairs) for family,pairs in panels.items()}
    if any(row['subjects']!=len(ids) for rows in comparisons.values() for row in rows):
        raise ValueError('Incorrect statistical sample size')
    params = {a:sum(p.numel() for p in DualStream(spatial=i>=2,channels=1 if i==1 else 3).parameters())
              for i,a in enumerate(A_NAMES)}
    params.update({b:sum(p.numel() for p in LowDoF(DualStream(),bool(i)).parameters() if p.requires_grad)
                   for i,b in enumerate(B_NAMES)})
    latency = single_clip_latency(device)
    elapsed = perf_counter()-started
    summary = dict(mode=mode,subjects=len(ids),recordings=len(active),tests_passed=tests,params=params,
                   single_clip_forward_ms=latency,
                   environment=dict(python=sys.executable,torch=str(torch.__version__),device=str(device),
                                    gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None),
                   baseline_validation=frozen['validation'],scores=scores,calibration=calibration,grid=GRID,
                   statistics=comparisons,safety=safety(scores,B_NAMES),decision=decision,extraction=extraction,
                   timing=dict(seconds=timing.seconds,steps=timing.steps,calls=timing.calls,wall_seconds=elapsed))
    if smoke:
        summary['full_estimate'] = timing_projection(timing,extraction,elapsed,calibration,BATCH)
    prefix = 'smoke_' if smoke else ''
    rows = [(m,*row) for m,items in results.rows.items() for row in items]
    write(OUT/(prefix+'oof_metrics.npz'),lambda stream: np.savez_compressed(
        stream, arm=[r[0] for r in rows],room=[r[1] for r in rows],anchor_index=[r[2] for r in rows],
        subject_index=[r[3] for r in rows], metrics=np.stack([r[4] for r in rows]),
        columns=(*METRICS,'root_mse_x_mm2','root_mse_y_mm2','root_mse_z_mm2')))
    save_json(prefix+'summary.json',summary)
    publish(summary,OUT/(prefix+'report.md'),FULL_COMMAND)
    print(f'{mode}: {len(ids)} subjects, {len(active)} clips, {elapsed:.1f}s',flush=True)
    for arm in (*A_NAMES,*B_NAMES,V2,EB):
        print(arm, ' / '.join(f'{scores[arm]["overall"][m]:.3f}' for m in METRICS),flush=True)
    if smoke:
        print(f'Estimated full run {summary["full_estimate"]["seconds"]/60:.1f} min',flush=True)
    print(FULL_COMMAND,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('test','smoke','full'),required=True)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--_worker',action='store_true',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers<1:
        parser.error('--workers must be positive')
    safe_input(Path(__file__).absolute())
    if args.mode!='full' and not args._worker:
        try:
            command = [str(safe_input(PYTHON)),'-B','-u',__file__,*sys.argv[1:],'--_worker']
            deadline = min(LIMIT,float(os.environ.get('STAGE2A_RUNTIME_LIMIT',LIMIT)))
            return subprocess.run(command,timeout=deadline,env=dict(os.environ,PYTHONUTF8='1')).returncode
        except subprocess.TimeoutExpired:
            print('Stage 2A reached the shared runtime limit',file=sys.stderr)
            return 124
    sys.addaudithook(restrict_project_io)
    if args.mode=='test':
        run_tests()
    else:
        run(args.mode,args.device,args.workers)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
