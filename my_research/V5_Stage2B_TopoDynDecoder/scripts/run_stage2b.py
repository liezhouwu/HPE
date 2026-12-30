"""Stage 2B CLI. The smoke path runs acceptance tests before fitting."""
import argparse
import os
import sys
import threading
import traceback
from pathlib import Path
from time import perf_counter

START = perf_counter()
sys.dont_write_bytecode = True
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var] = '1'

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from core import ACTIONS, OUT, ReadBoundary, canonical, csv_out, folds, json_out, keys, text
from evaluate import measure, output, statistics
from features import CACHE, Cache, extract, reference_check, verify_sources
from frozen_math import geomed
from model import ARMS, Clips, TopoDynNet, fit, fit_scaler, predict, train_median
from test_stage2b import run_tests

BANNER = 'SMOKE_ONLY_N3_NOT_FOR_STATS'
MANUAL = '"D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe" -B "'+Path(__file__).as_posix()+'" --mode full --resume --workers 4 --device auto'


class Budget:
    def __init__(self, out, smoke):
        self.out = out
        self.smoke = smoke
        self.done = threading.Event()
        if smoke:
            threading.Thread(target=self.watch, daemon=True).start()

    def check(self):
        if self.smoke and perf_counter()-START >= 400.:
            raise TimeoutError('400 s soft deadline reached; completed packs and evaluations retained')

    def watch(self):
        # Failsafe for a stalled native call; no partial file is promoted.
        if not self.done.wait(max(0, 416.-(perf_counter()-START))):
            try:
                text(self.out/'smoke_verdict.txt', BANNER+'\nstatus=TIMEOUT\nwall_s=416 (hard watchdog)\nCompleted cache commits retained.\n')
            finally:
                os._exit(124)


def memory_mib():
    if os.name != 'nt':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)
    import ctypes as c
    from ctypes import wintypes as w
    class Info(c.Structure):
        _fields_ = [('cb',w.DWORD),('PageFaultCount',w.DWORD)] + [(n,c.c_size_t) for n in (
            'PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
            'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    process = c.windll.kernel32.GetCurrentProcess
    process.restype = w.HANDLE
    fn = c.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = (w.HANDLE,c.POINTER(Info),w.DWORD)
    m = Info(); m.cb = c.sizeof(m)
    if not fn(process(),c.byref(m),m.cb):
        raise OSError('GetProcessMemoryInfo failed')
    return m.PeakWorkingSetSize/2**20


def run_protocol(protocol, packs, clip_keys, device, *, smoke, budget, rows, timing):
    loao = protocol=='loao'
    a_subset = ('A12','A24') if smoke else ACTIONS
    arms = ARMS[:3] if loao else ARMS
    seeds = (42,) if smoke or loao else (42,43,44)
    epochs = (10 if loao else 12) if smoke else (40 if loao else 60)
    average = 3 if smoke else 5
    baseline = 'loao_const_gmed' if loao else 'const_sentinel'
    started = perf_counter()
    timings = []
    fit_wall = 0.
    ds = packs
    label = (BANNER+' ' if smoke else '') + protocol.upper()
    permutations = {k:torch.tensor(v,device=device) for k,v in dict(
        input_frame_shuffle=np.random.default_rng(42).permutation(50),
        input_time_reverse=np.arange(49,-1,-1), input_half_roll=np.roll(np.arange(50),25)).items()}
    for fold_id, tr, te in folds(clip_keys, a_subset if loao else None):
        budget.check()
        train_index = torch.as_tensor(tr,device=device)
        test_index = torch.as_tensor(te,device=device)
        median = train_median(ds,train_index)
        test_gt = ds.data['gt_rel_50'][test_index].cpu().numpy()
        def record(arm, condition, seed, pred, gate=None):
            for start in range(0,len(te),32):
                budget.check()
                sl = slice(start,start+32)
                scores = measure(pred[sl],test_gt[sl],None if gate is None else gate[sl])
                rows.extend(dict(clip_index=int(idx),fold=fold_id,arm=arm,condition=condition,seed=seed,**r)
                            for idx,r in zip(te[sl],scores))
        sentinel = np.broadcast_to(median.cpu().numpy()*1000.,test_gt.shape)
        for seed in seeds:
            record(baseline,'normal',seed,sentinel)
        for arm in arms:
            scale = fit_scaler(ds,train_index,arm)
            for seed in seeds:
                t0 = perf_counter()
                net, times = fit(ds,train_index,arm,seed,epochs,average,median,scale,budget.check)
                elapsed = perf_counter()-t0
                timings.extend(times[1:]); fit_wall += elapsed
                print(f'{label} {fold_id} {arm} seed={seed} fit_s={elapsed:.3f}',flush=True)
                pred,gate = predict(net,ds,test_index,arm,median,scale,None,budget.check)
                record(arm,'normal',seed,pred,gate)
                self_median = np.concatenate([geomed(p.transpose(1,0,2,3))[:,None]
                                              for p in np.array_split(pred,(len(pred)+31)//32)],axis=0)
                record(arm,'gmed_self',seed,np.broadcast_to(self_median,pred.shape),gate)
                record(arm,'output_time_reverse',seed,pred[:,::-1],gate)
                if arm==ARMS[0]:
                    record(arm,'output_half_roll',seed,np.roll(pred,25,axis=1),gate)
                    for condition, perm in permutations.items():
                        transformed, transformed_gate = predict(net,ds,test_index,arm,median,scale,perm,budget.check)
                        record(arm,condition,seed,transformed,transformed_gate)
    timing[protocol] = dict(wall_s=perf_counter()-started, train_wall_s=fit_wall,
                            epoch_mean_s=float(np.mean(timings)), train_jobs=len(timings)//(epochs-1),
                            smoke_train_batches=2 if smoke else None)


def full_estimate(timings, extraction_wall):
    estimate = {'extract_s': extraction_wall*810/81}
    # 17 full batches (540 / 520 clips) vs two smoke batches (54 / 52 clips).
    for protocol, models, epochs, other_scale in (('loro',6*3*3,60,30),('loao',3*81,40,135)):
        if protocol in timings:
            record = timings[protocol]
            estimate[protocol+'_fit_s'] = record['epoch_mean_s']*(17/2)*models*epochs
            estimate[protocol+'_other_s'] = (record['wall_s']-record['train_wall_s'])*other_scale
    return estimate


def run(args, out, device, audit, budget, partial):
    smoke = args.mode=='smoke'
    clip_keys = keys(smoke or args.mode=='test')
    prefix = BANNER+'\n' if smoke or args.mode=='test' else ''
    params = {a:sum(p.numel() for p in TopoDynNet(a).parameters()) for a in ARMS}
    name = torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'
    primitives = verify_sources()
    cache = Cache()
    audited_packs = {}
    reference = []
    def compare():
        def fresh(key):
            audited_packs[key] = extract(key,budget.check)
            return audited_packs[key][0]
        reference.extend(reference_check(fresh))
        return reference
    if smoke or args.mode=='test':
        ok, report = run_tests(compare)
        text(out/'test_report.txt',prefix+report)
        print(report,flush=True)
        if not ok:
            raise RuntimeError('Acceptance tests did not pass; see test_report.txt')
    audit_lines = [prefix.rstrip(),f'device={device.type} ({name})',
                   'parameters='+str(params), 'Frozen primitives: '+', '.join(primitives),
                   'Stage 2A comparisons (fresh raw MAT, float32): '+str(reference) if reference else
                   'Stage 2A numerical comparison not available / only executed by test and smoke modes.',
                   'No action IDs provided to fit/scaling/model; grouping performed only after inference.',
                   'Fold scales: 36 log1p Doppler channels and 70 raw diagonal means (no S arm: Doppler only).',
                   'GT and predictions use original Y direction; train meters, evaluate mm; rigid PA excludes reflections and scaling.',
                   'Dynamic metrics use original test chronology; inputs permuted in controls without undoing output time axes.',
                   'Training median: all 50 frames of training-fold clips, jointwise 3D corrected Weiszfeld.']
    text(out/'stage2b_audit.txt','\n'.join(line for line in audit_lines if line)+'\n')
    if args.mode=='test':
        return
    audit_extract_s = sum(sum(t) for _, t in audited_packs.values())
    t0 = perf_counter()
    def one(key):
        budget.check()
        if args.resume:
            stored = cache.read(key)
            if stored is not None:
                return stored, None
        pack, times = audited_packs[key] if key in audited_packs else extract(key,budget.check)
        cache.write(key,pack)
        return pack, times
    packs, extracts = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for i,(arrays,times) in enumerate(workers.map(one,clip_keys),1):
            packs.append(arrays)
            if times is not None:
                extracts.append(times)
            if i % 27 == 0:
                print(f'cache {i}/{len(clip_keys)} clips',flush=True)
    extraction_wall = perf_counter()-t0
    source_count = sum(path.suffix=='.mat' for path in audit.opened)
    gt_count = sum(path.suffix=='.npy' for path in audit.opened)
    expected_reads = len(extracts) + (len(audited_packs) if args.resume else 0)
    if gt_count not in range(len(extracts),expected_reads+1) or source_count != gt_count*297:
        raise RuntimeError('Unexpected raw read count')
    cache_mib = sum(p.stat().st_size for p in CACHE.glob('*.npz'))/2**20
    json_out(out/'read_audit.json',dict(clips=len(clip_keys),freshly_written=len(extracts),resumed=len(clip_keys)-len(extracts),
             unique_mat_reads=source_count,unique_gt_reads=gt_count,duplicate_reads=0,
             aggregate_mat_and_gt_io_s=sum(x[0] for x in extracts),aggregate_feature_compute_s=sum(x[1] for x in extracts)))
    ds = Clips(packs,device)
    del packs
    audited_packs.clear()
    timing = {}
    run_protocol('loro',ds,clip_keys,device,smoke=smoke,budget=budget,rows=partial['loro'],timing=timing)
    if not args.skip_loao:
        run_protocol('loao',ds,clip_keys,device,smoke=smoke,budget=budget,rows=partial['loao'],timing=timing)
    # Action metadata only used for grouping after all held-out predictions have finished.
    reports = {protocol:output(out,protocol,rows,clip_keys,full=not smoke) for protocol,rows in partial.items()}
    if not smoke:
        statistics(out,reports['loro'],reports['loao'])
    # Crash-safe resume is not a reliable throughput measurement when most packs were cached.
    usable = not smoke or len(extracts) >= 40
    full = full_estimate(timing,(extraction_wall+audit_extract_s)*81/len(extracts)) if smoke and usable else {}
    report = dict(status='COMPLETE', mode=args.mode, clips=len(clip_keys), subjects=len({k[1] for k in clip_keys}),
                  device=name, parameters=params, wall_s=perf_counter()-START, peak_rss_mib=memory_mib(),
                  cache_mib=cache_mib, preload_mib=ds.bytes()/2**20, extraction_wall_s=extraction_wall,
                  extraction_fresh_clip_worker_mean_s=float(np.mean([sum(t) for t in extracts])) if extracts else None,
                  peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                  timing=timing, estimated_full_s=sum(full.values()) if full else None, estimate_components_s=full,
                  full_command=MANUAL if smoke else None, skip_loao=args.skip_loao)
    json_out(out/'timing.json',report)
    line = prefix + '\n'.join(f'{k}={v}' for k,v in report.items())+'\n'
    if smoke:
        line += 'Estimate is a linear extrapolation, not a measured full runtime. Add --skip-loao for LORO only.\n'
    text(out/f'{args.mode}_verdict.txt',line)
    print(line,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=('test','smoke','full'))
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    parser.add_argument('--skip-loao',action='store_true',help='Full mode only: run LORO without LOAO')
    args = parser.parse_args()
    if args.workers<1 or (args.skip_loao and args.mode!='full'):
        parser.error('positive worker count required; --skip-loao is full-mode-only')
    out = canonical(OUT/('full' if args.mode=='full' else 'smoke'),False)
    out.mkdir(exist_ok=True)
    budget = Budget(out,args.mode=='smoke')
    torch.set_num_threads(1)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    audit = ReadBoundary()
    audit.permit(keys(args.mode!='full'))
    sys.addaudithook(audit)
    partial = {'loro':[], 'loao':[]}
    try:
        run(args,out,device,audit,budget,partial)
    except Exception as exc:
        trace = traceback.format_exc()
        prefix = BANNER+'\n' if args.mode!='full' else ''
        for protocol, rows in partial.items():
            if rows:
                csv_out(out/f'{protocol}_partial_clip_metrics.csv',rows)
        status = 'TIMEOUT' if isinstance(exc,TimeoutError) else 'FAILED'
        dest = out/(f'{args.mode}_verdict.txt' if args.mode!='test' else 'test_failure.txt')
        text(dest,f'{prefix}status={status}\nwall_s={perf_counter()-START:.3f}\n{trace}')
        print(trace,file=sys.stderr,flush=True)
        return 124 if status=='TIMEOUT' else 1
    finally:
        budget.done.set()
    return 0


if __name__=='__main__':
    raise SystemExit(main())

