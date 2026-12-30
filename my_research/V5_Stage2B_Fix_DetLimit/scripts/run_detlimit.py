"""Stage 2B Fix: cache-only LORO, with a bounded smoke path."""
import argparse
import json
import os
import sys
import threading
import traceback
from pathlib import Path
from time import perf_counter

START=perf_counter()
sys.dont_write_bytecode=True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'

import numpy as np
import torch

from core import Boundary, CACHE, OUT, canonical, csv_out, folds, inventory, text, verify_cache
from evaluation import BANNER, measure, output, statistics
from model import ARMS, MAIN, PROTO, Clips, Decoder, centers, fit, fit_prototypes, fit_scale, fold_targets, predict, train_anchor
from test_detlimit import run_tests

MANUAL = ('"D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe" -B '
          f'"{Path(__file__).resolve().as_posix()}" --mode full --device auto')


class Budget:
    def __init__(self,out,smoke):
        self.out,self.smoke=out,smoke
        self.done=threading.Event()
        if smoke:
            threading.Thread(target=self.watch,daemon=True).start()

    def check(self):
        if self.smoke and perf_counter()-START>=450:
            raise TimeoutError('450 s soft deadline; stopping before smoke hard limit')

    def watch(self):
        if not self.done.wait(max(0,475-(perf_counter()-START))):
            try:
                text(self.out/'smoke_verdict.txt', BANNER+'\nstatus=TIMEOUT\nwall_s=475 (hard watchdog)\nopened_mat_count=0\n')
            finally:
                os._exit(124)


def benchmark(clips,rooms,smoke,budget,rows,prototype_audit):
    seeds=(42,) if smoke else (42,43,44)
    epochs,avg=(12,3) if smoke else (60,5)
    dev=clips.device
    shape=clips.data['gt_rel_50'].shape
    permutations={k:torch.as_tensor(p,device=dev) for k,p in dict(
        input_frame_shuffle=np.random.default_rng(42).permutation(50),
        input_time_reverse=np.arange(49,-1,-1),input_half_roll=np.roll(np.arange(50),25)).items()}
    epoch_times=[]
    fit_wall=prototype_wall=0.
    start=perf_counter()
    for room,tr,te in folds(rooms):
        train_idx=torch.as_tensor(tr,device=dev)
        test_idx=torch.as_tensor(te,device=dev)
        targets=fold_targets(clips,train_idx)
        mu=train_anchor(targets,dev)
        clip_centers=centers(targets)
        gt=clips.data['gt_rel_50'][test_idx].cpu().numpy()
        gt_center=centers(gt)
        def scores(pred,w=None,pc=None):
            result=[]
            for j in range(0,len(te),32):
                budget.check()
                sl=slice(j,j+32)
                result+=measure(pred[sl],gt[sl],None if w is None else w[sl],
                                pred_center=None if pc is None else pc[sl],gt_center=gt_center[sl])
            return result
        def record(arm,condition,seed,values):
            rows.extend(dict(clip_index=int(i),fold=room,arm=arm,condition=condition,seed=seed,**r)
                        for i,r in zip(te,values,strict=True))
        anchor=mu.cpu().numpy()*1000.
        baseline=scores(np.broadcast_to(anchor,gt.shape),pc=np.broadcast_to(anchor,gt_center.shape))
        for seed in seeds:
            record('const_sentinel','normal',seed,baseline)
        for arm in ARMS:
            scale=fit_scale(clips,train_idx,arm)
            for seed in seeds:
                budget.check()
                proto=None
                if arm==PROTO:
                    t=perf_counter()
                    proto,counts=fit_prototypes(clip_centers,seed,dev)
                    prototype_wall+=perf_counter()-t
                    prototype_audit.append(dict(room=room,seed=seed,k=len(counts),n_train=len(tr),cluster_sizes=counts))
                t=perf_counter()
                net,times=fit(clips,train_idx,arm,seed,epochs,avg,mu,scale,proto,budget.check)
                fit_wall+=perf_counter()-t
                epoch_times.extend(times[1:])
                print(f'{BANNER+" " if smoke else ""}{room} {arm} seed={seed} mean_epoch_s={np.mean(times[1:]):.5f}',flush=True)
                pred,w=predict(net,clips,test_idx,arm,scale,mu,None,budget.check)
                pc=centers(pred)
                record(arm,'normal',seed,scores(pred,w,pc))
                record(arm,'gmed_self',seed,scores(np.broadcast_to(pc[:,None],gt.shape),w,pc))
                record(arm,'output_time_reverse',seed,scores(pred[:,::-1],w,pc))
                if arm in (MAIN,PROTO):
                    record(arm,'output_half_roll',seed,scores(np.roll(pred,25,axis=1),w,pc))
                for label,perm in permutations.items():
                    if label=='input_frame_shuffle' or arm in (MAIN,PROTO):
                        p,wp=predict(net,clips,test_idx,arm,scale,mu,perm,budget.check)
                        record(arm,label,seed,scores(p,wp,centers(p)))
    return dict(protocol_wall_s=perf_counter()-start,fit_wall_s=fit_wall,prototype_wall_s=prototype_wall,
                epoch_mean_s=float(np.mean(epoch_times)),train_jobs=len(epoch_times)//(epochs-1),
                preloaded_pose_shape=list(shape))


def audit_text(out,prefix,counts,device,boundary,shapes,selected,proto_records,summary):
    device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'
    prot=[dict(group=r['group'],proto_entropy_norm=r['proto_entropy_norm'],proto_max_weight=r['proto_max_weight'])
          for r in summary if r['arm']==PROTO and r['condition']=='normal']
    lines=[f'device={device.type} ({device_name})',f'parameters={counts}',f'cache_in={CACHE.as_posix()}',
           'manifest=PASS; source fingerprint, owner, frame grids, lag, pooling, dtype and keys match',
           f'validated_npz_count={len(boundary.packs_read)}; selected_clips={len(selected)}; forbidden_clips=0',
           f'opened_mat_count={boundary.opened_mat_count}',f'cache_keys={list(shapes)}',
           'All arrays validated for shape, dtype, finite values, ZIP integrity; required fields used verbatim.',
           'Stage 2B sidecars not read; no data outside manifest/compact packs used for training.',
           'Only fold-global 36-channel spectra are affine scaled; S_z follows the registered deterministic operation.',
           'AMP duplicates amplitude S to match main parameter count; SPEC has one pair channel (offset).',
           'Original GT Y direction; train m, evaluate mm; 16 nonpelvis joints used by distance loss and motion RMS.',
           'No action labels passed to scaling, prototypes, training, SWA or inference; used after inference for reporting.',
           'Historical references (text only): ours_v2 Rel=112.111 / PA=97.943; P2 Rel=112.536 / PA=98.477 mm.',
           f'prototype_folds={proto_records}',f'prototype_summary={prot}']
    text(out/'stage2b_fix_audit.txt',prefix+'\n'.join(lines)+'\n')


def run(args,out,device,budget,boundary,rows):
    smoke=args.mode=='smoke'
    prefix=BANNER+'\n' if args.mode!='full' else ''
    if args.mode!='full':
        passed,report=run_tests()
        text(out/'test_report.txt',prefix+report)
        print(report,flush=True)
        if not passed:
            raise RuntimeError('Acceptance tests failed; see test_report.txt')
    selected=inventory(smoke)
    if args.mode=='test':
        selected=()
    t=perf_counter()
    packs,shapes=verify_cache(selected,budget.check)
    check_s=perf_counter()-t
    counts={a:sum(x.numel() for x in Decoder(a,torch.zeros(16,17,3) if a==PROTO else None).parameters()) for a in ARMS}
    prototype_audit=[]
    audit_text(out,prefix,counts,device,boundary,shapes,selected,prototype_audit,[])
    if args.mode=='test':
        return
    if len(boundary.packs_read)!=810 or boundary.opened_mat_count!=0:
        raise RuntimeError('Unexpected data read count')
    clips=Clips(packs,device)
    del packs
    timing=benchmark(clips,[k[0] for k in selected],smoke,budget,rows,prototype_audit)
    budget.check()
    # First access to action labels as strata occurs after all held-out inference.
    persons,summary=output(out,rows,selected,smoke=smoke)
    audit_text(out,prefix,counts,device,boundary,shapes,selected,prototype_audit,summary)
    if not smoke:
        statistics(out,persons)
    estimate=None
    if smoke:
        # 540 vs 54 train clips -> 17 vs 2 batches; wall-clock evaluation grows with clip count and seeds.
        fit_est=timing['epoch_mean_s']*(17/2)*45*60
        overhead=max(0.,timing['protocol_wall_s']-timing['fit_wall_s'])*30
        estimate=dict(cache_verify_s=check_s,training_s=fit_est,eval_and_fold_overhead_s=overhead,total_s=check_s+fit_est+overhead)
    report=dict(status='COMPLETE',mode=args.mode,clips=len(selected),subjects=len({k[1] for k in selected}),
                opened_mat_count=boundary.opened_mat_count,valid_npz_count=len(boundary.packs_read),
                device=torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU',
                parameters=counts,wall_s=perf_counter()-START,peak_rss_mib=memory_mib(),
                peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=='cuda' else None,
                peak_cuda_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20 if device.type=='cuda' else None,
                cache_verify_wall_s=check_s,feature_extract_s=0.,**timing,full_estimate=estimate,
                full_command=MANUAL if smoke else None)
    text(out/'timing.json',json.dumps(report,indent=2,allow_nan=False)+'\n')
    verdict=prefix+'\n'.join(f'{k}={v}' for k,v in report.items())+'\n'
    if smoke:
        verdict+='Full estimate is a smoke extrapolation, not a measured runtime.\n'
    text(out/f'{args.mode}_verdict.txt',verdict)
    print(verdict,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',required=True,choices=('test','smoke','full'))
    p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    args=p.parse_args()
    out=canonical(OUT/('full' if args.mode=='full' else 'smoke'),False)
    out.mkdir(exist_ok=True)
    budget=Budget(out,args.mode=='smoke')
    torch.set_num_threads(1)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    boundary=Boundary()
    sys.addaudithook(boundary)
    rows=[]
    try:
        run(args,out,device,budget,boundary,rows)
    except Exception as e:
        trace=traceback.format_exc()
        status='TIMEOUT' if isinstance(e,TimeoutError) else 'FAILED'
        if rows:
            csv_out(out/f'{args.mode}_partial_clip_metrics.csv',rows)
        prefix=BANNER+'\n' if args.mode!='full' else ''
        text(out/f'{args.mode}_verdict.txt',f'{prefix}status={status}\nwall_s={perf_counter()-START:.3f}\nopened_mat_count={boundary.opened_mat_count}\n{trace}')
        print(trace,file=sys.stderr,flush=True)
        return 124 if status=='TIMEOUT' else 1
    finally:
        budget.done.set()
    return 0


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


if __name__=="__main__":
    raise SystemExit(main())
