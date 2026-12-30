"""V5 Stage 2A: unfitted Oracle/WiFi diagnostics. Full is a user-launched CLI mode."""
import os
import sys

sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['PYTHONIOENCODING'] = 'utf-8'

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import subprocess
from time import perf_counter
import traceback
import unittest

import numpy as np
import psutil

from core import (OUT, DATA, ROOMS, ACTIONS, GROUPS, Deadline, FileBoundary, all_keys, canonical,
                  subjects, text, csv_out, json_out, pool_speed)
from features import Cache, fresh, load_gt, stage1_audit
from frozen_math import holm, paired
from retrieval import Ranker, retrieval
from truth import module_b, oracle_symmetry

BANNER = 'SMOKE_ONLY_N3_NOT_FOR_STATS'
SMOKE_LIMIT = 475.0


def full_command(workers):
    path = (OUT/'scripts/run_stage2a.py').as_posix()
    python = Path(sys.executable).as_posix()
    return f'"{python}" -B "{path}" --mode full --resume --workers {workers}'


def test_run(out):
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromName('test_stage2a')
    r = unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    body = f'PASS {r.testsRun-len(r.failures)-len(r.errors)-len(r.skipped)}/{r.testsRun}\n'+stream.getvalue()
    text(out/'test_report.txt',body)
    print(body,flush=True)
    return 0 if r.wasSuccessful() and r.testsRun>=10 and not r.skipped else 1


def smoke_keys():
    # Search only the approved room-specific subject IDs, in lexicographic order.
    selected = [next(s for s in subjects(r) if canonical(DATA/r/s,False).is_dir()) for r in ROOMS]
    return tuple((r,s,a) for r,s in zip(ROOMS,selected) for a in ACTIONS)


def infer_statistics(mod_b, mod_c, out):
    def stats(family,test,a,b,larger):
        common = sorted(set(a)&set(b))
        delta = [(a[s]-b[s])*(1 if larger else -1) for s in common]
        row = dict(family=family,test=test,eligible_subjects=len(common))
        if len(delta)==30:
            row.update(paired(delta))
        else:
            row.update(n=len(delta),delta='',wins='',p=1.)  # retain its prescribed family slot
        return row

    tests = []
    a_rows = [r for r in mod_b if (r['group'],r['lag'],r['mask'])==('non_periodic_14',-4,'active_only_clipmed')]
    def b(arm,control):
        return {r['subject']:r['partial_rho_rel'] for r in a_rows if (r['arm'],r['control'])==(arm,control) and r['partial_rho_rel']!=''}
    for arm in ('unit_full','dyn_cir'):
        for control in ('amp_db','time_reverse','shuffle'):
            opponent = b('amp_db','normal') if control=='amp_db' else b(arm,control)
            tests.append(stats('A',f'{arm}/normal vs {control}: partial Rel rho',b(arm,'normal'),opponent,True))
    def c(protocol,arm,field):
        return {r['subject']:r[field] for r in mod_c if (r['protocol'],r['group'],r['arm'])==(protocol,'all_27',arm) and r.get(field,'')!=''}
    combo = 'wifi_Sv_combo'
    for protocol,family,specs in (
            ('LORO','B',[(combo,'nn1_rel_mm',combo,f) for f in ('const_rel_mm','gmed_ref_rel_mm','reverse_ref_rel_mm','rand_nn1_rel_mm')]
             +[(combo,'nn1_rel_mm','wifi_S_amp_only','nn1_rel_mm'),(combo,'min_rel_at10_mm',combo,'rand_min_rel_at10_mm')]),
            ('LORO_x_LOAO','C',[(x,'nn1_rel_mm',x,'const_rel_mm') for x in (combo,'wifi_subwin_W16')]
             +[(combo,'min_rel_at10_mm',combo,'rand_min_rel_at10_mm'),(combo,'nn1_rel_mm','wifi_Sv_combo_shuffle','nn1_rel_mm')])):
        for a,metric,b_arm,ref in specs:
            tests.append(stats(family,f'{protocol}: {a} {metric} vs {b_arm} {ref}',c(protocol,a,metric),c(protocol,b_arm,ref),False))
    assert len(tests)==16
    verdict = ['FULL_N30', 'Paired subject-equal two-sided 10,000 sign flips, per-family Holm. Positive delta favors the main arm.',
               'Protocol gives no global unlock rule. Per-test directional evidence below uses Holm p < 0.05 as a reporting threshold.']
    for family in ('A','B','C'):
        subset = holm([r for r in tests if r['family']==family])
        for row in subset:
            row['positive_evidence'] = bool(row['n']==30 and row['delta']>0 and row['holm_p']<.05)
        verdict.append(f"Family {family}: {sum(r['positive_evidence'] for r in subset)}/{len(subset)} directional comparisons pass; "
                       f"{sum(r['n']!=30 for r in subset)} comparisons have incomplete subjects.")
    csv_out(out/'holm_stats.csv',tests)
    text(out/'gate_decision.txt','\n'.join(verdict)+'\n')


def workflow(args,out,deadline):
    smoke = args.mode=='smoke'
    boundary = FileBoundary(); sys.addaudithook(boundary)
    keys = all_keys()
    if smoke:
        stage1_audit(out)
    boundary.permit(keys)
    print(f'GT-only Oracle: {len(keys)} recordings; raw MAT reads so far: 0',flush=True)
    ground = []
    for k in keys:
        deadline.check(); ground.append(load_gt(k))
    topology = oracle_symmetry(keys,ground,out)
    oracle = Ranker({'S':topology},np.stack([g.velocity for g in ground]),wifi=False)
    retrieval(keys,ground,oracle,out,args.workers,deadline)
    print(f'Oracle artifacts committed; elapsed {deadline.elapsed():.1f}s; raw MAT reads still 0',flush=True)
    del oracle, topology
    gt_bank = dict(zip(keys,ground))
    selected = smoke_keys() if smoke else keys
    boundary.permit(selected,mat=True)
    cache = Cache(OUT/'cache_s2a_rawmat')

    def one(k,flip=False):
        deadline.check()
        cached = cache.load(k) if args.resume and not flip else None
        if cached is not None:
            arrays,meta = cached
            if not np.array_equal(arrays['gt_rel_50'],gt_bank[k].rel.astype(np.float32)) or not np.array_equal(arrays['gt_v_dense'],gt_bank[k].velocity.astype(np.float32)):
                raise RuntimeError(f'Cache GT mismatch: {k}')
            return k,arrays,meta,True
        pack,meta = fresh(k,gt_bank[k],flip=flip)
        cache.save(k,pack,meta)
        return k,pack,meta,False

    first = [next(k for k in selected if k[0]==r) for r in ROOMS]
    readout = {}
    reduced = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        def collect(jobs,allowed):
            for k,pack,meta,resume in jobs:
                readout[k] = (pack,meta,resume)
                now = len(readout)
                if now in (3,len(allowed)) or now%9==0:
                    print(f'Raw/cache {now}/{len(allowed)} clips ({deadline.elapsed():.1f}s elapsed)',flush=True)
        if smoke:
            begin = perf_counter()
            futures = [pool.submit(one,k,i==0) for i,k in enumerate(first)]
            collect((j.result() for j in futures),selected)
            elapsed = perf_counter()-begin
            projected = elapsed*27 + deadline.elapsed()-elapsed
            if projected>380:
                subset = set(GROUPS['periodic_4']+GROUPS['non_periodic_14'][:8])
                selected = tuple(k for k in selected if k[2] in subset)
                reduced = True
                print(f'WARNING: early estimate {projected:.1f}s exceeds 380s; use 36 large-dynamic clips',flush=True)
            else:
                print(f'Early projected Oracle + raw wall: {projected:.1f}s',flush=True)
        collect(pool.map(one,(k for k in selected if k not in readout)),selected)
    packs = [readout[k][0] for k in selected]
    stage_gt = [gt_bank[k] for k in selected]
    flip = readout[first[0]][1].get('flip_max_abs') if first[0] in readout else None
    if not smoke:
        # Full never re-reads raw MAT just to repeat a smoke-confirmed flip check.
        flip = next((item[1]['flip_max_abs'] for item in readout.values() if item[1].get('flip_max_abs') is not None),None)
    n_new = sum(not readout[k][2] for k in readout)
    mat_reads = sum(n for p,n in boundary.opens.items() if p.suffix=='.mat')
    gt_reads = sum(n for p,n in boundary.opens.items() if p.suffix=='.npy')
    if mat_reads!=297*n_new or gt_reads!=810 or any(n!=1 for n in boundary.opens.values()):
        raise RuntimeError('Raw read scope/count audit failed')
    json_out(out/'read_audit.json',dict(raw_mat_unique=mat_reads,raw_gt_unique=gt_reads,violations=0,duplicate_reads=0,
                                      extracted_clips=n_new,resumed_clips=len(readout)-n_new,scored_clips=len(selected),
                                      probe_doppler_flip_max_abs=flip,selected_keys=selected,early_probe_only=[k for k in first if k not in selected]))
    b, skipped = module_b(selected,stage_gt,packs,out,deadline)
    print(f'Module B: skipped clips {skipped}',flush=True)
    ranker = Ranker({name:np.stack([p[field] for p in packs]) for name,field in
                    [('unit','S_unit_full'),('dyn','S_dyn_cir'),('amp','S_amp_db')]},
                    np.stack([p['v_32_conj'] for p in packs]),wifi=True,
                    long_speed=np.stack([p['v_128_conj'] for p in packs]),amp_speed=np.stack([p['v_32_amp_db'] for p in packs]))
    c,_ = retrieval(selected,stage_gt,ranker,out,args.workers,deadline)
    if not smoke:
        infer_statistics(b,c,out)
    mem = psutil.Process().memory_info()
    peak = getattr(mem,'peak_wset',mem.rss)/2**20
    cache_bytes = sum(canonical(p).stat().st_size for p in cache.root.iterdir() if p.suffix in ('.json','.npz'))
    lines = [BANNER if smoke else 'FULL_N30', 'status=COMPLETE',f'wall_s={deadline.elapsed():.3f}',f'peak_working_set_mib={peak:.3f}',
             f'cache_bytes={cache_bytes}',f'cache_mib={cache_bytes/2**20:.3f}',f'downsampled={str(reduced).lower()}',
             f'oracle_clips=810; wifi_clips={len(selected)}; unique_mat_reads={mat_reads}; unique_gt_reads={gt_reads}; duplicate_reads=0',
             f'doppler_flip_max_abs={flip}',f'active_skipped={skipped} of {len(selected)}',
             'Module B smoke cross-clip same-room/different-subject controls are unavailable with one subject per room.' if smoke else 'Full statistics: holm_stats.csv.',
             'Stage 1 has no archived per-frame velocity estimates: Stage 2A v is a band-power proxy, not a fitted speed model.',
             'Reference gmed is computed from its 50 frames. Constant prototypes are subject-balanced source-clip geometry medians. W16 uses rank-matched overlap averages and window-domain random controls.',
             'LORO x LOAO uses action only to exclude candidates. LORO same-action rate is post-hoc. Raw arms use negative squared Euclidean distances.',
             'Historical supplied reference only: ours_v2 same-action=27.90%, Rel=112.111 mm; no historical files opened for those numbers.',
             'Manual CMD / Anaconda Prompt command (not launched by smoke):',full_command(args.workers)]
    text(out/('smoke_verdict.txt' if smoke else 'full_verdict.txt'),'\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


def main():
    sys.stdout.reconfigure(encoding='utf-8',errors='backslashreplace')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('test','smoke','full'),required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true',help='Full only: reuse validated Stage 2A local clip cache')
    p.add_argument('--smoke-worker',action='store_true',help=argparse.SUPPRESS)
    args = p.parse_args()
    if not 1<=args.workers<=8 or args.resume and args.mode!='full' or args.smoke_worker and args.mode!='smoke':
        p.error('Workers must be 1–8; --resume is full-only, --smoke-worker is internal smoke-only.')
    target = canonical(OUT/('full' if args.mode=='full' else 'smoke'),False)
    target.mkdir(exist_ok=True)
    if args.mode=='test':
        return test_run(target)
    if args.mode=='smoke':
        test_report = canonical(target/'test_report.txt').read_text(encoding='utf-8')
        pass_line = test_report.splitlines()[0].split()[-1]
        n,d = map(int,pass_line.split('/'))
        if not (n==d and n>=10 and test_report.rstrip().endswith('OK')):
            raise RuntimeError('Run --mode test and pass all tests before smoke')
        if not args.smoke_worker:
            argv = [sys.executable,'-B',str(Path(__file__).resolve()),*sys.argv[1:],'--smoke-worker']
            print(BANNER,flush=True)
            try:
                return subprocess.run(argv,timeout=SMOKE_LIMIT).returncode
            except subprocess.TimeoutExpired:
                text(target/'smoke_verdict.txt',f'{BANNER}\nstatus=TIMEOUT\nwall_limit_s={SMOKE_LIMIT}\nCommitted outputs and complete cache clips retained.\n')
                print(f'TIMEOUT ({SMOKE_LIMIT:.0f}s hard watchdog)',file=sys.stderr)
                return 124
    deadline = Deadline(457. if args.mode=='smoke' else float('inf'))
    try:
        workflow(args,target,deadline)
    except Exception as e:
        label = 'TIMEOUT' if isinstance(e,TimeoutError) else 'ERROR'
        trace = traceback.format_exc()
        if args.mode=='smoke':
            text(target/'smoke_verdict.txt',f'{BANNER}\nstatus={label}\nwall_s={deadline.elapsed():.3f}\n{trace}')
        print(trace,file=sys.stderr,flush=True)
        return 124 if label=='TIMEOUT' else 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
