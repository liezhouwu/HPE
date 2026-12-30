"""CPU-only Stage 1 CLI. Smoke runs in a subprocess bounded by a wall-clock watchdog."""
import os

# Set before NumPy/SciPy load and before the smoke subprocess or extraction workers start.
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'

from config import (DATA_ROOT, H1_DIR, OUT_DIR, PYTHON, FileAudit, checked_path,
                    guard_path, keys, write_json)
import argparse
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time
import unittest

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['MPLCONFIGDIR'] = str(OUT_DIR / '.matplotlib')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',required=True,choices=('part0','test','smoke','full'))
    p.add_argument('--data-root',type=Path,default=DATA_ROOT)
    p.add_argument('--h1-dir',type=Path,default=H1_DIR)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--smoke-seconds',type=float,default=475.)
    p.add_argument('--smoke-worker',action='store_true',help=argparse.SUPPRESS)
    return p


def test():
    suite = unittest.defaultTestLoader.discover(str(OUT_DIR/'tests'))
    return unittest.TextTestRunner(verbosity=2).run(suite)


def full_command(args):
    return (f"& '{PYTHON.as_posix()}' -B '{(OUT_DIR/'run_stage1.py').as_posix()}' --mode full "
            f"--data-root '{args.data_root.as_posix()}' --h1-dir '{args.h1_dir.as_posix()}' --workers {args.workers}")


def stage(args):
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    import psutil
    from io_and_csi import clip_paths, extract
    from gt_kinematics import JOINTS, PARENTS
    import mod1_ssm
    import mod2_loao

    start, cpu_start = perf_counter(), process_time()
    out = OUT_DIR/args.mode  # Keep pre-patch root-level smoke artifacts as the comparison baseline.
    if out.exists():
        checked_path(out)
    else:
        out.mkdir()
    clip_keys = keys(args.mode)
    audit = FileAudit(args.data_root,OUT_DIR,(p for k in clip_keys for p in clip_paths(args.data_root,k)))
    sys.addaudithook(audit)
    records = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(extract,args.data_root,k,42+i) for i,k in enumerate(clip_keys)]
            try:
                for i,task in enumerate(jobs,1):
                    records.append(task.result())
                    if i%9==0:
                        print(f'Extracted {i}/{len(clip_keys)} recordings in {perf_counter()-start:.1f} s',flush=True)
            except BaseException:
                for task in jobs:
                    task.cancel()
                raise
    finally:
        opened = audit.manifest()
        write_json(out/'opened_files_manifest.json',opened)
    if (opened['violations'] or opened['duplicate_reads'] or not opened['complete'] or
            (opened['mat_unique'],opened['gt_unique'])!=(297*len(clip_keys),len(clip_keys))):
        raise RuntimeError('Source read audit failed')
    t1, cpu1 = perf_counter(), process_time()
    poses = [r.pose.anatomy for r in records]
    mean_y = {k:float(np.mean([p['mean_y_mm'][k] for p in poses])) for k in poses[0]['mean_y_mm']}
    mean_length_ratios = np.mean([p['left_right_mean_bone_ratios'] for p in poses],axis=0).tolist()
    if not (min(mean_y['head'],mean_y['neck'])>mean_y['pelvis']>max(mean_y['left_ankle'],mean_y['right_ankle']) and
            all(.65<r<1.55 for r in mean_length_ratios)):
        raise RuntimeError('Mean GT anatomy check failed')
    flip_diff = max(r.flip_max_diff for r in records)
    if flip_diff>=1e-6:
        raise RuntimeError(f'Doppler sign-fold check failed: {flip_diff}')
    m1 = mod1_ssm.analyze(records,out)
    t2, cpu2 = perf_counter(), process_time()
    print(f'Module 1 complete in {t2-t1:.1f} s',flush=True)
    m2 = mod2_loao.analyze(records,out)
    timings = dict(extract=t1-start,mod1=t2-t1,mod2=perf_counter()-t2)
    cpu = dict(extract=cpu1-cpu_start,mod1=cpu2-cpu1,mod2=process_time()-cpu2)
    worker_s = dict(mat_io=sum(r.mat_io_s for r in records),feature_extract=sum(r.feature_extract_s for r in records))
    # Threads can overlap I/O and FFTs. Attribute overlapped extraction wall time by
    # measured worker-time share; keep the actual worker durations separately.
    mat_wall = timings['extract']*worker_s['mat_io']/sum(worker_s.values())
    split = dict(mat_io_s=mat_wall,feature_extract_s=timings['extract']-mat_wall,
                 mod1_s=timings['mod1'],mod2_s=timings['mod2'])
    print(' '.join(f'{k}={v:.3f}' for k,v in split.items()) + ' (I/O and feature wall shares estimated)',flush=True)
    print('Worker elapsed sums: '+', '.join(f'{k}={v:.3f} s' for k,v in worker_s.items()),flush=True)
    state_1 = max((r['state'] for r in m1['gate']), key=('NO-GO','WEAK','GO').index)
    state_3 = m2['state']
    result = ('UNLOCK_STAGE2_FULL' if state_1==state_3=='GO' else 'UNLOCK_STAGE2_M3_ONLY' if state_3=='GO' else
              'UNLOCK_STAGE2_M1_ONLY' if state_1=='GO' else 'STOP_STAGE2')
    smoke = args.mode=='smoke'
    decision = dict(mode=args.mode, n_subjects=len({r.key[1] for r in records}),
                    mechanism_1='PENDING_FULL' if smoke else state_1,mechanism_3='PENDING_FULL' if smoke else state_3,
                    stage2_unlock_recommendation='PENDING_FULL' if smoke else result,
                    descriptive_smoke_states=dict(mechanism_1=state_1,mechanism_3=state_3) if smoke else None,
                    m1_gate=m1['gate'],m3_oracle_gain_mm=m2['oracle_gain_mm'],m3_candidates=m2['candidates'],
                    m3_attributes_passing_at_one_lag=m2['n_passing_at_one_lag'])
    mem = psutil.Process().memory_info()
    peak = getattr(mem,'peak_wset',mem.rss)/2**20
    # Volume scaling and fold-load scaling. Frame/ridge work is near linear in source rows,
    # while exact kernel eigendecomposition is cubic. The latter dominates the conservative bound.
    ci = {k:v for k,v in opened.items() if not k.endswith('_paths')}
    full_wall = (10*(timings['extract']+timings['mod1'])+30*timings['mod2'],
                 10*(timings['extract']+timings['mod1'])+80*timings['mod2'])
    full_cpu = (10*(cpu['extract']+cpu['mod1'])+30*cpu['mod2'],10*(cpu['extract']+cpu['mod1'])+80*cpu['mod2'])
    record_bytes = sum(v.nbytes for r in records for f in r.wifi.values()
                       for values in (f.ssm,f.euclid,f.w,f.frame,{'energy':f.energy,'root':f.root}) for v in values.values())
    full_memory = (peak+9*record_bytes/2**20,peak+9*record_bytes/2**20+512.)
    header = dict(h1_dir=args.h1_dir.as_posix(),joint_indices={k:i for i,k in enumerate(JOINTS)},parents=list(PARENTS),
                  topology_sources=['V4_H1_LagLinearDynAudit/neural.py','SSMTTAScreen/model.py'],
                  gt_mean_y_mm=mean_y,gt_left_right_mean_bone_ratios=mean_length_ratios,anatomy_pass=True,
                  csi_shape=[3,114,10],gt_shape=[297,17,3],packets_per_clip=2970,workers=args.workers)
    summary = dict(mode=args.mode,report_header=header,n_clips=len(records),n_subjects=decision['n_subjects'],
                   action_ids=sorted({r.key[2] for r in records}),timing_seconds=timings,process_cpu_seconds=cpu,
                   wall_timing_breakdown=split,extraction_worker_elapsed_seconds=worker_s,
                   wall_timing_breakdown_note='MAT and feature shares are apportioned by measured worker elapsed time; concurrent stages overlap.',
                   wall_seconds=perf_counter()-start,peak_working_set_mib=peak,manifest=ci,
                   full_estimate=dict(wall_s=full_wall,cpu_s=full_cpu,peak_mib=full_memory) if smoke else None,
                   doppler_flip_max_diff=flip_diff,invalid_amp_values=sum(r.invalid_amplitude for r in records),
                   nonzero_phase_when_amp_invalid=sum(r.bad_phase_on_invalid for r in records),
                   mechanism_1=m1,mechanism_3=m2)
    write_json(out/'decision.json',decision)
    write_json(out/'metrics_summary.json',summary)
    normal = [r for r in m1['gate'] if r['group']=='large_18']
    top = max(normal,key=lambda r:r['partial_rho'])
    best_attr = max(m2['candidates'],key=lambda r:r['r2'])
    lines = [f'# V5 Stage 1 · {args.mode}', '',
             f"{len(records)} 段、{decision['n_subjects']} 人。MAT 唯一打开 {opened['mat_unique']:,} 个，重复读取 {opened['duplicate_reads']} 次，违规 {opened['violations']} 次。",
             f"墙钟 {sum(timings.values()):.1f} s，进程 CPU {sum(cpu.values()):.1f} s，峰值工作集 {peak:.0f} MiB。",
             ' / '.join(f'{k}={v:.3f} s' for k,v in split.items()),
             'MAT I/O and feature wall shares are estimated from measured worker durations; Module 1 and Module 2 are timed directly.',
             '', '## 数据与关节', '', '[Part 0 归档复核](../part0_h1_recheck.md)', '',
             '关节顺序见 H1 `neural.py` 和 SSMTTAScreen `model.py` 的原生父节点序列。原始 Y 朝下。解剖检查与两个垂直高度属性使用 −Y，姿态与 dRoot 代理保留原生 XYZ。均值单位 mm。', '',
             '| idx | joint |', '|---:|---|', *[f'| {i} | {n} |' for i,n in enumerate(JOINTS)], '',
             str(mean_y), '', f'左右对应骨段长度比 {np.round(mean_length_ratios,3).tolist()}。',
             f'幅值非有限项 {summary["invalid_amp_values"]} 个，其中配对非零相位 {summary["nonzero_phase_when_amp_invalid"]} 个。',
             '', '## Module 1', '',
             f"大动态组偏 Spearman 最高的臂为 `{top['arm']}`，lag={top['lag']}，原始 ρ={top['rho']:.4f}，偏 ρ={top['partial_rho']:.4f}，最小检索改善 {top['min_retrieval_gain_mm']:.2f} mm。",
             '主检索间隔为 50 帧网格上的 10 个索引，原始 10 Hz 时间约 5.5 秒。补充指标使用 5 个索引。'
             'Spearman 和检索共用三角矩阵与查询遮罩，PA 检索逐配对做相似变换。CIR 保留全部 114 个延迟 bin。',
             'Family M1: large_18 / lag=-4 / min_gap=10, two preregistered SSM arms, three controls, and three Rel endpoints (18 tests). PA and sensitivity use separate families.',
             '', '## Module 2', '',
             f"全动作组 GT 属性解码器的最大平均收益为 {m2['oracle_gain_mm']:.2f} mm。大动态组最高 W4 R² 为 {best_attr['r2']:.4f}（`{best_attr['attribute']}`，lag={best_attr['lag']}）。",
             f"主协议 {m2['split_folds']['loro_loao']} 折。每折在源数据重拟合 q25、骨盆高度参考和 scaler。未见房的高度偏移使用来源房 pooled 均值。",
             'Oracle 与连续姿态瓶颈取前 9 维。主频与左右不对称性仍参与可观测性评估，频谱熵随 Oracle CSV 输出。',
             'Main Rel/PA errors use 50 real TARGET_FRAMES with per-frame alignment for PA. Clip-median errors are retained as *_vs_clip_med.',
             'Frame dynamics tests compare window width, adding dB, and lag independently (10 Hz). Attribute CSVs include MAE, Spearman and population gt_std.',
             '', '| Group | loao_const_gmed Rel-MPJPE (mm) | loao_const_gmed PA-MPJPE (mm) |',
             '|---|---:|---:|',
             *[f"| {group} | " + ' | '.join(f"{r['mean_mm']:.9f}" for r in m2['oracle_summary']
                  if (r['group'],r['lag'],r['arm'])==(group,0,'loao_const_gmed')) + ' |'
               for group in ('all_27','large_18','static_root_9')], '', 
             f'首段两种 lag 全部特征块的多普勒极性翻转最大差值 {flip_diff:.3g}。',
             '', 'CPU dRoot 代理分房相关性如下。历史 C1 的 Pearson r 在归档中缺失。', '',
             '| 房间 | X | Y | Z |','|---|---:|---:|---:|']
    for room in ('E01','E02','E03'):
        lines.append('| '+room+' | '+' | '.join(f"{r['pearson_r']:.4f}" for r in m2['root_proxy'] if r['room']==room)+' |')
    lines.extend(['', '## 裁决', '', f"`{decision['stage2_unlock_recommendation']}`。",
                  '烟测只覆盖 9 人和 9 个动作。30 人门槛在完整输入上生效。' if smoke else
                  '机制 1 单独通过时先审查旋转和置换歧义。'])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if smoke:
        delivery = ['# Stage 1 交付', '', '[报告](report.md) · [Part 0](../part0_h1_recheck.md) · [读取清单](opened_files_manifest.json) · [裁决](decision.json)', '',
                    f'81 段 / 24,057 MAT。墙钟 {sum(timings.values()):.1f} s，进程 CPU {sum(cpu.values()):.1f} s，峰值工作集 {peak:.0f} MiB。',
                    f'Full 估算墙钟 {full_wall[0]:.0f}–{full_wall[1]:.0f} s，CPU {full_cpu[0]:.0f}–{full_cpu[1]:.0f} s，峰值工作集约 {full_memory[0]:.0f}–{full_memory[1]:.0f} MiB。',
                    '提取和 Module 1 按录像数量 ×10 外推。Module 2 按折数和训练集尺寸外推，包含 RBF 特征分解开销的不确定性。', '',
                    '人工启动 PowerShell 命令。输出写入 `full/`。', '', '```powershell',full_command(args),'```','']
        (out/'DELIVERY.md').write_text('\n'.join(delivery),encoding='utf-8')
        print('\n'.join(delivery[4:]),flush=True)


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    args = parser().parse_args()
    args.data_root = guard_path(args.data_root.absolute())
    args.h1_dir = guard_path(args.h1_dir.absolute())
    if args.workers<1 or not 0<args.smoke_seconds<=475:
        raise ValueError('workers must be positive and smoke watchdog must be at most 475 s')
    checked_path(OUT_DIR)
    if args.mode in ('part0','test'):
        sys.addaudithook(FileAudit(args.data_root,OUT_DIR,
                                [args.data_root/'E01/S01/A01/ground_truth.npy'] if args.mode=='test' else []))
        if args.mode=='part0':
            from part0_h1_check import run
            run(args.h1_dir,OUT_DIR)
        else:
            return 0 if test().wasSuccessful() else 1
    elif args.mode=='smoke' and not args.smoke_worker:
        cmd = [sys.executable,'-B',str(OUT_DIR/'run_stage1.py'),*sys.argv[1:],'--smoke-worker']
        try:
            return subprocess.run(cmd,timeout=args.smoke_seconds).returncode
        except subprocess.TimeoutExpired:
            print(f'Smoke watchdog stopped the run at {args.smoke_seconds:g} s.',file=sys.stderr)
            return 124
    else:
        stage(args)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
