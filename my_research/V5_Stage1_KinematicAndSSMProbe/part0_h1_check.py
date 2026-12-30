"""Read the saved H1 summaries without importing or rerunning H1."""
from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np
from config import ROOMS, STATIC, checked_path, guard_path, write_csv


def read_text(path):
    return checked_path(path).read_text(encoding='utf-8-sig')


def run(h1, out):
    from matplotlib import pyplot as plt
    h1 = checked_path(h1)
    files = []
    for name in ('', 'full', 'smoke', 'tests'):
        folder = h1 / name
        if folder.is_dir():
            files.extend(sorted(str(guard_path(p).relative_to(h1)) for p in folder.iterdir() if p.is_file()))
    full = h1/'full'
    clip_csv = list(csv.DictReader(read_text(full/'partA_per_clip_lag.csv').splitlines()))
    summary = json.loads(read_text(full/'metrics_summary.json'))
    svg = read_text(full/'lag_distribution.svg')
    reports = {name: read_text(full/name) for name in ('report.md','h1_audit.md','RESULTS_BRIEF.md')}
    a = summary['partA']
    clip, subject, curves = a['per_clip'], a['per_subject_lag'], a['curve']
    columns = ('mode','window','room','subject','action')
    assert {(tuple(x[k] for k in columns),int(x['best_lag'])) for x in clip_csv} == {
        (tuple(x[k] for k in columns),x['best_lag']) for x in clip}
    lags = sorted({v['lag'] for v in curves})
    rows = []
    for mode, window in sorted({(r['mode'],r['window']) for r in clip}):
        for room in ROOMS:
            q = [r for r in clip if (r['mode'],r['window'],r['room']) == (mode,window,room)]
            s = [r['best_lag'] for r in subject if (r['mode'],r['window'],r['room']) == (mode,window,room)]
            curve = {r['lag']:r['d_root_err_mm'] for r in curves if
                     (r['mode'],r['window'],r['scope'],r['arm']) == (mode,window,room,'ridge')}
            for group, sel in [('all_27',q),('static_root_9',[r for r in q if r['action'] in STATIC]),
                               ('large_18',[r for r in q if r['action'] not in STATIC])]:
                v = [int(r['best_lag']) for r in sel]
                counts = Counter(v)
                q25,q75 = np.quantile(v,[.25,.75])
                rows.append(dict(mode=mode,window=window,room=room,group=group,n=len(v),
                                 mode_lags=json.dumps([l for l in lags if counts[l]==max(counts.values())]),
                                 median=np.median(v),q25=q25,q75=q75,iqr=q75-q25,
                                 fraction_minus5_to_minus3=np.mean(np.isin(v,[-5,-4,-3])),
                                 fraction_zero=counts[0]/len(v),subject_minimizer_median=np.median(s) if group=='all_27' else '',
                                 room_curve_min_lag=min(curve,key=curve.get) if group=='all_27' else '',
                                 room_curve_std_mm=np.std(list(curve.values())) if group=='all_27' else '',
                                 room_curve_0_minus_minus4_mm=curve[0]-curve[-4] if group=='all_27' else '',
                                 per_clip_curve='missing_in_archive',**{f'count_{x}':counts[x] for x in lags}))
    write_csv(out/'part0_lag_breakdown.csv',rows)
    fig, axes = plt.subplots(2,3,figsize=(10,5.8),sharex=True,sharey=True,layout='constrained')
    for ax,(mode,room) in zip(axes.ravel(),[(m,r) for m in ('legacy_db','linear_amp') for r in ROOMS]):
        for offset, group, color in [(-.15,'static_root_9','#326890'),(.15,'large_18','#e18b47')]:
            row = next(r for r in rows if (r['mode'],r['room'],r['window'],r['group'])==(mode,room,'full31',group))
            ax.bar(np.array(lags)+offset, [row[f'count_{l}']/row['n'] for l in lags],.30,label=group,color=color)
        ax.set(title=f'{room} / {mode}',xticks=lags)
    axes[0,0].legend(fontsize=8)
    fig.supxlabel('Best lag (GT frames)'); fig.supylabel('Fraction within action group')
    fig.savefig(out/'part0_lag_hist.png',dpi=150); plt.close(fig)
    axes_rows = []
    for arm in ('const_sentinel','C0','C1','C2','C3'):
        for room in (*ROOMS,'all'):
            z = summary['partC']['scores'][arm][room]
            corr_xyz = z.get('d_root_r_xyz', ['missing_in_json']*3)
            for i, axis in enumerate('XYZ'):
                axes_rows.append(dict(arm=arm,room=room,axis=axis,rmse_mm=z['d_root_rmse_xyz_mm'][i],
                                      r2=z['d_r2_xyz'][i],pearson_r=corr_xyz[i]))
    write_csv(out/'part0_c1_axis_polarity.csv',axes_rows)
    h1_code = read_text(h1/'lag_probe.py')
    assert "(z['d_root_err_mm'],abs(z['lag']),z['lag'])" in h1_code and 'ps[mode,w,room,s]' in h1_code
    assert '<svg' in svg and all(reports.values())
    main = [r for r in rows if r['window']=='full31']
    table = ['| 幅值 / 房间 | 静态 lag=0 | 大动态 lag=0 | 大动态众数 | 受试者最优 lag 中位数 | 房均 0−(−4) mm |',
             '|---|---:|---:|---:|---:|---:|']
    for mode in ('legacy_db','linear_amp'):
        for room in ROOMS:
            q = {r['group']:r for r in main if r['room']==room and r['mode']==mode}
            all_row, static, large = (q[k] for k in ('all_27','static_root_9','large_18'))
            table.append(f"| {mode} / {room} | {static['fraction_zero']:.1%} | {large['fraction_zero']:.1%} | {large['mode_lags']} | {all_row['subject_minimizer_median']:g} | {all_row['room_curve_0_minus_minus4_mm']:.3f} |")
    axis_table = ['| 房间 | C1 X RMSE mm | X R² | Y R² | Z R² |','|---|---:|---:|---:|---:|']
    for room in (*ROOMS,'all'):
        z = summary['partC']['scores']['C1'][room]
        axis_table.append(f"| {room} | {z['d_root_rmse_xyz_mm'][0]:.3f} | "+' | '.join(f'{v:.4f}' for v in z['d_r2_xyz'])+' |')
    text = ['# H1 归档复核','',f'读取 `{h1.as_posix()}` 下的已保存指标。逐段 CSV 字段为 '
            f'`{", ".join(clip_csv[0])}`。逐段最优 lag 与 JSON 一致。',
            '', '## Lag 聚合', '', *table, '',
            '逐段众数先对每段取误差最小的 lag。受试者指标先对同一受试者的动作误差逐 lag 求均值，再取最小值。两种统计可以同时出现众数 0 和中位数 −4。'
            '源码对完全相同的误差优先取绝对值较小的 lag，但逐段归档只保存最小点，无法判断静态段有多少平局，也无法计算逐段锐度、速度前半筛选或逐段双峰。'
            'CSV 提供分组频数及房间平均曲线的锐度代理。', '',
            '## C1 轴向误差', '', *axis_table, '',
            '各房 X 轴 R² 均为负。归档缺少预测与真值的 Pearson r，表中标记 `missing_in_json`。R² 无法区分极性翻转与近零相关。'
            'Module 2 的 CPU dRoot 代理可提供分房相关性，历史 C1 的极性仍需要其原始预测。', '',
            '## H1 文件清单', '', *[f'- `{name}`' for name in files]]
    (out/'part0_h1_recheck.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print('\n'.join(table+['']+axis_table),flush=True)
