"""Aggregate the two Phase 0 results without reading any dataset files."""
import json
import sys
from audit_common import dump, launch, output, write

if __name__ == '__main__' and len(sys.argv) == 1:
    raise SystemExit(launch([('summarize_phase0.py','--worker')]))

import numpy as np


def exact_sign_flip(d):
    # Meet in the middle: count all 2^30 sign assignments without materializing them.
    d = np.asarray(d, dtype=float)
    if d.shape != (30,) or not np.isfinite(d).all():
        raise ValueError('Expected 30 finite paired deltas')
    bits = 2*((np.arange(1<<15)[:,None] >> np.arange(15)) & 1)-1
    left, right = bits @ d[:15], np.sort(bits @ d[15:])
    threshold = abs(d.sum()) - 16*np.finfo(float).eps*np.abs(d).sum()
    if threshold <= 0:
        return 1., 1<<30
    tail_count = (np.searchsorted(right,-threshold-left,side='right') +
                  len(right)-np.searchsorted(right,threshold-left,side='left')).sum(dtype=np.int64)
    return float(tail_count/(1<<30)), int(tail_count)


def xyz(x):
    return ' / '.join(f'{v:.3f}' for v in x)


def run():
    s1,s2 = (json.loads(output(f).read_text(encoding='utf-8')) for f in ('part1_support.json','part2_phase_clean.json'))
    loro = s2['results']['loro']['arms']
    for row in s2['paired']:
        a,b,m = row['left'],row['right'],row['metric']
        d = [loro[a]['by_subject'][s][m]-loro[b]['by_subject'][s][m] for s in sorted(loro[a]['by_subject'])]
        row['p_exact'],row['extreme_exact'] = exact_sign_flip(d)
    s2['protocol']['statistics'] += '; supplement: exact 2^30 sign counts via sorted half-sums'
    primary = ('const_mean','F_amp','F_raw_phase','F_clean_phase','F_combined')
    metric_names = dict(rel_mm='Rel MPJPE',pa_mm='PA-MPJPE',dynamic_cosine='动态 cosine',root_x_mm='X RMSE',root_y_mm='Y RMSE',root_z_mm='Z RMSE')
    b = s1['budget_270_mm']; o = s1['box_oracles']; n = s1['nearest_neighbor']
    go = any(row['left']=='F_combined' and row['right']=='F_amp' and row['metric']=='dynamic_cosine' and
             row['mean_left_minus_right']>0 and row['p_exact']<.05 for row in s2['paired'])
    clean_evidence = [row['metric'] for row in s2['paired'] if row['left']=='F_clean_phase' and
                      row['metric'] in ('rel_mm','pa_mm','dynamic_cosine') and row['p_exact']<.05 and
                      (row['mean_left_minus_right']>0 if row['metric']=='dynamic_cosine' else row['mean_left_minus_right']<0)]
    amp_evidence = [row['metric'] for row in s2['paired'] if row['left']=='F_combined' and row['right']=='F_amp' and
                      row['metric'] in ('rel_mm','pa_mm','dynamic_cosine') and row['p_exact']<.05 and
                      (row['mean_left_minus_right']>0 if row['metric']=='dynamic_cosine' else row['mean_left_minus_right']<0)]
    c = loro['F_combined']['pooled']; shuffled = loro['F_combined/recording_frame_shuffle']['pooled']
    lines = ['# MM-Fi P3 V3 · Phase 0 立项审计', '',
             '只读历史产物，CPU，无神经网络训练、无 TTA 实跑。Part 1 读取四房 GT，冻结 Step 21 预测仅用于误差预算；Part 2 独立，仅读取 E01–E03 原始 CSI 和 GT。',
             'GT：`E##/S##/A##/ground_truth.npy`，原始 `(297,17,3)`、米；保留 17 关节，骨盆索引 0。CSI：`wifi-csi/frame{t+1:03d}.mat`，幅值、相位均为 `[3 天线,114 子载波,10 包]`；100 Hz 包流按 10 包成帧，GT 使用零基 t。', '',
             '## 1. 骨盆支撑集', '', '所有长度单位为 mm；各单元格均按 X / Y / Z 排列。帧级 n=每房 13,500；受试者级 n=每房 10。', '',
             '| 房间 | 层级 | 均值 | SD | Min | p01 | p05 | p25 | p50 | p75 | p95 | p99 | Max |', '|---|---|'+'---:|'*11]
    for room, groups in s1['distributions'].items():
        for kind in ('frame','subject'):
            g = groups[kind]
            body=' | '.join(xyz(g[k]) if k in g else '—' for k in ('mean','sd','min','p01','p05','p25','p50','p75','p95','p99','max'))
            lines.append(f'| {room} | {kind} | {body} |')
    lines += ['', '### E04 落入源域区间的比例 (%)', '', '| 层级 | 区间 | X / Y / Z | 三轴同时 |','|---|---|---:|---:|']
    for level, data in s1['overlap'].items():
        for interval,v in data.items(): lines.append(f"| {level} | {interval} | {xyz(v['xyz_pct'])} | {v['joint_xyz_pct']:.3f} |")
    lines += ['', '## 2. E04 几何 oracle 与 270 mm 预算', '',
              '| 允许的根输出 | 最小 Root Err | 对应 XYZ RMSE | 若单独最小化 X RMSE |','|---|---:|---:|---:|']
    for name,v in {**o,**n}.items():
        val=v.get('min_x_rmse_if_optimized_separately_mm',v['rmse_xyz_mm'][0])
        lines.append(f"| {name} | {v['root_err_mm']:.3f} | {xyz(v['rmse_xyz_mm'])} | {val:.3f} |")
    lines += ['', '截断是逐轴盒投影，不是真正的三维凸包投影。NN 按每帧真值选最近根，不等于可以从 CSI 推断该选择；单独最小化 X 可能选不同锚点。',
              f"实测有效耦合系数 ρ={b['effective_rho']:.4f}（由 Step 21 的均值指标反推，不是逐帧方向余弦），X RMSE / Root Err={b['pooled_x_to_root_ratio']:.4f}。直接缩放一列固定了该预测的误差方向与相对分布，再数值求解 270 mm 交点。", '',
              '| 假设 Rel | 正交近似 Root / X 上限 | 含 ρ 近似 Root / X 上限 | 直接缩放误差 Root / X 上限 |','|---:|---:|---:|---:|']
    for v in b['rows']:
        vals=' | '.join(xyz((v[k+'_root_limit_mm'],v[k+'_x_rmse_proxy_mm'])) for k in ('orthogonal','coupled','scaled_error'))
        lines.append(f"| {v['rel_mm']:.0f} | {vals} |")
    lines += ['', '这些是条件性估算，不是对任意模型的保证。Part 1 未用于 Part 2 的实现或选择。', '', '## 3. 逐包相位清洗与闭式岭回归', '',
              f"E01–E03 {s2['protocol']['clips']} 段 × {len(s2['protocol']['frame_indices'])} 帧；提取 {s2['io']['extraction_s']:.2f} 秒，Part 2 全程 {s2['elapsed_s']:.2f} 秒。特征维度：{s2['protocol']['feature_dims']}。", 
              '清洗逐帧逐天线逐包沿频率 unwrap，再去闭式最小二乘直线；比较复均值实/虚部与幅值（稳定性）。幅值在帧内标准化。固定子载波分组不需要拟合；回归标准化和 α 选择仅用训练子集。',
              '动态任务用每段所选帧去时间均值的特征和相对姿态；零向量余弦记 0，R² 的基线是零动态预测。', '',
              '| 切分 | 特征 | Rel MPJPE | PA-MPJPE | 动态 cosine | 动态 R² | Root XYZ RMSE |','|---|---|---:|---:|---:|---:|---:|']
    for scheme, data in s2['results'].items():
        for arm in primary:
            r = data['arms'][arm]['room_mean' if scheme=='within_room' else 'pooled']
            lines.append(f"| {scheme} | {arm} | {r['rel_mm']:.3f} | {r['pa_mm']:.3f} | {r['dynamic_cosine']:+.6f} | {r['dynamic_r2']:+.6f} | {xyz([r[f'root_{a}_mm'] for a in 'xyz'])} |")
    lines += ['', '同房表取三房指标均值；跨房表用全量 OOF。JSON 保留分房、逐人和逐折 α。', '', '### LORO 反作弊对照', '',
              '| 特征 / 对照 | Rel | PA | 动态 cosine | 动态 R² | Root XYZ RMSE |','|---|---:|---:|---:|---:|---:|']
    for arm, out in loro.items():
        if '/' not in arm: continue
        r=out['pooled']
        lines.append(f"| {arm} | {r['rel_mm']:.3f} | {r['pa_mm']:.3f} | {r['dynamic_cosine']:+.6f} | {r['dynamic_r2']:+.6f} | {xyz([r[f'root_{a}_mm'] for a in 'xyz'])} |")
    lines += ['', '帧序打乱在留出房逐段重排预测，保留段级均值；标签打乱仅重配训练录像的完整标签序列，固定同折正常臂的 α，不打乱测试真值。', '',
              '### N=30 配对检验', '', '左减右，动态 cosine 越大越好，其余越小越好。报告 seed=42 的 10,000 次蒙特卡洛及全部 2³⁰ 次精确计数；未作多重校正。', '',
              '| 左组 | 右组 | 指标 | 受试者平均差 | 胜场 | Monte Carlo p | Exact p |','|---|---|---|---:|---:|---:|---:|']
    for r in s2['paired']:
        lines.append(f"| {r['left']} | {r['right']} | {metric_names[r['metric']]} | {r['mean_left_minus_right']:+.6f} | {r['wins']}/30 | {r['p_mc']:.6g} | {r['p_exact']:.6g} |")
    decision = dict(tta='NO-GO as a performance claim; support feasibility depends on permitted decoder outputs',
                    clean_dynamic_increment_vs_amp_nominal_p_lt_05=bool(go),
                    nominal_favorable_vs_raw_phase=clean_evidence,nominal_favorable_combined_vs_amp=amp_evidence)
    lines += ['', '## 4. Go / No-Go', '',
              f"- **冻结解码器 + 无标签 TTA：不能宣称 Go。** 源域全范围盒 Root oracle 为 {o['min_max']['root_err_mm']:.2f} mm，30 个受试者锚点为 {n['30_subject_means']['root_err_mm']:.2f} mm，有几何余量；只允许 3 个房间中心时为 {n['3_room_centers']['root_err_mm']:.2f} mm，在所测 270 mm 预算模型下不够。oracle 使用真值，支撑覆盖不代表存在无标签选择器。",
              '- **相位支路：** 清洗单支路相对原始相位的名义显著改善指标：'+('、'.join(map(metric_names.get,clean_evidence)) or '无')+'；联合输入相对幅值：'+('、'.join(map(metric_names.get,amp_evidence)) or '无')+'。',
              f"- 联合输入 LORO 动态 cosine={c['dynamic_cosine']:+.5f}、R²={c['dynamic_r2']:+.5f}；段内打乱后 cosine={shuffled['dynamic_cosine']:+.5f}。不要把名义显著或非零余弦单独当作可用动态解码。"]
    if not go or c['dynamic_r2'] <= 0:
        lines.append('- **动态解码 No-Go（本线性探针）：** 没有同时得到相对幅值的显著增量和优于零预测的动态 R²。')
    else:
        lines.append('- **动态信号值得继续验证：** 联合输入相对幅值的余弦有名义显著增量，且 R² 为正；这不等价于仅靠清洗相位即可稳定解码。')
    dump('summary.json',dict(part1=s1,part2=s2,decision=decision))
    write('report.md','\n'.join(lines)+'\n')
    print('\n'.join(lines[-8:]),flush=True)


if __name__=='__main__':
    if sys.argv[1:] != ['--worker']: raise SystemExit('Invoke without arguments.')
    run()
