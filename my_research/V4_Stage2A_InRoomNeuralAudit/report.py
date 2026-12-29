"""Markdown tables for the Stage 2A neural audit."""
from probe_protocol import METRICS, ROOMS, write
from training import A_NAMES, B_NAMES


def table(headers, rows):
    return ['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |',
            *['| '+' | '.join(map(str,row))+' |' for row in rows], '']


def metric_values(row):
    return [*(f'{row[m]:.3f}' for m in METRICS),
            ' / '.join(f'{x:.3f}' for x in row['root_rmse_xyz_mm'])]


def by_room(scores, names):
    return [(name, room, *metric_values(scores[name]['overall'] if room=='Overall' else scores[name]['rooms'][room]))
            for name in names for room in ('Overall',*ROOMS)]


def publish(summary, path, command):
    scores = summary['scores']
    decision = summary['decision']
    env = summary['environment']
    lines = ['# V4 Stage 2A 同房神经时空上限与单人适配审计', '',
             f"运行模式 `{summary['mode']}`，{summary['subjects']} 人、{summary['recordings']} 段。",
             f"运行环境 `{env['device']}`，{env['gpu'] or 'CPU'}，PyTorch {env['torch']}。",
             f"总耗时 {summary['timing']['wall_seconds']:.1f} 秒。", '',
             '## 单测与开销', '', *[f'- `{test}`' for test in summary['tests_passed']], '']
    lines += table(['臂','参数数目','口径'], [(name,f'{n:,}','适配可训练' if name in B_NAMES else '总量')
                                           for name,n in summary['params'].items()])
    lines += [f"双流单段前向 {summary['single_clip_forward_ms']:.3f} ms，batch=1，预热后同步计时 50 次，输入已在计算设备。", '']
    lines += table(['阶段','秒','训练步数','计时样本数'],
                   [(stage,f'{s:.2f}',summary['timing']['steps'][stage],summary['timing']['calls'][stage])
                    for stage,s in summary['timing']['seconds'].items()])
    lines += ['## 历史回放与评估口径', '',
              '冻结 ours_v2 的 E01–E03 复现目标为 223.848 / 180.933 / 112.111 / 97.943 mm。入口强校验四项误差均小于 0.05 mm。',
              '所有表按受试者等权聚合。Root RMSE 先等权聚合受试者 MSE 再开方。',
              '内层单源房互验使用拟合房 GT 计算根中心、几何中位姿态及 EB 方差。外层迁移使用冻结 V3 预测与 Probe F 的 EB 公式。',
              'K=1 适配每次仅访问锚点受试者，查询逐人独立推理。', '']
    if summary['mode']=='smoke':
        lines += ['冒烟每房 3 人，K=9 与 K=1 的查询每次对应 2 名非查询受试者。归档参照按这 9 名查询受试者匹配，归档训练预算沿用原实验。', '']
    columns = ['臂','房间','Abs (mm)','Root (mm)','Rel (mm)','PA (mm)','Root RMSE XYZ (mm)']
    lines += ['## 标尺 A（K=9）', '']
    lines += table(columns,by_room(scores,(*A_NAMES,'Upper/Nystrom_GPR/F3','ours_v2','Baseline_3D_EB')))
    lines += ['## 标尺 B（K=1）', '']
    lines += table(columns,by_room(scores,(*B_NAMES,'GPR_Gated/F3/B2','ours_v2','Baseline_3D_EB')))
    lines += table(['房间','臂','LR','候选 epoch','WD','Root/Rel 限幅 (mm)','源域验证配对数'],
                   [(room,arm,*entry['config'][:3], ' / '.join(f'{1000*c:.0f}' for c in entry['config'][3]), entry['source_pairs'])
                    for room,fold in summary['calibration'].items() for arm,entry in fold['arms'].items()])
    gap = decision['gap_b_minus_a_mm']
    lines += [f"最低总体 Abs 的 A 臂 `{decision['best_a']}` 与 B 臂 `{decision['best_b']}`，B−A 的 Root 差值为 {gap[METRICS[1]]:+.3f} mm，Rel 差值为 {gap[METRICS[2]]:+.3f} mm。", '']
    lines += ['## 物理归因与反作弊对照', '']
    lines += table(['臂','对照操作','ΔAbs','ΔRoot','ΔRel','ΔPA'],
                   [(arm,control,*(f'{scores[key]["overall"][m]-scores[arm]["overall"][m]:+.3f}' for m in METRICS))
                    for arm in (decision['best_a'],decision['best_b']) for control in ('doppler_flip','frame_shuffle','clip_label_shuffle')
                    if (key:=f'{arm}/{control}') in scores])
    lines += table(['K=1 臂','锚点 Abs 均值','中位数','SD','最差锚点','最差 Abs','相对 EB 最大恶化','对应锚点'],
                   [(arm, *(f'{r[k]:.3f}' for k in ('mean_mm','median_mm','sd_mm')),r['worst_subject'],
                     f'{r["worst_abs_mm"]:.3f}',f'{r["max_degradation_mm"]:+.3f}',r['max_degradation_subject'])
                    for arm,r in summary['safety'].items()])
    lines += table(['K=1 臂','锚点','Abs (mm)','相对 EB ΔAbs (mm)'],
                   [(arm,anchor,f'{value:.3f}',f'{r["by_anchor_delta_vs_eb_mm"][anchor]:+.3f}')
                    for arm,r in summary['safety'].items() for anchor,value in r['by_anchor_abs_mm'].items()])
    lines += ['## 受试者配对符号翻转与 Holm 校正', '',
              f"N={summary['subjects']}，seed=42，10,000 次双侧置换。差值为左臂减右臂。", '']
    for name, rows in summary['statistics'].items():
        lines += [f'### Family {name}', '']
        lines += table(['左臂','右臂','指标','Δ mm','胜场','p','Holm p'],
                       [(r['left'],r['right'],r['metric'],f'{r["mean_delta_mm"]:+.3f}',f'{r["wins"]}/{r["subjects"]}',
                         f'{r["p"]:.5f}',f'{r["p_holm"]:.5f}') for r in rows])
    lines += ['## 阶段 2A 判定', '',
              f"最低总体 Abs 的 A 臂在 **E03** 的 Abs 为 **{decision['e03_abs_mm']:.3f} mm**，总体 Rel 为 **{decision['overall_rel_mm']:.3f} mm**。"]
    status = decision['status']
    if status=='smoke_only':
        lines += ['正式物理判定待全量运行。', '',
                  f"正式运行估计 {summary['full_estimate']['seconds']/60:.1f} 分钟。估时按冒烟实测的单步和单查询时间外推。"]
    elif status=='information_sufficient':
        next_step = 'Tier 2 轻版 WiFi-JEPA' if decision['gap_large'] else '深度双流适配架构打磨'
        lines += [f'**神经时空信息充足。** 后续路线为 {next_step}。']
    elif status=='tested_ceiling':
        lines += ['**本次审计触发 3 天线 WiFi 跨人上限门槛。** 复核论文目标与卖点。']
    else:
        lines += ['处于两个预设阈值之间，暂缓路线判定。']
    lines += ['Gap 采用预设操作口径。B−A 的 Root 或 Rel 差值达到 10 mm 即记为大 Gap。', '',
              '```cmd',command,'```','']
    write(path,lambda stream:stream.write('\n'.join(lines).encode('utf8')))
