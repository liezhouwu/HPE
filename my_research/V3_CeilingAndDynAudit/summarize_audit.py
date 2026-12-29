"""Render the complete audit summary and Chinese review report."""
import json

from audit_common import OUT, ROOMS, write_json, write_text

LABELS = dict(const_sentinel='const_sentinel', ours_v2='ours_v2',
              action_static_median='Action-Static（几何中位数）',
              action_static_mean='Action-Static（算术均值）',
              action_dynamic_template='Action-Dynamic-Template',
              clip_static='Clip-Static',
              action_rel_clip_root='Action-Static Rel + Clip-Static Root',
              clip_rel_action_root='Clip-Static Rel + Action-Static Root')
METRICS = dict(abs_mpjpe_mm='Abs MPJPE', root_err_mm='Root Err', rel_mpjpe_mm='Rel MPJPE',
               pa_mpjpe_mm='PA-MPJPE', root_rmse_y_mm='Root RMSE Y', root_rmse_z_mm='Root RMSE Z')
TARGET_LABELS = ('运动速率', '四肢伸展', '骨盆高度 Y', '相对姿态变化幅度', '有符号相对姿态')


def table(headers, rows):
    def line(cells):
        return '| ' + ' | '.join(map(str, cells)) + ' |'
    return [line(headers), line(['---']*len(headers)), *(line(row) for row in rows), '']


def render(a, b):
    lines = ['# MM-Fi P3 V3 误差天花板与极性不变动态可观测性审计', '',
             '实验覆盖 E01–E03 的 810 段录像、30 名受试者。每段取 50 帧、17 关节。全流程使用 CPU 和闭式岭回归。', '',
             '## 1. 误差天花板', '',
             '历史 OOF 复现通过。两模型四项指标与总账的最大绝对偏差均小于 0.001 mm。下表误差单位均为 mm，Root RMSE 按 810 段的全部帧汇总。', '']
    rows = []
    for arm, label in LABELS.items():
        row = a['scores'][arm]['overall']
        rows.append([label, *(f'{row[m]:.3f}' for m in list(METRICS)[:4]),
                     *(f'{v:.3f}' for v in row['root_rmse_xyz_mm'])])
    lines += table(('预测或先知', 'Abs MPJPE', 'Root Err', 'Rel MPJPE', 'PA-MPJPE', 'RMSE X', 'RMSE Y', 'RMSE Z'), rows)
    lines += ['Action 先知使用留出房真实动作 ID 和另外两房的模板。几何中位数对每个相对关节及骨盆分别计算。Clip-Static 使用查询段的 GT 均值，衡量该固定均值预测器的剩余动态误差。各指标不可相加作误差预算。', '',
              'Action-Dynamic 相对匹配的 Action-Static 均值版增加 0.435 mm Abs、0.766 mm Rel 和 0.657 mm PA 误差。按录像位置直接平均的动作轨迹未带来额外红利。将动作模板的骨盆换成段内 GT 均值后，Abs 从 197.053 降至 106.224 mm，说明绝对误差对站位偏差敏感。', '',
              '### 静态动作红利吸收率', '',
              '吸收率定义为 `(const_sentinel − ours_v2) / (const_sentinel − Action-Static 几何中位数)`。分母非正时记为不适用。', '']
    rows = []
    for metric, row in a['static_action_dividend'].items():
        ratio = row['absorbed_percent']
        rows.append([METRICS[metric], f"{row['ours_gain_mm']:.3f}", f"{row['oracle_gain_mm']:.3f}",
                     '不适用' if ratio is None else f'{ratio:.1f}%'])
    lines += table(('指标', '实际改善 mm', '动作先知改善 mm', '吸收率'), rows)
    route = a['route_diagnostics']['relative']
    lines += ['### 冻结融合路由诊断', '',
              '用历史 CNN 成员 logits、TF105 logits 与源域温度、融合权重重建 softmax。下表为相对姿态路由，分轴根路由温度的结果见 JSON。', '']
    lines += table(('范围', 'Top-1 动作匹配', '熵 H / log 27'),
                   ((r, f"{route[r]['top1']:.2%}", f"{route[r]['entropy_norm']:.3f}") for r in (*ROOMS, 'overall')))
    lines += ['### 高动态与高相对误差动作', '']
    rows = []
    for rank, (left, right) in enumerate(zip(a['top5_by_rel']['clip_static'], a['top5_by_rel']['ours_v2']), 1):
        rows.append([rank, left, f"{a['by_action'][left]['clip_static']['rel_mpjpe_mm']:.3f}",
                     right, f"{a['by_action'][right]['ours_v2']['rel_mpjpe_mm']:.3f}"])
    lines += table(('排名', '高动态动作', 'Clip-Static Rel (mm)', '高误差动作', 'ours_v2 Rel (mm)'), rows)
    lines += ['## 2. 极性不变动态探针', '',
              '谱缓存按窗口去均值、乘 Hann 窗、排除 DC 并折叠正负频率。将缓存窗口中心的线性功率插值到 GT 帧中心，再拼接 ±2 个采样帧并逐段去均值。128 包窗约为 1.28 秒，结果反映这个时间尺度下的运动可观测性。完整谱使用五个通道，能量包络使用复数 CSI 平均功率通道。', '',
              '先按录像计算 Pearson r，有符号相对姿态改用帧级余弦相似度。表内为受试者宏平均，R² 以零动态为基线。训练折拟合标准化，并以源域受试者内层 3 折选择每个目标的 α。', '']
    rows = []
    for feature, splits in b['scores'].items():
        for split, arms in splits.items():
            for arm, result in arms.items():
                metrics = []
                for i, row in enumerate(result['overall'].values()):
                    corr = row['cosine' if i == 4 else 'pearson_r']
                    metrics.append(f"{corr:.3f} / {row['r2']:.3f}")
                rows.append([feature, {'within_room':'同房跨人','cross_room':'跨房 LORO'}[split], arm, *metrics])
    lines += table(('特征', '切分', '预测', *(t+' r / R²' for t in TARGET_LABELS[:-1]), TARGET_LABELS[-1]+' cosine / R²'), rows)
    lines += ['### 受试者配对检验', '',
              '按 30 名受试者配对，对模型与本模型的帧序打乱对照做双侧符号翻转。随机种子为 42，置换 10,000 次，使用 +1 计数修正。两套特征 × 四个标量 × 两个指标共 16 项作为一个 Holm 校正族。Δ 为模型减对照。', '']
    names = dict(zip(b['target_names'], TARGET_LABELS))
    lines += table(('特征', '目标', '指标', 'Δ', '胜场', 'raw p', 'Holm p'),
                   ((r['feature'], names[r['target']], r['metric'], f"{r['delta']:+.4f}",
                     f"{r['wins']}/{r['n']}", f"{r['raw_p']:.6f}", f"{r['holm_p']:.6f}") for r in b['paired_tests']))
    lines += ['## 3. V3-H2 Go / No-Go', '',
              '- **双管齐下，以跨房频谱域泛化与原型路由为主。** 路由 Top-1 为 27.9%，仅吸收 9.6% 的 Rel 静态动作红利。静态动作先知将 Rel 从 112.111 降到 81.547 mm，存在 30.564 mm 的差距。',
              '- **Go：用完整对称谱解码运动强度与姿态变化幅度。** 跨房运动速率的动态 R² 为 0.115，四肢伸展和相对姿态幅度分别为 0.042 和 0.040。录像标签重配后，这三项 R² 均为负。',
              '- **No-Go：以当前输入作为独立的骨盆高度或完整有符号姿态解码器。** 两项跨房动态 R² 分别为 0.005 和 0.017。能量包络对速率的跨房 R² 约为零，相关和 R² 对帧序打乱的差异均未通过 Holm 校正。',
              '- 两套特征的所有跨房目标均选中 α 网格上界 10000。结论适用于本次窗口、特征和预定搜索范围。', '']
    return '\n'.join(lines)


def main():
    part1 = json.loads((OUT/'part1_ceiling.json').read_text(encoding='utf-8'))
    part2 = json.loads((OUT/'part2_dynamic.json').read_text(encoding='utf-8'))
    report = render(part1, part2)
    write_json('summary.json', dict(protocol=dict(rooms=ROOMS, subjects=30, clips=810, frames=50, joints=17,
                                                 device='CPU', neural_training=False),
                                    part1=part1, part2=part2))
    write_text('report.md', report)


if __name__ == '__main__':
    main()
