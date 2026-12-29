"""Markdown report for the H2c Part 2 LORO benchmark."""
METRICS = ('abs_mpjpe_mm', 'root_err_mm', 'rel_mpjpe_mm', 'pa_mpjpe_mm')


def fmt(value, percent=False):
    if value is None:
        return '—'
    return f'{value:.2%}' if percent else f'{value:.3f}'


def result_table(scores, group):
    lines = ['| 方法 | Abs | Root | Rel | PA | Root RMSE X / Y / Z | Top-1 | Top-3 | H/log27 | Rel 静态红利 |',
             '|:--|--:|--:|--:|--:|:--|--:|--:|--:|--:|']
    for name, result in scores.items():
        row = result[group]
        fields = [name, *(fmt(row[k]) for k in METRICS),
                  ' / '.join(fmt(x) for x in row['root_rmse_xyz_mm']),
                  fmt(row.get('top1'), True), fmt(row.get('top3'), True), fmt(row.get('entropy_norm'))]
        dividend = result['static_dividend_percent'][METRICS[2]] if group == 'overall' else None
        fields.append('—' if dividend is None else f'{dividend:.2f}%')
        lines.append('| ' + ' | '.join(fields) + ' |')
    return lines


def render_report(summary):
    scores = summary['scores']
    lines = ['# V3-H2c Part 2 · E01–E03 LORO', '']
    if summary['smoke']:
        lines += ['**CUDA 冒烟结果，仅用于验证全链路。**', '']
    lines += [f"新支路每次拟合 {summary['epochs']} epoch，种子 {summary['seeds']}，"
              f"每个骨干 {summary['parameter_count']:,} 参数。内外层使用相同的 epoch 与余弦学习率计划。",
              f"历史 Long128 与 TF105 logits 冻结复用。Long128 的历史训练为 {summary['frozen_training_epochs']} epoch。",
              '短窗以长窗的 50 个包流中心对齐，GT 协议复用冻结的 50 个目标帧。短窗频率位置参数由原生参数插值，'
              '池化后读出保留原生六带形状。LightDG 在原生两个挂载点使用仅跨房 MixStyle。',
              '融合权重由两源房互验的 Rel MPJPE 选定，两套温度共用这组权重。Rel 温度以源域 Rel 最小化，'
              'Y/Z 各以源域轴向 MSE 最小化。固定温度口径沿用历史支路缩放及 V3 路由温度。X 恒为冻结源域常量。',
              '整体候选按三条融合臂的校准版 OOF Abs 选择。Family 4 的检验随候选而选，供探索性比较。',
              '', '## Overall', '', *result_table(scores, 'overall'), '']
    for room in ('E01', 'E02', 'E03'):
        lines += [f'## {room}', '', *result_table(scores, room), '']
    lines += ['## 各折源域校准', '',
              '| 留出房 | 方法 | 融合权重 | 固定 T（Rel / Y / Z） | 校准 T（Rel / Y / Z） | 内层 Rel 固定 / 校准（mm） |',
              '|:--|:--|:--|:--|:--|--:|']
    for room, arms in summary['calibrations'].items():
        for name, config in arms.items():
            weights = ', '.join(f'{key}={value:g}' for key, value in config['weights'].items())
            fixed, calibrated = config['fixed'], config['calibrated']
            def temperature(row):
                return ' / '.join(f'{x:g}' for x in (row['rel_t'], row['axis'][1][0], row['axis'][2][0]))
            inner_rel = f"{fixed['source_rel_mm']:.3f} / {calibrated['source_rel_mm']:.3f}"
            lines.append(f'| {room} | {name} | {weights} | {temperature(fixed)} | {temperature(calibrated)} | {inner_rel} |')
    lines.append('')
    actions = tuple(scores['ours_v2']['by_action_rel_mm'])
    lines += ['## 高误差动作的 Rel MPJPE 相对 ours_v2 变化（mm）', '',
              '| 方法 | ' + ' | '.join(actions) + ' |', '|:--|' + '--:|'*len(actions)]
    for name, result in scores.items():
        lines.append('| ' + ' | '.join([name] + [f'{result["rel_delta_vs_ours_by_action_mm"][a]:+.3f}' for a in actions]) + ' |')
    lines += ['', '## 输入乱序对照', '']
    reference = scores['const_sentinel']['overall']
    shuffled = scores['test_input_shuffle']['overall']
    lines += [f"选中 `{summary['best']}`。房内同步置换该融合臂各支路的输入对应 logits 后，Top-1 为 "
              f"{shuffled['top1']:.2%}（27 类均匀随机参考为 {1/27:.2%}）。"
              f"Abs 相对 const_sentinel 变化 {shuffled[METRICS[0]]-reference[METRICS[0]]:+.3f} mm。", '',
              '## N=30 受试者配对符号翻转与分族 Holm 校正', '',
              '| 检验族 | 对比 | 指标 | 配对均值差 | raw p | Holm p |', '|:--|:--|:--|--:|--:|--:|']
    for family, tests in summary['tests'].items():
        for row in tests:
            change = f"{100*row['mean_delta']:+.2f} pp" if row['metric'] == 'top1' else f"{row['mean_delta']:+.3f} mm"
            lines.append(f"| {family} | {row['left']} − {row['right']} | {row['metric']} | {change} | {row['p']:.5f} | {row['p_holm']:.5f} |")
    if summary['smoke']:
        lines += ['', f"每个 epoch 最多 {summary['batch_limit']} 个训练 batch。正式比较采用 80 epoch 和三种子。"]
    return '\n'.join(lines)+'\n'
