"""Markdown report for the H2a LORO runs."""
from train_eval_h2a_loro import METRICS, ROOMS


def table(headers, rows):
    return ['| '+' | '.join(row)+' |' for row in (headers, ['---']*len(headers), *rows)] + ['']


def line(name, row):
    return [name, *(f'{row[k]:.3f}' for k in METRICS),
            ' / '.join(f'{v:.3f}' for v in row['root_rmse_xyz_mm']),
            *(f'{row[k]:.2%}' if k in row else '—' for k in ('top1','top3')),
            f"{row['entropy_norm']:.3f}" if 'entropy_norm' in row else '—']


def render(result):
    settings = result['settings']
    lines = ['# MM-Fi P3 V3-H2a 频谱域泛化与几何原型路由', '',
             ('**冒烟结果。训练阶段每次拟合只跑 2 epoch，每 epoch 最多 2 批。**'
              if settings['smoke'] else '**正式 E01–E03 三折 LORO。**'), '',
             f"外层固定 {settings['epochs']} epoch，内层每个方向 {settings['calibration_epochs']} epoch，seed={settings['seed']}，设备 {settings['device']}。",
             '历史 ours_v2 与 const_sentinel 的四项指标均通过 0.05 mm 复现校验。', '',
             '输入缓存包含 810×5×24×50 个 log1p 谱统计量，按录像键与 810×50×17×3 姿态对齐。历史 STFT 逐窗去均值，移除 DC，折叠正负频率并只计一次 Nyquist。', '',
             '各折使用两个源房训练，使用固定 epoch 的 EMA 权重。内层由两个源房互训互测，在各自训练房生成原型，分别按相对姿态 MPJPE、Y 轴 RMSE、Z 轴 RMSE 搜索温度。内层单房训练没有可用的跨房 MixStyle 配对。', '',
             'X 轴沿用 V3 的零门控常量和源域历史 fit 掩码，每个源房使用前 8 名受试者。相对姿态与 Y/Z 动作原型使用训练折的全部样本。NoDG 关闭四种 DG 增强。', '',
             '## 三折 OOF 汇总', '',
             '位置误差与 Root RMSE 的单位为 mm。路由熵使用相对姿态温度。测试输入置换在各留出房内独立进行，27 类随机匹配的 Top-1 期望为 3.70%。', '']
    headers = ['预测', 'Abs MPJPE', 'Root Err', 'Rel MPJPE', 'PA-MPJPE', 'Root RMSE X/Y/Z', 'Top-1', 'Top-3', 'H/log27']
    rows = [line(k,v['overall']) for k,v in result['historical'].items()]
    rows.append(line('Action-Static 先知',result['action_static_oracle']))
    for arm, data in result['arms'].items():
        rows.extend(line(f'{arm} {variant}',v['overall']) for variant,v in data['scores'].items())
    lines += table(headers,rows)
    lines += ['## 逐房间指标', '']
    rows = []
    for arm,data in result['arms'].items():
        for variant,v in data['scores'].items():
            rows.extend(line(f'{arm} {variant} {r}',v[r]) for r in ROOMS)
    lines += table(headers,rows)
    lines += ['## 静态动作红利吸收率', '',
              '以 const_sentinel 到 Action-Static 几何中位数先知的误差差值为分母。负值表示相对 const_sentinel 退化。', '']
    rows = [[f'{arm} {variant}', *('—' if p is None else f'{p:.1f}%' for p in v['dividend_absorbed_pct'].values())]
            for arm,data in result['arms'].items() for variant,v in data['scores'].items()]
    lines += table(['预测','Abs','Root','Rel','PA','RMSE Y','RMSE Z'],rows)
    lines += ['## 内层温度与运行时间', '']
    rows = [[arm,r,*(f'{t:g}' for t in v['temperature'].values()),f"{v['seconds']:.1f}",str(v['parameters'])]
            for arm,data in result['arms'].items() for r,v in data['folds'].items()]
    lines += table(['实验臂','留出房','T Rel','T Y','T Z','秒','参数量'],rows)
    lines += ['## 受试者级配对检验', '',
              'N=30。双侧符号翻转 10,000 次，seed=42，每族独立进行 Holm 校正。差值为 Full 减参照，位置误差用 mm，Top-1 用百分点。', '']
    rows = [[str(v['family']),v['right'],v['metric'],f"{v['delta']*(100 if v['metric']=='top1' else 1):+.4f}",
             f"{v['wins']}/30",f"{v['p']:.6f}",f"{v['p_holm']:.6f}"] for v in result['tests']]
    lines += table(['族','参照','指标','差值','胜场','raw p','Holm p'],rows)
    return '\n'.join(lines)
