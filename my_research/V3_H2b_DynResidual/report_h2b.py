"""Render the H2b combined audit as Markdown."""
from h2b_common import BASE, FULL, GATED, HIGH, METRICS, NOCOND, RAW, ROOMS


def table(headers,rows):
    return ['| '+' | '.join(map(str,row))+' |' for row in (headers,['---']*len(headers),*rows)] + ['']


def metrics(row):
    return [*(f'{row[key]:.3f}' for key in METRICS),f"{row['dynamic_cosine']:.5f}",f"{row['dynamic_r2']:.5f}"]


def render(result):
    tcn = result['tcn']
    rows = result['scores']
    lines = ['# V3-H2b 冻结底座与动态残差评估','',
             'E01–E03 三折 LORO，30 名受试者、810 段录像。Arm 1 为正式三折结果。',
             f"Arm 2 {'冒烟' if tcn['smoke'] else '正式'}训练，{tcn['epochs']} epoch，seed {tcn['seed']}，设备 {tcn['device']}。",'',
             '两条历史基线通过 0.05 mm 复现门槛。逐段对齐 128 包去 DC 对称谱并在时间轴去均值。训练端冻结姿态与路由使用当前外层折的源房互验缓存，查询端使用历史留出房预测。每段动态增量的时间均值为零，骨盆增量为零。','',
             '输出头权重和门控偏移 α 均从零开始。残差以 100 mm 为单位，初始有效增益 1 + α = 1，零输出头保证初始预测与冻结底座一致。','','## 三折 OOF','',
             '姿态误差单位为 mm。动态余弦以帧为单位，零向量记 0。动态 R² 以零动态预测为基准，按帧与坐标汇总。','']
    header = ['实验臂','Abs MPJPE','Root Err','Rel MPJPE','PA-MPJPE','动态余弦','动态 R²']
    lines += table(header,[[k,*metrics(v['overall'])] for k,v in rows.items()])
    lines += ['## 逐房间指标','']
    lines += table(['留出房',*header],[[r,k,*metrics(v[r])] for r in ROOMS for k,v in rows.items()])
    lines += ['## 高动态动作','']
    arms = [k for k in (BASE,RAW,GATED,FULL,NOCOND) if k in rows]
    lines += table(['动作',*(f'{a} Rel / 动态余弦' for a in arms)],
                   [[action,*(f"{rows[a]['by_action'][action]['rel_mpjpe_mm']:.3f} / "
                              f"{rows[a]['by_action'][action]['dynamic_cosine']:.4f}" for a in arms)] for action in HIGH])
    lines += ['## 岭回归源域网格选择','']
    lines += table(['留出房','Raw α','Gated α','γ'],[[k,f"{v['raw_alpha']:g}",f"{v['alpha']:g}",v['gamma']]
                   for k,v in result['ridge']['folds'].items()])
    lines += ['## TCN 源域训练诊断','']
    diagnostic_rows = []
    for arm, folds in tcn['folds'].items():
        for room, fold in folds.items():
            first, *_, last = fold['source_diagnostics']
            diagnostic_rows.append([arm,room,f"{first['source_mpjpe_mm']:.4f}",
                                    f"{last['source_mpjpe_mm']:.4f}",f"{last['residual_rms_mm']:.4f}",
                                    f"{last['gain']:.4f}"])
    lines += table(['实验臂','留出房','初始源域 MPJPE (mm)','最终源域 MPJPE (mm)',
                    '最终残差 RMS (mm)','最终增益'],diagnostic_rows)
    lines += ['## 受试者级配对检验','',
              'N=30，双侧符号翻转 10,000 次，seed 42，各族独立做 Holm 校正。Δ 为左减右。输入对照包含逐段帧序置换和源域跨录像动态标签重配。','']
    lines += table(['族','左','右','指标','Δ','胜场','raw p','Holm p'],
                   [[t['family'],t['left'],t['right'],t['metric'],f"{t['delta']:+.6f}",f"{t['wins']}/30",
                     f"{t['p']:.6f}",f"{t['p_holm']:.6f}"] for t in [*result['tests'],*result['ridge']['control_tests']]])
    return '\n'.join(lines)
