"""Render the formal Probe Z report from the frozen run summaries."""
import json
from time import perf_counter

from probe_protocol import METRICS, OUT, ROOMS, safe_input, write

NAMES = {
    'Z0':'Z0_Baseline', 'Z1a':'Z1a_LogFreq', 'Z1b':'Z1b_LogFreq_Mellin',
    'Z1b_pure':'Z1b 纯 Mellin', 'Z2':'Z2_RASTA', 'Z3':'Z3_WaveletScat', 'Z4':'Z4_Rhythm',
    'Z5a':'Z5a_AllNew', 'Z5b':'Z5b_InnerSelected', 'Z5c':'Z5c_Fuse_With_ours_v2',
    'best_single':'源域选中单臂', 'best_dynamic':'源域选中动态臂',
}
ENDPOINT = dict(zip(METRICS, ('Abs','Root','Rel','PA'))) | {'top1':'Top-1'}
DYNAMIC = ('speed_r', 'extension_r', 'amplitude_r', 'pca_r2')


def title(name):
    method, *suffix = name.split('/')
    return NAMES.get(method, method)+(' / '+suffix[0] if suffix else '')


def table(headers, rows):
    def line(values):
        return '| '+' | '.join(map(str, values))+' |'
    return [line(headers), line(['---']*len(headers)), *(line(row) for row in rows), '']


def number(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def percent(value):
    return '—' if value is None else f'{value:.2%}'


def a_row(name, score, group, baseline=None, reference=None):
    row = score[group]
    result = [title(name), percent(row.get('top1')), number(row.get('entropy_norm')),
              *(number(row[k]) for k in METRICS), ' / '.join(number(x, 2) for x in row['root_rmse_xyz_mm'])]
    if baseline is not None:
        for key in ('top1', METRICS[2]):
            for compared in (baseline, reference):
                result.append('—' if key not in row else f'{(row[key]-compared[group][key])*(100 if key=="top1" else 1):+.3f}')
    return result


def b_row(name, score, group, baseline):
    row = score[group]
    return [title(name), *(number(row[k], 4) for k in DYNAMIC),
            *(f'{row[k]:.3f} ({row[k]-baseline[group][k]:+.3f})' for k in METRICS[2:])]


def render(summary, smoke, budget):
    a, b, tests = (summary[key] for key in ('head_a', 'head_b', 'tests'))
    base = a['ours_v2']
    z0 = a['Z0']
    shown = [name for name in ('const_sentinel', 'ours_v2', *NAMES) if name in a]
    main = ['# V4 Probe Z · E01–E03 零样本跨房审计', '',
            f'正式运行覆盖 {summary["recordings"]} 段、{summary["subjects"]} 名受试者及三折 LORO。',
            f'慢时网格采用 {summary["hop"]} 包 hop、{summary["env_hz"]:g} Hz 和 128 包 Hann 窗。'
            '频谱按 342 条复 CSI 链路功率取均值。25–75 分位数与四等分段均值均在密集网格计算。',
            'Z0 与 Z1a 使用同一 0.781–29.688 Hz 支持区间，以便比较频率坐标。相邻两中心的线性分配守恒保留区间内的谱能量。',
            '有限离散频带的 Mellin 幅值对循环移位严格不变。连续缩放还受采样、边界与裁带影响。'
            'Z1b 拼接频带能量和低频重心，纯幅值结果单列。',
            'Z2 以 0.3–4.2 Hz 零相位带通逐原始频点处理对数功率，先取绝对调制幅度，再聚合成 24 带。'
            '测试覆盖原始频点间相差 10 倍的静态增益。对数下限附近残留的增益效应取决于信号能量。',
            'Z4 的周期能量比为 ACF 主峰对应基频及前两次谐波邻域的包络功率占比。', '',
            '## 校验与耗时', '',
            '- 六项合成测试通过。覆盖路径拦截、Mellin 缩放、RASTA 房间增益与调制深度、节律增益与极性、小波平移稳定性及嵌套留房隔离。',
            '- 原始谱缓存逐段验证频率翻转前后逐位相等。各折同时比较重新提取后的分类和动态预测。',
            '- 回放冻结 ours_v2 和 const_sentinel 的 Abs / Root / Rel / PA，与历史总账的最大差值均小于 0.05 mm。V3 X 轴门控在三折均为零。',
            '- 频谱提取扫描 E01–E03 指定受试者的 MAT 文件。历史姿态真值、原型和 logits 走只读回放路径。', '',
            *table(('阶段','秒'), [
                ('单元测试', f"{budget['stage_seconds']['test']:.2f}"),
                ('162 段初次提取与冒烟（合计）', f"{budget.get('initial_smoke_seconds', budget['stage_seconds'].get('smoke', 0.)):.2f}"),
                ('冒烟评估总计（含当次缓存读取或构建）', f"{smoke['wall_seconds']:.2f}"),
                *((name, f'{seconds:.2f}') for name, seconds in summary['timings'].items()),
                ('本次复用前已耗实验预算', f"{budget['previously_measured_seconds']:.2f}"),
                ('正式阶段含进程启动', f"{budget['stage_seconds']['full']:.2f}"),
                ('共享实验耗时', f"{budget['total_seconds']:.2f} / {budget['limit_seconds']:g}"),
            ]),
            '## Head A · 段级动作路由', '',
            '姿态指标为 mm，熵为 H/log(27)。C 以两源房互验 OOF 的未校准 NLL 最小化，T 以同组 OOF 的 NLL 最小化。'
            '融合按训练折 StandardScaler 后除以块宽平方根平衡。新表征使用冻结 V3 原型及根路由参数。',
            '“源域选中单臂”在每折从 Z1a–Z4 的五个候选中选 Inner-LORO Rel 最低者。'
            'Z5b 按同一指标逐臂与 Z0 比较，空集时回退 Z0。Z5c 在 0.1 权重网格上按 Inner-LORO Rel 选取新表征权重。', '',
            '### 整体', '']
    columns = ('方法','Top-1','熵','Abs','Root','Rel','PA','Root RMSE X / Y / Z')
    main += table((*columns,'ΔTop-1 对 Z0 (pp)','ΔTop-1 对 ours_v2 (pp)','ΔRel 对 Z0','ΔRel 对 ours_v2'),
                  [a_row(name, a[name], 'overall', z0, base) for name in shown])
    main += ['### 温度对照', '', 'Z5c 的 T=1 行保留冻结 ours_v2 分支的历史温度，仅关闭 Z5b 新分支温度。', '']
    main += table(('方法','T=1 Rel','校准 Rel','T=1 PA','校准 PA','T=1 熵','校准熵'),
                  [[title(name), *(number(a[variant]['overall'][key]) for key in ('rel_mpjpe_mm','pa_mpjpe_mm','entropy_norm')
                                         for variant in (name+'/T1',name))]
                   for name in shown if name+'/T1' in a])
    for room in ROOMS:
        main += [f'### {room}', '', *table(columns, [a_row(name, a[name], room) for name in shown])]
    main += ['### 每折 Inner-LORO 选参', '',
             *table(('留出房','方法','特征块','C','T','Inner Rel (mm)','Z5c 新表征权重'),
                    [(room,title(name),', '.join(row.get('blocks', [])) or '—', row.get('c', '—'), number(row.get('t')),
                      number(row.get('source_rel_mm')), number(row.get('weight_probe')))
                     for room, configs in summary['a_config'].items() for name, row in configs.items()]),
             '## Head B · 帧级连续动态岭回归', '',
             '速率、四肢伸展和姿态幅度使用录像内中心化目标。r 为段内 Pearson 系数经受试者聚合后的均值。'
             '12 维 PCA 仅在相关训练域拟合，R² 先按受试者汇合帧级解释方差，再对受试者等权汇总。'
             '解码残差逐段去均值后叠加至冻结 ours_v2，括号为相对冻结预测的变化（mm）。', '',
             *table(('方法','速率 r','伸展 r','幅度 r','PCA R²','叠加 Rel (Δ)','叠加 PA (Δ)'),
                    [b_row(name, score, 'overall', base) for name, score in b.items() if '/' not in name]),
             *table(('方法','速率 R²','伸展 R²','幅度 R²'),
                    [[title(name), *(number(row['overall'][k], 4) for k in ('speed_r2','extension_r2','amplitude_r2'))]
                     for name, row in b.items() if '/' not in name]),
             *table(('留出房','动态臂','alpha','Inner 标准化误差'),
                    [(room, title(cfg['selected']), f"{cfg['alpha']:g}", f"{cfg['source_loss']:.4f}")
                     for room, all_cfg in summary['b_config'].items() for cfg in [all_cfg['best_dynamic']]]),
             '## 反作弊对照', '',
             'Top-1 的 27 类均匀随机参考为 3.70%。帧序打乱在 Head A 随机置换密集网格，在 Head B 置换已采样 50 帧。'
             '时间反转作用于密集谱网格后重新提特征。动作标签乱序在每个训练房内进行，保留类别计数，重新拟合分类器。', '',
             *table(('方法','Top-1','熵','Abs','Root','Rel','PA'),
                    [a_row(name, score, 'overall')[:-1] for name, score in a.items()
                     if name.split('/')[0] in ('best_single','Z5b') and not name.endswith('/T1')]),
             *table(('动态臂','速率 r','伸展 r','幅度 r','PCA R²','叠加 Rel (Δ)','叠加 PA (Δ)'),
                    [b_row(name, score, 'overall', base) for name, score in b.items() if name.split('/')[0]=='best_dynamic']),
             '## 受试者配对检验', '',
             '双侧符号翻转使用 seed 42 和 10,000 次置换。Holm 校正按表中族分别执行。'
             '族 B 对比冻结历史基线的四项姿态指标，附加 B_Top1 族用于预设门槛中的 Top-1。', '']
    def tests_row(family, row):
        endpoint = row['metric']
        change = f"{100*row['mean_delta']:+.3f} pp" if endpoint == 'top1' else f"{row['mean_delta']:+.4f}"
        return [family, title(row['left']), title(row['right']), ENDPOINT.get(endpoint, endpoint), change,
                f"{row['wins']}/{row['subjects']}", f"{row['p']:.5f}", f"{row['p_holm']:.5f}"]
    main += table(('族','方法','参照','指标','差值','胜场','raw p','Holm p'),
                  [tests_row(family, row) for family, group in tests.items() for row in group])
    outcome = summary['decision']
    gate_rows = [row for family in ('B', 'B_Top1') for row in tests[family]
                 if row['right']=='ours_v2' and row['metric'] in ('top1','rel_mpjpe_mm')]
    main += ['## Go / No-Go', '',
             '以冻结 ours_v2 为进入下一阶段的比较锚点。任一候选的 Top-1 增益 ≥ 4.0 pp 或 Rel 降幅 ≥ 2.0 mm，且对应 Holm p < 0.05，即判定 Go。', '',
             *table(('候选','指标','改变量','Holm p'),
                    [(title(row['left']), ENDPOINT[row['metric']],
                      f"{row['mean_delta']*100:+.3f} pp" if row['metric']=='top1' else f"{row['mean_delta']:+.3f} mm",
                      f"{row['p_holm']:.5f}") for row in gate_rows]),
             f'**判定为 {"Go" if outcome["go"] else "No-Go"}。**', '']
    linear_hits = [row for row in tests['A'] if row['p_holm'] < .05 and
                   ((row['metric'] == 'top1' and row['mean_delta'] >= .04) or
                    (row['metric'] == 'rel_mpjpe_mm' and row['mean_delta'] <= -2.))]
    main.append(f'以 Z0 为参照，达到同一幅度及 Holm 门槛的特征臂共 {len(linear_hits)} 个。')
    if all(rows['Z5c']['weight_probe'] == 0 for rows in summary['a_config'].values()):
        main.append('Z5c 三折的新表征权重均为 0，直接使用冻结 ours_v2 预测，配对差值严格为零。')
    main.append('')
    return '\n'.join(main)


def publish():
    start = perf_counter()
    def load(name):
        return json.loads(safe_input(OUT/name).read_text(encoding='utf8'))
    summary, smoke, budget = (load(name) for name in ('summary.json', 'smoke_summary.json', 'run_timing.json'))
    if summary['smoke'] or summary['subjects'] != 30 or summary['recordings'] != 810:
        raise ValueError('Cannot render a formal report from an incomplete evaluation')
    if any(len(row['by_subject']) != 30 for name in ('head_a', 'head_b') for row in summary[name].values()):
        raise ValueError('Malformed subject-level results')
    result = render(summary, smoke, budget)
    write(OUT/'report.md', lambda f: f.write(result.encode('utf8')))
    print(f'report.md rendered in {perf_counter()-start:.2f}s', flush=True)


if __name__ == '__main__':
    publish()

