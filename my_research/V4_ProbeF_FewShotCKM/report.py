"""Render the Probe F results and their selection protocol."""
from probe_protocol import METRICS, OUT, ROOMS, write

RAW, EB = 'Baseline_3D_Raw', 'Baseline_3D_EB'
TIER1 = ('Ridge','GPR_Gated','SPDAlign')
TIER2 = ('EA_Ridge','EA_GPR','Laplacian','Anchor_Debias')
ALIASES = ('Tier1_best','Tier2_best','Tier2_Inductive_Unlabeled_Check')
FEATURE_NAMES = {'F1':'AmpProfile','F2':'CrossAoA','F3':'CIR/PDP','F4':'SPD Cov','F5':'CKM All'}
COLUMNS = ('方法','Abs','Root','Rel','PA','Root RMSE X / Y / Z')


def table(columns, rows):
    def line(values):
        return '| '+' | '.join(map(str,values))+' |'
    return [line(columns),line(['---']*len(columns)),*(line(row) for row in rows),'']


def triple(values):
    return ' / '.join(f'{x:.3f}' for x in values)


def metric_row(name,row):
    return [name,*(f'{row[key]:.3f}' for key in METRICS),triple(row['root_rmse_xyz_mm'])]


def publish(s, smoke, budget):
    scores = s['scores']
    target_count = s['subjects']
    if s['smoke'] or target_count != 30 or s['recordings'] != 810:
        raise ValueError('Report requires the full three-room evaluation')
    decision = s['decision']
    worst = s['safety']
    k9 = [key for key in scores if key.startswith('Upper/')]
    headings = [f'# V4 Probe F · E01–E03 单受试者 CKM 空间可观测性', '',
                f'正式评估覆盖 {s["recordings"]} 段录像与 {s["subjects"]} 名受试者。每名查询受试者先对同房其余九名标定人取均值。',
                f'原始特征由 100 Hz CSI 在每个目标帧中心 ±15 包提取。四组原始特征维度为 171 / 171 / 168 / 225。',
                'F4 的 171 维对数 SPD 切向量另拼接六个宽带的 54 维 Hermitian 实数编码。F5 只用源域拟合每块至多 64 维的双尺度 PCA。', '',
                '## 校验与耗时', '',
                '六项合成测试覆盖路径守卫、Tier 1 的特征访问隔离、SFO 与 AGC 不变性、SPD 正定性、GPR 外推衰减和拉普拉斯闭式解。',
                '冻结 ours_v2 的四项姿态指标重建误差小于 0.05 mm。实验限定 E01–E03，GPR 与矩阵求解由 PyTorch 执行。',
                '源房校准使用两房各自完整的标定人和查询人组合，每段固定取 10 帧计算拟合与验证误差。目标房正式拟合和评估使用每段 50 帧。',
                '源房的冻结路由代理使用当前外折的 Inner-LORO logits 与另一源房的姿态原型。K=9 的参数在两个源房分别留一人评估后迁移。',
                '目标房的 Tier 1 每次预测只索引当前查询受试者。Tier 2 的白化和图构造只接收允许池的特征。所有标定模型使用标定真值，查询真值用于指标汇总。', '',
                *table(('阶段','秒'), [('预先完成的提取与冒烟',f"{budget['prior_seconds']:.2f}"),
                    ('冒烟评估',f"{smoke['wall_seconds']:.2f}"),('单测',f"{budget['stage_seconds']['tests']:.2f}"),
                    *((name,f'{value:.2f}') for name,value in s['timings'].items()),
                    ('共享预算用时',f"{budget['total_seconds']:.2f} / {budget['limit_seconds']:g}")]),
                '## Phase F0 · 单人空间覆盖', '',
                '各统计量按 X / Y / Z 排列。标准差以 mm 计，覆盖率为单人 p05–p95 活动幅度与房间活动幅度之比。', '',
                *table(('房间','总标准差','受试者间标准差','单人内标准差','房间 p05–p95','覆盖率均值','最小','最大'),
                    [[r,*(triple(s['f0'][r][k]) for k in ('total_std','between_std','within_std','p05_p95_room_mm',
                                                         'cover_mean','cover_min','cover_max'))] for r in ROOMS]),
                *table(('房间','根锚点选择','GT 房内无偏方差 mm²','源房残差均值先验 mm','平均收缩系数'),
                    [(r,c['root_mode'],triple(c['source_variance_mm2']),triple(c['source_prior_mm']),triple(s['f0'][r]['mean_lambda']))
                     for r,c in s['calibration'].items()]),
                *table(COLUMNS,[metric_row(name,scores[name]['overall']) for name in ('ours_v2', RAW, EB)]),
                '## Tier 1 · 单受试者归纳式', '',
                'Task A 单独修正根位置。B1 为 PCA 流形残差，B2 为动作原型路由，B1+B2 以重新路由的姿态为残差基座。'
                '各 B 读出与同一 Task A 根预测合成。Abs / Root / Rel / PA 与分轴 RMSE 均以 mm 计。', '',
                *table(COLUMNS,[metric_row(name,scores[name]['overall']) for name in scores if name.split('/')[0] in TIER1]),
                '## Tier 2 · 全目标房无标注特征', '',
                'EA、EA-GPR、Laplacian 和 Anchor Debias 使用全房目标 CSI 估计统计量。F4 对数协方差块在 Log-Euclidean 均值处中心化，'
                '再与其他输入块一起白化。归纳式消融的白化与图均排除当前标定人及查询人，查询特征独立投影。', '',
                *table(COLUMNS,[metric_row(name,scores[name]['overall']) for name in scores if name.split('/')[0] in TIER2 or name in ALIASES]),
                '## K=9 · 九人标定上限审计', '',
                '每房十折，当前查询受试者始终从监督、特征标准化和 Nyström 地标中排除。正式 Nyström 使用 600 个训练侧地标。', '',
                *table(COLUMNS,[metric_row(name,scores[name]['overall']) for name in k9]),
                f"按整体 Abs 最低的 K=9 配置为 `{decision['upper']}`。相对 `{decision['strongest']}`，K=9 的 Root 变化为 {-decision['gap_root_mm']:+.3f} mm，Rel 变化为 {-decision['gap_rel_mm']:+.3f} mm。", '',
                '## 逐房 · 源房选定配置及主结果', '',
                *table(('留出房','Tier','特征','模型','Rel 读出','B2 权重','源域 Abs'),
                    [(room,alias,row['feature'],row['method'],row['head'],c['features'][row['feature']]['weight_b2'],
                      f"{c['features'][row['feature']]['models'][row['method']]['source_abs_mm']:.3f}")
                     for room,c in s['calibration'].items() for alias,row in c['selected'].items()]),
                *table(('房间',*COLUMNS),[(r,*metric_row(name,scores[name]['rooms'][r]))
                         for r in ROOMS for name in (RAW,EB,*ALIASES,decision['upper'])]),
                '## 反作弊与最差标定人', '',
                '错房供体遍历两个源房的全部单人标定组合。标签乱序在标定人内部打乱段配对，帧序乱序只置换查询段内的帧。', '',
                *table(COLUMNS,[metric_row(name,data['overall']) for name,data in scores.items()
                    if name.split('/')[0] in ALIASES and '/' in name]),
                *table(('配置','均值','中位数','SD','最差标定人','最差 Abs','相对 EB 最大恶化标定人','最大恶化'),
                    [(alias,f"{v['mean']:.3f}",f"{v['median']:.3f}",f"{v['sd']:.3f}",v['worst'],f"{v['worst_abs_mm']:.3f}",
                      v['worst_vs_eb'],f"{v['max_degradation_mm']:+.3f}") for alias,v in worst.items()]),
                '## 四族 Holm 配对检验', '',
                f'受试者聚合 N={target_count}，双侧符号翻转 seed=42，10,000 次置换。胜场采用左侧误差严格更小。', '',
                *table(('族','方法','参照','指标','左−右 mm','胜场','raw p','Holm p'),
                    [(fam,row['left'],row['right'],row['metric'],f"{row['mean_delta_mm']:+.3f}",
                      f"{row['wins']}/{row['subjects']}",f"{row['p']:.5f}",f"{row['p_holm']:.5f}")
                     for fam,rows in s['tests'].items() for row in rows]),
                '## Go / No-Go 与 V4 阶段 2', '',
                '任务未给定数值门槛。采用以下分流。若 Tier 1 的 Abs 低于 EB 且 Family B Holm p < 0.05，选分支 1。'
                '若 Tier 2 达到相同条件且排除查询人的无标注消融仍优于 EB，选分支 2。其余结果选分支 3。', '',
                f"**{'Go' if decision['go'] else 'No-Go'}，分支 {decision['route']} · "
                f"{ {1:'直接深度双流',2:'JEPA 无标签建图 + 反向映射',3:'非线性端到端物理编码器'}[decision['route']]}。**", '']
    text = '\n'.join(headings)
    write(OUT/'report.md',lambda f:f.write(text.encode('utf8')))
    print('Wrote report.md',flush=True)
