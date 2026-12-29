"""Markdown rendering; smoke reports never imply formal significance."""
from audit_guard import ROOMS


def fmt(x):
    if x is None: return '—'
    return f'{x:.4f}' if isinstance(x,float) else str(x)


def table(header,rows):
    def line(items): return '| '+' | '.join(fmt(x) for x in items)+' |'
    return [line(header),line(['---']*len(header)),*[line(x) for x in rows],'']


def report(s,pipes):
    groups=(*ROOMS,'Overall'); m=s['metrics']; t=s['timing']; smoke=s['mode']=='smoke'
    lines=['# V4 原始 CSI 物理信号体检','','E01–E03，直接读取原始 MAT 与 GT。',
           f"**{s['mode']}**：{s['subjects']} 人、{s['recordings']} 段；CPU {s['workers']} 工作线程；耗时 {t['wall_seconds']:.2f} s。",
           f"单段工作线程 I/O / 计算均值 {t['mean_io_seconds']:.3f} / {t['mean_compute_seconds']:.3f} s；并行壁钟提取 {t['wall_extraction_seconds_per_clip']:.3f} s/段。",'']
    if smoke: lines += [f"全量外推 **{t['full_estimate_seconds']:.1f} s**；本次仅冒烟，统计为 N=6 描述性输出；同房为 K=1 验证运行，固定 Ridge α=10，不是正式 K=9。",'']
    lines += ['## 1. Stage 2A 源码取证','']
    for item in s['forensics']:
        lines += [f"- **{item['question']}**：{item['conclusion']}", '  - '+', '.join(f'`{x}`' for x in item['evidence'])]
    lines += ['', '## 2. 原始硬件数据体检','',
              '比例按录像计算，再按受试者等权。增益方差比是公共轨迹方差 / 动态对数幅值方差，不是正交回归 R²。SFO 斜率波动也含传播相位变化。','']
    lines += table(['指标',*groups],[(k,*(m['hardware'][r][k] for r in groups)) for k in m['hardware']['Overall']])
    lines += ['## 3. 清洗管线与子载波集中度','',
              'SNR 是频带功率密度比，不是外部噪声真值。P4 在 0.3–15 Hz 带通之后测得的高 SNR 受滤波压噪影响；横向比较应使用同一复投影矩阵应用于带通前 P3 的宽带校验。Top20 指 23/114，按 SNR 排序，能量份额用低频功率。','']
    cols=['snr_db','broadband_projection_snr_db','mean_abs_dai','sd_dai','gini_snr','top20_energy_share','top20_r_delta']
    lines += table(['组','处理',*cols],[(r,p,*(m[p][r].get(c) for c in cols)) for r in groups for p in pipes])
    lines += ['## 4. 真值、时延与欠采样','',
              'lag > 0 表示 CSI 在 t 对应真值 t+lag。峰值取组内受试者等权曲线的最大有符号 r，不是逐录像挑峰。STFT 用有效窗；50 帧同时间跨度比较不重新差分。','']
    lines += table(['组','GT >0.89 Hz 动态能量比例','AGC |dg| 与相对肢体速率 r','骨盆速率 mm/s','肢体速率 mm/s'],
                   [(r,*(m['motion'][r][k] for k in ('gt_high_freq_fraction','agc_abs_diff_r','root_speed_mean_mm_s','limb_speed_mean_mm_s'))) for r in groups])
    def lagrow(r,p):
        curve=m[p+'/lag'][r]; good=[(int(k),v) for k,v in curve.items() if v is not None]
        peak=max(good,key=lambda x:x[1]) if good else (None,None)
        return (r,p,dict(good).get(0),dict(good).get(4),*peak,*(m[p][r][k] for k in ('r_10hz_matched','r_50','r_50_minus_10hz_matched')))
    lines += table(['组','处理','r@0','r@+4','峰值 lag','峰值 r','匹配区间 10Hz r','50 帧 r','50−10Hz'],[lagrow(r,p) for r in groups for p in pipes])
    lines += ['`summary.json` 保存每组完整的 17 个 lag 点及所有骨盆/末端关节轴相关。极性反转使有符号 r 反号，但必然保留最大 |r|；绝对相关不变不能作为防作弊成功。时间反转同时翻转频号并反转帧序。','']
    lines += table(['组','处理','对照','DAI max |r|','质心 max |r|','DAI→X signed r','DAI→Z signed r'],
       [(r,p,c,m[p][r][f'dai_max_abs_r_{c}'],m[p][r][f'centroid_max_abs_r_{c}'],m[p+'/speed_r_'+c][r]['dai/root_x'],m[p+'/speed_r_'+c][r]['dai/root_z']) for r in groups for p in pipes[2:] for c in ('clean','doppler_flip','time_reverse')])
    lines += ['## 5. Ridge 动作可分性与姿态原型','', 'Top-k 为百分比，原型误差为 mm。受试者分组内验选择 α；源域每动作原型为录像时间均值的逐关节 3D 几何中位数。软路由固定温度 1。帧逆序、频轴翻转只作用于查询，不重新拟合。','']
    def probe_row(protocol,p,c,r):
        a=m[f'{protocol}/{p}/{c}'][r]; return (r,protocol,p,c,100*a['top1'],100*a['top3'],*(a[k] for k in ('hard_rel_mm','hard_pa_mm','soft_rel_mm','soft_pa_mm')))
    lines += table(['组','协议','处理','对照','Top-1 %','Top-3 %','硬 Rel','硬 PA','软 Rel','软 PA'],
       [probe_row(p0,p,'clean',r) for r in groups for p0 in ('within','loro') for p in pipes]+
       [probe_row(p0,p,c,'Overall') for p0 in ('within','loro') for p in pipes[2:] for c in ('doppler_flip','time_reverse')])
    lines += ['## 6. 受试者配对检验','',f"N={s['subjects']}，双侧符号翻转，seed=42、10,000 次，族内 Holm。正负方向为左减右。",'']
    for family,rows in s['statistics'].items():
        lines += [f'### {family}','']+table(['比较','Δ','胜场','p','Holm p'],[(r['comparison'],r['delta'],f"{r['wins']}/{r['n']}",r['p'],r['holm_p']) for r in rows])
    if s['skipped_tests']: lines += ['缺少有效相关、未作配对：'+', '.join(s['skipped_tests']),'']
    peak={q:max(pipes,key=lambda p:m[f'{q}/{p}/clean']['Overall']['top1']) for q in ('within','loro')}
    axis=m['motion']['Overall']['gt_high_freq_fraction']; gain=m['hardware']['Overall']['gain_variance_ratio']; d=m[pipes[3]]['Overall']['snr_db']-m[pipes[2]]['Overall']['snr_db']
    lines+=['## 7. 建议与局限','',
            f'- 公共增益方差比 {gain:.1%}；P3 相对 P2 的动态频带 SNR 差为 {d:+.2f} dB。不同清洗同时改变多项物理因素，不能把差异全部归于子载波平均。',
            f'- GT 速率有 {axis:.1%} 的去均值谱能量高于约 0.89 Hz；50 帧相关变化见同跨度表。这并不直接等于模型误差损失。',
            f"- 同房最高 Top-1 为 `{peak['within']}`，LORO 为 `{peak['loro']}`；只按这些正式/冒烟比较的范围解读。",
            '- 后续优先做 10 Hz 的 P1 增益分离包络及 P3 天线对 × 子载波（或分频带）× 有符号频率功率；用轻量共享时序编码器和训练折内通道门控。保留未滤噪声对照，不以 P4 带通后 SNR 单独选型。方向回归需固定坐标映射和跨人验证，不能以最大绝对相关代替。','']
    if smoke: lines += ['**本报告是冒烟材料，不能给出全量物理结论或 N=30 显著性判断。**','']
    return '\n'.join(lines)

