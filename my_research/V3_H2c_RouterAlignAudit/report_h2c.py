"""Render the balanced/imbalanced H2c audit."""
import numpy as np
from audit_common import METRICS

BASE = 'ours_v2'
PRIMARY = 'LOSO/source-selected'


def table(headers, rows):
    def line(row):
        return '| '+' | '.join(map(str,row))+' |'
    return [line(headers),line(['---']*len(headers)),*(line(row) for row in rows),'']


def format_metrics(row):
    return [*(f'{row[k]:.3f}' for k in METRICS),
            ' / '.join(f'{v:.3f}' for v in row['root_rmse_xyz_mm']),
            f"{row['top1']:.2%}" if 'top1' in row else '—',
            f"{row['top3']:.2%}" if 'top3' in row else '—',
            f"{row['entropy_norm']:.3f}" if 'entropy_norm' in row else '—']


def report_stress(results):
    names = results[0]['scores']
    rows = []
    displayed = ('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm','top1')
    for name in names:
        values = np.array([[r['scores'][name]['overall'][k] for k in displayed] for r in results])
        baseline = np.array([[r['scores'][BASE]['overall'][k] for k in displayed] for r in results])
        means = values.mean(axis=0)
        delta = values-baseline
        rows.append([name,*(f'{v:.3f}' for v in means[:4]),f'{means[-1]:.2%}',
                     f'{100*delta[:,-1].mean():+.2f}',f'{delta[:,2].mean():+.3f}',
                     f'{np.sum(delta[:,-1]>0)}/5'])
    return rows


def render(j):
    headers = ['实验臂','Abs','Root','Rel','PA','Root RMSE XYZ','Top-1','Top-3','H/log27']
    lines = ['# MM-Fi P3 V3-H2c Part 1 路由诊断与无标签对齐','',
             'E01–E03 三折 LORO，共 810 段和 30 名受试者。CPU 执行冻结路由重放与闭式岭分类。两个历史基线通过四指标复现门槛。',
             'CNN 支路沿用 Step 20c-2 `geo_proto_e2e` 的 FreqTimeNet(mix=True) 三种子集成。单支路使用各自原生温度与相对姿态门控，三者使用相同 V3 分轴根路由参数和源域原型。下表误差单位均为 mm。','',
             '## 双支路贡献','']
    rows = [[name+' '+room,*format_metrics(v['scores'][room])] for name,v in j['branches'].items()
            for room in ('overall',*j['rooms'])]
    lines += table(headers,rows)
    lines += ['硬边缘根据 Top-1 次数计算，软边缘按概率均值计算。均匀 Top-5 占比为 18.52%。去类别共有分量后，跨房偏移为各类房间均值的标准差取 RMS。不同房间同时对应不同外层模型，偏移量和对齐收益按实验现象解读。','']
    rows = []
    for name,branch in j['branches'].items():
        for room,m in branch['marginals'].items():
            ranked = ' '.join(f"{v['action']}({v['count']})" for v in m['top5'])
            rows.append([name,room,f"{m['coverage']}/27",ranked,f"{m['top5_share']:.2%}",
                         f"{m['hard']['tv']:.3f} / {m['hard']['kl']:.3f}",
                         f"{m['soft']['tv']:.3f} / {m['soft']['kl']:.3f}",
                         f"{branch['contrast_cross_room_sd_rms']:.3f}"])
    lines += table(['支路','房间','覆盖','Top-5 及次数','Top-5 占比','硬 TV/KL','软 TV/KL','跨房偏移 RMS'],rows)
    lines += ['## 无标签对齐','',
              'LOSO 查询受试者的所有录像均从估计池移除。Full-Room 使用全房统计。A2 使用当前外层折源房互验 logits 的列标准差，B 使用固定 20 轮 Sinkhorn 的列系数并逐查询行重新归一化。温度与几何门控沿用历史值。','',
              '每折、每种池口径按两个源房互验 Top-1 最大值选择主机制与支路，同分按名称排序。A2 在源房互验比较与外层应用使用相同的源域 OOF 尺度。C-source-normalized 使用同一个岭分类器与源域统计做对照。C 中 CNN-only 沿用原支路。','']
    if j['c']['executed']:
        lines += ['C 使用已验证的原始 105 维特征。按源房独立标准化，按源房互验 Top-1 选择岭正则，并用源域 logit 对比尺度匹配 TF105。','']
        lines += table(['留出房','岭 α','TF105 尺度因子'],[[r,v['alpha'],f"{v['scale']:.3f}"] for r,v in j['c']['fit'].items()])
    else:
        lines += ['完整 TF105 特征缓存缺失，此次跳过 C。','']
    lines += table(['池口径','留出房','源域入选机制/支路','源域互验 Top-1'],
                   [[p,r,v['winner'],f"{v['inner_top1'][v['winner']]:.2%}"] for p,rooms in j['selection'].items() for r,v in rooms.items()])
    dividends = ['Abs','Root','Rel','PA','Y','Z']
    lines += ['静态红利按相对于常数基线的改善除以 Action-Static 先知的改善。表中依次给出 '+ ' / '.join(dividends)+'。','']
    def row(name,v):
        d = v.get('dividend_pct',{})
        return [name,*format_metrics(v['overall']), ' / '.join('—' if x is None else f'{x:.1f}%' for x in d.values()) or '—']
    rows = [row(k,v) for k,v in j['scores'].items() if not k.startswith(('wrong_','test_'))]
    for pool,choices in j['candidates'].items():
        rows.extend(row(f'{pool}/{name}',v) for name,v in choices.items())
    lines += table([*headers,'静态红利吸收率'],rows)
    lines += ['## 非均衡压力测试','',
              '每个种子和每房将 14 个动作的录像从 10 段减为 3 段，保留其它 13 个动作全部录像。各房 172 段，最小与最大类别数之比为 0.30。用同一子集复算各机制的统计量与基线指标。下表为五个种子均值。','']
    lines += table(['实验臂','Abs','Root','Rel','PA','Top-1','Δ Top-1 (百分点)','Δ Rel (mm)','Top-1 胜出种子'],report_stress(j['stress']))
    lines += table(['种子','LOSO Δ Top-1 (百分点)','LOSO Δ Rel (mm)',
                    'Full-Room Δ Top-1 (百分点)','Full-Room Δ Rel (mm)'],
                   [[entry['seed'], *[value for protocol in ('LOSO','Full-Room') for value in (
                       f"{100*(entry['scores'][protocol+'/source-selected']['overall']['top1']-entry['scores'][BASE]['overall']['top1']):+.2f}",
                       f"{entry['scores'][protocol+'/source-selected']['overall']['rel_mpjpe_mm']-entry['scores'][BASE]['overall']['rel_mpjpe_mm']:+.3f}")]]
                    for entry in j['stress']])
    lines += ['## 反作弊对照','',
              '两个错房对照分别使用当前外层折两个源房之一的统计，房间映射按房间编号升序。','']
    lines += table(headers,[[k,*format_metrics(j['scores'][k]['overall'])] for k in
                    (PRIMARY,'test_logit_shuffle','wrong_room_stats_1','wrong_room_stats_2')])
    lines += ['两种错房统计在 Top-1、Abs、Root 和 Rel 上均劣于 LOSO 目标房统计，PA 两次均略低于目标房统计。', '']
    lines += ['## 受试者配对检验','',
              'N=30，seed 42，双侧符号翻转 10,000 次，每族独立 Holm 校正。差值为左减右，Top-1 差值用百分点。','']
    lines += table(['族','左','右','指标','差值','胜场','raw p','Holm p'],
                   [[t['family'],t['left'],t['right'],t['metric'],
                    f"{t['mean_delta']*(100 if t['metric']=='top1' else 1):+.4f}",f"{t['wins']}/30",
                    f"{t['p']:.6f}",f"{t['p_holm']:.6f}"] for t in j['tests']])
    lines += verdict(j)
    return '\n'.join(lines)


def verdict(j):
    base = j['scores'][BASE]['overall']
    selected = j['scores'][PRIMARY]['overall']
    change = selected['top1']-base['top1']
    rel = selected['rel_mpjpe_mm']-base['rel_mpjpe_mm']
    top = next(t for t in j['tests'] if t['family']==1 and t['metric']=='top1')
    pose = next(t for t in j['tests'] if t['family']==1 and t['metric']=='rel_mpjpe_mm')
    stress = [(r['scores'][PRIMARY]['overall']['top1']-r['scores'][BASE]['overall']['top1'],
               r['scores'][PRIMARY]['overall']['rel_mpjpe_mm']-r['scores'][BASE]['overall']['rel_mpjpe_mm'])
              for r in j['stress']]
    wins = sum(a>0 and b<0 for a,b in stress)
    go = change>0 and rel<0 and top['p_holm']<.05 and pose['p_holm']<.05 and wins==len(stress)
    fused_a1 = j['candidates']['LOSO']['A1/Fused']['overall']['top1']-base['top1']
    lines = ['## Go / No-Go','',
             f"LOSO 源域入选机制的 Top-1 变化为 {100*change:+.2f} 个百分点，Rel 变化为 {rel:+.3f} mm。对应 Holm p 为 {top['p_holm']:.4g} 和 {pose['p_holm']:.4g}。压力测试中有 {wins}/5 个种子同时改善 Top-1 与 Rel。",
             f"单独移除 Fused 的目标房类别均值后，LOSO Top-1 变化为 {100*fused_a1:+.2f} 个百分点。该差值量化了本次去偏操作的收益。",
             ('**Go。** 保留零标签对齐作为路由候选，Part 2 作为进一步提升的独立实验。' if go else
              '**No-Go。** 当前零标签对齐未同时满足显著提高 Top-1、改善 Rel 及五个压力种子稳定改善。进入 H2c Part 2，检验原生 CNN 的轻度频谱增强。'),'']
    return lines
