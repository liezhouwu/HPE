"""Markdown results, with smoke and formal evidence explicitly distinguished."""
from guard_and_io import ROOMS,METRICS


def fmt(v):
    if v is None:return '—'
    if isinstance(v,(tuple,list)):return ' / '.join(fmt(x) for x in v)
    return f'{v:.4f}' if isinstance(v,float) else str(v)


def table(cols,rows):
    def line(xs): return '| '+' | '.join(fmt(v) for v in xs)+' |'
    return [line(cols),line(['---']*len(cols)),*[line(x) for x in rows],'']


def render(s):
    t=s['timing']; score=s['scores']; modes=['Overall',*ROOMS]
    out=['# V4 Stage 2B 清洗复数时频原型审计','',f"**{s['mode']}**：{s['subjects']} 人 / {s['recordings']} 段，{s['device']}，{s['epochs']} epoch / fit，总耗时 {t['wall_seconds']:.2f}s。模型参数 {s['parameters']:,}。",'']
    if s['mode']=='smoke':
        out += ['**仅冒烟，不作 Go/No-Go 判定。** 每房 2 人：同房为单支持人且无内层验证；Tier2 inductive 空池时回退到锚点原型；三种 Root 预算臂在冒烟同为 1 人。8 人池隔离和 27 段分配另由单测覆盖。', '',f"剩余全量估计 {t['full_estimate']['total_seconds']:.1f}s，按训练步数、提取剩余段数与非训练阶段实测外推。",'']
    out+=['## 入口历史回放','']+table(['资产','观测（mm）','锚定参考（mm）','最大偏差（mm）'],[(k,v['observed'],v['reference'],v['max_delta_mm']) for k,v in s['replay'].items()])
    out+=['训练只用当前折估计标准化与姿态原型；Rel 始终为 27 个骨盆归零原型的凸组合。新训练采用固定几何 loss 温度 1；预测温度与融合权重使用内层验证锁定。','',
          'Tier2 的软传播使用后验加权类均值（防池规模改变锚点权重），可选边缘均衡；Inductive 仅指排除当前查询人，不等同于完全无目标房无标签数据。','',
          '3×9 采用循环块 10 组，受试者各作 3 次支持、7 次查询；不同组查询集合必然重叠，组内严格不交。历史 243 段参照为 Probe F 的 Nyström GPR。','']
    def detail(names):
        return table(['臂','房间','Abs','Root','Rel','PA','Root RMSE XYZ','Top1 %','Top3 %','熵(nat)'],
          [(n,g,*(v.get(k) for k in (*METRICS,'root_rmse_xyz_mm')),None if 'top1' not in v else 100*v['top1'],None if 'top3' not in v else 100*v['top3'],v.get('entropy')) for n in names for g in modes for v in [score[n]['overall'] if g=='Overall' else score[n]['rooms'][g]]])
    for title,names in [('Module 1 零样本',[n for n in score if n.startswith('Z') and '/' not in n]),('Module 2 Oracle 与 Tier1/2',[n for n in score if n.startswith(('O','T')) and 'shuffle' not in n and 'NoBalance' not in n]+['Baseline_3D_EB','GPR_Gated_F3_1Subj']),('Module 3 等预算空间秩亏',[n for n in score if n.startswith(('R_','Upper_'))]+['Baseline_3D_EB']),('反作弊对照',[n for n in score if 'shuffle' in n or 'NoBalance' in n])]:
        out += [f'## {title}','']+detail(names)
    out+=['## 锚点安全性','']+table(['臂','指标','均值','中位数','SD','最坏','受试者','vs V2 最大恶化','受试者','vs EB 最大恶化','受试者'],[(n,k,v['mean'],v['median'],v['sd'],v['worst'],v['worst_id'],v['max_degradation_v2'],v['max_degradation_v2_id'],v['max_degradation_eb'],v['max_degradation_eb_id']) for n,r in s['safety'].items() for k,v in r.items()])
    out += ['## 配对符号翻转与 Holm','',f"N={s['subjects']}，seed=42，10,000 次双侧置换，逐族校正。",'']
    for f,rs in s['statistics'].items():
        out+=['### '+f,'']+table(['左','右','指标','差值','胜场','raw p','Holm p'],[(r['left'],r['right'],r['metric'],r['delta'],f"{r['wins']}/{r['n']}",r['p'],r['holm_p']) for r in rs])
    out+=['## 判定','', 'Tier 最差锚点爆炸的操作阈值：相对 EB 或 ours_v2 单锚点 Abs 恶化 >10 mm。','']
    if s['mode']=='full': out+=table(['门槛','判定'],[(k,'Go' if v else 'No-Go') for k,v in s['decision'].items()])
    out+=['源域选参、空间支撑质心秩（>0.001 mm）及实测阶段耗时详见汇总 JSON。','',
          '```cmd',r'python -B -u V4_Stage2B_CleanComplexTF_ProtoAudit\run_stage2b.py --mode full --device cuda','```','']
    return '\n'.join(out)
