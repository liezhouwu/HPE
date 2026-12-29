"""Run and aggregate the Step 20c-2 E01–E03 LORO ablation."""
import sys
sys.dont_write_bytecode = True

import argparse
from contextlib import contextmanager
import json
from time import perf_counter

import numpy as np
import torch

from losses import geometry
from protocol import (ARMS, KEYS, LABEL, OUT, ROOM, ROOMS, SEEDS, TARGET_FRAMES, VERSION,
                      atomic, c1_logits, destination, features, fold, ground_truth, history, write_json)
from routing import (ENDPOINTS, branch, classification, inner_groups, paired_holm_tests,
                     permutation, prototypes, route, sentinel, summarize)
from train import BATCH, EPOCHS, GRID, configure, fit, logits

REL = ('rel_mpjpe_mm','pa_mpjpe_mm')
ACTION_GROUPS = (('原低频/包络短板', ('A01','A09','A10','A14','A26')),
                 ('高几何混淆反噬监控', ('A02','A12','A16','A17','A18','A19')))
C1 = 'c1_freqtime_mix'
COMMAND = r'python -B -u GeoProtoFreqTime\run_step20c2.py --arm all --device cuda'


@contextmanager
def run_lock(directory):
    import msvcrt
    path = destination(directory/'run.lock')
    if not path.exists():
        try:
            atomic(path,lambda f:f.write(b'0'))
        except PermissionError:
            if not path.is_file(): raise
    with path.open('r+b') as f:
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as e:
            raise RuntimeError(f'Another run is active in {directory}') from e
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def read_pack(path,arm,room,epochs):
    _,_,src,held=fold(room)
    with np.load(destination(path),allow_pickle=False) as z:
        for k,v in dict(version=VERSION,arm=arm,room=room,epochs=epochs,smoke=epochs==2,source_keys=KEYS[src],
                        held_keys=KEYS[held],target_frames=TARGET_FRAMES,seeds=SEEDS).items():
            np.testing.assert_array_equal(z[k],v)
        oof,members=z['oof_cnn'],z['held_cnn_members']
        params=json.loads(z['training'].item())
        if tuple(params['params']) not in GRID[arm] or len(params['candidates'])!=4:
            raise ValueError(f'Invalid selection metadata: {path}')
        np.testing.assert_array_equal(members.mean(0),z['held_cnn_mean'])
    if oof.shape!=(540,27) or members.shape!=(3,270,27) or not all(np.isfinite(x).all() for x in (oof,members)):
        raise ValueError(f'Invalid logits: {path}')
    return oof,members,params


def train_fold(arm,room,x,gt,groups,directory,device,smoke):
    _,_,src,held=fold(room)
    epochs=2 if smoke else EPOCHS
    path=directory/'predictions'/f'{arm}_{room}.npz'
    log=directory/'logs'/f'{arm}_{room}.json'
    if destination(path).is_file():
        oof,members,training=read_pack(path,arm,room,epochs)
        write_json(log,dict(status='completed',room=room,arm=arm,epochs=epochs,smoke=smoke,training=training))
        print(f'Validated completed fold {arm}/{room}; skip training',flush=True)
        return
    start=perf_counter()
    ck=directory/'checkpoints'/arm/room
    source_rooms=np.unique(ROOM[src]); split=[]
    for r in source_rooms:
        local=ROOM[src]==r
        rows=src[local]
        split.append((r,rows,~local,geometry(gt,rows)))
    trials=[]
    for i,params in enumerate(GRID[arm]):
        z=np.full((540,27),np.nan)
        for r,rows,val,geo in split:
            if np.intersect1d(rows,held).size: raise ValueError('Held overlap')
            trained,_=fit(x,rows,geo,arm,params,42,epochs,device,ck/f'inner{i}_{r}_42.pt')
            z[val]=logits(trained,x[src[val]])
            del trained
        e,g,t=branch(z,groups)
        trials.append(((e,g,*params,t),z))
    (e,g,wd,drop,weight,t),oof=min(trials,key=lambda trial:trial[0])
    params=(wd,drop,weight)
    print(f'{arm}/{room} source-only pick: wd={wd:g} dropout={drop:g} lambda_pose={weight:g} inner_rel_mm={e:.4f}',flush=True)
    geo=geometry(gt,src); members=[]
    for seed in SEEDS:
        cp=ck/f'refit_{seed}.pt'
        if smoke and arm==ARMS[1] and seed==42 and not destination(cp).exists():
            fit(x,src,geo,arm,params,seed,epochs,device,cp,stop_after=1)
        trained,_=fit(x,src,geo,arm,params,seed,epochs,device,cp)
        members.append(logits(trained,x[held]))
        del trained
    members=np.stack(members)
    training=dict(params=params,selection=dict(inner_rel_mm=e,gamma0=g,T=t),
                  wall_seconds_this_invocation=perf_counter()-start,
                  candidates=[dict(inner_rel_mm=ee,gamma0=gg,wd=w,dropout=d,lambda_pose=l,T=tt)
                              for (ee,gg,w,d,l,tt),_ in trials])
    atomic(path,lambda f:np.savez_compressed(f,version=VERSION,arm=arm,room=room,epochs=epochs,smoke=smoke,
                 source_keys=KEYS[src],held_keys=KEYS[held],target_frames=TARGET_FRAMES,seeds=SEEDS,
                 training=json.dumps(training,allow_nan=False),oof_cnn=oof,held_cnn_members=members,
                 held_cnn_mean=members.mean(0)))
    read_pack(path,arm,room,epochs)
    write_json(log,dict(status='completed',room=room,arm=arm,epochs=epochs,smoke=smoke,training=training))


def classification_summary(records):
    """Aggregate cross predictions by actual room; keep each outer fold explicit."""
    results={}
    for part in ('source_oof','held_out'):
        joined={}; by_fold={}
        for r,(oof,held) in records.items():
            rows,entries=(fold(r)[2],oof) if part=='source_oof' else (fold(r)[3],held)
            by_fold[r]={}
            for name,z in entries.items():
                by_fold[r][name]={'overall':classification(z,LABEL[rows]),
                    **{k:classification(z[ROOM[rows]==k],LABEL[rows][ROOM[rows]==k]) for k in ROOMS if (ROOM[rows]==k).any()}}
                joined.setdefault(name,[]).append((rows,z))
        pooled={}
        for name,blocks in joined.items():
            rows=np.concatenate([a for a,_ in blocks]); z=np.concatenate([v for _,v in blocks])
            pooled[name]={'overall':classification(z,LABEL[rows]),
                          **{r:classification(z[ROOM[rows]==r],LABEL[rows][ROOM[rows]==r]) for r in ROOMS if (ROOM[rows]==r).any()}}
        if part=='source_oof':
            for name in ('cnn_seed43','cnn_seed44'):
                pooled[name]=None
                for row in by_fold.values(): row[name]=None
        results[part]=dict(pooled=pooled,by_outer_fold=by_fold)
    return results


def aggregate(directory,gt,tf,refs,contexts,rooms,check,smoke):
    epochs=2 if smoke else EPOCHS
    ready=[a for a in ARMS if all(destination(directory/'predictions'/f'{a}_{r}.npz').is_file() for r in rooms)]
    if not ready: raise RuntimeError('No complete arm')
    primary={}; fine={}; scores=dict(refs); pred_all={}; pairs=[]
    rows=np.concatenate([fold(r)[3] for r in rooms]); truth=gt[rows]; keys=KEYS[rows]
    for fine_mode,output,arms in ((False,primary,ready),(True,fine,[C1,*ready])):
        for a in arms:
            params={}; records={}; poses={}
            for r in rooms:
                oof,members,training=(*c1_logits(r),None) if a==C1 else read_pack(directory/'predictions'/f'{a}_{r}.npz',a,r,epochs)
                cfg,z_oof,z_held,pose=route(oof,members,*tf[r],*contexts[r],fine=fine_mode)
                if not fine_mode:
                    assert (cfg['cnn']['T'],cfg['cnn']['gamma0'],cfg['cnn']['inner_rel_mm'])==tuple(training['selection'][k] for k in ('T','gamma0','inner_rel_mm'))
                    atomic(directory/'predictions'/f'{a}_{r}_routed.npz',lambda f:np.savez_compressed(f,version=VERSION,arm=a,
                        room=r,epochs=epochs,smoke=smoke,held_keys=KEYS[fold(r)[3]],target_frames=TARGET_FRAMES,**pose))
                params[r]=dict(calibration=cfg,training=training)
                records[r]=(z_oof,z_held)
                for name,p in pose.items(): poses.setdefault(name,[]).append(p)
            score={k:summarize(np.concatenate(v),truth,keys)[0] for k,v in poses.items()}
            output[a]=dict(folds=params,classification=classification_summary(records),scores=score)
            if not fine_mode:
                pred_all[a]=poses['ours']
                for k,v in score.items(): scores[f'{k}_{a}']=v
                pairs.extend((f'const_root_cnn_rel_{a}',ref,REL) for ref in ('old_const_root_cnn_rel','c1_const_root_cnn_rel_freqtime_mix'))
                pairs.extend((f'ours_{a}',ref,ENDPOINTS) for ref in ('old_ours_frozen','c1_ours_freqtime_mix'))
    best=min(ready,key=lambda a:(np.mean([r['calibration']['fusion']['inner_rel_mm'] for r in primary[a]['folds'].values()]),ARMS.index(a)))
    perm=permutation(270); h=int(np.sum((perm+1)*np.arange(1,len(perm)+1)))
    pred_perm=np.concatenate([p[perm] for p in pred_all[best]])
    scores['ours_best_perm']=summarize(pred_perm,truth,keys)[0]
    atomic(directory/'predictions'/'ours_best_perm.npz',lambda f:np.savez_compressed(f,version=VERSION,arm=best,keys=keys,
           pred_abs=pred_perm,perm=perm,perm_hash=h,target_frames=TARGET_FRAMES,smoke=smoke))
    pairs.append((f'ours_{best}','ours_best_perm',ENDPOINTS))

    def tests(contrasts):
        if smoke: return []
        out=paired_holm_tests(scores,contrasts,seed=42,draws=10000)
        for row in out:
            left,right,k=row['left'],row['right'],row['metric']
            a,b=(scores[v]['by_subject'] for v in (left,right))
            assert set(a)==set(b)==set(KEYS[:,1]) and row['subjects']==30
            row['wins']=sum(a[s][k]<b[s][k] for s in a)
        return out

    # These contrasts describe the increment of the joint training recipe; its grid also changes.
    incremental={}
    if len(ready)==2:
        for name in ('const_root_cnn_rel','const_root_fused_rel','ours'):
            a,b=(scores[f'{name}_{arm}']['overall'] for arm in reversed(ARMS))
            incremental[name]={k:a[k]-b[k] for k in ENDPOINTS}
    actions={}
    for label,group in ACTION_GROUPS:
        actions[label]={}
        for a in group:
            actions[label][a]={}
            for model in (f'const_root_cnn_rel_{best}',f'ours_{best}'):
                actions[label][a][model]={ref:{k:scores[model]['by_action'][a][k]-refs[ref]['by_action'][a][k] for k in REL}
                    for ref in ('old_const_root_cnn_rel','c1_const_root_cnn_rel_freqtime_mix','old_ours_frozen')}
    data=dict(protocol=dict(version=VERSION,smoke=smoke,rooms=rooms,epochs=epochs,batch=BATCH,seeds=SEEDS,
              arms_completed=ready,target_frames=TARGET_FRAMES.tolist(),oof_note='Pooled OOF repeats clips across outer folds. Only seed 42 is trained in Inner-LORO.',
              best_rule='Minimum mean source Inner-LORO primary fused relative MPJPE',perm_hash={r:h for r in rooms}),
              sentinel=check,best_arm=best,scores=scores,primary=primary,fine_grid_diagnostic=fine,
              paired_tests=tests(pairs),primary_vs_v1_tests=tests([(f'ours_{best}','old_ours_frozen',ENDPOINTS)]),
              arm2_minus_arm1=incremental,actions=actions)
    write_json(directory/('smoke_E01.json' if smoke else 'step20c2_E01_E03.json'),data)
    return data


def report(result):
    p=result['protocol']; best=result['best_arm']; score=result['scores']
    lines=['# Step 20c-2: E01–E03 GeoProtoFreqTime','',
           f"正式完成臂：{', '.join(p['arms_completed'])}；仅按源域 Inner-LORO 选出的最佳臂：`{best}`。",
           '所有姿态误差单位 mm；差值为新方法减参照。双臂骨干相同；Arm 2 同时更改了候选正则网格，因此臂间差值不等于固定超参数下的纯损失效应。',
           '训练根损失的原型在 Y/Z 平面单独拟合，避免 X 通过联合几何中位数间接进入根监督。推理仍用原冻结三轴规则。',
           'Primary 保留 Step 20a 网格与 fit-only 外层原型。Fine-Grid 单独报告，不参与选臂。',
           'Source OOF 汇总按预测实例合并，相同录像在不同外折可重复；仅 seed 42 有 OOF，43/44 仅有 held-out 结果。','',
           '## Primary：总体与逐房间汇总','',
           '| 房间 | 方法 | Abs MPJPE | 骨盆 | Rel MPJPE | PA-MPJPE |','|---|---|---:|---:|---:|---:|']
    for r in ('overall',*ROOMS):
        for name,row in score.items():
            values=' | '.join(f'{row[r][k]:.3f}' for k in ENDPOINTS)
            lines.append(f'| {r} | {name} | {values} |')
    lines.extend(['','## Fine-Grid：仅诊断','', '| 方法 | 路由 | Abs MPJPE | 骨盆 | Rel MPJPE | PA-MPJPE |',
                  '|---|---|---:|---:|---:|---:|'])
    for a,res in result['fine_grid_diagnostic'].items():
        for name,row in res['scores'].items():
            lines.append(f'| {a} | {name} | '+' | '.join(f"{row['overall'][k]:.3f}" for k in ENDPOINTS)+' |')
    lines.extend(['','## Primary：分类与熵门控','',
                  '| 臂 | 口径 | 分支 | 房间 | Top-1 % | Top-3 % | Top-5 % | Macro F1 % | NLL | H/log 27 | Mean conf |',
                  '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for a,res in result['primary'].items():
        for part,entry in res['classification'].items():
            for name,by_room in entry['pooled'].items():
                if by_room is None: continue
                for r,v in by_room.items():
                    nums=[100*v[k] for k in ('top1','top3','top5','macro_f1')]+[v[k] for k in ('nll','entropy_norm','mean_conf')]
                    lines.append(f'| {a} | {part} | {name} | {r} | '+' | '.join(f'{n:.4f}' for n in nums)+' |')
    for label,key in (('联合 Holm 校正','paired_tests'),('最佳臂 vs v1：独立四端点 Holm 校正','primary_vs_v1_tests')):
        lines.extend(['',f'## {label}','','| 对比 | 端点 | Δ mm | 胜率 | Raw p | Holm p |','|---|---|---:|---:|---:|---:|'])
        for t in result[key]:
            lines.append(f"| {t['left']} vs {t['right']} | {t['metric']} | {t['mean_delta_mm']:+.3f} | {t['wins']}/30 | {t['p']:.5f} | {t['p_holm']:.5f} |")
    for tag,(label,actions) in zip(('A','B'),result['actions'].items()):
        lines.extend(['',f'## 表 {tag}：{label}','','| 动作 | 最佳臂分支 | 参照 | Δ Rel | Δ PA |','|---|---|---|---:|---:|'])
        for action,models in actions.items():
            for model,refs in models.items():
                for ref,v in refs.items():
                    lines.append(f'| {action} | {model} | {ref} | {v[REL[0]]:+.3f} | {v[REL[1]]:+.3f} |')
    lines.extend(['','逐折超参、逐动作与子集指标、三轴 RMSE：[JSON](step20c2_E01_E03.json)。',''])
    atomic(OUT/'README_step20c2.md',lambda f:f.write('\n'.join(lines).encode('utf-8')))
    print('Primary overall (abs / pelvis / relative / PA, mm):',flush=True)
    for key in ('old_ours_frozen','c1_ours_freqtime_mix',*(f'ours_{a}' for a in p['arms_completed']),'ours_best_perm'):
        print(key,' / '.join(f'{score[key]["overall"][k]:.3f}' for k in ENDPOINTS),flush=True)
    print(f'Best by source OOF: {best}',flush=True)


def timing(x,gt,device):
    if device.type!='cuda': raise ValueError('Timing requires CUDA')
    folder=OUT/'timing'; path=folder/'arm2_80epoch.json'; arm=ARMS[1]
    with run_lock(folder):
        if destination(path).is_file():
            data=json.loads(path.read_text(encoding='utf-8'))
            assert data['version']==VERSION and data['epochs']==EPOCHS and data['arm']==arm
        else:
            src=fold('E01')[2]
            _,seconds=fit(x,src,geometry(gt,src),arm,GRID[arm][0],42,EPOCHS,device,folder/'arm2_80epoch.pt')
            data=dict(version=VERSION,arm=arm,held='E01',recordings=len(src),epochs=EPOCHS,
                      t_one_seconds=seconds,estimated_seconds=42*seconds,gpu=torch.cuda.get_device_name(device))
            write_json(path,data)
        print(json.dumps(data,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm',choices=(*ARMS,'all'),default='all')
    ap.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--smoke',action='store_true',help='One E01 fold, two epochs; defaults to Arm 2')
    mode.add_argument('--timing',action='store_true',help='One 80-epoch CUDA timing run; no formal evaluation')
    a=ap.parse_args(); device=torch.device(a.device); configure(device)
    gt=ground_truth(); check=sentinel(gt); x=features()
    print('Step 20a constant sentinel:',*[f'{check[k]:.3f}' for k in ('abs_mpjpe_mm',*REL)],flush=True)
    if a.timing:
        timing(x,gt,device)
        return
    directory=OUT/'smoke' if a.smoke else OUT
    rooms=('E01',) if a.smoke else ROOMS
    arms=(ARMS[1],) if a.smoke and a.arm=='all' else ARMS if a.arm=='all' else (a.arm,)
    with run_lock(directory):
        tf,refs=history(); contexts={}
        for r in rooms:
            f,_,src,held=fold(r)
            contexts[r]=(inner_groups(gt,src,held),prototypes(gt,f,src))
            for arm in arms:
                train_fold(arm,r,x,gt,contexts[r][0],directory,device,a.smoke)
        result=aggregate(directory,gt,tf,refs,contexts,rooms,check,a.smoke)
        if a.smoke:
            tpath=destination(OUT/'timing'/'arm2_80epoch.json')
            if tpath.is_file():
                t=json.loads(tpath.read_text(encoding='utf-8'))
                print(f"t_one_seconds={t['t_one_seconds']:.3f}; estimated_seconds={t['estimated_seconds']:.3f}; cutoff=480",flush=True)
            print(f'Smoke PASS: E01, 2 epochs, checkpoint resume, Primary + Fine-Grid, JSON.\nFormal CMD (auto-resume):\n{COMMAND}',flush=True)
        else:
            report(result)


if __name__=='__main__':
    main()
