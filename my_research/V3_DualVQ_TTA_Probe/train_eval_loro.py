"""Fixed-epoch source LORO training and separate, label-free target adaptations."""
import argparse
import sys
import time

import numpy as np
import torch

from model_dualvq_tta import DualVQ, bone_lengths, rec_loss, run_unlabeled_tta, supervised_loss
from protocol import (CACHE, GEMINI, KEYS, OUT, PYTHON, ROOMS, ROOM_ID, SUBJ_ID, atomic,
                      bounded, dump, historical, safe, split, text, validate)

FOUR = ('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')
STATES = ('zero_shot','tta','swap','permuted_tta','recording_frame_shuffle')
COMMAND = f'"{PYTHON.as_posix()}" -B -u V3_DualVQ_TTA_Probe/train_eval_loro.py --device cuda --seed 42 --epochs 40 --tta_steps 15 --tta_lr 2e-4'


def config():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=40); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tta_steps',type=int,default=15); p.add_argument('--tta_lr',type=float,default=2e-4)
    p.add_argument('--batch_size',type=int,default=16); p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--smoke',action='store_true'); p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.epochs < 1 or a.batch_size < 2 or a.tta_steps < 1 or a.tta_lr <= 0 or a.seed < 0:
        p.error('Need positive epochs/steps/lr, batch_size >= 2 and seed >= 0')
    return a


def require(ok, msg):
    if not ok: raise RuntimeError(msg)


def fit(x, gt, cfg, device, seed):
    # This function never receives held-room CSI or labels. Pose targets are in metres.
    torch.manual_seed(seed)
    model=DualVQ().to(device)
    y=torch.from_numpy(gt.astype(np.float32)/1000.)
    rel=y[:,:,1:]-y[:,:,:1]
    with torch.no_grad():
        model.rel_center.copy_(rel.mean((0,1)))
        model.root_center.copy_(y[:,:,0].mean((0,1)))
    bones=bone_lengths(y).mean((0,1)).to(device)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=5e-4,weight_decay=1e-4)
    epochs=2 if cfg.smoke else cfg.epochs
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    rng=torch.Generator().manual_seed(seed)
    return model,y,bones,opt,schedule,epochs,rng


def train(x, gt, rooms, cfg, device, seed, fold):
    model,y,bones,opt,schedule,epochs,rng=fit(x,gt,cfg,device,seed)
    room=torch.from_numpy(rooms)
    batch=min(cfg.batch_size,4) if cfg.smoke else cfg.batch_size
    logs=[]
    for ep in range(epochs):
        model.train()
        order=torch.randperm(len(x),generator=rng)
        if cfg.smoke: order=order[:2*batch]
        running=[]
        for idx in order.split(batch):
            xb=x[idx].to(device,dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            o=model(xb,ema=True)
            loss=supervised_loss(model,o,xb,y[idx].to(device),room[idx].to(device),bones)
            require(bool(torch.isfinite(loss)),f'{fold}: nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            running.append((loss.item(),o['sv'][3].item(),o['ev'][3].item(),len(idx)))
        loss,sp,env=np.average(np.array(running)[:,:3],axis=0,weights=np.array(running)[:,3])
        logs.append(dict(epoch=ep+1,batches=len(running),clips_seen=sum(z[3] for z in running),loss=loss,
                         semantic_perplexity=sp,environment_perplexity=env))
        schedule.step()
        print(f'{fold} epoch {ep+1}/{epochs} loss={loss:.5f}',flush=True)
    return model.eval(),logs


@torch.no_grad()
def latents(model,x,device,batch):
    parts=[[],[]]
    for xb in x.split(batch):
        _,_,sv,ev=model.encode(xb.to(device,dtype=torch.float32))
        parts[0].append(sv[0]);parts[1].append(ev[0])
    return tuple(torch.cat(z) for z in parts)


@torch.no_grad()
def infer(model,x,device,batch):
    qs,qe=latents(model,x,device,batch)
    xyz=torch.cat([model.pose(s)[2] for s in qs.split(batch)])
    return xyz.cpu().numpy()*1000.,qs,qe


@torch.no_grad()
def swap_probe(model,x,qs,qe,device,batch,seed):
    # A seeded cyclic derangement on a randomly ordered cohort preserves its code histogram.
    rng=np.random.default_rng(seed); order=rng.permutation(len(x)); swap=np.empty_like(order)
    swap[order]=np.roll(order,1)
    other=qe[torch.from_numpy(swap).to(device)]
    original=changed=delta=0.
    swapped=[]
    for sem,env,sub,xb in zip(qs.split(batch),qe.split(batch),other.split(batch),x.split(batch)):
        xb=xb.to(device,dtype=torch.float32)
        normal=model.decode(sem,env)
        control=model.decode(sem,sub)
        delta=max(delta,float((control['xyz']-normal['xyz']).abs().max().item()*1000.))
        swapped.append(control['xyz'])
        original+=rec_loss(normal['rec'],xb).item()*len(xb)
        changed+=rec_loss(control['rec'],xb).item()*len(xb)
    require(delta<1e-6,'Environment code affected pose')
    swapped=torch.cat(swapped)
    original/=len(x); changed/=len(x)
    return swapped.cpu().numpy()*1000.,dict(max_pose_delta_mm=delta,rec_loss=original,swapped_rec_loss=changed,
             delta_rec_loss=changed-original,rec_loss_increased=changed>original,changed_environment_vector_fraction=
             float((other!=qe).any(-1).float().mean().item()),distinct_environment_vectors=int(qe.unique(dim=0).shape[0]))


def permute_csi(x,seed):
    rng=np.random.default_rng(seed); scrambled=torch.empty_like(x)
    for i in range(len(x)):
        tt=torch.from_numpy(rng.permutation(50)); ff=torch.from_numpy(rng.permutation(114))
        scrambled[i]=x[i].index_select(0,tt).index_select(-1,ff)
    return scrambled


def shuffle_frames(p,seed):
    rng=np.random.default_rng(seed)
    return np.stack([clip[rng.permutation(50)] for clip in p])


def changes(source,after):
    before=source.state_dict()
    deltas={name:float((val.detach().float()-before[name].detach().float()).abs().max().item())
            for name,val in after.state_dict().items()}
    prefixes=('rel_head.','root_head.','rec_decoder.','sem.','env.','sem_room.','env_room.')
    fixed=max(v for name,v in deltas.items() if name.startswith(prefixes) or not name.endswith('embedding') and name.startswith(('ce.','cs.')) or name in ('root_center','rel_center'))
    return dict(frozen_max_abs_delta=fixed,encoder_max_abs_delta=max(v for k,v in deltas.items() if k.startswith('encoder.')),
                environment_embedding_max_abs_delta=deltas['ce.embedding'],semantic_embedding_max_abs_delta=deltas['cs.embedding'])


def score(h,p,gt,rows):
    a=h.metric_arrays(p,gt)
    def dynamic(x):
        r=(x[:,:,1:]-x[:,:,:1]).reshape(len(x),50,48).astype(float)
        return r-r.mean(1,keepdims=True)
    v,y=dynamic(p),dynamic(gt)
    den=np.linalg.norm(v,axis=-1)*np.linalg.norm(y,axis=-1)
    cos=np.divide((v*y).sum(-1),den,out=np.zeros_like(den),where=den>1e-12).mean(1)
    def metric(mask):
        return dict(**{k:float(a[k][mask].mean()) for k in FOUR},
                    root_rmse_xyz_mm=np.sqrt(a['root_mse_xyz_mm2'][mask].mean(0)).tolist(),
                    signed_root_x_bias_mm=float((p[mask,:,0,0]-gt[mask,:,0,0]).mean()),dynamic_cosine=float(cos[mask].mean()))
    return dict(overall=metric(slice(None)),by_room={r:metric(KEYS[rows,0]==r) for r in ROOMS},
                by_subject={s:metric(KEYS[rows,1]==s) for s in np.unique(KEYS[rows,1])})


def paired(scores):
    subjects=sorted(scores['tta']['by_subject'])
    require(len(subjects)==30,'Formal paired cohort must contain 30 subjects')
    signs=np.random.default_rng(42).choice((-1.,1.),size=(10000,30))
    result=[]
    for ref in ('zero_shot','ours_v2','const_sentinel'):
        for endpoint in (*FOUR,'dynamic_cosine'):
            d=np.array([scores['tta']['by_subject'][s][endpoint]-scores[ref]['by_subject'][s][endpoint] for s in subjects])
            obs=float(d.mean()); null=signs@d/len(d)
            n=int(np.count_nonzero(np.abs(null)>=abs(obs)-1e-12))
            result.append(dict(left='tta',right=ref,metric=endpoint,mean_delta=obs,p_two_sided=(n+1)/10001,
                               wins=int((d>0).sum() if endpoint=='dynamic_cosine' else (d<0).sum()),subjects=30))
    return result


def render(s):
    lines=['# MM-Fi P3 V3-H1 · Dual-VQ / 无标签 TTA','',
           '**2 epoch 冒烟：仅检查执行链路，不是正式模型或有效性结论。**' if s['smoke'] else '正式 E01–E03 三折 LORO；固定 epoch，无目标 GT 选模。',
           f"设备：{s['device']}；总参数：{s['parameters']:,}；评估录像：{s['evaluated_clips']}；耗时：{s['elapsed_s']:.1f} s。",'',
           '## 指标（单位 mm，动态 cosine 除外）','',
           '| 状态 | 分组 | Abs | Root | Rel | PA | Root RMSE XYZ | X 偏差 | 动态 cosine |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for state,arm in s['scores'].items():
        for name,m in {'overall':arm['overall'],**arm['by_room']}.items():
            four=' | '.join(f'{m[k]:.3f}' for k in FOUR)
            xyz=' / '.join(f'{x:.3f}' for x in m['root_rmse_xyz_mm'])
            lines.append(f"| {state} | {name} | {four} | {xyz} | {m['signed_root_x_bias_mm']:+.3f} | {m['dynamic_cosine']:+.5f} |")
    lines+=['','Swap 在正常 TTA 模型上测试；只交换环境 VQ 编码。重建误差未上升时据实报告，不判定环境解耦已成功。',
            'Permuted-TTA 从同一源模型、同一批次种子出发，以逐录像独立的帧/频率乱序 CSI 适配；推理恢复使用原始 CSI。',
            '动态帧序对照打乱 TTA 姿态预测，不改 GT。TTA 在留出房全体无标签 CSI 池上进行（冒烟仅子集），每步重建损失与两码本 perplexity 见 JSON。','',
            '| 房间 | Swap pose Δmax mm | 重建损失 原→换 | 环境码变更比例 |','|---|---:|---:|---:|']
    for room,z in s['folds'].items():
        a=z['swap'];lines.append(f"| {room} | {a['max_pose_delta_mm']:.3g} | {a['rec_loss']:.6f} → {a['swapped_rec_loss']:.6f} | {a['changed_environment_vector_fraction']:.1%} |")
    if s['statistics'] is not None:
        lines+=['','## N=30 受试者配对检验','', '双侧 Monte Carlo 符号翻转 10,000 次，seed=42，add-one p，未作多重校正。历史臂从实际 OOF 张量重算，未将总体值复制给个体。','',
                '| 对照 | 指标 | TTA − 对照 | 胜数 | p |','|---|---|---:|---:|---:|']
        for r in s['statistics']:lines.append(f"| {r['right']} | {r['metric']} | {r['mean_delta']:+.5f} | {r['wins']}/30 | {r['p_two_sided']:.6f} |")
    else: lines+=['','冒烟不计算 N=30 推断统计；正式全量模式才对齐重建的历史逐人 OOF。']
    lines+=['','## 正式 GPU 命令（从 gemini 执行）','','```cmd',COMMAND,'```']
    return '\n'.join(lines)+'\n'


def run(cfg):
    start=time.monotonic()
    device=torch.device(cfg.device)
    if device.type=='cuda': require(torch.cuda.is_available(),'CUDA unavailable; check the specified pytorch environment')
    torch.set_num_threads(2)
    with np.load(safe(CACHE),allow_pickle=False) as z:
        validate(z); x=torch.from_numpy(z['csi']); gt=z['gt_xyz']
    path=OUT/'smoke' if cfg.smoke else OUT
    require(path.resolve()==path,'Redirected run directory')
    path.mkdir(exist_ok=True)
    batch=min(cfg.batch_size,4) if cfg.smoke else cfg.batch_size
    tta_steps=min(cfg.tta_steps,3) if cfg.smoke else cfg.tta_steps
    h=historical(GEMINI/'UnifiedDualHeadRouter'/'eval_harness.py','v3_h1_eval')
    all_pred={k:[] for k in STATES}; seen=[]; folds={}
    for i,room in enumerate(ROOMS):
        tr,va=split(ROOM_ID,SUBJ_ID,i)
        if cfg.smoke: va=va.reshape(10,27)[:,[0,13]].ravel()
        model,logs=train(x[tr],gt[tr],ROOM_ID[tr],cfg,device,cfg.seed+i,room)
        nparams=sum(p.numel() for p in model.parameters())
        require(500_000<=nparams<=1_200_000,f'Unexpected model size {nparams}')
        target=x[va]
        p0,_,_=infer(model,target,device,batch)
        kw=dict(steps=tta_steps,lr=cfg.tta_lr,batch_size=batch,seed=cfg.seed+100+i)
        adapted,tlog=run_unlabeled_tta(model,target,**kw)
        noise,nlog=run_unlabeled_tta(model,permute_csi(target,cfg.seed+200+i),**kw)
        diag,noise_diag=changes(model,adapted),changes(model,noise)
        for check in (diag,noise_diag):
            require(check['frozen_max_abs_delta']==0 and check['encoder_max_abs_delta']>0 and check['environment_embedding_max_abs_delta']>0,
                    f'{room}: invalid TTA update {check}')
        p1,qs,qe=infer(adapted,target,device,batch)
        p2,swap=swap_probe(adapted,target,qs,qe,device,batch,cfg.seed+300+i)
        require(np.max(np.abs(p1-p2))<1e-6,'Swap must preserve the same semantic pose')
        p3,_,_=infer(noise,target,device,batch)
        for arm,p in zip(STATES,(p0,p1,p2,p3,shuffle_frames(p1,cfg.seed+400+i))):
            require(p.shape==(len(va),50,17,3) and np.isfinite(p).all(),f'{arm}: bad prediction')
            all_pred[arm].append(p)
        seen.extend(va.tolist())
        folds[room]=dict(source_clips=len(tr),held_eval_clips=len(va),train_subject_ids=np.unique(SUBJ_ID[tr]).tolist(),
                         held_subject_ids=np.unique(SUBJ_ID[va]).tolist(),training=logs,tta=tlog,permuted_tta=nlog,
                         normal_update=diag,permuted_update=noise_diag,swap=swap)
        atomic(path/f'{room}_source.pt',lambda f:torch.save({'state_dict':model.state_dict(),'room':room,'seed':cfg.seed+i},f))
        print(f'{room} evaluated {len(va)} clips; swap delta pose={swap["max_pose_delta_mm"]:.3g} mm; delta rec={swap["delta_rec_loss"]:+.6f}',flush=True)
    rows=np.array(seen); expect=60 if cfg.smoke else 810
    require(len(np.unique(rows))==len(rows)==expect,'OOF coverage mismatch')
    if not cfg.smoke: np.testing.assert_array_equal(rows,np.arange(810))
    predictions={k:np.concatenate(p) for k,p in all_pred.items()}
    stats=None
    if not cfg.smoke:
        old=historical(GEMINI/'FewShotRoomAnchorCalib'/'run_room_anchor_calib.py','v3_h1_frozen_reference')
        y, refs, settings, _=old.reconstruction()
        np.testing.assert_array_equal(KEYS,old.KEYS)
        np.testing.assert_allclose(gt,y,atol=.001,rtol=0)
        old.check_zero(h,y,refs,settings)
        predictions.update(refs)
    scores={k:score(h,p,gt[rows],rows) for k,p in predictions.items()}
    if not cfg.smoke: stats=paired(scores)
    result=dict(smoke=cfg.smoke,device=cfg.device,seed=cfg.seed,epochs=2 if cfg.smoke else cfg.epochs,tta_steps=tta_steps,tta_lr=cfg.tta_lr,
                parameters=nparams,evaluated_clips=len(rows),scores=scores,folds=folds,statistics=stats,elapsed_s=time.monotonic()-start)
    atomic(path/'predictions.npz',lambda f:np.savez_compressed(f,rows=rows,keys=KEYS[rows],**{k:predictions[k] for k in STATES}))
    dump(path/'summary.json',result);text(path/'report.md',render(result))
    print(f'Completed: {path / "summary.json"}',flush=True)
    print(f'Formal GPU command (not executed):\n{COMMAND}',flush=True)


if __name__=='__main__':
    a=config()
    if a.smoke and not a.worker:
        raise SystemExit(bounded('train_eval_loro.py',[*sys.argv[1:],'--worker']))
    run(a)
