"""Closed, clip-random P1-like diagnostic using the existing MetaFi++ MMFi port."""
from math import ceil
import sys
from time import perf_counter
import numpy as np
from config import BENCH,SEED,safe
from evaluation import METRICS,core_metrics,subject_average
from physics import median


def split(people):
    rng=np.random.default_rng(SEED); donors=rng.permutation(np.unique(people))
    extra=int(round(.2*len(people)))-5*len(donors); valid=[]
    for i,p in enumerate(donors):
        v=np.flatnonzero(people==p)
        if len(v)!=27: raise ValueError('Expected one recording per action')
        valid.extend(rng.permutation(v)[:5+(i<extra)])
    te=np.sort(valid); tr=np.setdiff1d(np.arange(len(people)),te)
    return tr,te


def paired_rank_tests(metrics,people):
    ids=np.unique(people); signs=np.random.default_rng(SEED).choice([-1.,1.],(10000,len(ids))); out=[]
    for right in ('const_sentinel','subject_train_mean_EB','action_static','room_static','room_action_static','clip_label_shuffle'):
        if right not in metrics: continue
        d=metrics['MetaFi++']-metrics[right]
        for i,k in enumerate(METRICS):
            a=np.array([d[people==s,i].mean() for s in ids]); obs=float(a.mean())
            p=(1+int(np.count_nonzero(np.abs(signs@a/len(a))>=abs(obs)-1e-12)))/10001
            out.append(dict(family='rung3_MetaFi++',left='MetaFi++',right=right,metric=k,delta_mm=obs,n=len(ids),wins=int((a<0).sum()),p=p))
    running=0.
    for i,row in enumerate(sorted(out,key=lambda x:x['p'])):
        running=max(running,min(1.,row['p']*(len(out)-i))); row['holm_p']=running
    return out


def room_baselines(gt,rooms,actions,tr,te,const):
    room_bank={}; room_action_bank={}
    for r in np.unique(rooms[tr]):
        local=tr[rooms[tr]==r]; room_bank[r]=median(gt[local].reshape(-1,17,3))
        for a in np.unique(actions[local]):
            room_action_bank[r,a]=median(gt[local[actions[local]==a]].reshape(-1,17,3))
    center=lambda bank:np.stack([np.broadcast_to(p,(50,17,3)) for p in bank])
    return dict(room_static=center([room_bank.get(r,const) for r in rooms[te]]),room_action_static=center([
        room_action_bank.get((r,a),room_bank.get(r,const)) for r,a in zip(rooms[te],actions[te])]))


def run(records,gt,rooms,people,actions,harness,device,smoke,output,split_ids,packs,*,arms="both",bench_one_epoch=False):
    import torch
    torch.set_num_threads(1)
    if device.startswith('cuda') and not torch.cuda.is_available(): raise ValueError('CUDA unavailable')
    path=safe(BENCH/'MetaFi++/my_work'); sys.path.insert(0,str(path))
    try: from models.mynetwork import posenet,weights_init
    finally: sys.path.pop(0)
    tr,te=split_ids; train_x,te_x=packs
    true=gt[te]; source=gt[tr]; rel=source-source[...,:1,:]; shared_rel=median(rel.reshape(-1,17,3));
    center=median(source[:,:,0,:].reshape(-1,3)); const=center+shared_rel
    preds={'const_sentinel':np.broadcast_to(const,true.shape).copy()}
    by_action={a:median(gt[tr[actions[tr]==a]].reshape(-1,17,3)) for a in np.unique(actions[tr])}
    preds['action_static']=np.stack([np.broadcast_to(by_action.get(a,const),(50,17,3)) for a in actions[te]])
    preds.update(room_baselines(gt,rooms,actions,tr,te,const))
    # Room prior uses training people other than this query person; adaptation
    # uses only the query person's training clips, never their reserved clips.
    by_person={}; yy=gt[:,:,0].mean(1); tr_people=people[tr]; ssd=np.stack([((yy[tr[tr_people==p]]-yy[tr[tr_people==p]].mean(0))**2).sum(0) for p in np.unique(tr_people)])
    v=ssd.sum(0)/(len(tr)-len(ssd));
    for p in np.unique(people[te]):
        local=tr[tr_people==p]; room=rooms[local[0]]; other=tr[(rooms[tr]==room)&(tr_people!=p)];
        prior=np.stack([yy[other[people[other]==s]].mean(0) for s in np.unique(people[other])]).mean(0)
        d=yy[local].mean(0)-prior; root=prior+np.maximum(0,1-(v/len(local))/(d**2+1e-12))*d
        motion=gt[local]-gt[local,:,:1]; by_person[p]=root+median(motion.reshape(-1,17,3))
    preds['subject_train_mean_EB']=np.stack([np.broadcast_to(by_person[p],(50,17,3)) for p in people[te]])
    # Both neural arms train on the same CSI, with the control permuting whole
    # pose sequences among training clips of the same person. This preserves a
    # person/room mean and labeled marginals but breaks CSI–trajectory pairing.
    shuffle=np.arange(len(records)); rng=np.random.default_rng([SEED,9]);
    for p in np.unique(tr_people):
        idx=tr[tr_people==p]; shuffle[idx]=rng.permutation(idx)
    flat_x=torch.from_numpy(train_x.reshape(-1,3,114,10)); test=torch.from_numpy(te_x.reshape(-1,3,114,10));
    batch_size=32; lr=.001
    timing={}; epochs=1 if bench_one_epoch else 2 if smoke else 30; batches=3 if smoke else ceil(len(flat_x)/batch_size)
    n_val_batches=ceil(len(test)/batch_size)
    def vector(pred):
        if not np.isfinite(pred).all(): raise FloatingPointError('Nonfinite pose predictions')
        z=harness.metric_arrays(pred,true); return np.column_stack([*[z[k] for k in METRICS],z['root_mse_xyz_mm2']])
    def z_diagnostic(pred):
        z=pred[:,:,0,2]; g=true[:,:,0,2]; rmse=lambda e:float(np.sqrt(np.mean(np.square(e))))
        return dict(pred_mean_mm=float(z.mean()),pred_sd_mm=float(z.std()),gt_mean_mm=float(g.mean()),gt_sd_mm=float(g.std()),
                    pred_rmse_mm=rmse(z-g),zero_rmse_mm=rmse(g))
    bn=0
    arm_targets=[('MetaFi++',tr)]
    if arms=='both': arm_targets.append(('clip_label_shuffle',shuffle[tr]))
    for arm,target in arm_targets:
        torch.manual_seed(SEED)
        model=posenet().to(device); model.apply(weights_init)
        # Preserve the author architecture. Its ChannelTransformer already
        # has an original attention InstanceNorm2d; add no input norm layer.
        native_in=sum(isinstance(m,torch.nn.modules.instancenorm._InstanceNorm) for m in model.modules())
        bn=sum(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
        opt=torch.optim.SGD(model.parameters(),lr=lr,momentum=.9); amp=device.startswith('cuda')
        scaler=torch.amp.GradScaler('cuda',enabled=amp)
        y=torch.from_numpy(np.stack([records[i]['train_gt'] for i in target]).reshape(-1,17,3))
        history=[]
        for ep in range(epochs):
            start=perf_counter(); model.train(); loss_sum=torch.zeros((),device=device); n=0
            for g in opt.param_groups: g['lr']=lr*(1-ep/epochs)
            rng=torch.Generator().manual_seed(SEED+ep)
            for ids in torch.randperm(len(y),generator=rng)[:batches*batch_size].split(batch_size):
                a=flat_x[ids].to(device); b=y[ids].to(device); opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16,enabled=amp): pred=model(a[:,None])[0]; loss=(pred.float()-b).square().mean()
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                loss_sum+=loss.detach()*len(ids); n+=len(ids)
            train_loss=float(loss_sum)/n
            if not np.isfinite(train_loss): raise FloatingPointError(f'{arm} nonfinite train loss')
            train_s=perf_counter()-start
            model.eval(); pred=[]; start=perf_counter()
            with torch.inference_mode():
                for a in test.split(batch_size):
                    with torch.autocast('cuda',dtype=torch.float16,enabled=amp): z=model(a.to(device)[:,None])[0]
                    pred.append(z.float().cpu().numpy())
            pred_mm=np.concatenate(pred).astype(np.float64).reshape(true.shape)*1000.
            infer_s=perf_counter()-start
            val_abs,val_root,val_rel,*_=subject_average(vector(pred_mm),people[te]); val_s=perf_counter()-start
            epn=ep+1
            history.append(dict(epoch=epn,train_loss=train_loss,val_abs=val_abs,val_root=val_root,val_rel=val_rel,
                                lr=opt.param_groups[0]['lr'],train_seconds=train_s,val_seconds=val_s,val_inference_seconds=infer_s))
            if epn==1 or epn%5==0 or epn==epochs:
                print(f'{arm}: epoch {epn}/{epochs}, train_loss={train_loss:.6f} m^2, val_abs={val_abs:.3f}, val_root={val_root:.3f}, val_rel={val_rel:.3f} mm; train={train_s:.2f}s val={val_s:.2f}s',flush=True)
        preds[arm]=pred_mm
        timing[arm]=dict(epoch_log=history,z_diagnostic=z_diagnostic(pred_mm))
        if not smoke and not bench_one_epoch:
            torch.save({'model':model.state_dict(),'train_keys':[records[i]['key'] for i in tr],'seed':SEED,'epochs':epochs},output/f'{arm}.pt')
        del model,opt
    val={k:vector(v) for k,v in preds.items()}; ref=val['const_sentinel']; out=[]
    for room in ('all',*np.unique(rooms[te])):
        m=np.ones(len(te),bool) if room=='all' else rooms[te]==room
        b=subject_average(ref[m],people[te][m]);
        for k,v in val.items(): out.append(dict(method=k,scope=room,reference_r2='const_sentinel_training_geometric_median',n_clips=int(m.sum()),**core_metrics(subject_average(v[m],people[te][m]),b[4:])))
    return dict(metrics=out,stats=[] if smoke or bench_one_epoch else paired_rank_tests(val,people[te]),epochs=epochs,
                arms=arms,bench_one_epoch=bench_one_epoch,batches_per_epoch=batches,batch_norm_layers=bn,native_attention_instance_norm_layers=native_in,
                train_clips=len(tr),test_clips=len(te),train_keys=[records[i]['key'] for i in tr],test_keys=[records[i]['key'] for i in te],
                timing=timing,device=device,frame_schedule='64 stratified training; fixed 50 evaluation',uses_original_bn=True,
                batch_size=batch_size,val_batches_per_epoch=n_val_batches,base_lr=lr,target_units='m',validation='monitor only; fixed epochs; no model selection',
                amp_pack_bytes=sum(x.nbytes for x in packs),amp_pack_dtype='float32',
                optimizer='SGD(momentum=0.9)',loss='mse_m2',lr_schedule='linear',
                init='historical weights_init (Conv2d Xavier normal; BN affine 1/0)',
                precision='float16 AMP' if device.startswith('cuda') else 'float32')
