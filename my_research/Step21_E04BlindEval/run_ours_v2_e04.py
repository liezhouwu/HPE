"""Step 21 pre-registered candidate. Target CSI is opened only after source refit."""
import argparse
from itertools import product
import json
import sys
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from e04_io import (Access, ACTION, FRAMES, GEO, HELD, KEYS, LABEL, PERSON, ROOM, SOURCE, SOURCE_ROOMS,
                    SEEDS, VERSION, atomic, install_data_guard, load_prediction, output, prediction_path,
                    run_lock, save_npz, source_features, source_pose, target_features, write_json)

ARM='geo_proto_e2e'
TAG='ours_v2_E04'
C_GRID=(.003,.01,.03,.1,.3,1.)
THRESHOLD=5.


def geo_modules():
    sys.path.insert(0,str(GEO))
    import train, routing, losses
    sys.path.pop(0)
    if any(x.__file__ is None or GEO not in __import__('pathlib').Path(x.__file__).parents for x in (train,routing,losses)):
        raise ImportError('Wrong Step 20c-2 module')
    train.destination=output
    train.atomic=atomic
    return train,routing,losses


def physical(root):
    assert root.shape==(810,3) and np.isfinite(root).all()
    rooms,people,actions=ROOM[SOURCE],PERSON[SOURCE],ACTION[SOURCE]
    def mean_for(ids,x):
        centers={a:x[ids==a].mean(0) for a in np.unique(ids)}
        return np.stack([centers[a] for a in ids])
    room=mean_for(rooms,root); subject=mean_for(people,root); residual=root-subject
    main=mean_for(actions,residual)
    terms=np.stack([room-root.mean(0),subject-room,main,residual-main])
    flat=terms.transpose(2,0,1); cross=(flat@flat.transpose(0,2,1))/len(root)
    var=np.mean(terms**2,axis=1)
    np.testing.assert_allclose(cross,np.stack([np.diag(v) for v in var.T]),atol=1e-6,rtol=0)
    np.testing.assert_allclose(var.sum(0),root.var(0),atol=1e-6,rtol=0)
    ratio=var[2]/(var[0]+1e-8); locked=ratio<THRESHOLD
    return dict(threshold=THRESHOLD,ratio_xyz=ratio.tolist(),locked_xyz=locked.tolist(),
                x_only=locked.tolist()==[True,False,False],variance_mm2=dict(zip(('room','subject','action_main','spot'),var.tolist())))


def fit_linear(x,y,c):
    mu=x.mean(0); sd=x.std(0).clip(min=1e-6)
    model=LogisticRegression(C=c,solver='lbfgs',max_iter=1000,random_state=42).fit((x-mu)/sd,y)
    np.testing.assert_array_equal(model.classes_,np.arange(27))
    return mu,sd,model.coef_,model.intercept_


def linear_predict(fit,x):
    mu,sd,w,b=fit
    return ((x-mu)/sd)@w.T+b


def calibrate(routing,cnn,tf,groups,locked):
    ce,cg,ct=routing.branch(cnn,groups); te,tg,tt=routing.branch(tf,groups)
    zc,zt=cnn/ct,tf/tt
    rel,alpha,g=min((round(routing.rel_error(a*zc+(1-a)*zt,w,groups),10),a,w)
                    for a,w in product(routing.ALPHAS,routing.GAMMAS))
    fused=alpha*zc+(1-alpha)*zt
    baseline=[]; shifts=[]
    for val,(root,offset,_,_),_,target in groups:
        p,conf=routing.confidence(fused[val]); baseline.append(root-target); shifts.append(conf[:,None]*(p@offset))
    baseline=np.concatenate(baseline); shifts=np.concatenate(shifts)
    grid=product(*[(0.,) if lock else routing.GAMMAS for lock in locked])
    scored=[(float(np.linalg.norm(baseline+q*shifts,axis=1).mean()),q) for q in grid]
    best=min(v for v,_ in scored)
    achieved,gamma=min((h for h in scored if h[0]<=best+.05+1e-12),key=lambda h:(-sum(h[1]),tuple(-q for q in h[1]),h[0]))
    return dict(cnn=dict(T=ct,gamma0=cg,oof_rel_mm=ce),tf=dict(T=tt,gamma0=tg,oof_rel_mm=te),
                alpha=alpha,gamma_rel=g,oof_rel_mm=rel,T_rel=1.,gamma_xyz=list(gamma),
                oof_root_l2_mm=achieved,root_grid_min_mm=best,root_tie_mm=.05),fused


def source_fit(access,device,geo):
    train,route,losses=geo; x,tf=source_features(access)
    gt=np.stack([source_pose(r,access)[FRAMES].astype(float)*1000 for r in SOURCE]); assert gt.shape==(810,50,17,3)
    phys=physical(gt[:,:,0].mean(1)); groups=[]; folds=[]
    for room in SOURCE_ROOMS:
        valid=ROOM[SOURCE]==room; rows=SOURCE[~valid]; val=SOURCE[valid]; y=gt[val]
        assert len(rows)==540 and len(val)==270 and not np.intersect1d(rows,val).size
        folds.append((room,rows,val,losses.geometry(gt,rows)))
        groups.append((val,route.prototypes(gt,rows,rows),(y[:,:,1:]-y[:,:,:1])/1000.,y[:,:,0].mean(1)))
    epochs=2 if access.smoke else train.EPOCHS; seeds=(42,) if access.smoke else SEEDS
    models=[]; details=[]; trials=[]
    for i,params in enumerate(train.GRID[ARM]):
        logits=np.full((810,27),np.nan); seconds=0.
        for room,rows,val,geom in folds:
            cp=access.out/'checkpoints'/TAG/f'oof_{i}_{room}.pt'
            fitted,t=train.fit(x,rows,geom,ARM,params,42,epochs,device,cp); seconds+=t
            logits[val]=train.logits(fitted,x[val]); del fitted
        assert np.isfinite(logits).all()
        err,g,T=route.branch(logits,groups)
        trials.append(((err,g,*params,T),params,logits)); details.append(dict(params=params,oof_rel_mm=err,seconds=seconds))
    _,params,cnn_oof=min(trials,key=lambda t:t[0]); tf_trials=[]
    for c in C_GRID:
        logits=np.full((810,27),np.nan)
        for _,rows,val,_ in folds: logits[val]=linear_predict(fit_linear(tf[rows],LABEL[rows],c),tf[val])
        assert np.isfinite(logits).all()
        err,g,T=route.branch(logits,groups,temps=(.5,1.,2.,3.)); tf_trials.append(((err,c,T,g),logits))
    tkey,tf_oof=min(tf_trials,key=lambda t:t[0]); c=tkey[1]
    cfg,oo_fused=calibrate(route,cnn_oof,tf_oof,groups,phys['locked_xyz'])
    cfg['cnn']['params']=list(params); cfg['tf']['C']=c
    geo_full=losses.geometry(gt,SOURCE); bank=route.prototypes(gt,SOURCE,SOURCE); linear=fit_linear(tf,LABEL[SOURCE],c)
    refit_seconds={}
    for seed in seeds:
        cp=access.out/'checkpoints'/TAG/f'refit_{seed}.pt'
        fitted,t=train.fit(x,SOURCE,geo_full,ARM,params,seed,epochs,device,cp)
        models.append(fitted); refit_seconds[str(seed)]=t
    save_npz(access.out/'checkpoints'/TAG/'source_calibration.npz',version=VERSION,mode=access.mode,source_keys=KEYS[SOURCE],
             root=bank[0],offsets=bank[1],const_rel_m=bank[2],rel_bank_m=bank[3],
             tf_mu=linear[0],tf_sd=linear[1],tf_weight=linear[2],tf_bias=linear[3],cnn_oof=cnn_oof,tf_oof=tf_oof,
             fused_oof=oo_fused,config=json.dumps(cfg,allow_nan=False),phys=json.dumps(phys,allow_nan=False))
    return models,linear,bank,cfg,dict(physical=phys,cnn_grid=details,tf_grid=[dict(C=k[1],oof_rel_mm=k[0]) for k,_ in tf_trials],
                                       refit_seconds=refit_seconds,epochs=epochs,seeds=seeds)


def infer(geo,access,models,linear,bank,cfg):
    train,route,_=geo; root,offset,const,relbank=bank
    delta_gamma=np.array(cfg['gamma_xyz']); alpha=cfg['alpha']; m=[]; tf=[]
    for x,t in target_features(access):
        m.append(np.stack([train.logits(net,x[None])[0] for net in models]))
        tf.append(linear_predict(linear,t[None])[0])
    raw=np.stack(m,axis=1); tf=np.stack(tf); assert raw.shape==(len(models),270,27) and tf.shape==(270,27)
    fused_members=alpha*raw/cfg['cnn']['T']+(1-alpha)*tf/cfg['tf']['T']
    def route_pose(z):
        rela=route.relative(z,const,relbank,cfg['gamma_rel'])*1000
        p,conf=route.confidence(z)
        return route.assemble(root+conf[:,None]*(p@offset)*delta_gamma,rela),route.assemble(root,rela)
    fused=fused_members.mean(0); pred,cr=route_pose(fused)
    sentinel=route.assemble(root,np.broadcast_to(const*1000.,(270,16,3)))
    return dict(pred=pred,const_sentinel=sentinel,const_root_fused_rel=cr,
                pred_members=np.stack([route_pose(z)[0] for z in fused_members]),
                held_cnn_members=raw,held_tf=tf,held_fused=fused,held_fused_members=fused_members)


def main():
    p=argparse.ArgumentParser(description=__doc__); mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true'); mode.add_argument('--full',action='store_true')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda'); args=p.parse_args()
    access=Access('smoke' if args.smoke else 'full'); install_data_guard(access)
    geo=geo_modules(); train,_,_=geo; torch=train.torch
    raw_model=train.model_for
    def checked(drop):
        model=raw_model(drop)
        if any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in model.modules()): raise ValueError('BatchNorm forbidden')
        return model
    train.model_for=checked; device=torch.device(args.device); train.configure(device)
    seeds=(42,) if access.smoke else SEEDS
    with run_lock(access.out,TAG),threadpool_limits(limits=1):
        dest=prediction_path(access,TAG)
        if dest.is_file(): load_prediction(access,TAG,seeds); print(f'{TAG}: verified completed prediction'); return
        start=perf_counter(); models,linear,bank,cfg,meta=source_fit(access,device,geo)
        if device.type=='cuda': torch.cuda.synchronize()
        assert all(not x[0].training for x in models)
        log=dict(tag=TAG,mode=access.mode,version=VERSION,device=args.device,source_clips=810,calibration=cfg,
                 source_wall_seconds=perf_counter()-start,**meta)
        write_json(access.out/'logs'/f'{TAG}_frozen.json',dict(log,status='source_frozen'))
        print(f'{TAG}: source frozen, locks={meta["physical"]["locked_xyz"]}, gamma={cfg["gamma_xyz"]}',flush=True)
        access.frozen(TAG); t=perf_counter(); pred=infer(geo,access,models,linear,bank,cfg)
        if device.type=='cuda': torch.cuda.synchronize()
        output_log=dict(log,status='completed',inference_wall_seconds=perf_counter()-t,wall_seconds=perf_counter()-start)
        write_json(access.out/'logs'/f'{TAG}.json',output_log)
        save_npz(dest,tag=TAG,version=VERSION,mode=access.mode,seeds=seeds,keys=KEYS[HELD],target_frames=FRAMES,
                 calibration=json.dumps(cfg,allow_nan=False),**pred)
        load_prediction(access,TAG,seeds); print(dest,flush=True)


if __name__=='__main__': main()
