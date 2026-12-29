"""P2: fold-local unsupervised targets, source OOF calibration, held inference."""
import argparse
from dataclasses import dataclass
from itertools import product
import json
from time import perf_counter

import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from p2_io import (FRAMES,K,ROOMS,ROOM_ID,SUBJECT,VERSION,atomic,checked_rows,feature_inputs,fold,
                   ground_truth,mode_dir,posepath,read_json,run_lock,write_json)
from gt_manifold_cluster import Bank, cluster_source, cluster_variance, write_back
from p2_model import (C_GRID,EPOCHS,GRID,build,configure,fit_linear,fit_neural,linear_logits,
                      neural_logits,train_geometry)

TEMPS=(.5,1.,1.5,2.,3.)
ALPHAS=(0.,.25,.5,.75,1.)
GAMMAS=(0.,.2,.4,.6,.8,1.)


@dataclass(frozen=True)
class Inner:
    train: np.ndarray
    val: np.ndarray
    bank: Bank
    rel_gt: np.ndarray
    root_gt: np.ndarray
    geometry: tuple


def prepare_source(source_gt,room_ids,subject_ids):
    assert len(room_ids)==len(subject_ids)==len(source_gt)
    unique=np.unique(room_ids); assert len(unique)==2
    assert np.isin(room_ids,(0,1,2)).all() and ((subject_ids-1)//10==room_ids).all()
    assert np.all((subject_ids>=1)&(subject_ids<=30))
    code=cluster_source(source_gt); ids=code.ids; groups=[]
    for i in unique:
        tr=np.flatnonzero(room_ids==i); va=np.flatnonzero(room_ids!=i)
        bank=write_back(source_gt[tr],ids[tr]); v=source_gt[va]
        groups.append(Inner(tr,va,bank,v[:,:,1:]-v[:,:,:1],v[:,:,0].mean(1),
                           train_geometry(source_gt[tr],ids[tr],subject_ids[tr],bank)))
    phys=cluster_variance(source_gt[:,:,0].mean(1),room_ids,subject_ids,ids)
    return code,groups,phys


def confidence(z):
    p=softmax(z,axis=1)
    c=np.clip(1+(p*np.log(p+1e-12)).sum(1)/np.log(K),0,1)
    c[np.ptp(p,axis=1)==0]=0
    return p,c


def rel_components(z,bank):
    p,c=confidence(z); const=bank.const_rel[1:]
    delta=(p@bank.rel[:,1:].reshape(K,48)).reshape(-1,16,3)-const
    return const,c[:,None,None]*delta


def rel_curve(z,groups):
    errs=np.zeros(len(GAMMAS)); count=0
    for g in groups:
        c,d=rel_components(z[g.val],g.bank)
        diff=c-g.rel_gt
        for i,gamma in enumerate(GAMMAS):
            residual=diff+gamma*d[:,None]
            errs[i]+=np.sqrt(np.einsum('...i,...i->...',residual,residual)).sum()
        count+=len(g.val)*50*17
    return (errs/count).tolist()


def branch(z,groups,temps=TEMPS):
    return min((round(e,10),g,t) for t in temps for e,g in zip(rel_curve(z/t,groups),GAMMAS))


def calibrate(cnn,tf,groups,locked):
    ce,cg,ct=branch(cnn,groups); te,tg,tt=branch(tf,groups)
    co,to=cnn/ct,tf/tt
    e,a,g=min((round(e,10),a,g) for a in ALPHAS for e,g in zip(rel_curve(a*co+(1-a)*to,groups),GAMMAS))
    fused=a*co+(1-a)*to
    roots=[]; d=[]
    for group in groups:
        p,c=confidence(fused[group.val]); roots.append(group.bank.root-group.root_gt)
        d.append(c[:,None]*(p@group.bank.offsets))
    base=np.concatenate(roots); delta=np.concatenate(d)
    choices=product(*[(0.,) if lock else GAMMAS for lock in locked])
    curve=[(float(np.linalg.norm(base+np.array(q)*delta,axis=1).mean()),q) for q in choices]
    best=min(v for v,_ in curve)
    root_err,gamma=min((v,q) for v,q in curve if v<=best+.05+1e-12) if all(locked) else min(
        ((v,q) for v,q in curve if v<=best+.05+1e-12),key=lambda vq:(-sum(vq[1]),tuple(-i for i in vq[1]),vq[0]))
    cfg=dict(cnn=dict(T=ct,gamma0=cg,inner_rel_mm=ce),tf=dict(T=tt,gamma0=tg,inner_rel_mm=te),
             fusion=dict(alpha=a,gamma0=g,inner_rel_mm=e),root=dict(T_rel=1.,gamma_xyz=list(gamma),inner_root_l2_mm=root_err,
             strict_grid_min_mm=best,tie_tolerance_mm=.05))
    return cfg,co,to,fused


def pose_prediction(fused,bank,cfg):
    p,c=confidence(fused)
    const,delta=rel_components(fused,bank)
    rel=const+cfg['fusion']['gamma0']*delta
    xyz=bank.root+np.array(cfg['root']['gamma_xyz'])*c[:,None]*(p@bank.offsets)
    def assemble(root):
        native=np.concatenate((np.zeros((len(rel),1,3)),rel),axis=1)+np.broadcast_to(root,(len(rel),3))[:,None]
        return np.broadcast_to(native[:,None],(len(rel),50,17,3))
    return assemble(bank.root),assemble(xyz)


def fit_source(x_spec,x_tf,source_gt,room_ids,subject_ids,epochs,device,tag):
    """All model and routing parameters are selected before held inference."""
    assert len(x_spec)==len(x_tf)==len(source_gt)
    code,groups,physical=prepare_source(source_gt,room_ids,subject_ids); ids=code.ids
    cnn_grid=[]
    for j,params in enumerate(GRID):
        trial=np.full((len(ids),K),np.nan); logs=[]
        for k,group in enumerate(groups):
            tr,va=group.train,group.val
            fit,hist=fit_neural(x_spec[tr],ids[tr],room_ids[tr],group.geometry,group.bank.present,
                               params,42,epochs,device,f'{tag} inner{j}/{k}')
            trial[va]=neural_logits(fit,x_spec[va]); del fit
            logs.append(dict(train_room=ROOMS[room_ids[tr[0]]],**hist))
        key=branch(trial,groups); cnn_grid.append((key,params,trial,logs))
    best_cnn=min(cnn_grid,key=lambda v:(v[0][0],v[0][1],*v[1],v[0][2]))
    tf_grid=[]
    for c in C_GRID:
        trial=np.full((len(ids),K),np.nan)
        for group in groups:
            tr,va=group.train,group.val
            trial[va]=linear_logits(fit_linear(x_tf[tr],ids[tr],c),x_tf[va])
        key=branch(trial,groups,temps=(.5,1.,2.,3.)); tf_grid.append((key,c,trial))
    best_tf=min(tf_grid,key=lambda v:(v[0][0],v[1],v[0][2],v[0][1]))
    cfg,*oof=calibrate(best_cnn[2],best_tf[2],groups,physical['locked'])
    cfg['cnn']['params']=list(best_cnn[1]); cfg['tf']['C']=best_tf[1]
    meta=dict(cnn_candidates=[dict(params=list(p),inner_rel_mm=key[0],gamma=key[1],T=key[2],fits=h) for key,p,_,h in cnn_grid],
              tf_candidates=[dict(C=c,inner_rel_mm=key[0],gamma=key[1],T=key[2]) for key,c,_ in tf_grid],
              inner_missing_clusters={ROOMS[room_ids[g.train[0]]]:np.flatnonzero(~g.bank.present).tolist() for g in groups})
    return code,physical,cfg,oof,meta


def checked_pack(room,smoke):
    src,held=fold(room); seeds=np.array((42,) if smoke else (42,43,44)); path=posepath(room,smoke)
    with np.load(path,allow_pickle=False) as z:
        for k,v in dict(version=VERSION,held_room=room,smoke=smoke,epochs=2 if smoke else EPOCHS,
                        seeds=seeds,source_rows=src,held_rows=held,target_frames=FRAMES).items(): np.testing.assert_array_equal(z[k],v)
        pack={k:z[k] for k in ('source_cluster_ids','held_cnn_members','held_fused_members','held_fused','oof_fused','oof_cnn','oof_tf',
                              'held_tf','const_root_fused_rel','pred_routed','pred_routed_members')}
    sizes=dict(source_cluster_ids=(540,),held_cnn_members=(len(seeds),270,K),held_fused_members=(len(seeds),270,K),
               held_fused=(270,K),oof_fused=(540,K),oof_cnn=(540,K),oof_tf=(540,K),held_tf=(270,K),
               const_root_fused_rel=(270,50,17,3),pred_routed=(270,50,17,3),pred_routed_members=(len(seeds),270,50,17,3))
    for k,a in pack.items(): assert a.shape==sizes[k] and np.isfinite(a).all(), k
    ids=pack['source_cluster_ids']; assert ids.dtype.kind in 'iu' and set(ids)==set(range(K))
    np.testing.assert_allclose(pack['held_fused_members'].mean(0),pack['held_fused'],atol=1e-12,rtol=0)
    return pack


def run_fold(room,x_spec,x_tf,smoke,device):
    src,held=fold(room); path=posepath(room,smoke); log=mode_dir(smoke)/'logs'/f'train_{room}.json'
    if path.is_file() and log.is_file():
        checked_pack(room,smoke); assert read_json(log)['status']=='completed'
        print(f'{room}: verified saved fold, skipping',flush=True); return
    start=perf_counter(); epochs=2 if smoke else EPOCHS; seeds=(42,) if smoke else (42,43,44)
    src=checked_rows(src); sg=ground_truth(src); rr,pp=ROOM_ID[src],SUBJECT[src]
    code,phys,cfg,(co,to,fo),train_meta=fit_source(x_spec[src],x_tf[src],sg,rr,pp,epochs,device,room)
    ids=code.ids; geo=train_geometry(sg,ids,pp,code.bank); fits=[]; raw_members=[]
    tf=fit_linear(x_tf[src],ids,cfg['tf']['C']); tf_held=linear_logits(tf,x_tf[held])
    for s in seeds:
        fit,hist=fit_neural(x_spec[src],ids,rr,geo,code.bank.present,tuple(cfg['cnn']['params']),s,epochs,device,f'{room} refit{ s }')
        raw_members.append(neural_logits(fit,x_spec[held])); fits.append(dict(seed=s,**hist)); del fit
    m=np.stack(raw_members); a=cfg['fusion']['alpha']
    fused_members=a*(m/cfg['cnn']['T'])+(1-a)*(tf_held/cfg['tf']['T'])
    fused=fused_members.mean(0); const,pred=pose_prediction(fused,code.bank,cfg)
    pm=np.stack([pose_prediction(z,code.bank,cfg)[1] for z in fused_members])
    pack=dict(version=VERSION,held_room=room,smoke=smoke,epochs=epochs,seeds=seeds,source_rows=src,held_rows=held,
              target_frames=FRAMES,source_cluster_ids=ids,cluster_sizes=code.sizes,oof_cnn=co,oof_tf=to,oof_fused=fo,
              held_cnn_members=m,held_tf=tf_held,held_fused=fused,held_fused_members=fused_members,
              const_root_fused_rel=const,pred_routed=pred,pred_routed_members=pm,proto_rel=code.bank.rel,
              proto_root_offset=code.bank.offsets,source_const_root=code.bank.root,D_proto=code.bank.distance,
              calibration=json.dumps(cfg,allow_nan=False))
    atomic(path,lambda fh:np.savez_compressed(fh,**pack)); checked_pack(room,smoke)
    train_meta.update(status='completed',held_room=room,device=str(device),epochs=epochs,seeds=seeds,calibration=cfg,physical=phys,
                      cluster_sizes=code.sizes.tolist(),inertia=code.inertia,refit=fits,wall_seconds=perf_counter()-start,
                      model_params=sum(p.numel() for p in build(cfg['cnn']['params'][1]).parameters()))
    write_json(log,train_meta)
    print(f'{room}: saved, root locks {phys["locked"]}, gamma {cfg["root"]["gamma_xyz"]}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__); mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke',action='store_true'); mode.add_argument('--full',action='store_true')
    p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto'); args=p.parse_args()
    name=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    device=torch.device(name); configure(device)
    print(f'P2 {"smoke" if args.smoke else "full"}, device={device}',flush=True)
    with run_lock(mode_dir(args.smoke)), threadpool_limits(limits=1):
        xs,xt=feature_inputs()
        for room in ROOMS: run_fold(room,xs,xt,args.smoke,device)


if __name__=='__main__': main()
