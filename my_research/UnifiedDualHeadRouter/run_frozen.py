"""Freeze the Step 19b dual-head router and export a single prediction archive."""
from __future__ import annotations
import argparse, json, sys, time
from itertools import product
from pathlib import Path
import numpy as np
from scipy.special import softmax

HERE=Path(__file__).resolve().parent; BENCH=HERE.parents[0]; GEMINI=BENCH/'gemini'; sys.path.insert(0,str(GEMINI))
from GlobalRootAudit import run_probe as audit
from eval_harness import summarize, paired_holm_tests
ROOMS=tuple(audit.ROOMS); KEYS=np.asarray(audit.KEYS); ROOM=KEYS[:,0]; PERSON=KEYS[:,1]; ACTION=KEYS[:,2]; ACTIONS=tuple(audit.ACTIONS)
ROOT_CACHE=GEMINI/'GlobalRootAudit'/'root_phys_features_E01_E03.npz'; LOGIT_CACHE=GEMINI/'GlobalRootAudit'/'step18b_logits_E01_E03.npz'; VERSION='frozen-dual-head-v1'
T_GRID=(.5,1.,1.5,2.,3.); G_GRID=(0.,.2,.4,.6,.8,1.)

def geom_median(x,tol=1e-7,max_iter=100): return audit.geom_median(np.asarray(x,float),tol,max_iter)
def root_prototypes(abs_root,fit,source_indices):
    rec=abs_root.mean(1); people=PERSON
    const=geom_median(rec[fit]); by={s:rec[source_indices[people[source_indices]==s]].mean(0) for s in sorted(set(people[source_indices]))}
    centered=rec[source_indices]-np.stack([by[s] for s in people[source_indices]])
    delta=np.stack([geom_median(centered[np.isin(source_indices,fit) & (ACTION[source_indices]==a)]) for a in ACTIONS])
    return const,delta

def entropy_conf(logits,T):
    p=softmax(np.asarray(logits)/float(T),axis=1); h=-(p*np.log(p+1e-12)).sum(1); c=np.clip(1-h/np.log(27),0,1); c[np.ptp(p,axis=1)==0]=0.; return p,c

def route_from_params(logits,rows,const,delta,T0,g0):
    rows=np.asarray(rows,int); z=audit._logit_rows(logits,rows,len(KEYS))
    p,c=entropy_conf(z,T0); return const+g0*c[:,None]*np.einsum('na,ad->nd',p,delta)

def select_root(abs_root,oof,source,held,fit):
    source=np.asarray(source); rooms=np.unique(ROOM[source])
    if len(rooms)!=2 or np.intersect1d(source,held).size or not np.isin(fit,source).all():
        raise ValueError('Invalid outer split')
    oof=audit._logit_rows(oof,source,len(KEYS))
    rec=abs_root.mean(1)
    splits=[]
    for tr_room,va_room in ((rooms[0],rooms[1]),(rooms[1],rooms[0])):
        tr=source[ROOM[source]==tr_room]; pos=np.flatnonzero(ROOM[source]==va_room); va=source[pos]
        c,d=root_prototypes(abs_root,tr,tr)
        splits.append((c,d,oof[pos],rec[va]))
    residuals={}
    for T,g in product(T_GRID,G_GRID):
        chunks=[]
        for c,d,z,y in splits:
            p,conf=entropy_conf(z,T)
            chunks.append(c+g*conf[:,None]*(p@d)-y)
        residuals[T,g]=np.concatenate(chunks)
    def axis_params(temps):
        return [min((float(np.mean(residuals[T,g][:,d]**2)),T,g)
                    for T,g in product(temps,G_GRID)) for d in range(3)]
    def root_error(params):
        error=np.column_stack([residuals[T,g][:,d] for d,(_,T,g) in enumerate(params)])
        return float(np.linalg.norm(error,axis=1).mean())
    t1,grid=axis_params((1.,)),axis_params(T_GRID)
    shared=min((float(np.linalg.norm(residuals[1.,g],axis=1).mean()),1.,g) for g in G_GRID)
    return t1,grid,shared,root_error(t1),root_error(grid)


def frozen_variant(folds):
    gain=np.mean([f['inner_loro_axis_T1_root_err_mm']-f['inner_loro_axis_Tgrid_root_err_mm'] for f in folds.values()])
    return 'axis_Tgrid' if gain > .5 else 'axis_T1'


def verify_sentinels(scores):
    expected={'const_root_const_rel':(115.357,102.716), 'const_root_fused_rel':(112.616,98.457),
              'oracle_action27_both':(81.095,65.590)}
    checks={}
    for arm,values in expected.items():
        for metric,want in zip(('rel_mpjpe_mm','pa_mpjpe_mm'),values):
            got=scores[arm]['overall'][metric]
            if not abs(got-want)<.05:
                raise ArithmeticError(f'Sentinel {arm}/{metric}: {got:.6f} vs {want:.3f} mm')
            checks[f'{arm}/{metric}']={'observed_mm':got,'expected_mm':want}
    return checks


def assemble_pred(root_pred,rel_pred):
    root_pred=np.asarray(root_pred); rel_pred=np.asarray(rel_pred); return root_pred[:,None,None,:]+np.concatenate([np.zeros((len(root_pred),50,1,3)),np.broadcast_to(rel_pred[:,None],(len(root_pred),50,16,3))],axis=2)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda'); args=ap.parse_args()
    if args.device=='cuda':
        import torch
        if not torch.cuda.is_available(): ap.error('CUDA unavailable in selected environment')
    started=time.perf_counter()
    with np.load(ROOT_CACHE,allow_pickle=False) as z:
        if z['version'].item()!='global-root-v2' or not np.array_equal(z['keys'],KEYS): raise ValueError('root cache version/keys')
        abs_root=z['abs_root'].astype(float)
    gt=np.stack([audit.read_gt(GEMINI.parents[2]/'my_dataset',tuple(k)) for k in KEYS])
    rel_gt=(gt[:,:,1:]-gt[:,:,:1])/1000.
    np.testing.assert_allclose(abs_root,gt[:,:,0],atol=1e-3,rtol=0)
    with np.load(LOGIT_CACHE,allow_pickle=False) as z:
        if z['version'].item()!='global-root-v2' or not np.array_equal(z['keys'],KEYS): raise ValueError('logit cache version/keys')
        log={k:z[k] for k in z.files}; meta=json.loads(z['meta'].item()); rel_cache=z['rel_pred'].astype(float)*1000.; const_rel= z['const_rel_pred'].astype(float)*1000.
    fold_meta={}; fold_preds={}
    for held_room in ROOMS:
        split=audit.shared.split_fold(held_room); fit=np.flatnonzero(np.isin(PERSON,split['fit'])); held=np.flatnonzero(np.isin(PERSON,split['held'])); source=np.sort(np.r_[fit,np.flatnonzero(np.isin(PERSON,split['select']))])
        oof=log[f'oof_fused_{held_room}']; heldlog=log[f'held_fused_{held_room}']; t1,tgrid,shared,t1_error,grid_error=select_root(abs_root,oof,source,held,fit)
        const,delta=root_prototypes(abs_root,fit,source)
        for name,rows in (('fit',fit),('source',source),('held',held)):
            np.testing.assert_array_equal(meta[held_room][name],rows)
        rel_proto=audit.geo.prior.static_prototypes(rel_gt,ACTION,fit)
        fold_meta[held_room]=dict(axis_T1=[dict(mse_mm2=q[0],T=q[1],gamma0=q[2]) for q in t1],axis_Tgrid=[dict(mse_mm2=q[0],T=q[1],gamma0=q[2]) for q in tgrid],shared=dict(inner_loro_root_err_mm=shared[0],T=shared[1],gamma0=shared[2]),inner_loro_axis_T1_root_err_mm=t1_error,inner_loro_axis_Tgrid_root_err_mm=grid_error)
        roots={}
        roots['const']=np.broadcast_to(const,(len(held),3)).copy()
        roots['shared']=route_from_params(heldlog,held,const,delta,shared[1],shared[2])
        roots['axis_T1']=np.column_stack([route_from_params(heldlog,held,const,delta,q[1],q[2])[:,d] for d,q in enumerate(t1)])
        roots['axis_Tgrid']=np.column_stack([route_from_params(heldlog,held,const,delta,q[1],q[2])[:,d] for d,q in enumerate(tgrid)])
        labels=np.array([ACTIONS.index(a) for a in ACTION[held]])
        roots['oracle_action']=const+delta[labels]
        roots['oracle_recording']=abs_root[held].mean(1)
        params=meta[held_room]['params']; rels={'const':const_rel[held]}
        for model,key in (('tf105','tf'),('cnn','cnn'),('fusion','fused')):
            # Step 19b archives already store temperature-scaled logits.
            p,g=audit.geo.route(log[f'held_{key}_{held_room}'][held],1.,params[model]['gamma0'],True)
            rels[model]=audit.geo.apply_gate(p,g,rel_proto)*1000.
        rels['fused_cache']=rel_cache[held]; rels['oracle_action']=rel_proto['action'][labels]*1000.
        np.testing.assert_allclose(rel_proto['global']*1000.,const_rel[held][0],atol=.005,rtol=0)
        np.testing.assert_allclose(rels['fusion'],rels['fused_cache'],atol=.005,rtol=0)
        perm=audit.geo.prior.routing_permutation(len(held)); fold_meta[held_room]['perm_hash']=int(np.sum((perm+1)*np.arange(1,len(perm)+1)))
        fold_preds[held_room]=(held,roots,rels,perm)
    frozen=frozen_variant(fold_meta)
    for held,roots,rels,perm in fold_preds.values():
        roots['ours_frozen']=roots[frozen]
    # Assemble 10 registered arms.
    arm_root={k:np.zeros((len(KEYS),3)) for k in ('const_root_const_rel','const_root_tf105_rel','const_root_cnn_rel','const_root_fused_rel','shared_root_fused_rel','axis_T1_root_fused_rel','axis_Tgrid_root_fused_rel','ours_frozen','ours_frozen_perm','oracle_action27_both','oracle_rec_root_fused_rel')}
    arm_rel={k:np.zeros((len(KEYS),16,3)) for k in arm_root}
    for room,(held,roots,rels,perm) in fold_preds.items():
        arm_root['const_root_const_rel'][held]=roots['const']; arm_rel['const_root_const_rel'][held]=rels['const']
        arm_root['const_root_tf105_rel'][held]=roots['const']; arm_rel['const_root_tf105_rel'][held]=rels['tf105']
        arm_root['const_root_cnn_rel'][held]=roots['const']; arm_rel['const_root_cnn_rel'][held]=rels['cnn']
        arm_root['const_root_fused_rel'][held]=roots['const']; arm_rel['const_root_fused_rel'][held]=rels['fused_cache']
        for n in ('shared','axis_T1','axis_Tgrid','ours_frozen'):
            key={'shared':'shared_root_fused_rel','axis_T1':'axis_T1_root_fused_rel','axis_Tgrid':'axis_Tgrid_root_fused_rel','ours_frozen':'ours_frozen'}[n]; arm_root[key][held]=roots[n]; arm_rel[key][held]=rels['fused_cache']
        arm_root['ours_frozen_perm'][held]=roots['ours_frozen'][perm]; arm_rel['ours_frozen_perm'][held]=rels['fused_cache'][perm]
        arm_root['oracle_action27_both'][held]=roots['oracle_action']; arm_rel['oracle_action27_both'][held]=rels['oracle_action']
        arm_root['oracle_rec_root_fused_rel'][held]=roots['oracle_recording']; arm_rel['oracle_rec_root_fused_rel'][held]=rels['fused_cache']
    predictions={k:assemble_pred(arm_root[k],arm_rel[k]) for k in arm_root}
    scores={k:summarize(v,gt,KEYS)[0] for k,v in predictions.items()}
    pairs=[('ours_frozen','const_root_const_rel',('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')),('ours_frozen','ours_frozen_perm',('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')),('ours_frozen','const_root_fused_rel',('abs_mpjpe_mm','root_err_mm')),('const_root_fused_rel','const_root_tf105_rel',('rel_mpjpe_mm','pa_mpjpe_mm'))]
    result=dict(protocol=dict(version=VERSION,device=args.device,seconds=time.perf_counter()-started,rooms=ROOMS,recordings=810,target_frames=audit.TARGET_FRAMES.tolist(),units='mm'),folds=fold_meta,scores=scores,paired_tests=paired_holm_tests(scores,pairs),frozen_variant=frozen,sentinels=verify_sentinels(scores),arms=list(arm_root))
    out=HERE/'unified_dual_head_E01_E03.json'; out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (HERE/'ours_E01_E03_pred.npz.tmp').open('wb') as f: np.savez_compressed(f,pred_abs=predictions['ours_frozen'],keys=KEYS,const_pred_abs=predictions['const_root_const_rel'],frozen_variant=result['frozen_variant'],version=VERSION)
    (HERE/'ours_E01_E03_pred.npz.tmp').replace(HERE/'ours_E01_E03_pred.npz')
    lines=['# UnifiedDualHeadRouter','',f"Frozen variant: `{result['frozen_variant']}`",'', '| arm | overall abs | root | relative | PA |','|---|---:|---:|---:|---:|']
    for k,v in scores.items(): lines.append(f"| `{k}` | {v['overall']['abs_mpjpe_mm']:.3f} | {v['overall']['root_err_mm']:.3f} | {v['overall']['rel_mpjpe_mm']:.3f} | {v['overall']['pa_mpjpe_mm']:.3f} |")
    (HERE/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8'); print(f'Completed {out}',flush=True)
if __name__=='__main__': main()
