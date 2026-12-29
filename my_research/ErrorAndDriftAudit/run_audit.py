"""Offline attribution and unlabeled feature-drift audit for Step 14 no-calib."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
sys.path.insert(0,str(HERE.parent/'RoomCalibProbe'))
from my_method.RoomCalibProbe import run_probe as step14
from my_method.SSMDecodeScreen import train_eval as shared

ROOMS=step14.data.ROOMS
KEYS=step14.data.KEYS
STATIC=step14.data.STATIC
C_VALUES=(.01,.1,1.)
SCALES=(0.,.1,.2,.3,.5,.7,1.)
FEATURE_NAMES=('full_171_rms','amp_57_rms','cross_phase_114_rms','amp_57_diff1_rms','amp_57_dyn_pack')
EXPECTED_NOCAL=121.874
TOLERANCE_MM=.05
BASELINE=shared.BASE


def read_record(key):
    """Load only allowlisted Step 14 inputs and the cached root target."""
    step14.data.validate_key(key)
    record=step14.tta.read_record(step14.tta.CACHE,key,('x','y','energy'))
    path=step14.tta.cache_file(step14.data.CACHE,key)
    with np.load(path,allow_pickle=False) as z:
        if z['version'].item()!=step14.data.VERSION or tuple(z['key'])!=key:
            raise ValueError(f'Invalid Step 12 cache metadata: {path}')
        cached_y=z['y_rel']
        root=z['y_root_dyn']
    if cached_y.shape!=(50,16,3) or not np.isfinite(cached_y).all():
        raise ValueError(f'Invalid relative target: {path}')
    np.testing.assert_allclose(cached_y,record['y'],rtol=0,atol=1e-6)
    if root.shape!=(50,3) or root.dtype!=np.float32 or not np.isfinite(root).all():
        raise ValueError(f'Invalid root target: {path}')
    return record['x'],record['y'],record['energy'],root


def prepend_root(x):
    return np.concatenate((np.zeros_like(x[...,:1,:]),x),axis=-2)


def mse_decomposition(pred, gt, anchor):
    pred=np.asarray(pred,dtype=np.float64)
    gt=np.asarray(gt,dtype=np.float64)
    anchor=np.asarray(anchor,dtype=np.float64)
    if pred.shape != gt.shape or pred.shape != (50,16,3) or anchor.shape != (16,3):
        raise ValueError('Expected pred/gt [50,16,3] and anchor [16,3]')
    p,y,base=prepend_root(pred),prepend_root(gt),prepend_root(anchor)
    pm,ym=p.mean(0),y.mean(0)
    pd,yd=p-pm,y-ym
    es=p-y
    total=np.mean(es**2)
    static=np.mean((pm-ym)**2)
    dynamic=np.mean((pd-yd)**2)
    base_static=np.mean((base-ym)**2)
    base_dynamic=np.mean(yd**2)
    if not np.isclose(total,static+dynamic,rtol=0,atol=1e-12):
        raise ArithmeticError('Static/dynamic MSE orthogonality failed')
    direction=dynamic_direction_metrics(pd,yd)
    return dict(mse_total_m2=total,mse_static_m2=static,mse_dynamic_m2=dynamic,
                rms_total_mm=float(np.sqrt(total)*1000),rms_static_mm=float(np.sqrt(static)*1000),
                rms_dynamic_mm=float(np.sqrt(dynamic)*1000),mse_static_base_m2=base_static,
                mse_dynamic_base_m2=base_dynamic,delta_mse_static_m2=static-base_static,
                delta_mse_dynamic_m2=dynamic-base_dynamic,**direction)


def dynamic_direction_metrics(pred_dyn,gt_dyn):
    pred_dyn=np.asarray(pred_dyn,dtype=np.float64)
    gt_dyn=np.asarray(gt_dyn,dtype=np.float64)
    if pred_dyn.shape!=gt_dyn.shape:
        raise ValueError('Dynamic prediction/target shape mismatch')
    dot=float(np.sum(pred_dyn*gt_dyn))
    pred_norm=float(np.linalg.norm(pred_dyn)); gt_norm=float(np.linalg.norm(gt_dyn))
    return dict(dynamic_amplitude_ratio=pred_norm/(gt_norm+1e-8),
                dynamic_direction_cosine=dot/(pred_norm*gt_norm+1e-8),
                beta_star=dot/(pred_norm*pred_norm+1e-8))


def feature_pack(x,energy):
    x=np.asarray(x,dtype=np.float64)
    if x.shape != (50,171) or not np.isfinite(x).all() or not np.isfinite(energy) or energy < 0:
        raise ValueError('Expected finite cached [50,171] and nonnegative recording energy')
    amp=x[:,:57]
    phase=x[:,57:]
    rms=lambda a: np.sqrt(np.mean(a*a,axis=0))
    amp_rms=rms(amp)
    return dict(full_171_rms=rms(x).astype(np.float64),amp_57_rms=amp_rms,
                cross_phase_114_rms=rms(phase),amp_57_diff1_rms=rms(np.diff(amp,axis=0)),
                amp_57_dyn_pack=np.r_[amp_rms,rms(np.diff(amp,axis=0)),np.log1p(energy)])


def zscore_fit(x,fit):
    a=np.asarray(x,dtype=np.float64)
    mu=a[fit].mean(0)
    sigma=a[fit].std(0).clip(1e-6)
    return (a-mu)/sigma,mu,sigma


def fit_classifier(x,labels,fit,select,c_values=C_VALUES,task='action'):
    """Every statistic and coefficient is fit-only; select chooses C only."""
    x=np.asarray(x,dtype=np.float64)
    labels=np.asarray(labels)
    fit=np.asarray(fit,dtype=int); select=np.asarray(select,dtype=int)
    if set(fit)&set(select) or not len(fit) or not len(select):
        raise ValueError('Fit/select ids must be nonempty and disjoint')
    z,mu,sigma=zscore_fit(x,fit)
    trials=[]
    for c in c_values:
        clf=LogisticRegression(C=float(c),solver='lbfgs',max_iter=1000,
                               class_weight='balanced' if task=='binary' else None,
                               random_state=42)
        clf.fit(z[fit],labels[fit])
        if task=='action':
            score=accuracy_score(labels[select],clf.predict(z[select]))
        elif task=='binary':
            score=balanced_accuracy_score(labels[select],clf.predict(z[select]))
        else:
            raise ValueError(task)
        trials.append(dict(C=float(c),select_score=float(score),weights=clf.coef_.copy(),
                           intercept=clf.intercept_.copy(),classes=clf.classes_.copy(),model=clf))
    best=max(trials,key=lambda q:(q['select_score'],-q['C']))
    return dict(model=best['model'],mu=mu,sigma=sigma,selected_C=best['C'],
                select_score=best['select_score'],trials=[{k:v for k,v in t.items() if k not in ('model','weights','intercept','classes')} for t in trials])


def fisher_room_ratio(z,rooms):
    z=np.asarray(z,dtype=np.float64); rooms=np.asarray(rooms)
    if z.ndim!=2 or len(z)!=len(rooms):
        raise ValueError('Feature/room mismatch')
    grand=z.mean(0)
    between=within=0.
    for room in sorted(set(rooms)):
        group=z[rooms==room]
        between+=len(group)*np.sum((group.mean(0)-grand)**2)
        within+=np.sum((group-group.mean(0))**2)
    return float(between/max(within,1e-12))


def smooth_replicate(x,width=5):
    x=np.asarray(x,dtype=np.float64)
    if x.shape != (50,16,3) or width != 5:
        raise ValueError('Expected [50,16,3] and width 5')
    padded=np.pad(x,((2,2),(0,0),(0,0)),mode='edge')
    return np.stack([padded[t:t+5].mean(0) for t in range(50)])


def recording_relative_metrics(pred,gt):
    p=np.asarray(pred,dtype=np.float64); y=np.asarray(gt,dtype=np.float64)
    err=np.linalg.norm(p-y,axis=-1).mean((1,2))*16/17
    pd=p-p.mean(1,keepdims=True); yd=y-y.mean(1,keepdims=True)
    de=np.linalg.norm(pd-yd,axis=-1).sum((1,2))
    zero=np.linalg.norm(yd,axis=-1).sum((1,2))
    rec=shared.recovery(de,zero)[0]
    return float(err.mean()*1000),rec


def summarize_values(values):
    v=np.asarray(values,dtype=np.float64)
    return dict(mean=float(v.mean()),median=float(np.median(v)),q25=float(np.percentile(v,25)),
                q75=float(np.percentile(v,75)),iqr=float(np.percentile(v,75)-np.percentile(v,25)))


def classifier_fold(features,action_labels,binary_labels,split,rooms):
    fit,select,held=(np.asarray(split[k],dtype=int) for k in ('fit','select','held'))
    outputs={}
    for name,x in features.items():
        source=np.sort(np.r_[fit,select])
        if len(np.unique(np.r_[source,held]))!=len(rooms):
            raise ValueError('Expected disjoint fit/select/held covering all recordings')
        zs,mu,sigma=zscore_fit(x,source)
        action=fit_classifier(x,action_labels,fit,select,task='action')
        model=action['model'].fit(zs[source],action_labels[source]); z=zs[held]
        proba=model.predict_proba(z)
        top=np.argsort(proba,axis=1)[:,-min(5,proba.shape[1]):]
        classes=model.classes_
        top5=np.mean([action_labels[idx] in classes[row] for idx,row in zip(held,top)])
        action_result=dict(top1=float(accuracy_score(action_labels[held],model.predict(z))),top5=float(top5),
                           selected_C=action['selected_C'],select_grid=action['trials'],
                           fit_mu=action['mu'].tolist(),fit_sigma=action['sigma'].tolist())
        binary=fit_classifier(x,binary_labels,fit,select,task='binary')
        bm=binary['model'].fit(zs[source],binary_labels[source]); bz=zs[held]
        positive=int(np.flatnonzero(bm.classes_==1)[0])
        probs=bm.predict_proba(bz)[:,positive]
        binary_result=dict(auroc=float(roc_auc_score(binary_labels[held],probs)),
                           balanced_accuracy=float(balanced_accuracy_score(binary_labels[held],bm.predict(bz))),
                           selected_C=binary['selected_C'],select_grid=binary['trials'],
                           fit_mu=binary['mu'].tolist(),fit_sigma=binary['sigma'].tolist())
        outputs[name]=dict(action=action_result,binary=binary_result,
                           refit_source_mu=mu.tolist(),refit_source_sigma=sigma.tolist(),
                           room_fisher_ratio=fisher_room_ratio(zs,rooms))
    return outputs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--out',type=Path,default=HERE/'error_drift_audit_E01_E03.json')
    args=ap.parse_args()
    if args.out.exists(): ap.error('Choose a fresh output path')
    start=time.perf_counter()
    records=[read_record(k) for k in KEYS]
    x=np.stack([q[0] for q in records]); y=np.stack([q[1] for q in records]); energy=np.array([q[2] for q in records])
    root_dyn=np.stack([q[3] for q in records])
    if root_dyn.shape!=(len(KEYS),50,3): raise ValueError('Invalid cached root-dynamic targets')
    del records
    packed=[feature_pack(a,e) for a,e in zip(x,energy)]
    features={name:np.stack([q[name] for q in packed]) for name in FEATURE_NAMES}
    key_arr=np.asarray(KEYS); room_ids=key_arr[:,0]; person_ids=key_arr[:,1]; action_ids=key_arr[:,2]
    action_map={a:i for i,a in enumerate(step14.data.ACTIONS)}
    action_y=np.array([action_map[a] for a in action_ids])
    binary_y=(~np.isin(action_ids,STATIC)).astype(int)
    predictions=np.full((len(KEYS),50,51),np.nan,np.float32)
    anchors=np.full((len(KEYS),16,3),np.nan,np.float32)
    fold_meta={}; classifier={}
    checkpoint_dir=step14.HERE/'checkpoints'/'room_calib_probe_E01_E03'
    reference=json.loads((step14.HERE/'room_calib_probe_E01_E03.json').read_text(encoding='utf8'))
    for held_room in ROOMS:
        split=step14.data.split_fold(held_room)
        idx={s:np.flatnonzero(np.isin(person_ids,split[s])) for s in ('fit','select','held')}
        fit,held=idx['fit'],idx['held']
        if tuple(map(len,(fit,idx['select'],held)))!=(432,108,270): raise ValueError('Step 14 split mismatch')
        fold=reference['folds'][held_room]
        if any(tuple(fold['subjects'][s])!=tuple(split[s]) for s in split): raise ValueError('Archived split mismatch')
        mu=np.asarray(fold['x_mu'],np.float32); sigma=np.asarray(fold['x_sigma'],np.float32)
        anchor=np.asarray(fold['anchor'],np.float32)
        if mu.shape!=(171,) or sigma.shape!=(171,) or anchor.shape!=(16,3): raise ValueError('Invalid fit metadata')
        model=step14.RoomModel(step14.PoseAE(anchor),step14.CSIEncoder(),step14.RootHead()).to(args.device)
        path=checkpoint_dir/f'{held_room}.pt'
        if not path.is_file(): raise FileNotFoundError(path)
        model.load_state_dict(torch.load(path,map_location=args.device,weights_only=True),strict=True)
        model.eval().requires_grad_(False)
        z=(x[held]-mu)/sigma
        with torch.inference_mode():
            yp=torch.cat([model(torch.from_numpy(b).to(args.device))[0] for b in np.array_split(z,10)]).cpu().numpy()
        predictions[held]=yp
        anchors[held]=anchor
        fold_meta[held_room]=dict(fit_people=list(split['fit']),select_people=list(split['select']),held_people=list(split['held']),
                                  checkpoint=str(path),x_mu=mu.tolist(),x_sigma=sigma.tolist(),anchor=anchor.tolist(),
                                  held_recordings=len(held))
        if len(held)==270:
            print(f'{held_room}: reproduced no-calib predictions',flush=True)
        fold_meta[held_room]['classification_counts']=dict(tuning_fit=len(fit),tuning_select=len(idx['select']),final_source=len(fit)+len(idx['select']),held=len(held))
    y51=np.concatenate((y.reshape(len(y),50,48),root_dyn),axis=-1)
    score=shared.report(shared.summarize(predictions,y51))
    reproduced=score['overall']['relative_mpjpe_mm']
    delta=reproduced-EXPECTED_NOCAL
    if abs(delta)>=TOLERANCE_MM: raise ValueError(f'Step14 checkpoint mismatch: {reproduced:.6f} vs {EXPECTED_NOCAL}')

    archived=reference['held'][step14.NO]['overall']['relative_mpjpe_mm']
    if abs(reproduced-archived)>=TOLERANCE_MM: raise ValueError('Archived Step 14 mismatch')
    for held_room, meta in fold_meta.items():
        idx={part:np.flatnonzero(np.isin(person_ids,meta[f'{part}_people'])) for part in ('fit','select','held')}
        classifier[held_room]=classifier_fold(features,action_y,binary_y,idx,room_ids)
    y=y.astype(np.float64)
    per={k:[] for k in ('mse_total_m2','mse_static_m2','mse_dynamic_m2','mse_static_base_m2','mse_dynamic_base_m2',
                         'delta_mse_static_m2','delta_mse_dynamic_m2','dynamic_amplitude_ratio','dynamic_direction_cosine','beta_star')}
    low_preds=[]; high_energy=[]
    shrink={str(s):{'pred':[], 'anchor':[]} for s in SCALES}
    for i in range(len(KEYS)):
        pred=predictions[i,:,:48].reshape(50,16,3).astype(np.float64); gt=y[i]; anchor=anchors[i].astype(np.float64)
        d=mse_decomposition(pred,gt,anchor)
        for k in per: per[k].append(d[k])
        pm=pred.mean(0); pd=pred-pm
        low=smooth_replicate(pd); low_preds.append(pm[None]+low)
        high_energy.append(float(np.sum((pd-low)**2)/(np.sum(pd**2)+1e-12)))
        for s in SCALES:
            shrink[str(s)]['pred'].append(pm[None]+s*pd)
            shrink[str(s)]['anchor'].append(anchor[None]+s*pd)
    groups={'overall':np.ones(len(KEYS),bool),'large_18':~np.isin(action_ids,STATIC),'static_root_9':np.isin(action_ids,STATIC),**{r:room_ids==r for r in ROOMS}}
    stats_by={k:np.asarray(v) for k,v in per.items()}
    audit_a={'orthogonal_decomposition':{},'direction_amplitude_beta':{},'shrink_curve':{},'frequency_jitter':{}}
    for group,mask in groups.items():
        n=int(mask.sum()); dd={'recordings':n}
        for k in ('mse_total_m2','mse_static_m2','mse_dynamic_m2','mse_static_base_m2','mse_dynamic_base_m2','delta_mse_static_m2','delta_mse_dynamic_m2'):
            mean=float(stats_by[k][mask].mean())
            dd[k+'_mean']=mean
            dd[k.replace('_m2','_mm2')]=mean*1e6
            if not k.startswith('delta_'):
                dd[k.replace('_m2','_equiv_rms_mm')]=float(np.sqrt(mean)*1000)
        dd['max_abs_decomp_residual_mm2']=float(np.max(np.abs(stats_by['mse_total_m2'][mask]-stats_by['mse_static_m2'][mask]-stats_by['mse_dynamic_m2'][mask]))*1e6)
        dd['mean_abs_decomp_residual_m2']=float(np.mean(np.abs(stats_by['mse_total_m2'][mask]-stats_by['mse_static_m2'][mask]-stats_by['mse_dynamic_m2'][mask])))
        audit_a['orthogonal_decomposition'][group]=dd
        q={name:summarize_values(stats_by[name][mask]) for name in ('dynamic_amplitude_ratio','dynamic_direction_cosine','beta_star')}
        q['beta_positive_fraction']=float(np.mean(stats_by['beta_star'][mask]>0))
        audit_a['direction_amplitude_beta'][group]=q
        audit_a['shrink_curve'][group]={}
        for scale in SCALES:
            scores={}
            for mode in ('pred','anchor'):
                pp=np.stack(shrink[str(scale)][mode])[mask]
                yy=y[mask]
                err=np.linalg.norm(pp-yy,axis=-1).mean((1,2))*16/17
                pdyn=pp-pp.mean(1,keepdims=True); ydyn=yy-yy.mean(1,keepdims=True)
                dynerr=np.linalg.norm(pdyn-ydyn,axis=-1).sum((1,2)); zero=np.linalg.norm(ydyn,axis=-1).sum((1,2))
                scores[mode]=dict(relative_mpjpe_mm=float(err.mean()*1000),recording_dynamic_recovery_pct=shared.recovery(dynerr,zero)[0])
            audit_a['shrink_curve'][group][str(scale)]=scores
        lo=np.stack(low_preds)[mask]
        raw=predictions[mask,:,:48].reshape(n,50,16,3)
        base_err=np.linalg.norm(raw-y[mask],axis=-1).mean((1,2))*16/17
        low_err=np.linalg.norm(lo-y[mask],axis=-1).mean((1,2))*16/17
        audit_a['frequency_jitter'][group]=dict(high_energy_fraction_mean=float(np.mean(np.asarray(high_energy)[mask])),
            full_relative_mpjpe_mm=float(base_err.mean()*1000),low_only_relative_mpjpe_mm=float(low_err.mean()*1000),
            low_only_delta_mm=float((low_err-base_err).mean()*1000))

    drift={}
    for room,by_feature in classifier.items():
        drift[room]=by_feature
    merged={}
    for name in FEATURE_NAMES:
        vals=[classifier[r][name] for r in ROOMS]
        merged[name]=dict(action_top1_mean=float(np.mean([v['action']['top1'] for v in vals])),
                          action_top5_mean=float(np.mean([v['action']['top5'] for v in vals])),
                          binary_auroc_mean=float(np.mean([v['binary']['auroc'] for v in vals])),
                          binary_balanced_accuracy_mean=float(np.mean([v['binary']['balanced_accuracy'] for v in vals])),
                          room_fisher_ratio_mean=float(np.mean([v['room_fisher_ratio'] for v in vals])),
                          per_fold={r:classifier[r][name] for r in ROOMS})
    result=dict(protocol=dict(rooms=ROOMS,recordings=len(KEYS),device=str(args.device),seed=42,
        reads_raw_mat=False,reads_e04=False,uses_env_lag4=False,uses_old_csi_cache=False,
        feature_cache='SSMTTAScreen tta_cache x/y/energy plus only SSMDecodeScreen y_root_dyn; per-key y_rel agreement atol=1e-6',
        root_target_records_loaded=int(len(root_dyn)),
        no_calib_reproduction=dict(expected_relative_mpjpe_mm=EXPECTED_NOCAL,observed_relative_mpjpe_mm=reproduced,
                                   archived_relative_mpjpe_mm=archived,absolute_delta_mm=abs(delta),tolerance_mm=TOLERANCE_MM),
        mse_units='per-coordinate MSE with zero pelvis (17 joints x 3 coordinates); m^2 and mm^2; equivalent per-coordinate RMS in mm',
        classifier=dict(type='L2 multinomial/binary LogisticRegression',C_values=C_VALUES,
                        action_C_selection='select top-1',binary_C_selection='select balanced accuracy',
                        feature_zscore='fit-only at each stage; tune on 432 fit / 108 select then refit on all 540 source clips',binary_positive='large_18',
                        random_top1=1/27,random_top5=5/27),
        room_fisher='trace between-room SS / within-room SS on fit-zscored unlabeled features',
        action_label_names=step14.data.ACTIONS),
        folds=fold_meta,no_calib_metrics=score,archived_constant_metrics=reference['held'][BASELINE],
        audit_a=audit_a,feature_drift_by_fold=drift,feature_drift_summary=merged,
        elapsed_seconds=time.perf_counter()-start)
    shared.atomic_json(args.out,result)
    print(f'Saved {args.out} ({result["elapsed_seconds"]:.1f}s), no-calib {reproduced:.4f} mm',flush=True)


if __name__=='__main__': main()
