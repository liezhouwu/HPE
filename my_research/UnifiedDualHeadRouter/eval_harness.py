"""Unified 17-joint evaluation and paired Holm tests for Step 20."""
from __future__ import annotations
import numpy as np


ENDPOINTS = ("abs_mpjpe_mm","root_err_mm","rel_mpjpe_mm","pa_mpjpe_mm")
GROUPS = ("overall", "large_18", "static_root_9", "E01", "E02", "E03")
STATIC_ACTIONS = ("A02","A03","A07","A08","A11","A13","A14","A17","A18")

def _check(pred, gt):
    pred=np.asarray(pred,float); gt=np.asarray(gt,float)
    if pred.shape != gt.shape or pred.ndim != 4 or pred.shape[1:] != (50,17,3):
        raise ValueError(f"Expected [N,50,17,3], got {pred.shape} and {gt.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(gt).all(): raise ValueError("nonfinite pose")
    return pred,gt

def procrustes_recording(pred_rel, gt_rel):
    p=np.concatenate([np.zeros((*pred_rel.shape[:2],1,3)),pred_rel],axis=2)
    y=np.concatenate([np.zeros((*gt_rel.shape[:2],1,3)),gt_rel],axis=2)
    ym=y.mean(-2,keepdims=True)
    y0,p0=y-ym,p-p.mean(-2,keepdims=True)
    u,s,vh=np.linalg.svd(y0.swapaxes(-1,-2) @ p0,full_matrices=False)
    v=vh.swapaxes(-1,-2).copy(); ut=u.swapaxes(-1,-2)
    sign=np.where(np.linalg.det(v @ ut)<0,-1.,1.)
    v[..., -1] *= sign[...,None]
    norm2=(p0*p0).sum((-2,-1))
    valid=(norm2>1e-24)&((y0*y0).sum((-2,-1))>1e-24)
    scale=np.divide(s[...,0]+s[...,1]+sign*s[...,2],norm2,out=np.zeros_like(norm2),where=valid)
    aligned=(p0 @ (v @ ut))*scale[...,None,None]+ym
    return np.linalg.norm(aligned-y,axis=-1).mean((1,2))

def metric_arrays(pred,gt):
    pred,gt=_check(pred,gt)
    rel_pred=pred[:,:,1:]-pred[:,:,:1]; rel_gt=gt[:,:,1:]-gt[:,:,:1]
    abs_mpjpe=np.linalg.norm(pred-gt,axis=-1).mean(axis=(1,2))
    root_err=np.linalg.norm(pred[:,:,0]-gt[:,:,0],axis=-1).mean(axis=1)
    rel_mpjpe=np.linalg.norm(rel_pred-rel_gt,axis=-1).mean(axis=(1,2))*(16./17.)
    xyz2=((pred[:,:,0]-gt[:,:,0])**2).mean(1)
    pa=procrustes_recording(rel_pred,rel_gt)
    return dict(abs_mpjpe_mm=abs_mpjpe,root_err_mm=root_err,rel_mpjpe_mm=rel_mpjpe,pa_mpjpe_mm=pa,root_mse_xyz_mm2=xyz2)

def _groups(keys):
    keys=np.asarray(keys); actions=keys[:,2]; rooms=keys[:,0]; static=np.isin(actions,STATIC_ACTIONS)
    return {"overall":np.ones(len(keys),bool),"large_18":~static,"static_root_9":static,**{r:rooms==r for r in ("E01","E02","E03")}}

def summarize(pred,gt,keys):
    vals=metric_arrays(pred,gt); masks=_groups(keys); out={}
    def group(mask):
        return {**{k:float(vals[k][mask].mean()) for k in ENDPOINTS},
                'root_rmse_xyz_mm':np.sqrt(vals['root_mse_xyz_mm2'][mask].mean(0)).tolist()}
    for name,mask in masks.items():
        if mask.any(): out[name]=group(mask)
    keys=np.asarray(keys)
    for name,col in (('by_subject',1),('by_action',2)):
        out[name]={value:group(keys[:,col]==value) for value in sorted(set(keys[:,col]))}
    return out, vals

def paired_holm_tests(scores,pairs,seed=42,draws=10000):
    people=sorted(next(iter(scores.values()))["by_subject"])
    rng=np.random.default_rng(seed); signs=rng.choice((-1.,1.),size=(draws,len(people)))
    rows=[]
    for left,right,metrics in pairs:
        for metric in metrics:
            d=np.asarray([scores[left]["by_subject"][s][metric]-scores[right]["by_subject"][s][metric] for s in people])
            obs=float(d.mean()); null=signs@d/len(d)
            p=float((1+np.count_nonzero(np.abs(null)>=abs(obs)-1e-12))/(draws+1))
            rows.append(dict(left=left,right=right,metric=metric,mean_delta_mm=obs,p=p,subjects=len(d)))
    order=np.argsort([r["p"] for r in rows]); prev=0.
    for rank,idx in enumerate(order):
        prev=max(prev,min(1.,(len(rows)-rank)*rows[idx]["p"])); rows[idx]["p_holm"]=prev
    return rows
