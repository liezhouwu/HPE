"""Balanced variance decomposition, continuity and lag sanity probes."""
from collections import defaultdict
import numpy as np
from scipy.linalg import solve
from scipy.stats import spearmanr
from config import FRAMES,LAGS,ROOMS,SEED


def median(points, axis=0):
    """Geometric median over a sample axis, independently per 3D joint."""
    x=np.moveaxis(np.asarray(points,dtype=float),axis,0); p=np.median(x,axis=0)
    for _ in range(120):
        w=1./np.linalg.norm(x-p,axis=-1).clip(1e-8)
        z=np.sum(x*w[...,None],axis=0)/np.sum(w,axis=0)[...,None]
        if np.max(np.abs(z-p))<1e-6: return z
        p=z
    return p


def decompose(x, subtract_room=True, room_action=True):
    """x [room,subject,action,frame,axis]; balance makes ANOVA projections orthogonal."""
    if x.ndim!=5 or x.shape[-1]!=3: raise ValueError('Expected balanced [r,s,a,t,xyz]')
    g=x.mean((0,1,2,3),keepdims=True); r=x.mean((1,2,3),keepdims=True)
    s=x.mean((2,3),keepdims=True); a=x.mean((1,3),keepdims=True); c=x.mean(3,keepdims=True)
    pieces={}
    if subtract_room: pieces['room']=r-g
    pieces['subject_given_room' if subtract_room else 'subject_includes_room']=s-(r if subtract_room else g)
    if room_action: pieces['action_given_room']=a-r
    pieces['clip_residual_no_room_action' if not room_action else 'clip_interaction']=c-s-(a-r if room_action else 0)
    pieces['frame_given_clip']=x-c
    mean2=lambda y: np.mean(np.square(y),axis=(0,1,2,3))
    mse={n:mean2(v) for n,v in pieces.items()}; total=mean2(x-g)
    error=float(np.max(np.abs(sum(mse.values())-total)))
    np.testing.assert_allclose(sum(mse.values()),total,rtol=0,atol=1e-6)
    for n,v in pieces.items():
        for other in list(pieces)[:list(pieces).index(n)]:
            if np.max(np.abs(np.mean(v*pieces[other],axis=(0,1,2,3))))>1e-6: raise ValueError('Non-orthogonal components')
    return [dict(component=n,mse_x_mm2=m[0],mse_y_mm2=m[1],mse_z_mm2=m[2],rms_x_mm=np.sqrt(m[0]),
                 rms_y_mm=np.sqrt(m[1]),rms_z_mm=np.sqrt(m[2]),rms_3d_mm=np.sqrt(m.sum()),
                 mean_l2_mm=float(np.linalg.norm(v,axis=-1).mean()),identity_error_mm2=error)
            for n,m,v in [('total',total,x-g),*((n,mse[n],v) for n,v in pieces.items())]]


def corr(a,b):
    a=a-a.mean(0); b=b-b.mean(0); d=np.sqrt((a*a).sum(0)*(b*b).sum(0))
    return np.divide((a*b).sum(0),d,out=np.zeros_like(d,dtype=float),where=d>0)


def step0(records,gt,rooms,people):
    byroom=np.unique(rooms)
    root=gt[:,:,0].reshape(len(byroom),-1,27,50,3)
    var=[]
    for name,kwargs in [('room_and_room_action',{}),('without_room_action',{'room_action':False}),
                        ('room_centered',{})]:
        x=root-root.mean((1,2,3),keepdims=True) if name=='room_centered' else root
        var.extend(dict(scope='all',scheme=name,**r) for r in decompose(x,**kwargs))
    for i,r in enumerate(byroom):
        var.extend(dict(scope=r,scheme='within_room',**v) for v in decompose(root[i:i+1]))
    action_y=(root-root.mean((2,3),keepdims=True)).mean((1,3))[...,1]
    groups={}; boundaries={}
    for room in byroom:
        found=defaultdict(list); boundary=[]; inside=[]; pose_boundary=[]
        for p in sorted(set(people[rooms==room])):
            ix=np.flatnonzero(people==p); rec=[records[i] for i in ix]
            x=gt[ix,:,0].mean(1); f=np.stack([r['features']['F1_power_3'] for r in rec]);
            phase=np.stack([r['phase'] for r in rec]); mag=np.stack([r['cross_magnitude'] for r in rec]);
            theta=np.angle(phase); circ=np.sin(theta-np.angle(np.mean(np.exp(1j*theta),axis=0)))
            for lag in range(1,6):
                found[lag].append(np.stack([corr(z[:-lag],z[lag:]) for z in (x,f,circ,mag)]))
            edge=np.stack([r['ends'] for r in rec]); e=edge[1:,0]-edge[:-1,1]
            boundary.extend(np.linalg.norm(e[:,0],axis=-1)); pose_boundary.extend(np.linalg.norm(e,axis=-1).mean(1))
            inside.extend(r['native_speed'] for r in rec)
        groups[str(room)]={str(l):dict(zip(('pelvis_xyz','logamp_antenna','circular_phase_01_02_12','cross_magnitude_01_02_12'),np.mean(v,0).tolist()))
                           for l,v in found.items()}
        boundaries[str(room)]=dict(root_boundary_mean_mm=float(np.mean(boundary)),root_boundary_p50_mm=float(np.median(boundary)),
                                   pose_boundary_mean_mm=float(np.mean(pose_boundary)),within_native_root_step_mean_mm=float(np.mean(inside)),
                                   boundary_over_within=float(np.mean(boundary)/max(np.mean(inside),1e-12)),notes='Action order is not a timestamp')
    action={str(label):[dict(action=f'A{i+1:02d}',signed_y_mm=float(y[i])) for i in np.argsort(-np.abs(y))[:10]]
            for label,y in [('all',action_y.mean(0)),*zip(byroom,action_y)]}
    drift={str(r):np.sqrt(np.mean((root[i].mean(2)-root[i].mean((1,2),keepdims=True).reshape(-1,1,3))**2,axis=(0,1))).tolist()
           for i,r in enumerate(byroom)}
    from raw_and_features import NONFINITE_KINDS,NEG_INF_PHASE_KINDS
    def nonfinite_summary(rec):
        counts=np.sum([r['nonfinite'] for r in rec],axis=0)
        phase=np.sum([r['neg_inf_phase_counts'] for r in rec],axis=0)
        if phase.sum()!=counts[0,1]: raise AssertionError('Amplitude -Inf phase audit coverage mismatch')
        return dict(**{key:dict(zip(NONFINITE_KINDS,count.tolist())) for key,count in zip(('CSIamp','CSIphase'),counts)},
                    amp_neg_inf_paired_phase=dict(zip(NEG_INF_PHASE_KINDS,phase.tolist())))
    quality=nonfinite_summary(records)
    quality['by_room']={str(room):nonfinite_summary([r for r in records if r['key'][0]==room]) for room in byroom}
    quality['amp_neg_inf_samples']=[]
    for room in byroom:
        sample=[dict(key=list(r['key']),**v) for r in records if r['key'][0]==room for v in r['neg_inf_samples']]
        quality['amp_neg_inf_samples'].extend(sample[:8])
    return dict(variance=var,action_y_top10=action,continuity=groups,segment_boundary=boundaries,within_person_clip_drift_sd_xyz_mm=drift,
                inspected=[dict(key=list(r['key']),fields=r['raw_fields']) for r in records if r['raw_fields']],
                nonfinite_values=[sum(quality[k].values()) for k in ('CSIamp','CSIphase')],nonfinite_by_kind=quality)


def lag_index(anchors,d):
    # d is the correction applied to the CSI timeline, in native 10 Hz frames.
    shifted=np.asarray(anchors)-d
    if (shifted<0).any() or (shifted>=297).any(): raise ValueError('Lag out of range')
    return shifted


def lag_corr(csi,gt,anchors):
    # A CSI recording delayed by +4 needs a timeline correction of -4.
    return {d:float(spearmanr(csi[lag_index(anchors,d)],gt[anchors]).statistic) for d in LAGS}


def fit_ridge(x,y,q,alpha=100.):
    m=x.mean(0); sd=x.std(0).clip(1e-8); a=(x-m)/sd; b=(q-m)/sd
    mu=y.mean(0); target=y-mu; g=a@a.T; g.flat[::len(a)+1]+=alpha
    return b@a.T@solve(g,target,assume_a='pos')+mu


RUNG0_ALPHAS=tuple(10.**np.arange(1,7))


def fit_frame_probe(x,gt,tr,te,*,blocked=False,shuffle_seed=None):
    if np.intersect1d(tr,te).size: raise ValueError('Frame fit/query overlap')
    label_rows=tr if shuffle_seed is None else np.random.default_rng(shuffle_seed).permutation(tr)
    xfit=x[tr]; target=gt[label_rows].reshape(len(tr),-1)
    blocks=np.array_split(np.arange(len(tr)),4 if blocked else 3)
    loss=np.zeros(len(RUNG0_ALPHAS))
    for j in range(1 if blocked else 0,len(blocks)):
        va=blocks[j]; fit=np.concatenate(blocks[:j] if blocked else [b for i,b in enumerate(blocks) if i!=j])
        for i,alpha in enumerate(RUNG0_ALPHAS):
            err=fit_ridge(xfit[fit],target[fit],xfit[va],alpha)-target[va]
            loss[i]+=np.linalg.norm(err.reshape(-1,17,3),axis=-1).mean()
    alpha=RUNG0_ALPHAS[int(np.argmin(loss))]
    pred=fit_ridge(xfit,target,x[te],alpha).reshape(len(te),17,3)
    return pred,np.broadcast_to(median(gt[tr]),pred.shape),alpha


def static_mean_pose(train):
    root=train[:,:1]; return root.mean(0)+(train-root).mean(0)


def split_scores(harness,x,gt,tr,te,*,blocked=False,shuffle_seed=None,with_static_mean=False):
    y,base,alpha=fit_frame_probe(x,gt,tr,te,blocked=blocked,shuffle_seed=shuffle_seed)
    def one(p):
        # True frames are scored once each by padding the harness's frame axis
        # and slicing exact metrics manually for lengths other than 50.
        g=gt[te]; rr=g[:,0]; e=p[:,0]-rr
        rel=p-p[:,:1]; target_rel=g-g[:,:1]
        return np.r_[np.linalg.norm(p-g,axis=-1).mean(),np.linalg.norm(e,axis=-1).mean(),
                     np.linalg.norm(rel-target_rel,axis=-1).mean(),harness.procrustes_recording(rel[None,:,1:],target_rel[None,:,1:])[0],
                     np.mean(e**2,axis=0)]
    avg=np.broadcast_to(static_mean_pose(gt[tr]),y.shape) if with_static_mean else None
    return one(y),one(base),one(avg) if avg is not None else None,alpha


def rung0(records,harness):
    from evaluation import core_metrics
    data=defaultdict(list); curve=defaultdict(list); coherence=defaultdict(list); alpha_counts=defaultdict(dict)
    for record in records:
        room=str(record['key'][0]); coherence[room].append(record['phase_coherence'])
        if 'lag' not in record: continue
        x,energy,g=record['lag']; gt=g[FRAMES]; idx=np.random.default_rng([SEED,record['row']]).permutation(50)
        tr=np.arange(25); te=np.arange(25,50)
        for arm,fit,test,shuffle in [('block50',tr,te,None),('random80',idx[:40],idx[40:],None),
                                     ('frame_shuffle',idx[:40],idx[40:],[SEED,record['row'],8])]:
            p,b,m,alpha=split_scores(harness,x[FRAMES],gt,fit,test,blocked=arm=='block50',shuffle_seed=shuffle,with_static_mean=True)
            data[room,arm].append((record['key'][1],p,b,m)); bucket=alpha_counts[arm]; bucket[str(alpha)]=bucket.get(str(alpha),0)+1
        vel=np.r_[0.,np.linalg.norm(np.diff(g[:,0],axis=0),axis=-1)]
        rel=g-g[:,:1]; vrel=np.r_[0.,np.linalg.norm(np.diff(rel,axis=0),axis=-1).mean(-1)]
        correlations=[lag_corr(e,v,FRAMES) for e in energy.T for v in (vel,vrel)]
        for d in LAGS:
            p,b,_,alpha=split_scores(harness,x[lag_index(FRAMES,d)],gt,tr,te,blocked=True)
            bucket=alpha_counts['lag_block50']; bucket[str(alpha)]=bucket.get(str(alpha),0)+1
            curve[room,d].append((record['key'][1],p,b,[z[d] for z in correlations]))
    def average(rows):
        g=defaultdict(list)
        for s,*v in rows: g[s].append(v)
        return np.nanmean([np.nanmean(v,axis=0) for v in g.values()],axis=0)
    out=[]; lags=[]; shuffle_deltas=[]
    for (room,arm),rows in data.items():
        p,b,m=average(rows); out.append(dict(room=room,method=arm,**core_metrics(p,b[4:])))
        out.append(dict(room=room,method=arm+'/static_median',**core_metrics(b,b[4:])))
        out.append(dict(room=room,method=arm+'/static_mean',**core_metrics(m,b[4:])))
        if arm=='frame_shuffle':
            fields=('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')
            shuffle_deltas.append(dict(room=room,n_clips=len(rows),**dict(zip(fields,(p[:4]-m[:4]).tolist()))))
    for (room,d),rows in curve.items():
        p,b=average([(s,p,b) for s,p,b,_ in rows]); co=average([(s,v) for s,_,_,v in rows])[0]
        lags.append(dict(room=room,lag_native_frames=d,lag_ms=d*100,**core_metrics(p,b[4:]),
                         **dict(zip(('amp_root_speed','amp_relative_speed','cross_root_speed','cross_relative_speed'),[float(x) if np.isfinite(x) else None for x in co]))))
    return dict(metrics=out,lag_curve=lags,frame_shuffle_minus_static_mean=shuffle_deltas,ridge_grid=list(RUNG0_ALPHAS),ridge_alpha_counts=dict(alpha_counts),coherence={r:dict(zip(('p10','p50','p90'),np.quantile(v,[.1,.5,.9],axis=0).tolist())) for r,v in coherence.items()})
