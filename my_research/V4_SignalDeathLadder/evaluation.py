"""Nested Ridge/RBF probes, matched baselines and paired subject summaries."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.linalg import eigh
from config import SEED,ROOMS
from physics import median
from raw_and_features import NAMES

METRICS=('abs_mpjpe_mm','root_err_mm','rel_mpjpe_mm','pa_mpjpe_mm')
ALPHAS=tuple(10.**np.arange(1,7)); RBF_ALPHA=(.001,.01,.1,1.)
LENGTHS=(.5,2.)


def core_metrics(x,ref):
    out=dict(zip(METRICS,map(float,x[:4])))
    for k,a,b in zip('xyz',x[4:],ref):
        out[f'root_rmse_{k}_mm']=float(np.sqrt(a)); out[f'r2_{k}']=float(1-a/b) if b>1e-15 else None
    out['root_rmse_xyz_mm']=np.sqrt(x[4:]).tolist()
    return out


def scale(x,fit,query,*,pca=None):
    fit=np.asarray(fit); query=np.asarray(query)
    if not len(fit) or not len(query) or len(np.unique(fit))!=len(fit) or np.intersect1d(fit,query).size:
        raise ValueError('Overlapping/invalid feature fit and query indices')
    a=x[fit]; avg=a.mean(0); sd=a.std(0).clip(1e-8); a=(a-avg)/sd; b=(x[query]-avg)/sd
    if pca is not None:
        v=np.linalg.svd(a,full_matrices=False)[2][:pca].T; a=a@v; b=b@v
    return a,b


def grid_predict(x,y,fit,q,family):
    a,b=scale(x,fit,q); target=y[fit]; mu=target.mean(0); target=target-mu
    aa=a@a.T; ba=b@a.T
    if family=='Ridge':
        matrices=[(None,aa,ba,ALPHAS)]
    elif family=='RBF':
        ad=np.square(a).sum(1); bd=np.square(b).sum(1)
        sqaa=(ad[:,None]+ad[None,:]-2*aa).clip(0); sqba=(bd[:,None]+ad[None,:]-2*ba).clip(0)
        matrices=[(l,np.exp(-sqaa/(a.shape[1]*l)),np.exp(-sqba/(a.shape[1]*l)),RBF_ALPHA) for l in LENGTHS]
    else: raise ValueError(family)
    for length,k,p,alphas in matrices:
        eigen,v=eigh(k,check_finite=False); pr=p@v; c=v.T@target
        for alpha in alphas:
            yield (length,alpha),pr@(c/(eigen.clip(0)+alpha)[:,None])+mu


def folds(rows,groups,n,seed):
    u=np.unique(groups[rows]); rng=np.random.default_rng(seed)
    if len(u)<2: raise ValueError('Too few independent inner groups')
    for held in np.array_split(rng.permutation(u),min(n,len(u))):
        b=np.isin(groups[rows],held)
        yield rows[~b],rows[b]


def outer_splits(rooms,people,actions):
    allrows=np.arange(len(people))
    for i,p in enumerate(np.unique(people)):
        group=allrows[people==p]
        for fit,test in folds(group,allrows,5,[SEED,i]): yield 'within_person_random5',fit,test,allrows
        for block in range(3):
            mask=(actions[group]//9)==block; yield 'within_person_block3',group[~mask],group[mask],actions//9
        room=rooms[group[0]]; yield 'within_room_loso',allrows[(rooms==room)&(people!=p)],group,people
    if len(np.unique(rooms))==3:
        for room in np.unique(rooms): yield 'cross_room_loro',allrows[rooms!=room],allrows[rooms==room],rooms


def choose(x,y,fit,query,groups,family,seed,classification=False):
    if np.intersect1d(fit,query).size: raise ValueError('Outer fit/query overlap')
    loss=defaultdict(list)
    for tr,va in folds(fit,groups,3,seed):
        for p,z in grid_predict(x,y,tr,va,family):
            if classification:
                seen=np.any(y[tr]>0,axis=0); pred=np.where(seen,z,-np.inf).argmax(1)
                e=np.mean(pred!=y[va].argmax(1))
            else:
                e=np.linalg.norm(z-y[va],axis=1).mean()
            loss[p].append(e)
    best=min(loss,key=lambda p:np.mean(loss[p])); return best,dict(grid_predict(x,y,fit,query,family))[best]


def subject_average(rows,people):
    return np.mean([rows[people==s].mean(0) for s in np.unique(people)],axis=0)


def subject_root_eb(y,room,person,fit,query,people,rooms):
    # Within-room LOSO has no labels from the query subject. The common
    # training-room EB center is the mean of available training-subject means.
    donor=np.unique(people[fit]); means=np.stack([y[fit[people[fit]==s]].mean(0) for s in donor]); return np.broadcast_to(means.mean(0),(len(query),3))


def geometry_train(gt,fit):
    r=gt[fit,:,0,:].mean(1); x=gt[fit]-gt[fit,:,:1]
    return median(r),median(x.reshape(-1,17,3))


def values(pred_root, truth, rel, p_rel):
    rr=truth[...,0,:]; e=pred_root[:,None,:]-rr
    offset=rel[None,None]-(truth-truth[...,:1,:]); clip_error=pred_root-rr.mean(1)
    return np.column_stack((np.linalg.norm(offset+e[...,None,:],axis=-1).mean((1,2)),np.linalg.norm(e,axis=-1).mean(1),
                            p_rel, np.mean(e**2,axis=1), clip_error**2, np.linalg.norm(clip_error,axis=1)))


def top(z,labels,seen):
    order=np.argsort(-np.where(seen,z,-np.inf),axis=-1,kind='stable')
    return np.column_stack((order[:,0]==labels,(order[:,:3]==labels[:,None]).any(1),seen[labels]))


def summarize(book,people,rooms):
    summaries=[]; subjects={}
    for (protocol,feature,method), rows in book.items():
        ids=np.concatenate([x[0] for x in rows]); data=np.concatenate([x[1] for x in rows]); ref=np.concatenate([x[2] for x in rows]);
        subjects[protocol,feature,method]={str(s):data[people[ids]==s].mean(0) for s in np.unique(people[ids])}
        for room in ('all',*np.unique(rooms[ids])):
            keep=np.ones(len(ids),bool) if room=='all' else rooms[ids]==room
            v=subject_average(data[keep],people[ids][keep]); b=subject_average(ref[keep],people[ids][keep]);
            summaries.append(dict(protocol=protocol,feature=feature,method=method,scope=room,subjects=len(set(people[ids][keep])),
                                  reference_r2='train_subject_mean' if protocol.startswith('within_person') else ('equal_donor_root_mean' if protocol=='within_room_loso' else 'source_root_mean'),
                                  gain_root_vs_reference_mm=float(b[1]-v[1]),
                                  clip_mean_root_err_mm=float(v[10]),clip_mean_gain_vs_reference_mm=float(b[10]-v[10]),
                                  **{f'clip_mean_root_rmse_{k}_mm':float(np.sqrt(z)) for k,z in zip('xyz',v[7:10])},
                                  **{f'clip_mean_r2_{k}':float(1-z/u) if u>1e-15 else None for k,z,u in zip('xyz',v[7:10],b[7:10])},
                                  **core_metrics(v[:7],b[4:7])))
    return summaries,subjects


def ladder(x,gt,rooms,people,actions,harness):
    y=gt[:,:,0].mean(1); cls=np.eye(27)[actions]; book=defaultdict(list); cbook=defaultdict(list); picks=[]
    for step,(protocol,fit,q,groups) in enumerate(outer_splits(rooms,people,actions),1):
        if np.intersect1d(fit,q).size: raise AssertionError('Fit/query intersection')
        *_, rel=geometry_train(gt,fit)
        relpred=np.broadcast_to(rel,gt[q].shape)
        p_rel=np.stack((np.linalg.norm(relpred-(gt[q]-gt[q,:,:1]),axis=-1).mean((1,2)),
                         harness.procrustes_recording(relpred[:,:,1:],(gt[q]-gt[q,:,:1])[:,:,1:])),axis=1)
        control=y[fit].mean(0)
        mean=np.broadcast_to(control,(len(q),3)) if protocol!='within_room_loso' else subject_root_eb(y,None,None,fit,q,people,rooms)
        ref=values(mean,gt[q],rel,p_rel)
        def put(feature,method,z): book[protocol,feature,method].append((q,values(z,gt[q],rel,p_rel),ref))
        put('baseline','reference_mean',mean)
        put('baseline','geometric_median',np.broadcast_to(median(y[fit]),(len(q),3)))
        action_bank={a:median(y[fit[actions[fit]==a]]) for a in np.unique(actions[fit])}; fallback=median(y[fit]);
        put('baseline','action_static',np.stack([action_bank.get(a,fallback) for a in actions[q]]))
        rng=np.random.default_rng([SEED,step]); shuffled=y.copy();
        # Within each training donor, permute complete clip labels; no test GT moves into fit.
        for donor in np.unique(people[fit]):
            ix=fit[people[fit]==donor]; shuffled[ix]=y[rng.permutation(ix)]
        for name in NAMES:
            for fam in ('Ridge','RBF'):
                picked,pred=choose(x[name],y,fit,q,groups,fam,[SEED,step]); put(name,fam,pred)
                picks.append(dict(protocol=protocol,feature=name,method=fam,held=list(np.unique(people[q])),length=picked[0],alpha=picked[1]))
                if protocol!='cross_room_loro':
                    # Same source-selected tuning; refit on shuffled labels as a fixed placebo.
                    sh=dict(grid_predict(x[name],shuffled,fit,q,fam))[picked]; put(name,fam+'/clip_label_shuffle',sh)
            if protocol in ('within_room_loso','cross_room_loro') and name in NAMES[2:]:
                present=np.any(cls[fit]>0,axis=0)
                _,z=choose(x[name],cls,fit,q,groups,'Ridge',[SEED,step],classification=True)
                cbook[protocol,name].append((q,top(z,actions[q],present)))
        if step%12==0: print(f'Nested outer split {step}: {protocol}',flush=True)
    rows,by=summarize(book,people,rooms); cl=[]
    for (protocol,feature),rr in cbook.items():
        ix=np.concatenate([u for u,_ in rr]); v=np.concatenate([z for _,z in rr]);
        for room in ('all',*np.unique(rooms[ix])):
            m=np.ones(len(ix),bool) if room=='all' else rooms[ix]==room
            a=subject_average(v[m],people[ix[m]]); cl.append(dict(protocol=protocol,feature=feature,scope=room,top1=float(a[0]),top3=float(a[1]),test_labels_seen_fraction=float(a[2])))
    return rows,by,cl,picks


def collision(x,gt,rooms,people,actions,selected):
    root=gt[:,:,0].mean(1); shuffled=root.copy(); rng=np.random.default_rng(SEED)
    for p in np.unique(people):
        idx=np.flatnonzero(people==p); shuffled[idx]=root[rng.permutation(idx)]
    buckets=defaultdict(list); edges=(0,1,5,10,25,50,100)
    for room in np.unique(rooms):
        ids=np.flatnonzero(rooms==room)
        for p,q in combinations(np.unique(people[ids]),2):
            left=ids[people[ids]==p]; right=ids[people[ids]==q]; fit=ids[~np.isin(people[ids],[p,q])]
            if not len(fit): raise ValueError('Collision scaler needs a third person')
            same=(actions[left,None]==actions[right]).ravel();
            d=np.abs(root[left,None]-root[right]).reshape(-1,3); null=np.abs(shuffled[left,None]-shuffled[right]).reshape(-1,3)
            for feature in dict.fromkeys((selected,'F7_F3_locked','F7_linear_fixed','F8_concat_all')):
                _,z=scale(x[feature],fit,np.r_[left,right]); a,b=z[:len(left)],z[len(left):]; prod=a@b.T
                eu=(np.square(a).sum(1)[:,None]+np.square(b).sum(1)[None,:]-2*prod).clip(0)**.5
                den=np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(b,axis=1)[None,:]
                co=1-np.divide(prod,den,out=np.zeros_like(prod),where=den>1e-12).clip(-1,1)
                for dist,metric in [(eu,'euclidean'),(co,'cosine')]:
                    for name,mask,target in [('same_action',same,d),('different_action',~same,d),('shuffle_same_action',same,null),('shuffle_different_action',~same,null)]:
                        v=target[mask]; vec=np.column_stack((dist.ravel()[mask],v,np.linalg.norm(v,axis=1)))
                        for scope in ('all',str(room)): buckets[scope,feature,metric,name].append(vec)
    out=[]
    for (scope,f,m,group),rows in buckets.items():
        data=np.concatenate(rows); z=data[np.argsort(data[:,0],kind='stable')]; bounds=np.ceil(np.array(edges)*len(z)/100).astype(int)
        near=z[:bounds[1],4].mean(); far=z[bounds[-2]:,4].mean()
        for i,(first,last) in enumerate(zip(bounds,bounds[1:])):
            if first==last: continue
            a=z[first:last]; v=a.mean(0)
            out.append(dict(scope=scope,feature=f,distance=m,pair_type=group,percentile=f'{edges[i]}–{edges[i+1]}',n=len(a),distance_mean=v[0],
                            x_abs_mm=v[1],y_abs_mm=v[2],z_abs_mm=v[3],l2_mm=v[4],near_over_far_3d=float(near/far) if far else None))
    return out


def paired(by):
    p=[]; rng=np.random.default_rng(SEED)
    # Fixed contrasts (no selection on the reporting folds).
    for protocol in sorted({k[0] for k in by}):
        ref=by[protocol,'baseline','reference_mean']; ids=sorted(ref); signs=rng.choice((-1.,1.),(10_000,len(ids)))
        for f in NAMES[1:]:
            for m in ('Ridge','RBF'):
                for endpoint,i in [('root_err_mm',1)]:
                    b=by[protocol,f,m]; d=np.array([b[s][i]-ref[s][i] for s in ids]); obs=d.mean()
                    prob=(1+np.sum(np.abs(signs@d/len(d))>=abs(obs)-1e-12))/10001
                    p.append(dict(family=protocol,feature=f,method=m,endpoint=endpoint,n=len(ids),delta_mm=float(obs),wins=int((d<0).sum()),p=float(prob)))
        rr=sorted([x for x in p if x['family']==protocol],key=lambda a:a['p']); running=0.
        for i,r in enumerate(rr): running=max(running,min(1.,(len(rr)-i)*r['p'])); r['holm_p']=running
    return p
