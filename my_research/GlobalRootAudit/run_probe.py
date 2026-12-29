"""Step 19: absolute-root audit, frozen Step 18b relative pose, and physics probes."""
from __future__ import annotations
import argparse, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import t
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
GEMINI = HERE.parent
sys.path.insert(0, str(BENCH))
import my_method
my_method.__path__ = [str(GEMINI), *my_method.__path__]
from my_method.SSMDecodeScreen import build_cache as shared
from my_method.GeoRoutingProbe import run_probe as geo
from my_method.TimeFreqProtoProbe import run_probe as tf
from my_method.SpecCNNProtoProbe import run_probe as spec
from scipy import fft, io

ROOMS = tuple(shared.ROOMS); ACTIONS = tuple(shared.ACTIONS); KEYS = tuple(shared.KEYS)
ROOM, PERSON, ACTION = np.asarray(KEYS).T
ALLOWED = frozenset(KEYS); SEED = 42; DRAWS = 10_000
TARGET_FRAMES = np.linspace(10, 285, 50, dtype=int)
ALPHAS = (.1, 1., 10., 100., 1000., 10000., 100000., 1000000.)
CACHE = HERE / 'root_phys_features_E01_E03.npz'; LOGIT_CACHE = HERE / 'step18b_logits_E01_E03.npz'
OUTPUT = HERE / 'global_root_audit_E01_E03.json'; VERSION = 'global-root-v2'


def guard_path(path):
    p = Path(path)
    for part in p.parts:
        if re.fullmatch(r'E04|S(?:3[1-9]|40)|env_lag4|csi_cache', part, re.I):
            raise ValueError(f'Forbidden path: {p}')
    return p


def validate_key(key):
    key = tuple(key)
    if key not in ALLOWED:
        raise ValueError(f'Outside E01-E03 allowlist: {key}')
    return key


def read_gt(root, key):
    key = validate_key(key); root = guard_path(root).absolute()
    path = guard_path(root.joinpath(*key, 'ground_truth.npy'))
    if path.resolve() != path: raise ValueError(f'Redirected ground truth: {path}')
    gt = np.load(path, allow_pickle=False)
    if gt.shape != (297, 17, 3) or gt.dtype.kind != 'f' or not np.isfinite(gt).all():
        raise ValueError(f'Invalid ground truth: {path}')
    return gt[TARGET_FRAMES].astype(np.float64) * 1000.


def vertical_axis(abs_pose):
    mean = np.asarray(abs_pose, dtype=np.float64).mean(axis=(0, 1))
    rel = mean - mean[0]
    axis = int(np.argmax(np.ptp(abs_pose.mean(axis=(0, 1)), axis=0)))
    order = np.argsort(rel[:, axis])
    v = rel[order[-1]] - rel[order[0]]
    return axis, int(np.sign(v[axis]) or 1), v.tolist()


def metric_arrays(root_pred, rel_pred, gt):
    root_pred = np.asarray(root_pred, float); rel_pred = np.asarray(rel_pred, float)
    gt = np.asarray(gt, float)
    if root_pred.shape != (len(gt), 3) or rel_pred.shape != (len(gt), 16, 3): raise ValueError('Bad metric shapes')
    pred = np.concatenate((np.broadcast_to(root_pred[:, None, None, :], (len(gt), 50, 1, 3)),
                           np.broadcast_to(root_pred[:, None, None, :] + rel_pred[:, None], (len(gt), 50, 16, 3))), axis=2)
    err = np.linalg.norm(pred - gt, axis=-1)
    root_err = err[:, :, 0]
    return err.mean(axis=(1, 2)), root_err.mean(axis=1), np.sqrt(np.mean((pred[:, :, 0, :] - gt[:, :, 0, :]) ** 2, axis=1))


def rel_metric(rel_pred, rel_gt):
    rel_gt=np.asarray(rel_gt,float); rel_pred=np.asarray(rel_pred,float)
    if rel_gt.ndim==3: rel_gt=np.broadcast_to(rel_gt[:,None],(len(rel_gt),50,16,3))
    if rel_gt.ndim!=4: raise ValueError("Bad relative ground truth shape")
    root=np.zeros((len(rel_gt),50,1,3),float)
    pred_rel=np.broadcast_to(rel_pred[:,None],(len(rel_gt),50,16,3))
    pred=np.concatenate((root,pred_rel),axis=2)
    fake=np.concatenate((root,rel_gt),axis=2)
    return np.linalg.norm(pred-fake,axis=-1).mean(axis=(1,2))

def group_metrics(values, roots, xyz, names, actions):
    static = np.isin(actions, getattr(shared, 'STATIC', ()))
    masks = {'overall': np.ones(len(names), bool), 'large_18': ~static, 'static_root_9': static}
    masks.update({r: names[:,0] == r for r in ROOMS})
    out = {}
    for name, mask in masks.items():
        out[name] = dict(abs_mpjpe_mm=float(values[mask].mean()), root_err_mm=float(roots[mask].mean()),
                         root_rmse_xyz_mm=np.sqrt(np.mean(xyz[mask]**2, axis=0)).tolist(), n=int(mask.sum()))
    out['by_subject'] = {s: dict(abs_mpjpe_mm=float(values[names[:,1]==s].mean()), root_err_mm=float(roots[names[:,1]==s].mean())) for s in sorted(set(names[:,1]))}
    out['by_action'] = {a: dict(abs_mpjpe_mm=float(values[names[:,2]==a].mean()), root_err_mm=float(roots[names[:,2]==a].mean())) for a in ACTIONS}
    return out


def evaluate(root_pred, rel_pred, gt, names):
    v, r, xyz = metric_arrays(root_pred, rel_pred, gt)
    return group_metrics(v, r, xyz, names, names[:,2]), v, r


def geom_median(x, tol=1e-7, max_iter=100):
    x = np.asarray(x, float); y = x.mean(0)
    for _ in range(max_iter):
        d = np.linalg.norm(x-y, axis=1); w = 1./np.maximum(d, 1e-12); z = (x*w[:,None]).sum(0)/w.sum()
        if np.linalg.norm(z-y) < tol: return z
        y = z
    return y


def root_prototypes(abs_root, fit, actions, people):
    rec = abs_root.mean(1); const = geom_median(rec[fit])
    by_sub = {s: rec[np.array(people)==s].mean(0) for s in sorted(set(people))}
    centered = rec - np.stack([by_sub[s] for s in people])
    delta = np.stack([geom_median(centered[fit][actions[fit] == a]) for a in ACTIONS])
    return const, delta


def tof_proxy(h):
    """ToF/CIR summaries with raw-frequency phase-difference statistics.

    ``x`` stays in the original [subcarrier, time] frequency layout.  The
    aligned CIR is used only for the PDP/peak summaries; all adjacent-
    subcarrier phase features are computed from the unaligned raw spectrum.
    """
    h = np.asarray(h, np.complex128)
    if h.shape[0:2] != (3, 114):
        raise ValueError(f'Bad CSI shape for tof_proxy: {h.shape}')
    rows=[]
    for a in range(3):
        x=h[a]  # [114, T], raw subcarrier frequency domain
        cir=fft.ifft(x*np.hanning(114)[:,None], n=128, axis=0)
        power=np.abs(cir)**2; peak=np.argmax(power,axis=0)
        aligned=np.stack([np.roll(cir[:,j],-int(peak[j])) for j in range(cir.shape[1])],1)
        pdp=np.mean(np.abs(aligned)**2,axis=1)
        q=pdp/(pdp.sum()+1e-12); d=np.minimum(np.arange(128),128-np.arange(128))
        mean=float((q*d).sum()); rms=float(np.sqrt((q*(d-mean)**2).sum())); peakratio=float(np.log((pdp.max()+1e-12)/(pdp.mean()+1e-12)))
        neigh=[float(pdp[d <= k].sum()/(pdp.sum()+1e-12)) for k in (1,3,8)]
        rows += [mean,rms,peakratio,*neigh]
        # Keep the dynamic-energy proxy explicit in the raw frequency domain.
        dyn=np.mean(np.abs(x-x.mean(1,keepdims=True))**2)/(np.mean(np.abs(x)**2)+1e-12)
        rows.append(float(dyn))
        z=x[1:, :] * x[:-1, :].conj()  # [113, T]
        u=z/(np.abs(z)+1e-12)
        cm=u.mean(); time_cm=u.mean(axis=0)
        rows += [float(cm.real),float(cm.imag),float(abs(cm)),
                 float(time_cm.real.std()),float(time_cm.imag.std()),
                 float(np.angle(u).mean())]
    return np.asarray(rows, np.float32)


def aoa_proxy(h):
    h=np.asarray(h,np.complex128); out=[]
    bands=(slice(None),slice(0,38),slice(38,76),slice(76,114))
    for i,j in ((0,1),(1,2),(0,2)):
        c=h[i]*h[j].conj(); dyn=(h[i]-h[i].mean(1,keepdims=True))*(h[j]-h[j].mean(1,keepdims=True)).conj()
        u=c/(np.abs(c)+1e-12)
        cm=u.mean(axis=(0,1))
        out += [float(cm.real),float(cm.imag),float(abs(cm))]
        for sl in bands[1:]:
            q=u[sl,:].mean(); out += [float(q.real),float(q.imag)]
        q=(dyn/(np.abs(dyn)+1e-12)).mean(); out += [float(q.real),float(q.imag),float(abs(q))]
    return np.asarray(out,np.float32)


def rssi_proxy(a):
    l=np.log1p(np.maximum(np.asarray(a,float),0)); out=[]
    for x in l:
        q=np.percentile(x,[10,25,50,75,90]); out += [float(x.mean()),float(x.std()),float(q[2]),float(q[3]-q[1]),float(q[0]),float(q[4])]
    means=l.mean(axis=(1,2)); out += [float(means[0]-means[1]),float(means[1]-means[2]),float(means[0]-means[2])]
    bands=(slice(0,38),slice(38,76),slice(76,114))
    bm=np.stack([[x[sl].mean() for sl in bands] for x in l])
    out += bm.ravel().tolist(); out += (bm[:,2]-bm[:,0]).tolist()
    return np.asarray(out,np.float32)


def phys_features(a,h):
    vals=[rssi_proxy(a),tof_proxy(h),aoa_proxy(h)]
    z=np.concatenate(vals).astype(np.float32)
    if z.shape != (33+39+36,) or not np.isfinite(z).all(): raise ValueError(f'Bad physics feature shape {z.shape}')
    return z


def raw_read_unscaled(root, key):
    """Read only CSIamp/CSIphase, without per-recording amplitude scaling."""
    root=guard_path(root).absolute(); key=validate_key(key)
    folder=guard_path(root.joinpath(*key,'wifi-csi'))
    packets=2970; a=np.empty((3,114,packets),np.float32); h=np.empty((3,114,packets),np.complex128)
    for frame in range(297):
        path=guard_path(folder/f'frame{frame+1:03d}.mat')
        if path.resolve()!=path: raise ValueError(f'Redirected CSI frame: {path}')
        mat=io.loadmat(path, variable_names=('CSIamp','CSIphase'))
        amp=np.asarray(mat['CSIamp'],dtype=np.float32)
        phase=np.asarray(mat['CSIphase'],dtype=np.float32)
        if amp.shape != (3,114,10) or phase.shape != (3,114,10):
            raise ValueError(f'Unexpected raw shapes at {path}: amp={amp.shape}, phase={phase.shape}')
        valid_amp=np.isfinite(amp); amp=np.where(valid_amp,amp,0.)
        amp=np.maximum(amp,0.)
        valid_phase=np.isfinite(phase); phase=np.where(valid_phase,phase,0.)
        sl=slice(frame*10,(frame+1)*10)
        a[...,sl]=amp
        h[...,sl]=np.where(valid_amp & valid_phase, amp*np.exp(1j*phase), 0.)
    return a,h,None


def raw_physics(root,key):
    a,h,_=raw_read_unscaled(root,key); return phys_features(a,h)


def build_phys_cache(root, workers=4):
    shape=(len(KEYS),108); x=np.zeros(shape,np.float32); roots=np.zeros((len(KEYS),50,3),np.float64); done=np.zeros(len(KEYS),bool)
    if CACHE.exists():
        with np.load(CACHE,allow_pickle=False) as z:
            if z['version'].item()==VERSION and np.array_equal(z['keys'],KEYS):
                x[:]=z['features']; roots[:]=z['abs_root']; done[:]=z['done']
                if not np.isfinite(x[done]).all() or not np.isfinite(roots[done]).all(): raise ValueError('Nonfinite root cache')
            else:
                print(f'Rebuilding root/physics cache for {VERSION}',flush=True)
    root=guard_path(root).absolute()
    def save():
        tmp=CACHE.with_suffix('.tmp')
        with tmp.open('wb') as f: np.savez(f,version=VERSION,keys=KEYS,features=x,abs_root=roots,done=done,dataset_root=str(root))
        tmp.replace(CACHE)
    missing=np.flatnonzero(~done); print(f'Root/physics cache: {done.sum()}/{len(KEYS)} present',flush=True)
    def work(i):
        gt=read_gt(root,KEYS[i]); return i,gt[:,0,:],raw_physics(root,KEYS[i])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(missing),10):
            fs=[pool.submit(work,int(i)) for i in missing[start:start+10]]
            for f in fs:
                i,r,z=f.result(); roots[i]=r; x[i]=z; done[i]=True
            save()
            if done.sum()%50==0 or done.all(): print(f'Root/physics cache: {done.sum()}/{len(KEYS)}',flush=True)
    if not done.all(): raise ValueError('Incomplete root cache')
    return x,roots


def standardize(train,test):
    mu=train.mean(0); sd=train.std(0).clip(1e-8); return (train-mu)/sd,(test-mu)/sd,mu,sd


def ridge_fit_select(x,y,rooms,train_idx,val_idx):
    rows=[]
    for alpha in ALPHAS:
        pred=[]
        for tr,va in ((train_idx,val_idx),):
            z,zz,mu,sd=standardize(x[tr],x[va]); m=Ridge(alpha=alpha).fit(z,y[tr]); pred.append(m.predict(zz))
        rows.append((alpha,float(np.mean((pred[0]-y[val_idx])**2))))
    return min(rows,key=lambda q:(q[1],q[0]))[0]


def ridge_inner(x,y,rooms):
    uniq=np.unique(rooms); preds=[]; errs=[]
    for tr_room in uniq:
        tr=np.flatnonzero(rooms==tr_room); va=np.flatnonzero(rooms!=tr_room)
        alpha=[]
        for d in range(3): alpha.append(ridge_fit_select(x,y,rooms,tr,va))
        z,zz,mu,sd=standardize(x[tr],x[va]); ms=[Ridge(alpha=a).fit(z[:, :],y[tr,d]) for d,a in enumerate(alpha)]
        p=np.column_stack([m.predict(zz) for m in ms]); preds.append(p); errs.append(float(np.sqrt(np.mean((p-y[va])**2))))
    return np.asarray([min([ridge_fit_select(x,y,rooms,np.flatnonzero(rooms==r),np.flatnonzero(rooms!=r)) for r in uniq],key=lambda a:a) for _ in range(3)]) if False else None


def select_ridge(x,y,rooms):
    uniq=np.unique(rooms); scores=np.zeros((3,len(ALPHAS)))
    for j,a in enumerate(ALPHAS):
        for train_room in uniq:
            tr=np.flatnonzero(rooms==train_room); va=np.flatnonzero(rooms!=train_room); z,zz,_,_=standardize(x[tr],x[va]); m=Ridge(alpha=a).fit(z,y[tr]); scores[:,j]+=((m.predict(zz)-y[va])**2).mean(0)
    chosen=np.asarray(ALPHAS)[np.argmin(scores,axis=1)]; return chosen,scores


def fit_predict_ridge(x,y,xt,alpha):
    z,zz,mu,sd=standardize(x,xt); ms=[Ridge(alpha=float(a)).fit(z,y[:,d]) for d,a in enumerate(alpha)]; return np.column_stack([m.predict(zz) for m in ms]),(mu,sd)



def select_same_alpha(x,y):
    scores=np.zeros((3,len(ALPHAS))); folds=np.array_split(np.arange(len(x)),5)
    for va in folds:
        tr=np.setdiff1d(np.arange(len(x)),va)
        if not len(tr) or not len(va): continue
        z,zz,_,_=standardize(x[tr],x[va])
        for j,a in enumerate(ALPHAS):
            m=Ridge(alpha=a).fit(z,y[tr]); scores[:,j]+=((m.predict(zz)-y[va])**2).mean(0)
    return np.asarray(ALPHAS)[np.argmin(scores,axis=1)]
def same_room_probe(x,target,names):
    out={}
    for room in ROOMS:
        idx=np.flatnonzero(names[:,0]==room); people=np.unique(names[idx,1]); rows=[]
        for fold in np.array_split(people,5):
            tr=np.flatnonzero(np.isin(names[idx,1],np.setdiff1d(people,fold))); va=np.flatnonzero(np.isin(names[idx,1],fold)); tr=idx[tr]; va=idx[va]
            alpha=select_same_alpha(x[tr],target[tr]); p,_=fit_predict_ridge(x[tr],target[tr],x[va],alpha); rows.append(dict(alpha=alpha.tolist(),r2=[float(r2_score(target[va,d],p[:,d])) for d in range(3)],rmse=np.sqrt(np.mean((p-target[va])**2,0)).tolist()))
        out[room]=rows
    return out


def _cache_arrays_by_fold(prefixes, n):
    return {f'{prefix}_{room}': np.full((n,27), np.nan, dtype=np.float64)
            for prefix in prefixes for room in ROOMS}


def build_logits_cache(x105,specx,y,device):
    labels=np.array([geo.prior.ACTION_MAP[a] for a in ACTION]); n=len(KEYS)
    arrays=_cache_arrays_by_fold(('oof_tf','oof_cnn','oof_fused','held_tf','held_cnn','held_fused'),n)
    rel=np.full((n,16,3),np.nan); const=np.full((n,16,3),np.nan); meta={}
    if LOGIT_CACHE.exists():
        with np.load(LOGIT_CACHE,allow_pickle=False) as z:
            if z['version'].item()==VERSION and np.array_equal(z['keys'],KEYS):
                expected=set(arrays)|{'rel_pred','const_rel_pred','meta','version','keys'}
                if expected.issubset(set(z.files)):
                    return {k:z[k] for k in arrays},z['rel_pred'],z['const_rel_pred'],json.loads(z['meta'].item())
            print(f'Rebuilding logits cache for {VERSION}',flush=True)
    for held_room in ROOMS:
        split=shared.split_fold(held_room); fit=np.flatnonzero(np.isin(PERSON,split['fit'])); sel=np.flatnonzero(np.isin(PERSON,split['select'])); held=np.flatnonzero(np.isin(PERSON,split['held'])); source=np.sort(np.r_[fit,sel])
        print(f'Logits {held_room}: training Step 18b-compatible source models',flush=True)
        models,params=spec.fit_fold(specx,x105,y,ACTION,ROOM,source,device=device,verbose=True)
        tfp,cnnp,fp=params['tf105'],params['cnn'],params['fusion']
        held_tf=spec.tf_fit_predict(x105[source],ACTION[source],x105[held],tfp['C'])/tfp['T']
        held_cnn=np.mean([spec.cnn_logits(m,specx[held]) for m in models],0)/cnnp['T']
        held_fused=fp['alpha']*held_cnn+(1-fp['alpha'])*held_tf
        arrays[f'held_tf_{held_room}'][held]=held_tf
        arrays[f'held_cnn_{held_room}'][held]=held_cnn
        arrays[f'held_fused_{held_room}'][held]=held_fused
        # Exactly two source-room cross predictions, kept under this outer fold.
        for tr_room,va_room in ((r,s) for r in ROOMS if r!=held_room for s in ROOMS if s!=held_room and s!=r):
            tr=np.flatnonzero(ROOM==tr_room); va=np.flatnonzero(ROOM==va_room)
            model=spec.train_cnn(specx[tr],labels[tr],cnnp['wd'],cnnp['dropout_p'],42,device,spec.EPOCHS)
            cv=spec.cnn_logits(model,specx[va])/cnnp['T']
            tv=spec.tf_fit_predict(x105[tr],ACTION[tr],x105[va],tfp['C'])/tfp['T']
            arrays[f'oof_cnn_{held_room}'][va]=cv
            arrays[f'oof_tf_{held_room}'][va]=tv
            arrays[f'oof_fused_{held_room}'][va]=fp['alpha']*cv+(1-fp['alpha'])*tv
        proto=geo.prior.static_prototypes(y,ACTION,fit); p=softmax(held_fused,axis=1)
        conf,_=geo.entropy_gate(p,fp['gamma0'])
        rel[held]=geo.apply_gate(p,fp['gamma0']*conf,proto); const[held]=proto['global']
        meta[held_room]=dict(fit=fit.tolist(),select=sel.tolist(),source=source.tolist(),held=held.tolist(),
            params={k:{q:v for q,v in params[k].items() if q not in ('cnn_grid','fusion_grid')} for k in ('tf105','cnn','fusion')})
    tmp=LOGIT_CACHE.with_suffix('.tmp')
    with tmp.open('wb') as f: np.savez(f,version=VERSION,keys=KEYS,**arrays,rel_pred=rel,const_rel_pred=const,meta=json.dumps(meta))
    tmp.replace(LOGIT_CACHE)
    return arrays,rel,const,meta


def _logit_rows(logits, rows, full_n):
    """Select rows from either a full [N,27] cache array or a compact array."""
    logits=np.asarray(logits)
    rows=np.asarray(rows,dtype=int)
    if logits.ndim != 2 or logits.shape[1] != 27:
        raise ValueError(f'Bad logits shape: {logits.shape}')
    if logits.shape[0] == full_n:
        return logits[rows]
    if logits.shape[0] == len(rows):
        return logits
    raise ValueError(f'Logits rows {logits.shape[0]} do not match full={full_n} or selected={len(rows)}')


def _route_from_params(logits, const, delta, rows, T0, g0):
    p=softmax(_logit_rows(logits,rows,len(ROOM)),axis=1)
    cf=np.clip(1-(-(p*np.log(p+1e-12)).sum(1)/np.log(27)),0,1)
    return const + g0*cf[:,None]*(p@delta)


def route_root(abs_root, oof_logits_source, held_logits, fit, source, held, y=None, perm=None, return_shared=False):
    """Route roots using source-only Inner-LORO selection and held-only inference.

    ``oof_logits_source`` is read only on ``source`` during selection; the
    separately supplied ``held_logits`` is read only on ``held`` at inference.
    Held root coordinates are never consulted by this function.
    """
    abs_root=np.asarray(abs_root,float); source=np.asarray(source,int); held=np.asarray(held,int)
    const,delta=root_prototypes(abs_root,fit,ACTION,PERSON); groups=[]; trrooms=np.unique(ROOM[source])
    if len(trrooms)!=2: raise ValueError('route_root requires exactly two source rooms')
    loros=((trrooms[0],trrooms[1]),(trrooms[1],trrooms[0]))
    # Axis-specific Inner-LORO selection.
    for d in range(3):
        trials=[]
        for T0,g0 in product((.5,1.,1.5,2.,3.),(0,.2,.4,.6,.8,1.)):
            ee=[]
            for tr_room,va_room in loros:
                tridx=source[ROOM[source]==tr_room]; idx=source[ROOM[source]==va_room]
                c0,da=root_prototypes(abs_root,tridx,ACTION,PERSON)
                pred=_route_from_params(oof_logits_source,c0,da,idx,T0,g0)
                ee.extend((pred[:,d]-abs_root[idx].mean(1)[:,d])**2)
            trials.append((float(np.mean(ee)),T0,g0))
        groups.append(min(trials,key=lambda q:(q[0],q[2],q[1])))
    pred=np.empty((len(held),3),float)
    for d,q in enumerate(groups): pred[:,d]=_route_from_params(held_logits,const,delta,held,q[1],q[2])[:,d]
    # A shared (T,gamma0) control, selected once on 3-D Inner-LORO error.
    shared_trials=[]
    for T0,g0 in product((.5,1.,1.5,2.,3.),(0,.2,.4,.6,.8,1.)):
        ee=[]
        for tr_room,va_room in loros:
            tridx=source[ROOM[source]==tr_room]; idx=source[ROOM[source]==va_room]
            c0,da=root_prototypes(abs_root,tridx,ACTION,PERSON)
            q=_route_from_params(oof_logits_source,c0,da,idx,T0,g0)
            ee.extend((q-abs_root[idx].mean(1)).ravel())
        shared_trials.append((float(np.mean(np.asarray(ee)**2)),T0,g0))
    shared_group=min(shared_trials,key=lambda q:(q[0],q[2],q[1]))
    shared_pred=_route_from_params(held_logits,const,delta,held,shared_group[1],shared_group[2])
    if return_shared:
        return pred,groups,const,delta,shared_pred,shared_group
    return pred,groups,const,delta


def paired_tests(scores,pairs):
    people=sorted(next(iter(scores.values()))['by_subject']); rng=np.random.default_rng(SEED); signs=rng.choice((-1.,1.),size=(DRAWS,len(people))); rows=[]
    for a,b,metrics in pairs:
        for metric in metrics:
            d=np.array([scores[a]['by_subject'][s][metric]-scores[b]['by_subject'][s][metric] for s in people]); mean=float(d.mean()); p=float((np.count_nonzero(np.abs(signs@d/len(d))>=abs(mean)-1e-12)+1)/(DRAWS+1)); rows.append(dict(arm=a,reference=b,metric=metric,mean_delta_mm=mean,p=p,subjects=len(d)))
    for rank,row in enumerate(sorted(rows,key=lambda r:r['p'])): row['p_holm']=min(1.,max([0]+[(len(rows)-j)*r['p'] for j,r in enumerate(sorted(rows,key=lambda r:r['p'])[:rank+1])]))
    return rows


def decompose(abs_root):
    """Five-layer orthogonal decomposition of absolute root trajectories."""
    abs_root=np.asarray(abs_root,float); rec=abs_root.mean(1); global_mean=rec.mean(0)
    room_mean={r:rec[ROOM==r].mean(0) for r in ROOMS}
    subj_mean={s:rec[PERSON==s].mean(0) for s in np.unique(PERSON)}
    # One recording per (subject, action), balanced over the three rooms.
    rec_sa={(s,a):rec[(PERSON==s)&(ACTION==a)].mean(0)
            for s in np.unique(PERSON) for a in ACTIONS}
    action_main={a:np.mean([rec_sa[(s,a)]-subj_mean[s] for s in np.unique(PERSON)],axis=0)
                 for a in ACTIONS}
    spot={(s,a):rec_sa[(s,a)]-subj_mean[s]-action_main[a]
          for s in np.unique(PERSON) for a in ACTIONS}
    comp={k:np.zeros_like(abs_root) for k in
          ('room','subject','action_main','subj_x_action_spot','dynamic')}
    for i in range(len(KEYS)):
        r,s,a=ROOM[i],PERSON[i],ACTION[i]
        comp['room'][i]=room_mean[r]-global_mean
        comp['subject'][i]=subj_mean[s]-room_mean[r]
        comp['action_main'][i]=action_main[a]
        comp['subj_x_action_spot'][i]=spot[(s,a)]
        comp['dynamic'][i]=abs_root[i]-rec[i]
    variance={k:np.mean(v*v,axis=(0,1)).tolist() for k,v in comp.items()}
    total=np.mean((abs_root-global_mean)**2,axis=(0,1))
    # Keep the exact arithmetic check visible in the report.
    if not np.allclose(np.sum(np.asarray(list(variance.values())),axis=0),total,atol=1e-6,rtol=0):
        raise AssertionError('H19a five-layer variance does not conserve total variance')
    pct={k:(np.asarray(v)/np.maximum(total,1e-12)*100).tolist() for k,v in variance.items()}
    return dict(global_mean_mm=global_mean.tolist(),variance_mm2=variance,percentage=pct,
                components={k:v.tolist() for k,v in comp.items()},
                room_stats={r:dict(mean=rec[ROOM==r].mean(0).tolist(),std=rec[ROOM==r].std(0).tolist()) for r in ROOMS})


def inner_loro_probe(x,target,rooms):
    """Return source-only two-room LORO predictions, errors and chosen alphas."""
    rooms=np.asarray(rooms); target=np.asarray(target,float); preds=[]; truth=[]; fold_meta=[]
    uniq=np.unique(rooms)
    if len(uniq)!=2: raise ValueError('Inner-LORO requires two source rooms')
    for va_room in uniq:
        va=np.flatnonzero(rooms==va_room); tr=np.flatnonzero(rooms!=va_room)
        alpha=np.asarray([ridge_fit_select(x,target,rooms,tr,va) for _ in range(3)])
        p,_=fit_predict_ridge(x[tr],target[tr],x[va],alpha)
        preds.append(p); truth.append(target[va]); fold_meta.append(dict(validation_room=str(va_room),alpha=alpha.tolist()))
    pred=np.concatenate(preds); truth=np.concatenate(truth)
    return float(np.sqrt(np.mean((pred-truth)**2))), pred, truth, fold_meta


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',choices=('cuda','cpu'),default='cuda'); ap.add_argument('--workers',type=int,default=4); args=ap.parse_args()
    if args.device=='cuda':
        import torch
        if not torch.cuda.is_available(): ap.error('CUDA unavailable')
    start=time.perf_counter(); root=guard_path(GEMINI.parents[2]/'my_dataset')
    x105,y,root_dyn=geo.load_data(); names=np.asarray(KEYS); gt=np.stack([read_gt(root,k) for k in KEYS])
    abs_root=gt[:,:,0]; rel_gt=gt[:, :, 1:] - abs_root[:,:,None]
    np.testing.assert_allclose(rel_gt/1000,y,rtol=0,atol=1e-3)
    axis,sign,vec=vertical_axis(gt); print(f'vertical_axis={axis}, sign={sign}, vector={vec}',flush=True)
    with np.load(spec.CACHE,allow_pickle=False) as z: specx=z['features'].astype(np.float32)
    phys,_=build_phys_cache(root,args.workers)
    logits,rel_pred,const_rel,log_meta=build_logits_cache(x105,specx,y,args.device)
    rel_pred=np.asarray(rel_pred,dtype=float)*1000.; const_rel=np.asarray(const_rel,dtype=float)*1000.
    checks={}
    # Build baselines and the two H19b routing arms.
    pred_roots={}; rel_arms={}; scores={}; fold_meta={}
    for held_room in ROOMS:
        split=shared.split_fold(held_room)
        fit=np.flatnonzero(np.isin(PERSON,split['fit']))
        held=np.flatnonzero(np.isin(PERSON,split['held']))
        source=np.sort(np.r_[fit,np.flatnonzero(np.isin(PERSON,split['select']))])
        proto,delta=root_prototypes(abs_root,fit,ACTION,PERSON); recmean=abs_root[held].mean(1)
        pred_roots.setdefault('const_root_step18b_rel',np.zeros((len(KEYS),3)))[held]=proto
        pred_roots.setdefault('const_root_const_rel',np.zeros((len(KEYS),3)))[held]=proto
        pred_roots.setdefault('oracle_action27_root_step18b_rel',np.zeros((len(KEYS),3)))[held]=proto+delta[np.array([geo.prior.ACTION_MAP[a] for a in ACTION[held]])]
        pred_roots.setdefault('oracle_room_mean_root_step18b_rel',np.zeros((len(KEYS),3)))[held]=abs_root[ROOM==held_room].mean((0,1))
        pred_roots.setdefault('oracle_room_plus_action_root_step18b_rel',np.zeros((len(KEYS),3)))[held]=pred_roots['oracle_room_mean_root_step18b_rel'][held]+delta[np.array([geo.prior.ACTION_MAP[a] for a in ACTION[held]])]
        pred_roots.setdefault('oracle_rec_mean_root_step18b_rel',np.zeros((len(KEYS),3)))[held]=recmean
        oof_source=logits[f'oof_fused_{held_room}']
        held_logits=logits[f'held_fused_{held_room}']
        routed,groups,_,_,shared_pred,shared_group=route_root(
            abs_root,oof_source,held_logits,fit,source,held,y,None,return_shared=True)
        pred_roots.setdefault('routed_action27_root_axis_step18b_rel',np.zeros((len(KEYS),3)))[held]=routed
        pred_roots.setdefault('routed_action27_root_shared_step18b_rel',np.zeros((len(KEYS),3)))[held]=shared_pred
        perm=geo.prior.routing_permutation(len(held))
        pred_roots.setdefault('routed_action27_root_axis_perm_step18b_rel',np.zeros((len(KEYS),3)))[held]=routed[perm]
        fold_meta[held_room]=dict(gamma0=[q[2] for q in groups],temperature=[q[1] for q in groups],
                                  shared_gamma0=float(shared_group[2]),shared_temperature=float(shared_group[1]),perm=perm.tolist(),
                                  source_count=int(len(source)),held_count=int(len(held)))
    for arm in ('const_root_const_rel','const_root_step18b_rel','oracle_action27_root_step18b_rel',
                'oracle_room_mean_root_step18b_rel','oracle_room_plus_action_root_step18b_rel',
                'oracle_rec_mean_root_step18b_rel','routed_action27_root_axis_step18b_rel',
                'routed_action27_root_shared_step18b_rel','routed_action27_root_axis_perm_step18b_rel'):
        rel_arms[arm]=const_rel if arm=='const_root_const_rel' else rel_pred
    for arm,rp in pred_roots.items(): scores[arm]=evaluate(rp,rel_arms[arm],gt,names)[0]
    checks['constant_geom_median_rel_mm']=float(rel_metric(const_rel,rel_gt).mean())
    checks['step18b_rel_mm']=float(rel_metric(rel_pred,rel_gt).mean())
    checks['oracle_frame_root_abs_mm']=float(np.mean(np.linalg.norm(np.concatenate((abs_root[:,:,None,:],abs_root[:,:,None,:]+rel_pred[:,None]),axis=2)-gt,axis=-1)))
    # H19c: feature choice is made only from each fold's source Inner-LORO.
    tf105=x105
    feature_groups={'feat_rssi_amp':phys[:,:33],'feat_tof_proxy':phys[:,33:72],'feat_aoa_proxy':phys[:,72:108],
                    'feat_tf105':tf105,'feat_all_phys':phys,'feat_all_plus_tf105':np.c_[phys,tf105]}
    target=abs_root.mean(1); h19c={}; best_feature_by_fold={}
    for fname,xx in feature_groups.items():
        same=same_room_probe(xx,target,names); outer={}; inner_scores=[]
        same_r2=np.mean([row['r2'] for rows in same.values() for row in rows],axis=0)
        for held_room in ROOMS:
            split=shared.split_fold(held_room); fit=np.flatnonzero(np.isin(PERSON,split['fit'])); held=np.flatnonzero(np.isin(PERSON,split['held']))
            source=np.sort(np.r_[fit,np.flatnonzero(np.isin(PERSON,split['select']))])
            inner_rmse,_,_,inner_folds=inner_loro_probe(xx[source],target[source],ROOM[source])
            alpha,_=select_ridge(xx[source],target[source],ROOM[source])
            p,_=fit_predict_ridge(xx[source],target[source],xx[held],alpha)
            outer[held_room]=dict(inner_loro_3d_rmse=inner_rmse,inner_loro_folds=inner_folds,
                alpha=alpha.tolist(),alpha_at_max=[bool(a==1e6) for a in alpha],
                alpha_1e6=[bool(a==1e6) for a in alpha],
                r2=[float(r2_score(target[held,d],p[:,d])) for d in range(3)],
                rmse=np.sqrt(np.mean((p-target[held])**2,0)).tolist())
            inner_scores.append(inner_rmse)
        h19c[fname]=dict(same_room=same,same_room_mean_r2=same_r2.tolist(),outer=outer,
                         strict_cross_room=outer,strict_cross_room_3d_rmse=float(np.mean([q['rmse'] for q in outer.values()])))
    for held_room in ROOMS:
        best_feature_by_fold[held_room]=min(feature_groups,key=lambda f:h19c[f]['outer'][held_room]['inner_loro_3d_rmse'])
    best=min(feature_groups,key=lambda f:float(np.mean([h19c[f]['outer'][r]['inner_loro_3d_rmse'] for r in ROOMS])))
    ridge_root=np.zeros((len(KEYS),3)); ridge_perm=np.zeros_like(ridge_root)
    for held_room in ROOMS:
        split=shared.split_fold(held_room); fit=np.flatnonzero(np.isin(PERSON,split['fit'])); held=np.flatnonzero(np.isin(PERSON,split['held']))
        source=np.sort(np.r_[fit,np.flatnonzero(np.isin(PERSON,split['select']))]); fname=best_feature_by_fold[held_room]
        alpha,_=select_ridge(feature_groups[fname][source],target[source],ROOM[source])
        p,_=fit_predict_ridge(feature_groups[fname][source],target[source],feature_groups[fname][held],alpha)
        ridge_root[held]=p; perm=geo.prior.routing_permutation(len(held)); ridge_perm[held]=p[perm]
    scores['phys_ridge_best_root_step18b_rel']=evaluate(ridge_root,rel_pred,gt,names)[0]
    scores['phys_ridge_best_root_perm_step18b_rel']=evaluate(ridge_perm,rel_pred,gt,names)[0]
    frame_pose=np.concatenate((abs_root[:,:,None,:],abs_root[:,:,None,:]+rel_pred[:,None]),axis=2)
    frame_err=np.linalg.norm(frame_pose-gt,axis=-1); frame_values=frame_err.mean(axis=(1,2)); frame_roots=frame_err[:,:,0].mean(1)
    frame_xyz=np.sqrt(np.mean((frame_pose[:,:,0,:]-gt[:,:,0,:])**2,axis=1))
    scores['oracle_frame_root_step18b_rel']=group_metrics(frame_values,frame_roots,frame_xyz,names,names[:,2])
    pairs=[('const_root_step18b_rel','const_root_const_rel',('abs_mpjpe_mm',)),
           ('routed_action27_root_axis_step18b_rel','const_root_step18b_rel',('abs_mpjpe_mm','root_err_mm')),
           ('routed_action27_root_shared_step18b_rel','const_root_step18b_rel',('abs_mpjpe_mm','root_err_mm')),
           ('routed_action27_root_axis_step18b_rel','routed_action27_root_axis_perm_step18b_rel',('abs_mpjpe_mm','root_err_mm')),
           ('phys_ridge_best_root_step18b_rel','const_root_step18b_rel',('abs_mpjpe_mm','root_err_mm')),
           ('phys_ridge_best_root_step18b_rel','phys_ridge_best_root_perm_step18b_rel',('abs_mpjpe_mm','root_err_mm'))]
    result=dict(protocol=dict(version=VERSION,rooms=ROOMS,recordings=len(KEYS),seed=SEED,draws=DRAWS,device=args.device,seconds=time.perf_counter()-start),
        vertical_axis=axis,vertical_sign=sign,vertical_vector=vec,h19a=decompose(abs_root),
        h19b=dict(folds=fold_meta),h19c=dict(features=h19c,best_feature=best,best_feature_by_fold=best_feature_by_fold),
        scores=scores,paired_tests=paired_tests(scores,pairs),sentinels=checks)
    result['protocol']['step18b_cache']=str(LOGIT_CACHE); result['protocol']['root_cache']=str(CACHE)
    result['protocol']['best_feature_selection']='Per-outer-fold source Inner-LORO only'
    tmp=OUTPUT.with_suffix('.tmp'); tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(OUTPUT)
    write_readme(result)
    print(f'Completed: {OUTPUT}',flush=True)


def write_readme(result):
    s=result['scores']; h19c=result['h19c']; h19a=result['h19a']; lines=[
        '# 第 19b 步：GlobalRootAudit（global-root-v2）','', '## 核心裁决',
        f"- **H19a：** 五层正交分解为 room、subject、action_main、subj_x_action_spot、dynamic；方差和守恒。自动判定垂直轴为 `{result['vertical_axis']}`（方向 `{result['vertical_sign']}`）。",
        f"- **H19b：** 轴独立路由绝对 MPJPE 为 {s['routed_action27_root_axis_step18b_rel']['overall']['abs_mpjpe_mm']:.3f} mm；共享 `(T, gamma0)` 对照为 {s['routed_action27_root_shared_step18b_rel']['overall']['abs_mpjpe_mm']:.3f} mm。",
        f"- **H19c：** 最佳特征组由每个外层折的源域 Inner-LORO 误差独立选择；总体源域选择为 `{h19c['best_feature']}`，各折见表 3。",'',
        '## 哨兵核对','', '```json', json.dumps(result['sentinels'],ensure_ascii=False,indent=2), '```','',
        '## 表 1：H19a 根方差正交拆解（占比 %）','', '| 成分 | X | Y | Z |','|---|---:|---:|---:|']
    for k,v in h19a['percentage'].items(): lines.append(f'| {k} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} |')
    lines += ['', '## 表 2：绝对 MPJPE / 根误差（mm）','', '| 实验臂 | overall | large_18 | static_root_9 | E01 | E02 | E03 |','|---|---:|---:|---:|---:|---:|---:|']
    for arm,v in s.items():
        cells=[v[k] for k in ('overall','large_18','static_root_9','E01','E02','E03')]
        lines.append(f"| `{arm}` | "+' | '.join(f"{x['abs_mpjpe_mm']:.3f} / {x['root_err_mm']:.3f}" for x in cells)+' |')
    lines += ['', '注：表 2 每个根 RMSE XYZ 为骨盆关节 index=0 的 XYZ 均方根；相对姿态冻结主干哨兵见上。', '',
              '## 表 3：H19c 物理特征探针（same-room 与 strict-cross-room）','',
              '| 特征组 | same-room mean R² X/Y/Z | strict-cross-room R² X/Y/Z | strict-cross-room RMSE X/Y/Z (mm) | α=10⁶ 比例 X/Y/Z |','|---|---|---|---|---|']
    for name,d in h19c['features'].items():
        same=np.asarray(d['same_room_mean_r2']); rooms=list(d['strict_cross_room'].values())
        r2=np.mean([q['r2'] for q in rooms],axis=0); rm=np.mean([q['rmse'] for q in rooms],axis=0); top=np.mean([q['alpha_1e6'] for q in rooms],axis=0)
        lines.append(f"| `{name}` | {np.round(same,3).tolist()} | {np.round(r2,3).tolist()} | {np.round(rm,1).tolist()} | {np.round(top,2).tolist()} |")
    lines += ['', '每折 Inner-LORO 选出的特征组：', '', '| held | feature | Inner-LORO 3D RMSE (mm) |', '|---|---|---:|']
    for room,fname in h19c['best_feature_by_fold'].items(): lines.append(f"| {room} | `{fname}` | {h19c['features'][fname]['outer'][room]['inner_loro_3d_rmse']:.3f} |")
    lines += ['', '## 表 4：配对检验','', '| arm | ref | metric | Δ mm | p | Holm p |','|---|---|---|---:|---:|---:|']
    for q in result['paired_tests']: lines.append(f"| `{q['arm']}` | `{q['reference']}` | {q['metric']} | {q['mean_delta_mm']:+.3f} | {q['p']:.4g} | {q['p_holm']:.4g} |")
    lines += ['', '## H19b 每折参数','', '| held | γx/γy/γz | Tx/Ty/Tz | shared γ0 | shared T |','|---|---|---|---:|---:|']
    for r,v in result['h19b']['folds'].items(): lines.append(f"| {r} | {v['gamma0']} | {v['temperature']} | {v['shared_gamma0']:.3g} | {v['shared_temperature']:.3g} |")
    lines += ['', '## 复现', '', '从 `benchmark_research/gemini` 根目录运行：','', '```powershell', '$env:OPENBLAS_NUM_THREADS="1"', '$env:MKL_NUM_THREADS="1"', '$env:OMP_NUM_THREADS="1"', 'python -B GlobalRootAudit/test_probe.py', 'if ($LASTEXITCODE -ne 0) { throw "GlobalRootAudit v2 tests failed" }', 'python -B -u GlobalRootAudit/run_probe.py --device cuda --workers 4', '```', '', '- `root_phys_features_E01_E03.npz`：global-root-v2 原始幅值物理代理特征。', '- `step18b_logits_E01_E03.npz`：global-root-v2，每个 outer fold 独立保存 OOF/held logits。', '- `global_root_audit_E01_E03.json`：完整逐折、分组和配对统计。', '']
    (HERE/'README.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__': main()



















