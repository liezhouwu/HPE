"""Part 2 CPU closed-form ridge probes, strictly E01–E03."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import sys
import time

from audit_common import DATA_ROOT, GEMINI, ROOMS, dump, frames, keys_for, launch, load_gt, output, safe

if __name__ == '__main__' and len(sys.argv) == 1:
    raise SystemExit(launch([('run_part2_phase_clean_probe.py','--worker')]))

import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import GroupKFold

SOURCE = ROOMS[:3]
ARMS = ('F_amp','F_raw_phase','F_clean_phase','F_combined')
ALPHAS = np.logspace(-1,4,6)
N_WORKERS = 8
ENDPOINTS = ('rel_mm','pa_mm','dynamic_cosine','root_x_mm','root_y_mm','root_z_mm')
K = np.linspace(-1.,1.,114)


def clean_phase(phase):
    """Last dimension is frequency; preceding dimensions are independent packets/chains."""
    phi = np.unwrap(phase,axis=-1)
    k = np.linspace(-1.,1.,phi.shape[-1])
    center = phi-phi.mean(-1,keepdims=True)
    return center-(np.sum(center*k,axis=-1,keepdims=True)/np.dot(k,k))*k


def band_mean(x, n):
    starts = np.arange(n)*x.shape[1]//n
    counts = np.diff(np.r_[starts,x.shape[1]])
    return (np.add.reduceat(x,starts,axis=1)/counts[None,:,None]).ravel()


def descriptors(amp, phase):
    if amp.shape != (3,114,10) or phase.shape != amp.shape:
        raise ValueError(f'Unexpected raw CSI shapes: {amp.shape} {phase.shape}')
    va = np.isfinite(amp)
    count = va.sum()
    avg = np.where(va,amp,0.).sum()/max(count,1)
    a = np.where(va,amp-avg,0.)
    a /= max(np.sqrt(np.square(a).sum()/max(count,1)),1e-12)
    # Packet mean and SD after frame-level gain normalization; exclude invalid values.
    na = np.maximum(va.sum(-1),1)
    ma = a.sum(-1)/na
    sa = np.sqrt(np.maximum(np.square(a).sum(-1)/na - ma*ma,0.))
    amp_feats = np.stack([ma,sa],axis=-1)
    phase = phase.transpose(0,2,1)
    vp = np.isfinite(phase).all(-1,keepdims=True)
    ph = np.where(vp,phase,0.)
    def circ(p):
        z = (np.exp(1j*p)*vp).sum(1)/np.maximum(vp.sum(1),1)
        return np.stack((z.real,z.imag,np.abs(z)),axis=-1)
    raw,clean = circ(ph),circ(clean_phase(ph))
    return (band_mean(amp_feats,16),band_mean(raw,10),band_mean(clean,10),
            np.r_[band_mean(amp_feats,8),band_mean(clean,5)]), [int(va.size-count),int(vp.size-vp.sum())]


def fetch(job):
    key, selected = job
    if key[0] not in SOURCE:
        raise PermissionError(f'Non-source CSI: {key}')
    clip = DATA_ROOT.joinpath(*key,'wifi-csi')
    values, invalid = [], np.zeros(2,dtype=int)
    for t in selected:
        path = safe(clip/f'frame{t+1:03d}.mat')
        try:
            d = loadmat(path,variable_names=('CSIamp','CSIphase'))
            feat, bad = descriptors(d['CSIamp'],d['CSIphase'])
        except Exception as exc:
            raise ValueError(f'Cannot process {path}') from exc
        values.append(feat); invalid += bad
    return values, invalid


def extract(keys):
    t0 = time.monotonic()
    selected = frames()
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        head = list(ex.map(fetch,((key,selected) for key in keys[:20])))
        pilot = time.monotonic()-t0
        estimate = pilot*len(keys)/20
        if estimate > 240.:
            selected = selected[::5]
            head = [([row[j] for j in range(0,50,5)], None) for row,_ in head]
        print(f'Pilot 20 clips: {pilot:.2f} s; extrapolated {estimate:.1f} s; using {len(selected)} frames/clip.',flush=True)
        rows = head
        for i,row in enumerate(ex.map(fetch,((key,selected) for key in keys[20:])),21):
            rows.append(row)
            if i%135 == 0:
                print(f'Raw extraction {i}/{len(keys)} clips; {time.monotonic()-t0:.1f} s',flush=True)
    features = {name:np.asarray([[f[j] for f in clip] for clip,_ in rows],dtype=np.float32)
                for j,name in enumerate(ARMS)}
    invalid = np.sum([bad for _,bad in rows if bad is not None],axis=0)
    with output('probe_feat_cache.npz.tmp').open('wb') as handle:
        np.savez_compressed(handle,keys=keys,frames_zero_based=selected,**features)
    output('probe_feat_cache.npz.tmp').replace(output('probe_feat_cache.npz'))
    return features, selected, dict(pilot_20_clips_s=pilot, estimate_50_frames_s=estimate,
        extraction_s=time.monotonic()-t0, workers=N_WORKERS, excluded_nonfinite_amp_cells=int(invalid[0]),
        excluded_phase_packets_per_antenna=int(invalid[1]), invalid_counts_exclude_pilot_if_downsampled=len(selected)==10)


def outer_splits(rooms, subjects):
    within, loro = [], []
    for room in SOURCE:
        ids = np.flatnonzero(rooms==room)
        for n,(a,b) in enumerate(GroupKFold(5).split(ids,groups=subjects[ids]),1):
            within.append((f'{room}/{n}',ids[a],ids[b]))
        tr,va = np.flatnonzero(rooms!=room),ids
        if np.intersect1d(rooms[tr],rooms[va]).size or np.intersect1d(subjects[tr],subjects[va]).size:
            raise ValueError(f'Leaky LORO {room}')
        loro.append((room,tr,va))
    return {'within_room':within,'loro':loro}


def center_clip(x):
    return x-x.mean(1,keepdims=True)


def pack_rows(x,idx):
    return x[idx].reshape(-1,x.shape[-1])


def fit_basis(x,y,idx):
    a,b = pack_rows(x,idx),pack_rows(y,idx)
    xm,ym = a.mean(0),b.mean(0)
    sd = a.std(0); sd[sd<1e-10] = 1.
    an = (a-xm)/sd
    eigen,u = np.linalg.eigh(an.T@an)
    return xm,sd,ym,np.maximum(eigen,0.),u,u.T@(an.T@(b-ym))


def tune(x,y,tr,subjects,blocks):
    # CV score is held-subject coordinate MSE; use quadratic sufficient stats for all alphas.
    losses = np.zeros((len(ALPHAS),len(blocks)))
    for a,b in GroupKFold(3).split(tr,groups=subjects[tr]):
        if np.intersect1d(subjects[tr[a]],subjects[tr[b]]).size:
            raise ValueError('Leaky inner CV')
        xm,sd,ym,ev,u,proj = fit_basis(x,y,tr[a])
        xv = ((pack_rows(x,tr[b])-xm)/sd)@u
        yv = pack_rows(y,tr[b])-ym
        g,c = xv.T@xv,xv.T@yv
        norm = np.square(yv).sum(0)
        for i,alpha in enumerate(ALPHAS):
            w = proj/(ev[:,None]+alpha)
            sse = norm - 2*np.sum(w*c,axis=0)+np.sum(w*(g@w),axis=0)
            losses[i] += [sse[part].mean()/len(yv) for part in blocks]
    return ALPHAS[losses.argmin(0)]


def predict(x,y,tr,va,alphas,blocks):
    xm,sd,ym,ev,u,proj = fit_basis(x,y,tr)
    reg = np.empty(y.shape[-1])
    for a,s in zip(alphas,blocks): reg[s] = a
    p = (((pack_rows(x,va)-xm)/sd)@u)@(proj/(ev[:,None]+reg)) + ym
    return p.reshape(len(va),x.shape[1],-1)


def load_metric():
    path = safe(GEMINI/'UnifiedDualHeadRouter'/'eval_harness.py')
    spec = importlib.util.spec_from_file_location('audit_pose_metrics',path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def measures(metric, rel, dyn, root, truths):
    y,d,r = truths
    n,t = y.shape[:2]
    p = rel.reshape(n,t,16,3); y = y.reshape(n,t,16,3)
    mpjpe = np.linalg.norm(p-y,axis=-1).mean((1,2))*16/17
    pa = metric.procrustes_recording(p,y)
    dyn = center_clip(dyn)
    # Remove any predicted clip DC (also zero for the dynamic constant).
    dot = (dyn*d).sum(-1)
    den = np.linalg.norm(dyn,axis=-1)*np.linalg.norm(d,axis=-1)
    cos = np.divide(dot,den,where=den>1e-12,out=np.zeros_like(dot))
    return dict(rel=mpjpe,pa=pa,cos=cos.mean(1),dsse=np.square(dyn-d).sum((1,2)),
                dtot=np.square(d).sum((1,2)),rse=np.square(root-r).mean(1))


def collect(m, mask):
    r2 = 1-m['dsse'][mask].sum()/m['dtot'][mask].sum()
    return dict(rel_mm=float(m['rel'][mask].mean()),pa_mm=float(m['pa'][mask].mean()),
                dynamic_cosine=float(m['cos'][mask].mean()),dynamic_r2=float(r2),
                **dict(zip(ENDPOINTS[3:],np.sqrt(m['rse'][mask].mean(0)).tolist())))


def perm_labels(y,tr,rng):
    # Shuffle complete label sequences across training recordings, preserving each label trajectory.
    idx = rng.permutation(tr)
    z = y.copy(); z[tr] = y[idx]
    return z


def phase_probe(features,gt,keys):
    rooms,subjects,_ = keys.T
    r = gt[:,:,0]; y = (gt[:,:,1:]-gt[:,:,:1]).reshape(*r.shape[:2],48)
    d = center_clip(y)
    dy = d
    yr = np.concatenate((y,r),axis=2)
    yr_blocks = (slice(0,48),slice(48,51)); d_blocks=(slice(0,48),)
    metric = load_metric(); results = {}
    for scheme,folds in outer_splits(rooms,subjects).items():
        predictions = {}; fold_params = {}
        for f,(name,tr,va) in enumerate(folds):
            rng = np.random.default_rng(42+f)
            perm = rng.permuted(np.broadcast_to(np.arange(gt.shape[1]),(len(va),gt.shape[1])).copy(),axis=1)
            # All features use identical split and control permutations.
            joint_perm = rng.permutation(tr)
            sy,sd = yr.copy(),dy.copy(); sy[tr]=yr[joint_perm]; sd[tr]=dy[joint_perm]
            def record(arm,p,q):
                if arm not in predictions:
                    predictions[arm] = (np.full_like(yr,np.nan),np.full_like(dy,np.nan))
                predictions[arm][0][va] = p; predictions[arm][1][va] = q
            record('const_mean',yr[tr].mean((0,1)),0.)
            fold_params[name] = dict(train_subjects=np.unique(subjects[tr]).tolist(),held_subjects=np.unique(subjects[va]).tolist(),arms={})
            for arm,frame_x in features.items():
                x = frame_x.astype(float); dx = center_clip(x)
                a = tune(x,yr,tr,subjects,yr_blocks); b = tune(dx,dy,tr,subjects,d_blocks)
                p = predict(x,yr,tr,va,a,yr_blocks); q = predict(dx,dy,tr,va,b,d_blocks)
                record(arm,p,q)
                fold_params[name]['arms'][arm] = dict(rel=float(a[0]),root=float(a[1]),dynamic=float(b[0]))
                if scheme=='loro' and arm in ('F_clean_phase','F_combined'):
                    ar = np.arange(len(va))[:,None]
                    record(arm+'/recording_frame_shuffle',p[ar,perm],q[ar,perm])
                    record(arm+'/label_shuffle',predict(x,sy,tr,va,a,yr_blocks),predict(dx,sd,tr,va,b,d_blocks))
            print(f'{scheme}: {name} complete',flush=True)
        result = {}
        for arm,(p,q) in predictions.items():
            if not np.isfinite(p).all() or not np.isfinite(q).all(): raise ValueError(f'Missing/nonfinite OOF {arm}')
            m = measures(metric,p[:,:,:48],q,p[:,:,48:],(y,d,r))
            by_room = {z:collect(m,rooms==z) for z in SOURCE}
            pooled = collect(m,slice(None))
            result[arm] = dict(pooled=pooled,room_mean={k:float(np.mean([z[k] for z in by_room.values()])) for k in pooled},
                               by_room=by_room,by_subject={s:collect(m,subjects==s) for s in np.unique(subjects)})
        results[scheme] = dict(arms=result,folds=fold_params)
    return results


def paired(scores):
    people = sorted(scores['const_mean']['by_subject'])
    if len(people)!=30: raise ValueError('Expected 30 paired subjects')
    signs = np.random.default_rng(42).choice((-1.,1.),size=(10000,30))
    rows = []
    for a,b in [('F_clean_phase','F_raw_phase'),('F_combined','F_amp'),('F_combined','const_mean')]:
        for m in ENDPOINTS:
            d = np.array([scores[a]['by_subject'][s][m]-scores[b]['by_subject'][s][m] for s in people])
            obs = d.mean(); tol = 8*np.finfo(float).eps*np.abs(d).mean()
            count = int(np.count_nonzero(np.abs(signs@d/30)>=abs(obs)-tol))
            rows.append(dict(left=a,right=b,metric=m,mean_left_minus_right=float(obs),
                             wins=int(np.count_nonzero(d>0 if m=='dynamic_cosine' else d<0)),n=30,
                             p_mc=(count+1)/10001.,extreme_draws=count))
    return rows


def run():
    start = time.monotonic()
    keys = np.asarray(keys_for(SOURCE))
    feat,selected,io = extract(keys)
    gt = load_gt(keys,selected)
    result = phase_probe(feat,gt,keys)
    out = dict(protocol=dict(rooms=list(SOURCE),clips=len(keys),subjects=30,frame_indices=selected.tolist(),
        feature_dims={name:x.shape[-1] for name,x in feat.items()},alphas=ALPHAS.tolist(),
        fit='Closed form ridge with train-only feature standardization, fixed bands, subject-grouped inner 3-fold coordinate MSE; relative and root alpha separate',
        dynamic='Clip-centered feature/target over selected frames, output clip-centered; zero-vector cosine is 0; R² around zero residual',
        control='Frame shuffle permutes held predictions within each clip; label shuffle swaps training labels by entire clip, freezes the matching unshuffled alpha',
        statistics='N=30 subject-paired two-sided Monte Carlo sign flips, seed 42, 10,000 draws with add-one; not exhaustive 2^30'),
        io=io,results=result,paired=paired(result['loro']['arms']),elapsed_s=time.monotonic()-start)
    dump('part2_phase_clean.json',out)
    for name,score in result['loro']['arms'].items(): print(name,score['pooled'],flush=True)


if __name__=='__main__':
    if sys.argv[1:]!=['--worker']: raise SystemExit('Invoke without arguments.')
    run()
