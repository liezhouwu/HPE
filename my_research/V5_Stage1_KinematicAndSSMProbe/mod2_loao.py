"""Source-only nested fitting for segment attributes, skeletons, and 10 Hz targets."""
from collections import defaultdict
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from config import ALPHAS, LAGS, ROOMS, STATIC, TARGET_FRAMES, write_csv
from gt_kinematics import ATTRS, ORACLE_DIM, envelope_spectrum
from io_and_csi import W0,W1,W2,W3,W4, FRAME_ARMS
from stats_utils import align_pose, corr, geomed, holm, paired, r2

SPLITS = ('loro_loao','same_room_loao','loro_seen')
ARMS = (W0,W1,W2,W3,W4,'W4_rbf','frame_shuffle','time_reverse','target_action_shuffle')
BASE = 'loao_const_gmed'
ORACLE = 'loao_gt_attr_oracle'
POSE_ARMS = (BASE,ORACLE,'loao_w4_closed26_proto','loao_w4_direct_ridge','loao_w4_attr_bottleneck',
             'loao_w4_attr_bottleneck_frame_shuffle','loao_w4_attr_bottleneck_time_reverse',
             'loao_w4_attr_bottleneck_target_action_shuffle')


def folds(keys, protocol):
    room, subject, action = np.asarray(keys).T
    for held_room in ROOMS:
        for held_action in (np.unique(action) if protocol!='loro_seen' else [None]):
            if protocol=='loro_loao':
                tr,te = (room!=held_room)&(action!=held_action),(room==held_room)&(action==held_action)
                assert not (set(room[tr]) & set(room[te]) or set(action[tr]) & set(action[te]))
            elif protocol=='same_room_loao':
                tr,te = (room==held_room)&(action!=held_action),(room==held_room)&(action==held_action)
            elif protocol=='loro_seen':
                tr,te = room!=held_room,room==held_room
            else:
                raise ValueError(protocol)
            yield held_room,held_action,np.flatnonzero(tr),np.flatnonzero(te)


def inner_folds(keys,tr):
    for col in (0,1):
        labels = keys[tr,col]
        if len(np.unique(labels))>1:
            for value in np.unique(labels):
                yield tr[labels!=value],tr[labels==value]
            return
    raise ValueError('Insufficient source subjects for inner validation')


class FoldTargets:
    def __init__(self,attrs,speed,rooms,train):
        self.q25 = np.quantile(speed[train],.25)
        self.pooled_height = attrs[train,1].mean()
        self.heights = {room:attrs[train[rooms[train]==room],1].mean() for room in np.unique(rooms[train])}

    def transform(self,attrs,speed,rooms,ix):
        x = attrs[ix].copy()
        x[:,1] -= [self.heights.get(room,self.pooled_height) for room in rooms[ix]]
        x[:,8] = np.mean(speed[ix]<self.q25,axis=1)
        return x


class Scaler:
    def __init__(self,x,blocks=None):
        self.mean = x.mean(0)
        self.scale = np.where(x.std(0)>1e-10,x.std(0),1.)
        if blocks:
            self.scale *= np.repeat(np.sqrt(blocks),blocks)

    def apply(self,x):
        return (x-self.mean)/self.scale


def ridge_grid(x,y,z,alphas=ALPHAS):
    mean = y.mean(0)
    value, u = np.linalg.eigh(x.T@x)
    zw, wy = z@u, u.T@(x.T@(y-mean))
    return np.stack([(zw/(value.clip(0)+a))@wy+mean for a in alphas])


def rbf_grid(x,y,z,alphas=ALPHAS):
    mean = y.mean(0)
    d = cdist(x,x,'sqeuclidean')
    q = cdist(z,x,'sqeuclidean')
    median = max(np.median(d[np.triu_indices(len(d),1)]),1e-12)
    result = []
    for factor in (.5,2.):
        gamma = factor/median
        value,u = np.linalg.eigh(np.exp(-gamma*d))
        zw, wy = np.exp(-gamma*q)@u, u.T@(y-mean)
        result.extend((zw/(value.clip(0)+a))@wy+mean for a in alphas)
    return np.stack(result)


def train_predict(x,tr,te,inner,target,blocks=None,model='ridge',frame=False):
    transform = ridge_grid if model=='ridge' else rbf_grid
    def predict(fit,held,y):
        a,b = x[fit],x[held]
        if frame:
            a,b,y = (v.reshape(-1,v.shape[-1]) for v in (a,b,y))
        scaler = Scaler(a,blocks)
        return transform(scaler.apply(a),y,scaler.apply(b))
    losses = []
    for a,b in inner:
        y,z = target(a,a),target(a,b)
        if frame:
            z = z.reshape(-1,z.shape[-1])
            y = y.reshape(-1,y.shape[-1])
        predictions = predict(a,b,target(a,a))
        losses.append(np.mean(((predictions-z)/(y.std(0)+1e-9))**2,axis=1))
    best = np.mean(losses,axis=0).argmin(0)
    predictions = predict(tr,te,target(tr,tr))
    out = predictions[best,np.arange(predictions.shape[1])[:,None],np.arange(predictions.shape[2])[None,:]]
    if frame:
        out = out.reshape(*x[te].shape[:-1],out.shape[-1])
    choices = ALPHAS[best%len(ALPHAS)].tolist()
    return out, choices, (np.array([.5,2.])[best//len(ALPHAS)].tolist() if model=='rbf' else None)


def errors(actual,pred):
    a,b = actual.reshape(-1,17,3),pred.reshape(-1,17,3)
    return np.column_stack((np.linalg.norm(a-b,axis=-1).mean(1),
                            np.linalg.norm(align_pose(b,a)-a,axis=-1).mean(1)))


def sequence_pose_errors(yrel, clip_med, pred):
    """One error pair per clip, averaged over TARGET_FRAMES; retain clip-median diagnostics."""
    n, t, j, d = yrel.shape
    if (t,j,d)!=(len(TARGET_FRAMES),17,3):
        raise ValueError('Expected 50 TARGET_FRAMES x 17 joints x XYZ')
    repeated = np.broadcast_to(pred.reshape(n,1,17,3),yrel.shape)
    primary = errors(yrel,repeated).reshape(n,t,2).mean(axis=1)
    return np.column_stack((primary,errors(clip_med,pred)))


def group_masks(action):
    return {'all_27':np.ones(len(action),bool),'large_18':~np.isin(action,STATIC),'static_root_9':np.isin(action,STATIC)}


def shuffled_attributes(y,keys,indices):
    actions = np.unique(keys[indices,2])
    rng = np.random.default_rng(42)
    order = rng.permutation(actions)
    swap = dict(zip(order,np.roll(order,1)))
    positions = {tuple(keys[i]):j for j,i in enumerate(indices)}
    return y[[positions[(room,subject,swap[action])] for room,subject,action in keys[indices]]]


def frame_stats(y,p):
    out = []
    for t in range(y.shape[1]):
        fs, a = envelope_spectrum(y[:,t]); _,b = envelope_spectrum(p[:,t]); band = fs>.89
        ya = np.fft.rfft(y[:,t]-y[:,t].mean()); pa = np.fft.rfft(p[:,t]-p[:,t].mean())
        ff = np.fft.rfftfreq(len(y),.1)
        high = (ff>.89)&(ff<=4.5)
        yh = np.fft.irfft(ya*high,n=len(y)); ph = np.fft.irfft(pa*high,n=len(p))
        out.append(dict(r2=float(r2(y[:,t],p[:,t])),rho=corr(rankdata(y[:,t]),rankdata(p[:,t])),
                        gt_high_band_fraction=float(a[band].sum()/max(a.sum(),1e-12)),
                        predicted_high_band_fraction=float(b[band].sum()/max(b.sum(),1e-12)),
                        high_band_trace_r=corr(yh,ph),peak_mae=float(np.mean(np.abs(y[y[:,t]>=np.quantile(y[:,t],.95),t]-p[y[:,t]>=np.quantile(y[:,t],.95),t])))))
    return out


def analyze(records,out):
    keys = np.array([r.key for r in records]); rooms, subjects, actions = keys.T
    attrs = np.stack([r.pose.attrs for r in records]); speed = np.stack([r.pose.speed for r in records])
    poses = np.stack([r.pose.median.ravel() for r in records]); dyn = np.stack([r.pose.dynamic for r in records])
    yrel = np.stack([r.pose.yrel for r in records])
    def score(te,pred):
        return sequence_pose_errors(yrel[te],poses[te],pred)
    root = np.stack([r.pose.root for r in records]); n = len(records)
    blocks = tuple(len(records[0].wifi[0,'normal'].w[w]) for w in (W1,W2,W3))
    features = {(lag,c,w):np.stack([r.wifi[lag,c].w[w] for r in records]) for lag in LAGS
                for c in ('normal','recording_frame_shuffle','time_reverse') for w in (W0,W1,W2,W3,W4)}
    frame_x = {(lag,c,w):np.stack([r.wifi[lag,c].frame[w] for r in records]) for lag in LAGS
               for c in ('normal','recording_frame_shuffle','time_reverse') for w in FRAME_ARMS}
    root_x = np.stack([r.wifi[-4,'normal'].root for r in records])
    root_p = np.empty_like(root)
    frame_rows, fold_rows, fit_rows = [], [], []
    pose_error = {(lag,arm):np.zeros((n,4)) for lag in LAGS for arm in POSE_ARMS}
    oracle_rows, attr_rows, attr_person, attr_tests, pose_rows, pose_tests = [], [], [], [], [], []
    for protocol in SPLITS:
        y_all = np.zeros_like(attrs)
        preds = {(lag,arm):np.zeros_like(attrs) for lag in LAGS for arm in ARMS}
        for room,action,tr,te in folds(keys,protocol):
            inner = tuple(inner_folds(keys,tr))
            target_cache = {}
            def target(a,b):
                ix = tuple(a)
                if ix not in target_cache:
                    spec = FoldTargets(attrs,speed,rooms,a)
                    target_cache[ix] = spec.transform(attrs,speed,rooms,np.arange(n))
                return target_cache[ix][b]
            outer = FoldTargets(attrs,speed,rooms,tr)
            y_all[te] = target(tr,te)
            fold_rows.append(dict(protocol=protocol,room=room,action=action or 'all',n_train=len(tr),n_test=len(te),
                                  train_rooms=','.join(np.unique(rooms[tr])),train_actions=','.join(np.unique(actions[tr])),
                                  q25_mm_s=float(outer.q25),pooled_height_mm=float(outer.pooled_height)))
            if protocol==SPLITS[0]:
                base = geomed(poses[tr].reshape(-1,17,3)).ravel()
                # Inner folds recompute attribute targets, then use the held source room's GT attributes.
                oracle_loss = []
                for a,b in inner:
                    x,z = target(a,a)[:,:ORACLE_DIM],target(a,b)[:,:ORACLE_DIM]
                    sc = Scaler(x)
                    pp = ridge_grid(sc.apply(x),poses[a],sc.apply(z))
                    oracle_loss.append(((pp-poses[b])**2).mean(axis=(1,2)))
                oracle_ix = int(np.mean(oracle_loss,0).argmin())
                x = target(tr,tr)[:,:ORACLE_DIM]
                sc = Scaler(x)
                oracle = ridge_grid(sc.apply(x),poses[tr],sc.apply(y_all[te,:ORACLE_DIM]),ALPHAS[[oracle_ix]])[0]
                oracle_base_error = score(te,np.broadcast_to(base,poses[te].shape))
                oracle_error = score(te,oracle)
                for j,i in enumerate(te):
                    oracle_rows.append(dict(room=room,action=action,subject=subjects[i],alpha=float(ALPHAS[oracle_ix]),
                                            const_rel_mm=oracle_base_error[j,0],const_pa_mm=oracle_base_error[j,1],
                                            oracle_rel_mm=oracle_error[j,0],oracle_pa_mm=oracle_error[j,1],
                                            rel_gain_mm=oracle_base_error[j,0]-oracle_error[j,0],pa_gain_mm=oracle_base_error[j,1]-oracle_error[j,1],
                                            const_rel_mm_vs_clip_med=oracle_base_error[j,2],const_pa_mm_vs_clip_med=oracle_base_error[j,3],
                                            oracle_rel_mm_vs_clip_med=oracle_error[j,2],oracle_pa_mm_vs_clip_med=oracle_error[j,3],
                                            rel_gain_mm_vs_clip_med=oracle_base_error[j,2]-oracle_error[j,2],
                                            pa_gain_mm_vs_clip_med=oracle_base_error[j,3]-oracle_error[j,3],
                                            gt_spectral_entropy=records[i].pose.spectral_entropy,gt_high_band_fraction=records[i].pose.high_band_ratio))
                root_p[te],_,_ = train_predict(root_x,tr,te,inner,lambda a,b:root[b],frame=True)
            for lag in LAGS:
                for arm in ARMS:
                    base_arm = W4 if arm not in (W0,W1,W2,W3,W4) else arm
                    c = {'frame_shuffle':'recording_frame_shuffle','time_reverse':'time_reverse'}.get(arm,'normal')
                    tgt = (lambda a,b:shuffled_attributes(target(a,b),keys,b) if np.array_equal(a,b) else target(a,b)) if arm=='target_action_shuffle' else target
                    pred,alpha,gamma = train_predict(features[lag,c,base_arm],tr,te,inner,tgt,
                                                     blocks if base_arm==W4 else None,'rbf' if arm=='W4_rbf' else 'ridge')
                    preds[lag,arm][te] = pred
                    fit_rows.append(dict(protocol=protocol,room=room,action=action or 'all',lag=lag,arm=arm,alpha=str(alpha),gamma_factor=str(gamma or [])))
                if protocol!=SPLITS[0]:
                    continue
                pose_error[lag,BASE][te],pose_error[lag,ORACLE][te] = oracle_base_error,oracle_error
                w4 = features[lag,'normal',W4]
                direct,_,_ = train_predict(w4,tr,te,inner,lambda a,b:poses[b],blocks)
                pose_error[lag,'loao_w4_direct_ridge'][te] = score(te,direct)
                labels = np.unique(actions[tr]); label = (actions[:,None]==labels).astype(float)
                logits,_,_ = train_predict(w4,tr,te,inner,lambda a,b:label[b],blocks)
                weights = np.exp(logits-logits.max(1,keepdims=True)); weights /= weights.sum(1,keepdims=True)
                proto = np.stack([geomed(poses[tr[actions[tr]==a]].reshape(-1,17,3)).ravel() for a in labels])
                pose_error[lag,'loao_w4_closed26_proto'][te] = score(te,weights@proto)
                for arm,suffix in ((W4,''),('frame_shuffle','_frame_shuffle'),('time_reverse','_time_reverse'),('target_action_shuffle','_target_action_shuffle')):
                    p = preds[lag,arm][te,:ORACLE_DIM]
                    pp = ridge_grid(sc.apply(x),poses[tr],sc.apply(p),ALPHAS[[oracle_ix]])[0]
                    pose_error[lag,'loao_w4_attr_bottleneck'+suffix][te] = score(te,pp)
                for frame_arm in FRAME_ARMS:
                    width = int(frame_arm.split('_',1)[0])
                    for c in ('normal','recording_frame_shuffle','time_reverse'):
                        pp,alpha,_ = train_predict(frame_x[lag,c,frame_arm],tr,te,inner,lambda a,b:dyn[b],frame=True)
                        for j,i in enumerate(te):
                            for t,vals in enumerate(frame_stats(dyn[i],pp[j])):
                                frame_rows.append(dict(room=room,subject=subjects[i],action=action,lag=lag,window=width,
                                                       arm=frame_arm,control=c,target=('inst_limb_speed_log','inst_upper_spread')[t],alpha=alpha[t],**vals))
        for group,mask in group_masks(actions).items():
            yy = y_all[mask]
            people = np.unique(subjects[mask])
            for lag in LAGS:
                w0 = preds[lag,W0][mask]
                for arm in ARMS:
                    yyhat = preds[lag,arm][mask]
                    for t,name in enumerate(ATTRS):
                        per = []
                        for person in people:
                            pm = subjects[mask]==person
                            obs,pr,b = yy[pm,t],yyhat[pm,t],w0[pm,t]
                            r = float(r2(obs,pr)); delta = r-float(r2(obs,b))
                            row = dict(protocol=protocol,group=group,lag=lag,arm=arm,subject=person,attribute=name,
                                       r2=r,delta_r2=delta,spearman=corr(rankdata(obs),rankdata(pr)),mae=float(np.abs(obs-pr).mean()),
                                       gt_std=float(obs.std()),mse=float(np.mean((obs-pr)**2)),w0_mse=float(np.mean((obs-b)**2)))
                            per.append(row); attr_person.append(row)
                        yt,pt = yy[:,t],yyhat[:,t]
                        result = dict(protocol=protocol,group=group,lag=lag,arm=arm,attribute=name,
                                      r2=float(r2(yt,pt)),delta_r2=float(r2(yt,pt)-r2(yt,w0[:,t])),
                                      spearman=corr(rankdata(yt),rankdata(pt)),mae=float(np.mean(np.abs(yt-pt))),
                                      gt_std=float(yt.std()),n_subjects=len(per),subject_mean_r2=float(np.nanmean([p['r2'] for p in per])) if any(np.isfinite(p['r2']) for p in per) else float('nan'))
                        attr_rows.append(result)
                        if protocol==SPLITS[0] and arm==W4 and group in ('all_27','large_18'):
                            attr_tests.append(dict(group=group,lag=lag,attribute=name,control=W0,
                                                   **paired([r['w0_mse']-r['mse'] for r in per])))
                            for ctrl in ('frame_shuffle','target_action_shuffle'):
                                control = preds[lag,ctrl][mask,t]
                                improvement = (yt-control)**2-(yt-pt)**2
                                attr_tests.append(dict(group=group,lag=lag,attribute=name,control=ctrl,
                                                       **paired([np.mean(improvement[subjects[mask]==p]) for p in people])))
        print(f'Module 2 complete: {protocol}',flush=True)
    for group,mask in group_masks(actions).items():
        for lag in LAGS:
            for arm in POSE_ARMS:
                for metric,col in (('rel',0),('pa',1)):
                    people = np.unique(subjects[mask]); err = pose_error[lag,arm][:,col]; baseline = pose_error[lag,BASE][:,col]
                    v = [err[mask&(subjects==s)].mean() for s in people]
                    gain = [(baseline-err)[mask&(subjects==s)].mean() for s in people]
                    med_err = pose_error[lag,arm][:,col+2]
                    med_gain = pose_error[lag,BASE][:,col+2]-med_err
                    v_med = [med_err[mask&(subjects==s)].mean() for s in people]
                    g_med = [med_gain[mask&(subjects==s)].mean() for s in people]
                    pose_rows.append(dict(group=group,lag=lag,arm=arm,metric=metric,mean_mm=float(np.mean(v)),
                                          median_mm=float(np.median(v)),gain_mm=float(np.mean(gain)),n=len(people),
                                          mean_mm_vs_clip_med=float(np.mean(v_med)),median_mm_vs_clip_med=float(np.median(v_med)),
                                          gain_mm_vs_clip_med=float(np.mean(g_med))))
                    if arm!=BASE:
                        pose_tests.append(dict(group=group,lag=lag,arm=arm,metric=metric,control=BASE,**paired(gain)))
                if arm=='loao_w4_attr_bottleneck':
                    for suffix in ('_frame_shuffle','_time_reverse','_target_action_shuffle'):
                        for metric,col in (('rel',0),('pa',1)):
                            d = pose_error[lag,arm+suffix][:,col]-pose_error[lag,arm][:,col]
                            pose_tests.append(dict(group=group,lag=lag,arm=arm,metric=metric,control=arm+suffix,
                                                   **paired([d[mask&(subjects==p)].mean() for p in np.unique(subjects[mask])])))
    for c in (W0,'frame_shuffle','target_action_shuffle'):
        holm([r for r in attr_tests if r['control']==c])
    holm(pose_tests)
    lookup = {(r['group'],r['lag'],r['attribute'],r['control']):r for r in attr_tests}
    oracle_gain = max(r['gain_mm'] for r in pose_rows if r['arm']==ORACLE and r['group']=='all_27')
    candidate = []
    for row in attr_rows:
        name,lag = row['attribute'],row['lag']
        if (row['protocol'],row['group'],row['arm'])!=(SPLITS[0],'large_18',W4) or name=='sym_lr_asymmetry':
            continue
        q = lookup['large_18',lag,name,W0]
        controls_pass = all(lookup['large_18',lag,name,c]['holm_p']<.01 and lookup['large_18',lag,name,c]['delta']>0
                            for c in ('frame_shuffle','target_action_shuffle'))
        significant = q['holm_p']<.01 and q['delta']>0
        candidate.append(dict(attribute=name,lag=lag,r2=row['r2'],delta_r2=row['delta_r2'],holm_p=q['holm_p'],wins=q['wins'],
                              passes_controls=controls_pass,significant=significant,
                              over_line=row['r2']>=.10 and row['delta_r2']>=.05 and significant and q['wins']>=22 and controls_pass))
    over_line = max(sum(r['over_line'] and r['lag']==lag for r in candidate) for lag in LAGS)
    weak = any(r['significant'] and r['delta_r2']>0 and .05<=r['r2']<.10 for r in candidate)
    state = 'GO' if oracle_gain>=10 and over_line>=2 else ('WEAK' if oracle_gain>=10 and (over_line==1 or weak) else 'NO-GO')
    polarity = []
    for room in ROOMS:
        sel = rooms==room
        for axis,label in enumerate('XYZ'):
            a,b = root[sel,:,axis].ravel(),root_p[sel,:,axis].ravel()
            polarity.append(dict(room=room,axis=label,model='CPU_W0_adjacent_db128_ridge_not_historical_C1',
                                 pearson_r=corr(a,b),rmse_mm=float(np.sqrt(np.mean((a-b)**2))),r2=float(r2(a,b))))
    frame_summary = []
    # Both members are subject-matched; each comparison changes exactly one factor.
    contrasts = [('window',lag,lag,f'32_{kind}',f'128_{kind}')
                 for lag in LAGS for kind in ('conj','conj_plus_db')]
    contrasts += [('db',lag,lag,f'{width}_conj_plus_db',f'{width}_conj')
                  for lag in LAGS for width in (32,128)]
    contrasts += [('lag',-4,0,arm,arm) for arm in FRAME_ARMS]
    for group in group_masks(actions):
        by = defaultdict(list)
        people = set()
        for row in frame_rows:
            if group=='all_27' or ((row['action'] in STATIC)==(group=='static_root_9')):
                people.add(row['subject'])
                by[row['control'],row['target'],row['subject'],row['lag'],row['arm']].append(row)
        people = sorted(people)
        for c in ('normal','recording_frame_shuffle','time_reverse'):
            for target_name in ('inst_limb_speed_log','inst_upper_spread'):
                for comparison,lag_a,lag_b,arm_a,arm_b in contrasts:
                    for metric in ('r2','rho','high_band_trace_r','peak_mae'):
                        def subject_means(lag,arm):
                            return np.array([np.nanmean([r[metric] for r in by[c,target_name,p,lag,arm]]) for p in people])
                        a,b = subject_means(lag_a,arm_a),subject_means(lag_b,arm_b)
                        gain = (a-b)*(-1 if metric=='peak_mae' else 1)
                        if np.isfinite(gain).all():
                            frame_summary.append(dict(group=group,comparison=comparison,control=c,target=target_name,metric=metric,
                                                      lag_a=lag_a,arm_a=arm_a,lag_b=lag_b,arm_b=arm_b,
                                                      mean_a=float(a.mean()),mean_b=float(b.mean()),**paired(gain)))
    for comparison in ('window','db','lag'):
        holm([r for r in frame_summary if r['comparison']==comparison])
    for file,data in [('mod2_gt_oracle.csv',oracle_rows),('mod2_attr_loao_loro.csv',attr_rows),('mod2_attr_per_subject.csv',attr_person),
                      ('mod2_pose_loao.csv',pose_rows),('mod2_frame_dyn.csv',frame_rows),('mod2_frame_dyn_summary.csv',frame_summary),
                      ('mod2_attr_paired_holm.csv',attr_tests),('mod2_pose_paired_holm.csv',pose_tests),
                      ('mod2_root_axis_proxy.csv',polarity),('mod2_fold_audit.csv',fold_rows),('mod2_hyperparameters.csv',fit_rows)]:
        write_csv(out/file,data)
    return dict(state=state,oracle_gain_mm=oracle_gain,n_passing_at_one_lag=over_line,candidates=candidate,
                oracle_summary=[r for r in pose_rows if r['arm'] in (BASE,ORACLE)],root_proxy=polarity,frame_summary=frame_summary,
                split_folds={s:sum(r['protocol']==s for r in fold_rows) for s in SPLITS})
