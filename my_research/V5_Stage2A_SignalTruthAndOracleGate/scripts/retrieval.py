"""Unfitted rankers and the shared Oracle/WiFi pose evaluator."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain

import numpy as np
from scipy.stats import rankdata

from core import SEED, csv_out, pool_speed, permute_ssm
from frozen_math import geomed
from truth import aggregate, group_rows

PROTOCOLS = ('LORO','LORO_x_LOAO')
KS = (1,5,10,20)
MAX_K = max(KS)
TRI = np.triu_indices(50,2)
W = 16
STARTS = (*range(0,50-W+1,5),50-W)
SUB_TRI = np.triu_indices(W,2)


def candidate_pool(keys):
    room,_,action = np.asarray(keys).T
    loro = room[:,None]!=room
    return dict(LORO=loro,LORO_x_LOAO=loro&(action[:,None]!=action))


def zscore(x):
    x = np.asarray(x,dtype=float)
    return (x-x.mean(-1,keepdims=True))/x.std(-1,keepdims=True).clip(1e-12)


def normalize(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-12)


def cosine(x):
    x = normalize(zscore(x))
    return x@x.T


def raw_scores(x):
    x = np.asarray(x,dtype=float)
    energy = (x*x).sum(-1)
    return 2*(x@x.T)-energy[:,None]-energy  # negative Euclidean squared; retains absolute scale


def lag_profile(s):
    return np.stack([np.diagonal(s,offset=k,axis1=-2,axis2=-1).mean(-1) for k in range(1,36)],axis=-1)


def sub_features(s,v):
    features = [np.concatenate((zscore(s[:,i:i+W,i:i+W][:,SUB_TRI[0],SUB_TRI[1]]),zscore(v[:,i:i+W])),axis=-1) for i in STARTS]
    return normalize(np.stack(features,axis=1))


def sub_scores(q,v):
    return q@v.reshape(-1,121).T


def assembled(poses, picks):
    # Each column follows the same match rank in every query window, then overlap-adds.
    k = picks.shape[1]
    out = np.zeros((k,50,17,3)); tally = np.zeros(50)
    for i,start in enumerate(STARTS):
        ids, windows = np.divmod(picks[i],len(STARTS))
        offsets = np.asarray(STARTS)[windows,None]+np.arange(W)
        out[:,start:start+W] += poses[ids[:,None],offsets]
        tally[start:start+W] += 1
    if not (tally>0).all():
        raise AssertionError('Subwindow stitching left uncovered frames')
    return out/tally[None,:,None,None]


def best_shifts(q,v):
    offsets = sorted(range(-8,9),key=lambda x:(abs(x),x))
    scores = []
    for d in offsets:
        i = np.arange(max(0,-d),min(50,50-d))
        scores.append(normalize(zscore(v[:,i+d]))@normalize(zscore(q[i])))
    scores = np.stack(scores,axis=1)
    selected = np.argmax(scores>=scores.max(axis=1,keepdims=True)-1e-12,axis=1)
    return np.asarray(offsets)[selected]


def pose_errors(ref,actual):
    """(candidate, frame, joint, XYZ) -> mean Rel, PA (similarity), rigid PA."""
    rel = np.linalg.norm(ref-actual,axis=-1).mean(axis=(-2,-1))
    a = ref-ref.mean(axis=-2,keepdims=True)
    b = actual-actual.mean(axis=-2,keepdims=True)
    u,s,vt = np.linalg.svd(a.swapaxes(-1,-2)@b)
    sign = np.where(np.linalg.det(u@vt)<0,-1,1)
    u[..., :, -1] *= sign[...,None]
    z = a@(u@vt)
    var = (a*a).sum(axis=(-1,-2))
    numerator = s[..., :2].sum(-1)+s[..., 2]*sign
    factor = np.divide(numerator,var,out=np.zeros_like(numerator),where=var>1e-20)
    pa = np.linalg.norm(z*factor[...,None,None]-b,axis=-1).mean(axis=(-2,-1))
    rigid = np.linalg.norm(z-b,axis=-1).mean(axis=(-2,-1))
    return np.column_stack((rel,pa,rigid))


class Ranker:
    """Ranking boundary: no pose arrays or action IDs; solely scores and eligibility."""
    def __init__(self, s, speed, *, wifi, long_speed=None, amp_speed=None):
        self.wifi = wifi
        self.prefix = 'wifi_' if wifi else 'oracle_'
        self.v = pool_speed(speed)
        primary = s['dyn'] if wifi else s['S']
        self.sub = sub_features(primary,self.v)
        self.direct, self.combos = {}, {}
        add = self.direct.__setitem__
        sv = cosine(self.v)
        if wifi:
            for name,x in s.items():
                flattened = x[:,TRI[0],TRI[1]]
                sim = cosine(flattened)
                add('S_'+name+'_only',sim)
                if name!='amp':
                    add('S_'+name+'_only_raw',raw_scores(flattened))
                    self.combos['Sv_unit_combo' if name=='unit' else 'Sv_combo'] = sim,sv
            add('lag_prof',cosine(np.concatenate([lag_profile(s['unit']),lag_profile(s['dyn'])],axis=1)))
            add('v_32_128', cosine(pool_speed((speed+long_speed)*.5)))
            add('v_32_amp_db_only',cosine(pool_speed(amp_speed)))
            perms = [np.random.default_rng(SEED+i).permutation(50) for i in range(len(primary))]
            shuffle_s = np.stack([permute_ssm(ss,p) for ss,p in zip(primary,perms)])
            shuffle_v = np.stack([vv[p] for vv,p in zip(self.v,perms)])
            self.combos['Sv_combo_shuffle'] = cosine(shuffle_s[:,TRI[0],TRI[1]]),cosine(shuffle_v)
        else:
            add('S_only',cosine(primary[:,TRI[0],TRI[1]]))
            add('lag_prof',cosine(lag_profile(primary)))
            self.combos['Sv_combo'] = self.direct['S_only'],sv
        add('v_only',sv)
        add('v_only_raw',raw_scores(self.v))

    def lists(self,i,eligible):
        k = min(MAX_K,len(eligible))
        result = {a:eligible[np.argsort(-mat[i,eligible],kind='stable')[:k]] for a,mat in self.direct.items()}
        for arm,(s,v) in self.combos.items():
            score = .5*rankdata(s[i,eligible])+.5*rankdata(v[i,eligible])
            result[arm] = eligible[np.argsort(-score,kind='stable')[:k]]
        result['Sv_vshift'] = result['Sv_combo']
        return result

    def sublists(self,i,eligible):
        k = min(MAX_K,len(eligible))
        v = self.sub[eligible]
        ranks = np.argsort(-sub_scores(self.sub[i],v),axis=-1,kind='stable')[:,:k]
        return eligible[ranks//len(STARTS)]*len(STARTS)+ranks%len(STARTS)


def record_metrics(prefix,best,e):
    if not np.isfinite(e).all():
        raise FloatingPointError('Nonfinite retrieval error')
    for k in KS:
        for j,kind in enumerate(('rel','pa','rigid_pa')):
            if k==1:
                best[f'{prefix}nn1_{kind}_mm'] = float(e[0,j])
            if k<=len(e):
                best[f'{prefix}min_{kind}_at{k}_mm'] = float(e[:k,j].min())


def retrieval(keys, ground, ranker, out, workers, deadline):
    """Apply the same candidate restrictions and evaluator to both modalities."""
    poses = np.stack([gt.rel for gt in ground]); mids = np.stack([gt.med for gt in ground])
    pools = candidate_pool(keys)
    elig = {(i,p):np.flatnonzero(mask[i]) for p,mask in pools.items() for i in range(len(keys))}
    # Fold geometry is derived from source clips only, equally weighting their static representatives.
    constants = {ix:geomed(mids[list(ix)]) for ix in {tuple(x) for x in elig.values()} if ix}

    def per_query(i):
        deadline.check()
        actual = poses[i]
        room,subject,action = keys[i]
        rows = []
        # Reuse the same candidate errors across rankers, protocols, and random controls.
        memo = {}
        gmed_errors = {}
        reverse_errors = {}

        def precompute(ids):
            new = sorted(set(map(int,ids))-memo.keys())
            if new:
                memo.update(zip(new,pose_errors(poses[new],actual)))

        def forward(ids):
            return np.stack([memo[int(ref)] for ref in ids])

        for protocol in PROTOCOLS:
            pool = elig[i,protocol]
            if not len(pool):
                raise RuntimeError(f'Empty {protocol} candidate pool for {keys[i]}')
            rng = np.random.default_rng(SEED+i)
            random_ids = rng.permutation(pool)[:MAX_K]
            scores = ranker.lists(i,pool)
            precompute(chain(random_ids,*scores.values()))  # Populate as one batched error pass.
            random_errors = forward(random_ids)
            constant = constants[tuple(pool)]
            baseline = pose_errors(np.broadcast_to(constant,(1,50,17,3)),actual)[0]
            for arm,ids in list(scores.items()) + ([('subwin_W16',None)] if protocol=='LORO_x_LOAO' else []):
                best = dict(room=room,subject=subject,action=action,protocol=protocol,
                            arm=ranker.prefix+arm,n_candidates=len(pool),baseline='const_sentinel' if protocol=='LORO' else 'loao_const_gmed')
                if ids is None:
                    picks = ranker.sublists(i,pool)
                    hits = assembled(poses,picks)
                    # Same window-domain candidate pool, rank paths and overlap-add for rand_K.
                    flat = (pool[:,None]*len(STARTS)+np.arange(len(STARTS))).ravel()
                    random_picks = np.stack([rng.permutation(flat)[:picks.shape[1]] for _ in STARTS])
                    rand_sub = pose_errors(assembled(poses,random_picks),actual)
                    errs = pose_errors(hits,actual)
                    middle = geomed(hits[0])
                    gmed = pose_errors(np.broadcast_to(middle,(1,50,17,3)),actual)[0]
                    rev = pose_errors(hits[:1,::-1],actual)[0]
                    rand = rand_sub
                else:
                    first = int(ids[0]); ref = poses[first]
                    if arm=='Sv_vshift':
                        shifts = best_shifts(ranker.v[i],ranker.v[ids])
                        hits = poses[ids[:,None],np.clip(np.arange(50)+np.asarray(shifts)[:,None],0,49)]
                        errs = pose_errors(hits,actual)
                        best['nn1_shift_frames'] = int(shifts[0])
                    else:
                        errs = forward(ids)
                    rand = random_errors
                    if first not in gmed_errors:
                        gmed_errors[first] = pose_errors(np.broadcast_to(mids[first],(1,50,17,3)),actual)[0]
                        reverse_errors[first] = pose_errors(ref[None,::-1],actual)[0]
                    gmed = gmed_errors[first]
                    rev = pose_errors(hits[:1,::-1],actual)[0] if arm=='Sv_vshift' else reverse_errors[first]
                    if protocol=='LORO':
                        best['same_action_match_rate'] = float(keys[first][2]==action)  # Never supplied to Ranker.
                for j,kind in enumerate(('rel','pa','rigid_pa')):
                    best[f'const_{kind}_mm'] = float(baseline[j])
                    best[f'gmed_ref_{kind}_mm'] = float(gmed[j])
                    best[f'reverse_ref_{kind}_mm'] = float(rev[j])
                record_metrics('',best,errs)
                record_metrics('rand_',best,rand)
                rows.append(best)
        return rows

    detail = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,rows in enumerate(pool.map(per_query,range(len(keys))),1):
            detail.extend(rows)
            if i%135==0 or i==len(keys):
                print(f'{ranker.prefix} evaluated {i}/{len(keys)} queries in {deadline.elapsed():.1f}s',flush=True)
    prefix = 'modC_retrieval' if ranker.wifi else 'oracle'
    grouped = group_rows(detail)
    fields = tuple(dict.fromkeys(k for r in detail for k,v in r.items() if isinstance(v,(int,float)) and k!='n_candidates'))
    by_subject = aggregate(grouped,('protocol','group','subject','arm','baseline'),fields)
    summary = aggregate(by_subject,('protocol','group','arm','baseline'),fields)
    for s in summary:
        s['n_subjects'] = s['n_rows']
    csv_out(out/(prefix+'_per_subject.csv'),by_subject)
    csv_out(out/(prefix+'_summary.csv'),summary)
    return by_subject, summary
