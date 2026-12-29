"""Matched-support spatial CKM, equal-subject aggregation and tail audits."""
from collections import defaultdict
import numpy as np
import torch

from config import PERSONS, ROOMS, SEED, subject
from stats_utils import FIELDS

BUDGETS = {'1x27':(1,27,9), '3x3':(3,3,10), '6x3':(6,3,10), '3x9':(3,9,10), '9x3':(9,3,5)}
TEMPORAL_BUDGETS = ('3x3','3x9','9x3')


def check_support(query, pairs, k, m):
    q = subject(query)
    s, a = pairs.T
    s = [subject(i) for i in s]
    if (pairs.shape != (k*m, 2) or q in s or any(i//10 != q//10 for i in s)
            or len(set(s)) != k or any(s.count(i) != m for i in set(s))
            or not np.isin(a,np.arange(27)).all() or len(set(a)) != k*m):
        raise ValueError(f'Invalid support for subject index {q}')


def episodes(query, budget, repeats=None):
    q = subject(query)
    k,m,n = BUDGETS[budget]
    # Shared cyclic subject blocks for 3x3/3x9; the tenth block is distinct
    # and each support subject is selected k or k+1 times across the ten.
    people = np.delete(np.arange(q//10*10, q//10*10+10), q%10)
    rng = np.random.default_rng([SEED,q])
    cycle = rng.permutation(people)
    for i in range(n if repeats is None else min(repeats,n)):
        if k == 9:
            ids = cycle
        elif i < 9:
            ids = cycle[(i+np.arange(k))%9]
        else:
            ids = cycle[np.r_[np.arange(k-1), k]]
        # Numeric action-ID strata A01–A09, A10–A18, A19–A27;
        # each donor receives exactly m/3 actions per stratum, no repeat within fold.
        # For 9x3 each donor's selected actions differ on all five repeats.
        blocks = np.stack([np.roll(np.random.default_rng([SEED,q,k,j]).permutation(np.arange(j*9,j*9+9)),i)
                           for j in range(3)])
        pairs = np.array([(s,a) for j,s in enumerate(ids)
                          for a in blocks[:,j*(m//3):(j+1)*(m//3)].ravel()], dtype=int)
        check_support(q,pairs,k,m)
        yield pairs


def gp_solver(x, y, cfg):
    from algebra import distance
    length = cfg['length']*x.shape[-1]
    kernel = torch.exp(-distance(x,x)/length)
    kernel.diagonal().fill_(1+cfg['noise'])
    chol = torch.linalg.cholesky(kernel)
    coeff = torch.cholesky_solve(y,chol)
    def predict(q):
        cross = torch.exp(-distance(x,q)/length)
        v = (1-torch.linalg.solve_triangular(chol,cross,upper=False).square().sum(0)).clamp_(0,1)
        return (cross.T @ coeff)*torch.exp(-cfg['beta']*v[:,None]),v
    return predict


def permute_labels(y, rng):
    order = rng.permutation(len(y))
    # A genuine permutation even for a small support set.
    if len(y)>1 and np.array_equal(order,np.arange(len(y))):
        order = np.roll(order,1)
    return y[order]


def predict(h, q, pairs, *, shuffle=None, upper=False, gpr_only=False, gp_override=None):
    from algebra import standardize, ridge, nystrom, stratified
    k = len(set(pairs[:,0])); m = len(pairs)//k
    check_support(q,pairs,k,m) if not upper else check_upper(q,pairs)
    s,a = pairs.T
    room = ROOMS[q//10]; f = h['folds'][room]
    x, xq = h['f3'][s,a], h['f3'][q]
    gt, source_root = h['gt'][s,a,...,0,:], h['root'][s,a]
    if shuffle is not None:
        gt = permute_labels(gt,shuffle)
    r = gt-source_root
    d = r.mean((0,1))-f['prior']
    shift = f['prior']+(1-(f['variance']/k)/(d.square()+1e-12)).clamp(0,1)*d
    raw = h['root'][q]+shift
    norm = standardize(x.flatten(0,1))
    aa, qq, yy = norm(x), norm(xq.flatten(0,1)), (r-shift).flatten(0,1)
    if upper:
        cfg = h['upper_params'][room]
        project = nystrom(stratified(aa.reshape(9,27,50,-1),600),cfg['length']*aa.shape[-1])
        p = ridge(project(aa.flatten(0,1)),yy,cfg['alpha'])(project(qq))
        return raw+p.reshape_as(raw)
    model = f['config']['models']
    gp = model['GPR_Gated']['params'] if gp_override is None else gp_override
    gpr,v = gp_solver(aa.flatten(0,1),yy,gp)(qq)
    result = {'GPR':raw+gpr.reshape_as(raw),'EB':raw,'variance':v.reshape(raw.shape[:-1])}
    if shuffle is None and not gpr_only:
        result['Ridge'] = raw+ridge(aa.flatten(0,1),yy,model['Ridge']['params']['alpha'])(qq).reshape_as(raw)
        centers = torch.stack([gt[s==i].mean((0,1)) for i in np.unique(s)])
        result['rank'] = int((torch.linalg.svdvals(centers-centers.mean(0))>1.e-3).sum())
    return result


def check_upper(query,pairs):
    q = subject(query)
    expected = np.array([(s,a) for s in range(q//10*10,q//10*10+10) if s!=q for a in range(27)])
    np.testing.assert_array_equal(pairs,expected)


class Scores:
    def __init__(self,h):
        self.h = h
        self.rows = defaultdict(lambda:defaultdict(list))
        self.trials = []
        self.delta_rel = h['rel'][:,:,None]-(h['gt']-h['gt'][...,:1,:])
        self.fixed = h['metric'](h['gt'],h['root'],h['rel'])[:,2:4]

    def measure(self, q, pred):
        e = pred-self.h['gt'][q,...,0,:]
        abs_dist = (self.delta_rel[q]+e[...,None,:]).norm(dim=-1).mean()
        return torch.cat((torch.stack((abs_dist,e.norm(dim=-1).mean())),self.fixed[q],e.square().mean((0,1)))).cpu().double().numpy()

    def add(self,name,q,v,*,pairs=None,rank=None,eb=None):
        v = np.asarray(v,float)
        if v.shape != (7,) or not np.isfinite(v).all():
            raise ValueError(f'Invalid metrics: {name} {q}')
        self.rows[name][q].append(v)
        self.trials.append(dict(method=name,subject=PERSONS[q],room=ROOMS[q//10],trial=len(self.rows[name][q]),
                                rank=rank,pairs='' if pairs is None else ' '.join(f'{PERSONS[s]}:A{a+1:02d}' for s,a in pairs),
                                delta_abs_vs_matched_eb_mm=None if eb is None else float(v[0]-eb[0]),
                                delta_root_vs_matched_eb_mm=None if eb is None else float(v[1]-eb[1]),
                                **as_dict(v)))

    def aggregate(self):
        by = {name:{q:np.mean(v,axis=0) for q,v in values.items()} for name,values in self.rows.items()}
        return by, {name:{'overall':as_dict(np.mean(list(vals.values()),axis=0)),
                           'rooms':{r:as_dict(np.mean([v for q,v in vals.items() if q//10==j],axis=0))
                                    for j,r in enumerate(ROOMS) if any(q//10==j for q in vals)},
                           'counts':{PERSONS[q]:len(self.rows[name][q]) for q in vals}} for name,vals in by.items()}

    def safety(self):
        def dist(x):
            x = np.asarray(x,float)
            return dict(mean=float(x.mean()),median=float(np.median(x)),p90=float(np.percentile(x,90)),
                        p95=float(np.percentile(x,95)),max=float(x.max()),sd=float(x.std()))
        groups = defaultdict(list)
        for row in self.trials:
            if row['delta_abs_vs_matched_eb_mm'] is not None:
                for sub in ('Overall',row['room'],row['subject']):
                    groups[row['method'],sub].append(row)
        result = defaultdict(dict)
        for (method, sub), rows in groups.items():
            result[method][sub] = {'abs':dist([r['abs_mpjpe_mm'] for r in rows]),
                                   'root':dist([r['root_err_mm'] for r in rows]),
                                   'worst_delta_abs_mm':max(r['delta_abs_vs_matched_eb_mm'] for r in rows),
                                   'worst_delta_root_mm':max(r['delta_root_vs_matched_eb_mm'] for r in rows),
                                   'count_abs_gt10':sum(r['delta_abs_vs_matched_eb_mm']>10 for r in rows), 'n_trials':len(rows),
                                   'observed_ranks':sorted({r['rank'] for r in rows if r['rank'] is not None})}
        return dict(result)


def as_dict(v):
    return dict(zip(FIELDS,np.r_[v[:4],np.sqrt(v[4:7])].tolist()))


def evaluate(h, qids, scores, temporal, smoke):
    for q in qids:
        print(f'Spatial {PERSONS[q]}',flush=True)
        scores.add('ours_v2',q,scores.measure(q,h['root'][q]))
        pairs = np.array([(s,a) for s in range(q//10*10,q//10*10+10) if s!=q for a in range(27)])
        scores.add('Upper_Nystrom_GPR_F3',q,scores.measure(q,predict(h,q,pairs,upper=True)),pairs=pairs)
        for budget in BUDGETS:
            for i,pairs in enumerate(episodes(q,budget,2 if smoke else None)):
                p = predict(h,q,pairs)
                eb = scores.measure(q,p['EB'])
                kwargs = dict(pairs=pairs,rank=p['rank'])
                scores.add('Baseline_3D_EB' if budget=='1x27' else f'{budget}/EB',q,eb,**kwargs)
                for method in ('GPR','Ridge'):
                    scores.add(f'{budget}/{method}',q,scores.measure(q,p[method]),eb=eb,**kwargs)
                if budget in TEMPORAL_BUDGETS:
                    temporal.add(q,budget,i,pairs,p,eb)
