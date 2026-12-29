"""Held-room exclusion for temporal shrinkage and permutation controls."""
from collections import defaultdict
from itertools import product
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from config import ROOMS, SEED
from spatial_ckm_eval import episodes, predict

GRID = {'T0': (0.,), 'T1': (0.,), 'T2': (1.,2.,4.,8.), 'T3': (0.,.25,.5,.75)}
SOURCE_BUDGETS = ('3x9','9x3')
PARAMS = tuple((m,p) for m,ps in GRID.items() for p in ps)


def transform(y, variance, method, p):
    if method == 'T0':
        return y
    if method == 'T1':
        return y.mean(-2,keepdim=True).expand_as(y)
    if method == 'T2':
        return torch.as_tensor(gaussian_filter1d(y.detach().cpu().numpy(),p,axis=-2,mode='reflect'),device=y.device)
    if method == 'T3':
        w = (variance[...,None]+1.e-8).reciprocal()
        mu = (w*y).sum(-2,keepdim=True)/w.sum(-2,keepdim=True)
        return mu+p*(y-mu)
    raise KeyError(method)


def shuffled_frames(y,v,method,p,rng):
    idx = np.argsort(rng.random(v.shape),axis=-1)
    inv = np.argsort(idx,axis=-1)
    def take(a,i):
        return a.gather(-2,torch.as_tensor(i,device=y.device)[...,None].expand_as(a))
    return take(transform(take(y,idx),take(v[...,None],idx)[...,0],method,p),inv)


def select(held, records):
    if held not in ROOMS:
        raise ValueError(held)
    source = tuple(r for r in ROOMS if r != held)
    # Candidate scores are (absolute MPJPE, root error), aggregated per subject first.
    # Explicitly index allowed source rooms: the held-room dictionary is never read.
    out = {}
    for method, grid in GRID.items():
        best = min((*np.mean([records[r][b][method,p] for r,b in product(source,SOURCE_BUDGETS)],axis=0),p) for p in grid)
        out[method] = dict(p=best[2],source_abs_mm=best[0],source_root_mm=best[1])
    winner = min(out,key=lambda m:(out[m]['source_abs_mm'],out[m]['source_root_mm'],m))
    return dict(source_rooms=list(source),operators=out,winner=winner)


def inner_records(h, held, source, geometry, repeats=None):
    """Score source-source cross-fitted trajectories; never use outer held GT or base.

    Historical source views contain fitted predictions and truth from the two
    legal source rooms. For a source-room episode, its EB prior comes only from
    the other source room, and its GPR recipe is fixed by the outer source mix.
    """
    expected = set(ROOMS)-{held}
    if held not in ROOMS or set(source)!=expected:
        raise ValueError('Rejected non-source view in temporal selection')
    out = {}
    model_cfg = h['folds'][held]['config']
    for r, view in source.items():
        ids = list(map(int,view.ids))
        if ids != list(range(10*ROOMS.index(r),10*(ROOMS.index(r)+1))):
            raise ValueError('Unexpected source IDs for temporal selection')
        other = next(v for k,v in source.items() if k!=r)
        _,prior,var = geometry([other])
        # Only legal room indices are populated in the local root and GT tensors.
        root = torch.full_like(h['root'],float('nan'))
        gt = torch.full_like(h['gt'],float('nan'))
        root[ids], gt[ids] = view.root,view.gt
        local = dict(root=root,gt=gt,f3=h['f3'],folds={r:dict(prior=prior,variance=var,config=model_cfg)})
        out[r] = {}
        for budget in SOURCE_BUDGETS:
            per_person = []
            for q,rel in zip(ids,view.rel):
                target = gt[q,...,0,:]
                dr = rel[:,None]-(gt[q]-target[...,None,:])
                trials = []
                for pairs in episodes(q,budget,repeats):
                    p = predict(local,q,pairs,gpr_only=True)
                    row = []
                    for m,z in PARAMS:
                        err = transform(p['GPR'],p['variance'],m,z)-target
                        row.append(torch.stack(((dr+err[...,None,:]).norm(dim=-1).mean(),err.norm(dim=-1).mean())))
                    trials.append(torch.stack(row))
                per_person.append(torch.stack(trials).mean(0))
            vals = torch.stack(per_person).mean(0).cpu().double().numpy()
            if not np.isfinite(vals).all():
                raise ValueError('Invalid temporal inner scores')
            out[r][budget] = dict(zip(PARAMS,vals))
    return out


class Temporal:
    def __init__(self,h,scores):
        self.h, self.scores = h,scores
        self.buffer = defaultdict(list)

    def add(self,q,budget,trial,pairs,p,eb):
        y,v = p['GPR'],p['variance']
        metrics = {(m,z):self.scores.measure(q,transform(y,v,m,z)) for m,z in PARAMS}
        self.buffer[q,budget].append((pairs,y.cpu(),v.cpu(),eb,metrics,p['rank']))

    def finish(self,smoke,inner=None):
        room_scores = defaultdict(lambda:defaultdict(dict))
        for j,r in enumerate(ROOMS):
            for b in SOURCE_BUDGETS:
                xs = [v for (q,bb),v in self.buffer.items() if q//10==j and bb==b]
                if xs:
                    room_scores[r][b] = {key:np.mean([np.mean([e[4][key][:2] for e in trials],0) for trials in xs],0) for key in PARAMS}
        self.source_scores = room_scores
        cfg = {}
        for (q,budget),trials in self.buffer.items():
            room = ROOMS[q//10]
            if room not in cfg:
                cfg[room] = (dict(source_rooms=[],operators={m:{'p':ps[0]} for m,ps in GRID.items()},winner='T2',status='smoke_fixed_not_selected')
                             if smoke else select(room,inner[room]))
                print(f'Temporal {room}: {cfg[room]}',flush=True)
            ops = cfg[room]['operators']; winner = cfg[room]['winner']; pwin = ops[winner]['p']
            for i,(pairs,y,v,eb,metrics,rank) in enumerate(trials):
                kwargs = dict(pairs=pairs,rank=rank,eb=eb)
                for m in GRID:
                    self.scores.add(f'{budget}/{m}',q,metrics[m,ops[m]['p']],**kwargs)
                self.scores.add(f'{budget}/T_locked',q,metrics[winner,pwin],**kwargs)
                device = self.h['root'].device
                rng = np.random.default_rng([SEED,q,i,len(pairs),123])
                self.scores.add(f'{budget}/frame_shuffle',q,self.scores.measure(q,shuffled_frames(y.to(device),v.to(device),winner,pwin,rng)),**kwargs)
                sh = predict(self.h,q,pairs,shuffle=rng)
                self.scores.add(f'{budget}/clip_label_shuffle',q,self.scores.measure(q,transform(sh['GPR'],sh['variance'],winner,pwin)),**kwargs)
                # T0/T1/T3 commute with frame permutations; keep a dedicated T2 check.
                if winner != 'T2':
                    self.scores.add(f'{budget}/T2_frame_shuffle',q,self.scores.measure(q,shuffled_frames(y.to(device),v.to(device),'T2',ops['T2']['p'],rng)),**kwargs)
        return cfg
