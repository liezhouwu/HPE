"""Nested source-room calibration and K=9 training support."""
from itertools import product

import numpy as np
import torch

from algebra import nystrom, ridge, standardize, stratified
from metrics import pose_metrics
from models import HEADS, MODELS, TIER1, TIER2, Episode, Unlabeled, rank_logits, source_supervision
from pose import geometry, offsets

RAW, EB = 'Baseline_3D_Raw','Baseline_3D_EB'
SOURCE_FRAMES = slice(None,None,5)
DEFAULT = dict(alpha=100.,length=1.,noise=.15,beta=6.,mix=.25,gamma=1.)


def base_choice(source):
    error = {RAW:[],EB:[]}
    for room in source:
        others = [r for r in source if r != room]
        _, prior, noise = geometry([source[r] for r in others])
        view = source[room]
        raw, eb, _ = offsets(view,prior,noise)
        for name, shift in ((RAW,raw),(EB,eb)):
            for anchor in range(len(view.ids)):
                query = np.flatnonzero(np.arange(len(view.ids))!=anchor)
                prediction = view.root[query]+shift[anchor]
                error[name].append(float((prediction-view.gt[query,...,0,:]).norm(dim=-1).mean()))
    return min(error,key=lambda name:np.mean(error[name])), {k:float(np.mean(v)) for k,v in error.items()}


def tune_weight(bundles):
    weights = (0.,.25,.5,.75,1.)
    scores = [0. for _ in weights]
    for view,get,*_ in bundles:
        for anchor in range(len(view.ids)):
            support = get(int(view.ids[anchor]))
            transform = standardize(support.flatten(0,1))
            x = transform(support)
            for q in range(len(view.ids)):
                if q==anchor:
                    continue
                logits = rank_logits(x,transform(get(int(view.ids[q]))))
                gt = view.gt[q,:,SOURCE_FRAMES]
                gt = gt-gt[...,:1,:]
                errors = torch.stack([(view.relative((1-w)*view.logits[q]+w*logits)[:,None]-gt).norm(dim=-1).mean() for w in weights])
                for j,value in enumerate(errors.tolist()):
                    scores[j] += value
    return weights[int(np.argmin(scores))]


def grid(model, picked):
    if model in ('Ridge','EA_Ridge'):
        return [dict(DEFAULT,alpha=float(a)) for a in 10.**np.arange(6)]
    if model == 'Anchor_Debias':
        return [picked['EA_Ridge']['params']]
    if model == 'SPDAlign':
        return [dict(picked['Ridge']['params'],mix=m) for m in (0.,.25,.5)]
    if model in ('GPR_Gated','EA_GPR'):
        return [dict(DEFAULT,length=l,noise=n,beta=b) for l,n,b in ((.5,.05,3.),(.5,.3,8.),(1.5,.05,8.),(1.5,.3,3.))]
    return [dict(picked['EA_Ridge']['params'],length=s,gamma=g) for s,g in product((.5,1.5),(.1,10.))]


def tune_feature(store, source, feature, anchor_mode):
    bundles = []
    for room,v in source.items():
        other = [a for r,a in source.items() if r!=room]
        pca, prior, var = geometry(other)
        get = store.view(np.concatenate([a.ids for a in other]),feature)
        raw, eb, _ = offsets(v,prior,var)
        pool = Unlabeled(get,v.ids)
        bundles.append((v,get,pca,(raw,eb),pool,source_supervision(get,other,pca)))
    weight = tune_weight(bundles)
    models = {}
    for method in MODELS:
        candidates = grid(method,models)
        values = torch.zeros((len(candidates),len(HEADS),3),device=next(iter(source.values())).gt.device)
        episodes = 0
        for view,get,pca,shift,pool,mapped in bundles:
            n = len(view.ids)
            for anchor in range(n):
                options = dict(pool=pool if method in TIER2 else None,source=mapped,
                               fit_frames=SOURCE_FRAMES)
                op = Episode(get,view,anchor,pca,shift[anchor_mode==EB or method in ('GPR_Gated','EA_GPR')],weight,method,**options)
                q_ids = [i for i in range(n) if i != anchor]
                truth = view.gt[q_ids,:,SOURCE_FRAMES]
                for index,cfg in enumerate(candidates):
                    predict = op.fit(cfg)
                    root, heads = predict(view,q_ids,SOURCE_FRAMES)
                    pose = torch.stack(heads)
                    summary = pose_metrics(truth,root,pose,include_pa=False).mean(1)
                    values[index] += summary
                episodes += 1
        score = (values/episodes).cpu().numpy()
        cand, head = np.unravel_index(np.argmin(score[:,1:,0]),score[:,1:,0].shape)
        head += 1
        models[method] = dict(params=candidates[cand],head=HEADS[head],source_abs_mm=float(score[cand,head,0]),
                              source_root_mm=float(score[cand,head,1]),source_rel_mm=float(score[cand,head,2]))
    return dict(weight_b2=weight,models=models),bundles


def k9_fit(get,view,test,pca,prior,variance,config,model,source_only=False):
    ids = [i for i in range(len(view.ids)) if i!=test]
    if view.ids[test] in view.ids[ids]:
        raise ValueError('Query in K=9 support')
    raw_train = get(list(view.ids[ids]))
    selection = SOURCE_FRAMES if source_only else slice(None)
    raw_train = raw_train[:,:,selection]
    raw_test = get(int(view.ids[test]))[:,selection]
    transform = standardize(raw_train.flatten(0,2))
    a, q = transform(raw_train),transform(raw_test)
    gt = view.gt[ids,:,selection]
    root0 = view.root[ids,:,selection]
    root_shift = (gt[...,0,:]-root0).mean((0,1,2))
    delta = root_shift-prior
    shrink = (1-(variance/len(ids))/(delta.square()+1.e-12)).clamp(0,1)
    offset = prior+shrink*delta
    yr = gt[...,0,:]-root0-offset
    yp = (gt-gt[...,:1,:]-view.rel[ids,:,None]).flatten(-2) @ pca
    y = torch.cat((yr,yp),dim=-1).flatten(0,2)
    if model == 'Nystrom_GPR':
        n = min(600,a.shape[0]*a.shape[1]*a.shape[2])
        project = nystrom(stratified(a,n),config['length']*a.shape[-1])
        train = project(a.flatten(0,2))
        x = project(q.flatten(0,1))
    else:
        train,x = a.flatten(0,2),q.flatten(0,1)
    prediction = ridge(train,y,config['alpha'])(x).reshape(*q.shape[:2],19)
    root = view.root[test,:,selection]+offset+prediction[...,:3]
    rel = (prediction[...,3:] @ pca.T).reshape(*prediction.shape[:2],17,3)
    rel[...,0,:] = 0.
    return root, view.rel[test,:,None]+rel


def tune_k9(bundles, param):
    result = {}
    for model in ('Ridge','Nystrom_GPR'):
        if model == 'Ridge':
            candidates = [dict(alpha=a,length=1.) for a in (param['alpha']/10,param['alpha'],param['alpha']*10)]
        else:
            candidates = [dict(alpha=a,length=l) for a,l in ((.1,.5),(1.,1.),(10.,1.5))]
        scores = []
        for cfg in candidates:
            buffer = []
            for view,get,pca,shift,pool,mapped in bundles:
                # The other source room supplies the exclusively source-domain EB prior.
                not_this = [v for v,*_ in bundles if v is not view]
                _, prior, variance = geometry(not_this)
                for q in range(len(view.ids)):
                    root,rel = k9_fit(get,view,q,pca,prior,variance,cfg,model,source_only=True)
                    buffer.append(pose_metrics(view.gt[q,:,SOURCE_FRAMES],root,rel,include_pa=False)[0])
            scores.append(float(torch.stack(buffer).mean()))
        result[model] = dict(candidates[int(np.argmin(scores))],source_abs_mm=min(scores))
    return result
