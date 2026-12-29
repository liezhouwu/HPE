"""Guarded historical views and episode construction for the two yardsticks."""
from copy import copy
from time import perf_counter

import numpy as np
import torch

from probe_protocol import GEMINI, OUT, safe_input, write
from training import (A_EPOCHS, A_NAMES, B_NAMES, BASE_CAPS, GRID, PRE_EPOCHS,
                      adapter_for, fixed_fit, identifier, infer)


def in_room_basis(gt):
    rel = gt-gt[...,:1,:]
    flat = rel.reshape(-1,51)
    center = flat-flat.mean(0)
    return torch.linalg.eigh(center.T @ center)[1][:,-16:].contiguous()


def median_pose(gt):
    points = (gt-gt[...,:1,:]).reshape(-1,17,3)
    estimate = points.mean(0)
    for _ in range(40):
        inverse = (points-estimate).norm(dim=-1).clamp_min(1.e-5).reciprocal()
        estimate = (points*inverse[...,None]).sum(0)/inverse.sum(0)[...,None]
    estimate[0] = 0.
    return estimate


def static_bases(view,index,root,rel=None):
    rr = view.root[index]+root
    pp = view.rel[index]
    if rel is not None:
        pp = rel.expand_as(pp)
    return rr/1000.,pp.unsqueeze(-3).expand(*rr.shape[:-1],17,3)/1000.


def supervised(view,positions):
    return view.gt[positions].reshape(-1,50,17,3)/1000.


def who(view,index):
    if not 0 <= index < len(view.ids):
        raise ValueError('Subject index outside active room')
    return int(view.ids[index])


def save_model(model,name,folder):
    if folder is None:
        return
    path = folder/name
    write(path,lambda f:torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},f))


def score(result,view,i,metrics):
    root,rel = result
    return metrics.pose_metrics(view.gt[i],root*1000,rel*1000)


def upper(view,store,metrics,results,room,timing,smoke,folder):
    for test in range(len(view.ids)):
        train = [j for j in range(len(view.ids)) if j!=test]
        train_subjects = tuple(who(view,i) for i in train)
        held_subject = who(view,test)
        if held_subject in train_subjects or len(train_subjects)!=(2 if smoke else 9):
            raise ValueError('Invalid A support membership')
        gt = supervised(view,train)
        rel_basis = in_room_basis(gt)
        center = median_pose(gt)*1000.
        root = gt[...,0,:].mean((0,1))*1000.
        train_root = root.expand(len(gt),50,3)/1000.
        test_root = root.expand(27,50,3)/1000.
        for arm, name in enumerate(A_NAMES):
            spatial = arm>=2
            channels = 1 if arm==1 else 3
            use_frozen = arm==3
            train_rel = (view.rel[train].reshape(-1,17,3) if use_frozen else center.expand(len(gt),17,3))/1000.
            test_rel = (view.rel[test] if use_frozen else center.expand(27,17,3))/1000.
            train_rel = train_rel[:,None].expand(len(gt),50,17,3)
            test_rel = test_rel[:,None].expand(27,50,17,3)
            standardize = store.scaler(train_subjects,channels)
            net = identifier(view.gt.device,spatial,channels)
            fixed_fit(net,standardize(store.many(train_subjects)),rel_basis,(train_root,train_rel),gt,
                      1 if smoke else A_EPOCHS,.001,.01,timing,'K9 training')
            query = standardize(store.one(held_subject))
            tick = perf_counter()
            for control in ('clean','doppler_flip','frame_shuffle'):
                pred = infer(net,query,rel_basis,(test_root,test_rel),control)
                values = score(pred,view,test,metrics)
                key = name if control=='clean' else name+'/'+control
                results.insert(room,key,-1,[held_subject],values[None])
            timing.done('K9 inference',tick,count=3)
            save_model(net,f'{room}_{name}_S{held_subject+1:02d}.pt',folder)
        print(f'{room} 同房留出 S{held_subject+1:02d} 完成',flush=True)


def root_offsets(view,other,geom):
    _,prior,var = geom.geometry(other)
    _,eb,lam = geom.offsets(view,prior,var)
    return eb,dict(source_prior_mm=prior.tolist(),source_variance_mm2=var.tolist(),
                   average_lambda_xyz=lam.mean(0).tolist())


def pretrain(view_list,store,geom,timing,smoke,held_ids,phase):
    subjects = tuple(int(s) for v in view_list for s in v.ids)
    if set(subjects)&set(held_ids):
        raise ValueError('Held subject in pretraining')
    norm = store.scaler(subjects)
    basis,_,_ = geom.geometry(view_list)
    roots,rel,gts = [],[],[]
    for v in view_list:
        gt = v.gt
        if len(view_list)>1:
            shifts,_ = root_offsets(v,[other for other in view_list if other is not v],geom)
            selector = np.roll(np.arange(len(v.ids)),1)
            base_root = v.root+shifts[selector,None,None,:]
            base_rel = v.rel
        else:
            # Single-room inner pretrain uses an EB root proxy without the validation room.
            # Each training subject receives another training subject's mean, shrunk to a leave-one-out mean.
            means = gt[...,0,:].mean((1,2))
            selector = np.roll(np.arange(len(v.ids)),1)
            prior = (means.sum(0)-means)/(len(means)-1)
            dev = means[selector]-prior
            # Room-internal variance contains training subjects only, excluding the recipient.
            sq = means.square().sum(0)-means.square()
            vol = (sq-(len(means)-1)*prior.square()).clamp_min(0)/max(1,len(means)-2)
            delta = (1-vol/(dev.square()+1.e-12)).clamp(0,1)*dev
            base_root = (prior+delta)[:,None,None,:].expand_as(v.root)
            base_rel = torch.stack([median_pose(gt[[k for k in range(len(means)) if k!=i]]/1000)*1000
                                    for i in range(len(means))])[:,None].expand_as(v.rel)
        roots.append(base_root.reshape(-1,50,3)/1000.)
        rel.append(base_rel.reshape(-1,17,3)[:,None].expand(-1,50,17,3)/1000.)
        gts.append(gt.reshape(-1,50,17,3)/1000.)
    model = identifier(view_list[0].gt.device)
    fixed_fit(model,norm(store.many(subjects)),basis,(torch.cat(roots),torch.cat(rel)),torch.cat(gts),
              1 if smoke else PRE_EPOCHS,.001,.01,timing,phase,pretrain=True)
    return model,norm,basis


def episode(train_model,norm,basis,view,anchor,shift,store,joint,config,timing,smoke,shuffle=False,source=False):
    lr,epochs,wd,caps = config
    if source and shuffle:
        raise ValueError('Invalid training mode')
    subject = who(view,anchor)
    features = norm(store.one(subject))
    model = adapter_for(train_model,joint,caps,view.gt.device)
    base_root,base_rel = static_bases(view,anchor,shift)
    gt = view.gt[anchor]/1000.
    if shuffle:
        ordering = np.random.default_rng(42).permutation(27)
        gt,base_root,base_rel = gt[ordering],base_root[ordering],base_rel[ordering]
    phase = 'source adaptation' if source else ('shuffled K1 adaptation' if shuffle else 'K1 adaptation')
    steps = (1 if epochs==15 else 2) if smoke else epochs
    fixed_fit(model,features,basis,(base_root,base_rel),gt,steps,lr,wd,timing,phase,adapter=True)
    return model


def nested_grid(sources,store,geom,metrics,timing,smoke,target_ids):
    choices = np.zeros((len(B_NAMES),len(GRID)))
    pairs = 0
    for name,validation in sources.items():
        fitting = [v for r,v in sources.items() if r!=name]
        if any(set(v.ids)&set(target_ids) for v in [validation,*fitting]):
            raise ValueError('Target subjects in adapter hyperparameter search')
        model,norm,basis = pretrain(fitting,store,geom,timing,smoke,validation.ids,'inner pretraining')
        # A fitting-room historical OOF prediction may have used this validation
        # room as its source. Derive the inner transfer bases and EB variance
        # from fitting GT alone. The outer transfer uses the frozen V3 bases.
        training_gt = supervised(fitting[0],list(range(len(fitting[0].ids))))*1000.
        root_center = training_gt[...,0,:].mean((0,1))
        pose_center = median_pose(training_gt/1000.)*1000.
        validation = copy(validation)
        validation.root = root_center.expand_as(validation.root)
        validation.rel = pose_center.expand_as(validation.rel)
        subject_roots = fitting[0].gt[...,0,:].mean((1,2))
        variance = subject_roots.var(dim=0,correction=1)
        _,eb,_ = geom.offsets(validation,torch.zeros_like(root_center),variance)
        for anchor in range(len(validation.ids)):
            queries = [q for q in range(len(validation.ids)) if q!=anchor]
            for b,joint in enumerate((False,True)):
                for k,cfg in enumerate(GRID):
                    net = episode(model,norm,basis,validation,anchor,eb[anchor],store,joint,cfg,timing,smoke,source=True)
                    tick = perf_counter()
                    total = torch.zeros((),device=validation.gt.device)
                    for q in queries:
                        query = norm(store.one(who(validation,q)))
                        root,rel = infer(net,query,basis,static_bases(validation,q,eb[anchor]))
                        total += metrics.pose_metrics(validation.gt[q],root*1000,rel*1000,include_pa=False)[0]
                    choices[b,k] += float(total)
                    timing.done('source inference',tick,count=len(queries))
            pairs += len(queries)
    return [dict(config=GRID[int(row.argmin())],grid_abs_mm=(row/pairs).tolist(),source_pairs=pairs) for row in choices]


def few_shot(view,sources,store,geom,metrics,results,room,timing,smoke,folder):
    selections = nested_grid(sources,store,geom,metrics,timing,smoke,view.ids)
    other = list(sources.values())
    model,norm,basis = pretrain(other,store,geom,timing,smoke,view.ids,'outer pretraining')
    save_model(model,f'{room}_source_pretrained.pt',folder)
    shifts,eb_info = root_offsets(view,other,geom)
    for anchor in range(len(view.ids)):
        anchor_id = who(view,anchor)
        for b,joint in enumerate((False,True)):
            arm = B_NAMES[b]
            opt = selections[b]['config']
            net = episode(model,norm,basis,view,anchor,shifts[anchor],store,joint,opt,timing,smoke)
            shuffled = episode(model,norm,basis,view,anchor,shifts[anchor],store,joint,opt,timing,smoke,shuffle=True)
            save_model(net,f'{room}_{arm}_S{anchor_id+1:02d}.pt',folder)
            tick = perf_counter()
            for q in range(len(view.ids)):
                if q==anchor:
                    continue
                query_id = who(view,q)
                if query_id==anchor_id:
                    raise ValueError('Anchor subject in evaluation query')
                query = norm(store.one(query_id))
                bases = static_bases(view,q,shifts[anchor])
                if b==0:
                    baseline = score(bases,view,q,metrics)
                    results.insert(room,'Baseline_3D_EB',anchor_id,[query_id],baseline[None])
                for control in ('clean','doppler_flip','frame_shuffle','clip_label_shuffle'):
                    pred = infer(shuffled if control=='clip_label_shuffle' else net,query,basis,bases,control)
                    if not joint and not torch.equal(pred[0],bases[0]):
                        raise ValueError('Rel-only adapter moved the frozen root')
                    values = score(pred,view,q,metrics)
                    key = arm if control=='clean' else arm+'/'+control
                    results.insert(room,key,anchor_id,[query_id],values[None])
            timing.done('K1 inference',tick,count=4*(len(view.ids)-1))
        print(f'{room} 单人标定 S{anchor_id+1:02d} 完成',flush=True)
    return dict(arms=dict(zip(B_NAMES,selections)),anchor=eb_info)
