"""Read-only frozen routing replay and data views for nested CKM calibration."""
import sys

import numpy as np
import torch
from scipy.special import softmax, xlogy

from probe_protocol import ACTION, FRAMES, GEMINI, KEYS, PERSON, ROOM, ROOMS, safe_input, split

sys.path.insert(0,str(safe_input(GEMINI/'V3_H2c_RouterAlignAudit')))
import audit_common as history


class PoseView:
    def __init__(self, ids, gt, pred, logits, bank, gamma, device):
        self.ids = np.asarray(ids)//27
        self.gt = torch.as_tensor(gt.reshape(-1,27,50,17,3),device=device,dtype=torch.float32)
        pred = torch.tensor(pred.reshape(-1,27,50,17,3),device=device,dtype=torch.float32)
        self.root = pred[...,0,:]
        self.rel = (pred-self.root[...,None,:])[...,0,:,:]
        self.logits = torch.as_tensor(logits.reshape(-1,27,27),device=device,dtype=torch.float32)
        self.const = torch.as_tensor(bank[2],device=device,dtype=torch.float32)*1000
        self.bank = torch.as_tensor(bank[3].reshape(27,48),device=device,dtype=torch.float32)*1000
        self.gamma = gamma

    def relative(self, logits):
        p = logits.softmax(dim=-1)
        w = (self.gamma*(1+(p*p.clamp_min(1.e-30).log()).sum(-1)/np.log(27)).clamp(0,1))[...,None,None]
        rel = (1-w)*self.const+w*(p @ self.bank).reshape(*p.shape[:-1],16,3)
        return torch.cat((torch.zeros_like(rel[...,:1,:]),rel),dim=-2)


def views(data, active, target, device):
    source, held, inner = split(active,target)
    fold = data['folds'][target]
    fit_gamma = fold['cfg']['fusion']['gamma0']
    gt = data['gt']
    frozen = data['frozen']['ours_v2']
    z_held = fold['target']['Fused'][np.searchsorted(fold['held'],held)]
    # For smoke, restrict the probe inputs to the selected subjects. The archived reference remains frozen.
    held_view = PoseView(held[::27], gt[held], frozen[held], z_held, fold['bank'], fit_gamma, device)
    anchor = history.module(safe_input(GEMINI/'FewShotRoomAnchorCalib/run_room_anchor_calib.py'))
    helper = history.module(safe_input(GEMINI/'V3_H2b_DynResidual/h2b_common.py'))
    source_views = {}
    for train, val in inner:
        if target in ROOM[train] or target in ROOM[val]:
            raise ValueError('Held room in source calibration')
        source_z = fold['inner']['Fused'][np.searchsorted(fold['source'],val)]
        root = anchor.root_prototypes(gt[train],np.ones(len(train),bool),PERSON[train],ACTION[train])
        rel = history.relative_bank(gt,train,helper.legacy_rel_median)
        local = dict(fold,bank=(*root,*rel))
        pred, _ = history.route(source_z,'Fused',local)
        source_views[ROOM[val[0]]] = PoseView(val[::27],gt[val],pred,source_z,local['bank'],fit_gamma,device)
    return held_view, source_views


def geometry(views):
    """Only source views define the PCA and EB hyperparameters."""
    if not views:
        raise ValueError('Empty source')
    target = torch.cat([(a.gt-a.gt[...,:1,:]).reshape(-1,51) for a in views])
    centered = target-target.mean(0)
    _, vec = torch.linalg.eigh(centered.T @ centered)
    pca = vec[:,-16:].contiguous()
    mean_gt = [a.gt[...,0,:].mean((1,2)) for a in views]
    count = sum(len(x)-1 for x in mean_gt)
    variance = sum((x-x.mean(0)).square().sum(0) for x in mean_gt)/count
    prior = torch.stack([(a.gt[...,0,:]-a.root).mean((0,1,2)) for a in views]).mean(0)
    return pca, prior, variance


def offsets(view, prior, variance):
    raw = (view.gt[...,0,:]-view.root).mean((1,2))
    discrepancy = raw-prior
    lam = (1-variance/(discrepancy.square()+1.e-12)).clamp(0,1)
    return raw, prior+lam*discrepancy, lam


def coverage(view):
    root = view.gt[...,0,:].cpu().numpy()
    flat = root.reshape(len(root),-1,3)
    low, high = np.quantile(flat,[.05,.95],axis=1)
    room_low, room_high = np.quantile(flat.reshape(-1,3),[.05,.95],axis=0)
    fractions = (high-low)/(room_high-room_low)
    return dict(total_std=flat.reshape(-1,3).std(0).tolist(),
                between_std=flat.mean(1).std(0,ddof=1).tolist(),
                within_std=np.sqrt(flat.var(1).mean(0)).tolist(),
                p05_p95_room_mm=(room_high-room_low).tolist(),
                cover_mean=fractions.mean(0).tolist(), cover_min=fractions.min(0).tolist(),
                cover_max=fractions.max(0).tolist(),
                by_subject={f'S{i+1:02d}':v.tolist() for i,v in zip(view.ids,fractions)})
