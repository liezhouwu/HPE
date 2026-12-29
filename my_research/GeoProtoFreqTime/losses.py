"""Training-only geometric targets and differentiable prototype losses."""
from dataclasses import dataclass
import math

import numpy as np
import torch
from scipy.special import softmax
from torch.nn import functional as F

from protocol import ACTION, ACTIONS, PERSON


def median_root(x):
    y = x.mean(0)
    for _ in range(100):
        w = 1./np.maximum(np.linalg.norm(x-y,axis=1),1e-12)
        z = (x*w[:,None]).sum(0)/w.sum()
        if np.linalg.norm(z-y)<1e-7:
            return z
        y = z
    return y


def median_rel(x):
    x = np.asarray(x,dtype=np.float64).reshape(-1,16,3)
    pose = x.mean(0)
    for _ in range(50):
        d = x-pose
        norm = np.linalg.norm(d,axis=-1)
        nz = norm>np.finfo(np.float64).eps
        w = np.divide(1.,norm,out=np.zeros_like(norm),where=nz)
        total = w.sum(0)
        grad = (w[...,None]*d).sum(0)
        g = np.linalg.norm(grad,axis=-1)
        factor = 1-np.divide((~nz).sum(0),g,out=np.ones_like(g),where=g>0).clip(0,1)
        move = np.divide(grad,total[:,None],out=np.zeros_like(grad),where=total[:,None]>0)*factor[:,None]
        pose += move
        if np.linalg.norm(move,axis=-1).max()<=1e-6:
            break
    return pose.astype(np.float32)


def subject_center(root, people):
    center = np.empty_like(root)
    for subject in np.unique(people):
        mask = people==subject
        center[mask] = root[mask]-root[mask].mean(0)
    return center


@dataclass(frozen=True)
class Geometry:
    D: np.ndarray
    Q: np.ndarray
    const_rel: np.ndarray
    rel_bank: np.ndarray
    root_bank: np.ndarray
    root_bank_yz: np.ndarray
    target_rel: np.ndarray
    target_root_yz: np.ndarray


def geometry(gt, rows):
    if not len(rows) or len(np.unique(rows))!=len(rows) or (rows<0).any() or (rows>=len(ACTION)).any():
        raise ValueError('Invalid training rows')
    g, labels = gt[rows], ACTION[rows]
    if set(labels)!=set(ACTIONS):
        raise ValueError('Geometry requires every action in the current training split')
    rel = (g[:,:,1:]-g[:,:,:1])/1000.
    bank = np.stack([median_rel(rel[labels==a]) for a in ACTIONS])
    p = bank.astype(np.float64)*1000.
    D = np.linalg.norm(p[:,None]-p[None],axis=-1).sum(-1)/17.
    diag = np.eye(27,dtype=bool)
    if not np.array_equal(D,D.T) or not np.all(D[diag]==0) or not np.all(D[~diag]>0):
        raise ValueError('Invalid prototype distances')
    z = -D/35.
    z[diag] = -np.inf
    Q = .1*softmax(z,axis=1)
    Q[diag] = .9
    np.testing.assert_allclose(Q.sum(1),1.,atol=1e-6,rtol=0)
    center = subject_center(g[:,:,0].mean(1)/1000.,PERSON[rows])
    root = np.stack([median_root(center[labels==a]) for a in ACTIONS])
    # The historical XYZ bank uses a joint 3D median. Project before fitting
    # the separate training bank, so X cannot affect the Y/Z loss indirectly.
    yz = np.ascontiguousarray(center[:,1:3])
    bank_yz = np.stack([median_root(yz[labels==a]) for a in ACTIONS])
    return Geometry(D,Q,median_rel(rel),bank,root,bank_yz,rel,yz)


def loss_terms(z,y,Q,const_rel,rel_bank,root_bank_yz,target_rel,target_root_yz):
    logp = F.log_softmax(z,dim=1)
    p = logp.exp()
    c = (1+(p*logp).sum(1)/math.log(27.)).clamp(0.,1.)
    w = c[:,None,None]
    pred_rel = (1-w)*const_rel + w*torch.einsum('bk,kjd->bjd',p,rel_bank)
    diff = pred_rel[:,None]-target_rel
    rel = (diff.square().sum(-1)+1e-8).sqrt().sum(-1).mean()/17.
    yz_diff = c[:,None]*(p@root_bank_yz)-target_root_yz
    root = (yz_diff.square().sum(-1)+1e-8).sqrt().mean()
    ce = -(Q[y]*logp).sum(1).mean()
    return ce,rel,root,c
