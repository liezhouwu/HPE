"""Frozen Step 20a geometry and source-only calibration for the new encoders."""
from itertools import product
import sys

import numpy as np
from scipy.special import log_softmax, softmax

from protocol import ACTION, ACTIONS, GEMINI, PERSON, ROOM, ROOMS, fold_indices

sys.path.insert(0, str(GEMINI / 'UnifiedDualHeadRouter'))
from eval_harness import ENDPOINTS, paired_holm_tests, summarize

TEMPS = (.5, 1., 1.5, 2., 3.)
GAMMAS = (0., .2, .4, .6, .8, 1.)
ALPHAS = (0., .25, .5, .75, 1.)


def median_root(x):
    y = x.mean(0)
    for _ in range(100):
        w = 1. / np.maximum(np.linalg.norm(x-y, axis=1), 1e-12)
        z = (x*w[:, None]).sum(0)/w.sum()
        if np.linalg.norm(z-y) < 1e-7:
            return z
        y = z
    return y


def median_rel(x):
    # Historical modified Weiszfeld, per joint, in metres. The omitted pelvis is identically zero.
    x = np.asarray(x, dtype=np.float64).reshape(-1, 16, 3)
    pose = x.mean(0)
    for _ in range(50):
        d = x-pose
        norm = np.linalg.norm(d, axis=-1)
        nz = norm > np.finfo(np.float64).eps
        w = np.divide(1., norm, out=np.zeros_like(norm), where=nz)
        total = w.sum(0)
        grad = (w[..., None]*d).sum(0)
        g = np.linalg.norm(grad, axis=-1)
        factor = 1-np.divide((~nz).sum(0), g, out=np.ones_like(g), where=g>0).clip(0, 1)
        move = np.divide(grad, total[:, None], out=np.zeros_like(grad), where=total[:, None]>0)*factor[:, None]
        pose += move
        if np.linalg.norm(move, axis=-1).max() <= 1e-6:
            break
    return pose.astype(np.float32)


def prototypes(gt, fit, source):
    if not np.isin(fit, source).all():
        raise ValueError('Prototypes require source-only fit rows')
    # Slice before computing statistics; do not inspect held labels.
    r = gt[source, :, 0].mean(1)
    subjects = PERSON[source]
    by = {s:r[subjects==s].mean(0) for s in sorted(set(subjects))}
    center = r - np.stack([by[s] for s in subjects])
    keep = np.isin(source, fit)
    root = median_root(r[keep])
    delta = np.stack([median_root(center[keep & (ACTION[source]==a)]) for a in ACTIONS])
    rel = (gt[fit, :, 1:]-gt[fit, :, :1])/1000.
    return root, delta, median_rel(rel), np.stack([median_rel(rel[ACTION[fit]==a]) for a in ACTIONS])


def confidence(z, T=1.):
    p = softmax(z / T, axis=1)
    h = -(p*np.log(p+1e-12)).sum(1)
    c = np.clip(1-h/np.log(27), 0, 1)
    c[np.ptp(p, axis=1)==0] = 0
    return p, c


def relative(z, const, bank, gamma):
    p, conf = confidence(z)
    g = (gamma*conf)[:, None, None]
    return (1-g)*const + g*(p@bank.reshape(27,48)).reshape(-1,16,3)


def roots(z, const, bank, axis):
    return np.column_stack([(const + g*conf[:, None]*np.einsum('na,ad->nd',p,bank))[:, d]
                            for d, (T,g) in enumerate(axis) for p,conf in [confidence(z,T)]])


def assemble(root, rel_mm):
    b = len(rel_mm)
    root = np.broadcast_to(root, (b,3))
    return root[:,None,None,:] + np.concatenate((np.zeros((b,50,1,3)),
                                             np.broadcast_to(rel_mm[:,None], (b,50,16,3))), axis=2)


def inner_geometry(gt, source, held):
    rooms = np.unique(ROOM[source])
    if len(rooms)!=2 or np.intersect1d(source, held).size:
        raise ValueError('Expected two source rooms with no held overlap')
    groups = []
    for tr_room, va_room in (rooms, rooms[::-1]):
        tr = source[ROOM[source]==tr_room]
        pos = np.flatnonzero(ROOM[source]==va_room)
        va = source[pos]
        proto = prototypes(gt, tr, tr)
        pose = (gt[va,:,1:]-gt[va,:,:1])/1000.
        groups.append((pos, proto, pose, gt[va,:,0].mean(1)))
    if sum(len(g[0]) for g in groups)!=len(source):
        raise ValueError('Incomplete inner folds')
    return groups


def relative_error(z, gamma, groups):
    n = sum(len(g[0]) for g in groups)
    total = 0.
    for pos, (_, _, r, bank), truth, _ in groups:
        pred = relative(z[pos], r, bank, gamma)
        total += np.linalg.norm(pred[:, None]-truth, axis=-1).sum()
    return total * (1000/(n*50*17))


def calibrate_branch(z, groups):
    return min((round(relative_error(z/T, g, groups),10), g, T) for T,g in product(TEMPS,GAMMAS))


def calibrate_fusion(cnn_z, tf_z, groups):
    err, alpha, gamma = min((round(relative_error(a*cnn_z+(1-a)*tf_z,g,groups),10),a,g)
                            for a,g in product(ALPHAS,GAMMAS))
    z = alpha*cnn_z+(1-alpha)*tf_z
    err_grid = {}
    for T,g in product(TEMPS,GAMMAS):
        pieces = []
        for pos, (c,d,_,_), _, target in groups:
            p, conf = confidence(z[pos], T)
            pieces.append(c + g*conf[:,None]*(p@d)-target)
        err_grid[T,g] = np.mean(np.concatenate(pieces)**2, axis=0)
    axis = [min((float(v[d]), T,g) for (T,g),v in err_grid.items()) for d in range(3)]
    return dict(alpha=alpha, gamma0=gamma, inner_rel_mm=err,
                axis_Tgrid=[dict(mse_mm2=m, T=T, gamma0=g) for m,T,g in axis]), z


def classification(z, y):
    order = np.argsort(-z, axis=1, kind='stable')
    c = np.zeros((27,27), dtype=int)
    np.add.at(c, (y,order[:,0]),1)
    q = log_softmax(z,axis=1)
    return dict(**{f'top{k}':float(np.any(order[:,:k]==y[:,None],axis=1).mean()) for k in (1,3,5)},
                macro_f1=float((2*c.diagonal()/(c.sum(0)+c.sum(1))).mean()),
                nll=float(-q[np.arange(len(y)), y].mean()), entropy_norm=float(-(np.exp(q)*q).sum(1).mean()/np.log(27)))


def permutation(n):
    p = np.random.default_rng(42).permutation(n)
    return np.roll(p,1) if np.array_equal(p, np.arange(n)) else p


def sentinel(gt, keys):
    pred = np.empty_like(gt)
    for room in ROOMS:
        fit, _, source, held = fold_indices(room)
        root, _, rel, _ = prototypes(gt,fit,source)
        pred[held] = assemble(root, np.broadcast_to(rel.astype(float)*1000,(len(held),16,3)))
    overall = summarize(pred,gt,keys)[0]['overall']
    for k,v in dict(abs_mpjpe_mm=227.957, rel_mpjpe_mm=115.357, pa_mpjpe_mm=102.716).items():
        if abs(overall[k]-v)>=.05:
            raise ValueError(f'Step 20a sentinel mismatch: {k} {overall[k]:.6f} vs {v:.3f}')
    return overall
