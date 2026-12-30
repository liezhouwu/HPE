"""Read-only snapshots of Stage 2B numerical and encoder primitives."""
import numpy as np
import torch
from torch import nn
from scipy.stats import rankdata
from core import OFFSET

def geomed(x, tol=1e-6, max_iter=200):
    x = np.asarray(x, dtype=float)
    y = x.mean(0)
    for _ in range(max_iter):
        delta = x-y
        distances = np.linalg.norm(delta, axis=-1)
        valid = distances > 1e-12
        weights = np.divide(1, distances, out=np.zeros_like(distances), where=valid)
        gradient = (weights[..., None]*delta).sum(0)
        norm = np.linalg.norm(gradient, axis=-1)
        shrink = 1-np.minimum(1, np.divide((~valid).sum(0), norm, out=np.ones_like(norm), where=norm>0))
        total = weights.sum(0)[..., None]
        step = np.divide(gradient, total, out=np.zeros_like(gradient), where=total>0)*shrink[..., None]
        y += step
        if np.max(np.linalg.norm(step, axis=-1)) <= tol:
            break
    return y


def align_pose(x, y, scale=True):
    """Similarity transform of x into y, with proper rotations only."""
    a, b = x-x.mean(-2, keepdims=True), y-y.mean(-2, keepdims=True)
    u, s, vt = np.linalg.svd(a.swapaxes(-1, -2)@b)
    sign = np.where(np.linalg.det(u@vt) < 0, -1, 1)
    u[..., :, -1] *= sign[..., None]
    z = a@(u@vt)
    if scale:
        var = (a*a).sum(axis=(-1, -2))
        numerator = s[..., :2].sum(-1)+s[..., 2]*sign
        factor = np.divide(numerator, var,
                           out=np.zeros_like(numerator), where=var>1e-20)
        z *= factor[..., None, None]
    return z+y.mean(-2, keepdims=True)


def paired(delta):
    delta = np.asarray(delta, float)
    signs = np.random.default_rng(42).choice((-1., 1.), (10000,len(delta)))
    statistic = delta.mean()
    exceed = np.count_nonzero(np.abs(signs@delta/len(delta)) >= abs(statistic)-1e-12)
    return dict(n=len(delta), delta=float(statistic), wins=int((delta>0).sum()), p=(1+int(exceed))/10001)


def holm(rows):
    running = 0.
    for i, row in enumerate(sorted(rows, key=lambda r:r['p'])):
        running = min(1., max(running, (len(rows)-i)*row['p']))
        row['holm_p'] = running
    return rows


BONES = ((0,1),(1,2),(2,3),(0,4),(4,5),(5,6),(0,7),(7,8),(8,9),(9,10),
         (8,11),(11,12),(12,13),(8,14),(14,15),(15,16))


BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
            nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d, nn.SyncBatchNorm)


def check_no_norm(model):
    if any(isinstance(m, BN_TYPES) for m in model.modules()):
        raise AssertionError('BatchNorm/InstanceNorm module detected')


class TopoBlock(nn.Module):
    def __init__(self, d=64, heads=4, pair_dim=5):
        super().__init__()
        self.heads, self.dim = heads, d//heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.bias = nn.Sequential(nn.Linear(pair_dim,16), nn.GELU(), nn.Linear(16,heads))
        self.out = nn.Linear(d,d)
        self.drop = nn.Dropout(.1)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,2*d), nn.GELU(), nn.Dropout(.1), nn.Linear(2*d,d))

    def forward(self, x, pairs):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b,t,3,self.heads,self.dim).permute(2,0,3,1,4).unbind(0)
        bias = self.bias(pairs).permute(0,3,1,2)
        logits = (q @ k.transpose(-2,-1)) * (self.dim**-.5) + bias
        z = (self.drop(logits.softmax(-1)) @ v).transpose(1,2).reshape(b,t,d)
        x = x + self.drop(self.out(z))
        return x + self.drop(self.ff(x))


EDGE0, EDGE1 = np.array(BONES).T
U, V = np.triu_indices(50, k=10)
OFFSET_RANK = rankdata(OFFSET[U,V]); OFFSET_RANK -= OFFSET_RANK.mean()
OFFSET_NORM = OFFSET_RANK @ OFFSET_RANK


def cosine(a,b):
    den = np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    return np.divide((a*b).sum(-1), den, out=np.zeros_like(den), where=den>1e-12).clip(-1,1)


def rank_center(x):
    ranks = rankdata(x, axis=-1)
    return ranks - ranks.mean(-1,keepdims=True)


def partial(x):
    x = rank_center(x)
    return x - ((x@OFFSET_RANK)/OFFSET_NORM)[..., None]*OFFSET_RANK


def base_metrics(pred, gt):
    pred, gt = np.asarray(pred, dtype=np.float64), np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 4 or pred.shape[1:] != (50,17,3):
        raise ValueError('Expected predictions and truth with shape (B,50,17,3)')
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise FloatingPointError('Nonfinite evaluation coordinates')
    def mpjpe(p):
        return np.linalg.norm(p-gt, axis=-1).mean((1,2))
    def bones(p):
        return np.linalg.norm(p[:,:,EDGE0]-p[:,:,EDGE1], axis=-1)
    def graph(p):
        return -np.linalg.norm(p[:,U]-p[:,V],axis=-1).mean(-1)
    def dynamic(p):
        return (p-p.mean(1,keepdims=True)).reshape(len(p),-1)
    def speed(p):
        return np.linalg.norm(np.diff(p,axis=1).reshape(len(p),49,-1),axis=-1)/np.sqrt(17.)
    raw = (mpjpe(pred), mpjpe(align_pose(pred,gt)), mpjpe(align_pose(pred,gt,False)),
           np.abs(bones(pred)-bones(gt)).mean((1,2)), cosine(dynamic(pred),dynamic(gt)),
           cosine(partial(graph(pred)),partial(graph(gt))), cosine(rank_center(speed(pred)),rank_center(speed(gt))))
    if not all(np.isfinite(values).all() for values in raw):
        raise FloatingPointError('Nonfinite evaluation statistic')
    return raw
