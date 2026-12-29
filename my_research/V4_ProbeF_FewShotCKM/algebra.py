"""CUDA/CPU linear algebra for guarded single-subject probes."""
import numpy as np
import torch


def distance(x, y):
    return ((x*x).sum(-1, keepdim=True)+(y*y).sum(-1)[None]-2*(x @ y.T)).clamp_min_(0)


def standardize(x):
    mu = x.mean(0)
    scale = x.std(0, correction=0).clamp_min(1.e-6)
    return lambda y:(y-mu)/scale


def whitener(x):
    mu = x.mean(0)
    z = x-mu
    c = z.T @ z/len(z)
    values, vectors = torch.linalg.eigh(c)
    return mu, (vectors*(values.clamp_min(0)+.05).rsqrt()) @ vectors.T, (vectors*(values.clamp_min(0)+.05).sqrt()) @ vectors.T


def ridge(x, y, alpha, penalty=None, weights=None):
    if weights is None:
        xm, ym = x.mean(0), y.mean(0)
        a, b = x-xm, y-ym
        gram, target = a.T @ a, a.T @ b
    else:
        w = weights[:, None]
        xm, ym = (w*x).sum(0)/w.sum(), (w*y).sum(0)/w.sum()
        a, b = x-xm, y-ym
        gram, target = a.T @ (w*a), a.T @ (w*b)
    if penalty is not None:
        gram = gram+penalty
    gram.diagonal().add_(alpha)
    coefficients = torch.linalg.solve(gram, target)
    return lambda q: (q-xm) @ coefficients+ym


def gpr(x, y, length, noise):
    kernel = torch.exp(-distance(x,x)/length)
    kernel.diagonal().fill_(1+noise)
    chol = torch.linalg.cholesky(kernel)
    weight = torch.cholesky_solve(y, chol)
    def predict(q, beta):
        cross = torch.exp(-distance(x,q)/length)
        v = (1-torch.linalg.solve_triangular(chol,cross,upper=False).square().sum(0)).clamp_(0,1)
        return (cross.T @ weight)*torch.exp(-beta*v[:,None])
    return predict


def nystrom(landmarks, length):
    c = torch.exp(-distance(landmarks,landmarks)/length)
    c.diagonal().fill_(1.0001)
    chol = torch.linalg.cholesky(c)
    return lambda x:torch.linalg.solve_triangular(chol, torch.exp(-distance(landmarks,x)/length),upper=False).T.contiguous()


def stratified(block, total):
    # block is [subject, recording, frame, feature]. Balance subjects and clips, then stride frames.
    n, clips, time, dim = block.shape
    starts = (np.arange(total,dtype=np.int64)*n*clips*time)//total
    return block.permute(2,1,0,3).reshape(-1,dim)[starts]


def graph_penalty(x, phi, k=15):
    if len(x) != len(phi):
        raise ValueError('Graph and Nyström features must use the same unlabeled pool')
    unit = torch.nn.functional.normalize(x, dim=1)
    links, strengths = [], []
    for start in range(0,len(x),512):
        v = unit[start:start+512] @ unit.T
        width = len(v)
        idx = torch.arange(width, device=x.device)
        v[idx, start+idx] = -2
        values, targets = v.topk(min(k,len(x)-1),dim=1)
        links.append(targets)
        strengths.append(values.clamp_min(1.e-4))
    j = torch.cat(links).flatten()
    vals = torch.cat(strengths).flatten()
    i = torch.arange(len(x),device=x.device).repeat_interleave(len(j)//len(x))
    degree = torch.zeros(len(x),device=x.device,dtype=x.dtype)
    degree.index_add_(0,i,vals)
    degree.index_add_(0,j,vals)
    vals = vals*degree[i].rsqrt()*degree[j].rsqrt()
    indices = torch.stack((torch.cat((i,j)),torch.cat((j,i))))
    adjacency = torch.sparse_coo_tensor(indices,torch.cat((vals,vals)),(len(x),len(x))).coalesce()
    lp = phi-torch.sparse.mm(adjacency,phi)
    gram = phi.T @ lp
    return (gram+gram.T)*.5


def reverse_warp(source, anchor):
    src_class = source.mean((0,2))
    target_class = anchor.mean(1)
    m1, white1, _ = whitener(src_class)
    m2, white2, color2 = whitener(target_class)
    u, _, vh = torch.linalg.svd(((src_class-m1) @ white1).T @ ((target_class-m2) @ white2),full_matrices=False)
    transform = white1 @ u @ vh @ color2
    return (source-m1) @ transform+m2


def root_rel_metrics(gt, root, rel, pa=True):
    gr = gt[...,0,:]
    target = gt-gr[...,None,:]
    pelvis = root-gr
    delta = (rel-target)
    ae = (delta+pelvis[...,None,:]).norm(dim=-1).mean()
    re = pelvis.norm(dim=-1).mean()
    le = delta.norm(dim=-1).mean()
    rmse2 = pelvis.square().mean((0,1))
    if pa:
        # Optimal similarity residual from signed singular trace. Equivalent to Step 20 framewise SVD.
        x = rel-rel.mean(-2,keepdim=True)
        y = target-target.mean(-2,keepdim=True)
        cov = y.mT @ x
        sq = cov.mT @ cov
        q = sq.diagonal(dim1=-2,dim2=-1).sum(-1)/3
        v = sq-q[...,None,None]*torch.eye(3,device=x.device,dtype=x.dtype)
        p = (v.square().sum((-2,-1))/6).sqrt()
        def determinant(m):
            return (m[...,0,0]*(m[...,1,1]*m[...,2,2]-m[...,1,2]*m[...,2,1])
                    -m[...,0,1]*(m[...,1,0]*m[...,2,2]-m[...,1,2]*m[...,2,0])
                    +m[...,0,2]*(m[...,1,0]*m[...,2,1]-m[...,1,1]*m[...,2,0]))
        cos = (determinant(v)/(2*p.clamp_min(1.e-15)**3)).clamp(-1,1)
        angle = cos.acos()/3
        eig_max = q+2*p*angle.cos()
        eig_min = q+2*p*(angle+2*np.pi/3).cos()
        eig_mid = 3*q-eig_max-eig_min
        best = eig_max.clamp_min(0).sqrt()+eig_mid.clamp_min(0).sqrt()+torch.sign(determinant(cov))*eig_min.clamp_min(0).sqrt()
        xnorm = x.square().sum((-2,-1)).clamp_min(1.e-10)
        ynorm = y.square().sum((-2,-1))
        # Metric is mean joint distance after alignment, so reconstruct the optimal rotation separately.
        # Fast analytic fallback is used only by the tuning loss. Full reporting uses the exact harness SVD.
        return torch.cat((torch.stack((ae,re,le,(ynorm-best.square()/xnorm).clamp_min(0).sqrt().mean())),rmse2))
    return torch.cat((torch.stack((ae,re,le)),rmse2))
