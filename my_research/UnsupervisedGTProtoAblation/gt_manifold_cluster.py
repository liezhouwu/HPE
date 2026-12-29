"""Source-only pose manifold and native millimeter prototype write-back."""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.special import softmax
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from p2_io import K


def geometric_median(points, iterations=100, tolerance=1e-8):
    """Modified Weiszfeld along samples, independently for each last-axis vector."""
    x=np.asarray(points,dtype=np.float64)
    if not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid geometric median input')
    center=x.mean(0)
    for _ in range(iterations):
        delta=x-center; norm=np.linalg.norm(delta,axis=-1); nonzero=norm>1e-12
        weights=np.divide(1.,norm,out=np.zeros_like(norm),where=nonzero)
        grad=(weights[...,None]*delta).sum(0); length=np.linalg.norm(grad,axis=-1)
        fraction=1-np.divide((~nonzero).sum(0),length,out=np.ones_like(length),where=length>0).clip(0,1)
        total=weights.sum(0)[...,None]
        move=np.divide(grad,total,out=np.zeros_like(grad),where=total>0)*fraction[...,None]
        center+=move
        if np.max(np.linalg.norm(move,axis=-1))<=tolerance: break
    return center


def proper_align(x,ref):
    """Root at origin; right multiply by the closest rotation in SO(3)."""
    u,_,vh=np.linalg.svd(x.transpose(0,2,1)@ref,full_matrices=False)
    u[:,:,-1]*=np.where(np.linalg.det(u@vh)<0,-1.,1.)[:,None]
    r=u@vh
    np.testing.assert_allclose(np.linalg.det(r),1.,atol=1e-10,rtol=0)
    return x@r


def manifold(poses):
    p=np.asarray(poses,dtype=np.float64)
    assert p.ndim==3 and p.shape[1:]==(17,3) and np.isfinite(p).all()
    p=p-p[:,:1]
    norm=np.linalg.norm(p,axis=(1,2))
    assert (norm>1e-6).all(), 'Degenerate source pose norm'
    x=p/norm[:,None,None]
    # A reference median is a median of whole poses (not 17 independent medians).
    median=lambda a:geometric_median(a.reshape(len(a),51)).reshape(17,3)
    initial=median(x); ref=initial
    if np.linalg.matrix_rank(ref,tol=1e-7)<2:
        ref=x[np.argmin(np.linalg.norm(x-ref,axis=(1,2)))]
    # Refine in aligned coordinates, so a balanced set of yaws cannot cancel the reference.
    for _ in range(16):
        nxt=median(proper_align(x,ref))
        if np.linalg.norm(nxt-ref)<1e-8: break
        ref=nxt
    return proper_align(x,ref),ref


@dataclass(frozen=True)
class Bank:
    root: np.ndarray
    offsets: np.ndarray
    const_rel: np.ndarray
    rel: np.ndarray
    distance: np.ndarray
    present: np.ndarray


@dataclass(frozen=True)
class Codebook:
    ids: np.ndarray
    bank: Bank
    sizes: np.ndarray
    ref: np.ndarray
    inertia: float


def write_back(gt, ids, k=K):
    g=np.asarray(gt,dtype=np.float64); ids=np.asarray(ids)
    assert g.shape==(len(ids),50,17,3) and np.isfinite(g).all()
    assert ids.dtype.kind in 'iu' and (ids>=0).all() and (ids<k).all()
    rel=g-g[:,:,:1]; mean_rel=rel.mean(1); pelvis=g[:,:,0].mean(1)
    root=geometric_median(pelvis)
    # Match Step 20c-2's frame-level constant bank; cluster write-back is clip-mean native pose.
    const_rel=geometric_median(rel.reshape(-1,17,3))
    bank=np.repeat(const_rel[None],k,axis=0); offsets=np.zeros((k,3))
    present=np.bincount(ids,minlength=k)>0
    for c in np.flatnonzero(present):
        use=ids==c
        bank[c]=geometric_median(mean_rel[use]); offsets[c]=geometric_median(pelvis[use])-root
    d=np.linalg.norm(bank[:,None]-bank[None],axis=-1).mean(-1)
    assert np.array_equal(d,d.T) and (d.diagonal()==0).all() and (bank[:,0]==0).all()
    return Bank(root,offsets,const_rel,bank,d,present)


def cluster_source(source_gt, k=K):
    """Fit only this supplied source tensor; no identifiers enter this function."""
    assert source_gt.ndim==4 and source_gt.shape[1:]==(50,17,3)
    poses=(source_gt-source_gt[:,:,:1]).mean(1)
    aligned,ref=manifold(poses)
    with threadpool_limits(limits=1):
        km=KMeans(n_clusters=k,init='k-means++',n_init=20,random_state=42).fit(aligned.reshape(len(aligned),51))
    ids=km.labels_.astype(np.int64)
    sizes=np.bincount(ids,minlength=k)
    if not (sizes>0).all(): raise ValueError(f'KMeans failed to populate {k} clusters: {sizes.tolist()}')
    if (sizes<2).any(): warnings.warn(f'Singleton clusters kept with their exact native pose: {np.flatnonzero(sizes<2).tolist()}')
    return Codebook(ids,write_back(source_gt,ids,k),sizes,ref,float(km.inertia_))


def soft_targets(distance):
    z=-distance/35.; diag=np.eye(len(z),dtype=bool); z[diag]=-np.inf
    q=.1*softmax(z,axis=1); q[diag]=.9
    np.testing.assert_allclose(q.sum(1),1.,rtol=0,atol=1e-6)
    return q


def cluster_variance(pelvis, room, person, ids):
    """Orthogonal analogue of P1 for unbalanced clusters, in mm squared."""
    rm=np.stack([pelvis[room==r].mean(0) for r in room]); sm=np.stack([pelvis[person==s].mean(0) for s in person])
    center=pelvis-sm
    indicators=np.eye(K)[ids]
    x=indicators-np.stack([indicators[person==s].mean(0) for s in person])
    main=x@np.linalg.lstsq(x,center,rcond=1e-12)[0]
    terms=np.stack((rm-pelvis.mean(0),sm-rm,main,center-main))
    v=np.mean(terms**2,axis=1)
    np.testing.assert_allclose(v.sum(0),pelvis.var(0),rtol=0,atol=1e-6)
    ratio=v[2]/(v[0]+1e-8)
    return dict(room=v[0].tolist(),subject=v[1].tolist(),cluster_main=v[2].tolist(),spot=v[3].tolist(),
                ratio=ratio.tolist(),locked=(ratio<5.).tolist(),threshold=5.)
