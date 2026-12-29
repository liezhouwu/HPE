import numpy as np
import pytest
import torch
from torch import nn
from guard_and_io import guard
from p4_tf_extractor import repair,symtf,raw_api
from model_freqtime import CleanComplexFreqTimeNet
from proto_routing import anchor_proto,pool,decode
from root_budget_audit import budgets


def test_no_e04_and_legacy_guard():
    for path in ('root/E04/S31','root/S40/a','root/env_lag4/a','root/csi_cache/a'):
        with pytest.raises(ValueError): guard(path)


def test_p4_symtf_nan_repair_and_polarity_invariance():
    rng=np.random.default_rng(42); t=np.arange(2970)/100; k=np.arange(342).reshape(3,114)
    h=np.exp(1j*k/120)[None]+.2*np.exp(1j*(2*np.pi*t[:,None,None]*(1+k[None]/85)+k[None]))
    h+=.04*(rng.normal(size=h.shape)+1j*rng.normal(size=h.shape)); h[rng.choice(len(h),30,replace=False)]=np.nan
    assert np.isfinite(repair(h)).all()
    a=raw_api(); x=symtf(h,a); y=symtf(h.conj(),a)
    assert x.shape==(6,24,297) and np.isfinite(x).all()
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-5)


def test_bn_and_in_free_freqtimenet():
    torch.set_num_threads(1); model=CleanComplexFreqTimeNet().eval(); x=torch.randn(1,6,24,297)
    assert not any(isinstance(a,(nn.BatchNorm1d,nn.BatchNorm2d,nn.BatchNorm3d,nn.InstanceNorm1d,nn.InstanceNorm2d,nn.InstanceNorm3d)) for a in model.modules())
    assert 90000<=sum(a.numel() for a in model.parameters())<=130000
    with torch.no_grad(): assert all(torch.equal(a,b) for a,b in zip(model(x),model(x)))


def test_proto_convex_hull_and_pelvis_zero():
    x=torch.randn(27,17,3); x[:,0]=0; r,p=decode(torch.randn(31,27),x)
    assert torch.count_nonzero(r[:,0])==0 and (p>=0).all()
    torch.testing.assert_close(p.sum(-1),torch.ones(31))
    assert (r>=x.amin(0)-1e-6).all() and (r<=x.amax(0)+1e-6).all()
    torch.testing.assert_close(r.flatten(1),p@x.flatten(1))


def test_tier1_and_tier2_inductive_isolation():
    log=[]; embed=torch.randn(10,27,128)
    def fetch(i): log.append(i); return embed[i],torch.zeros(27,27)
    a=anchor_proto(fetch,0); assert log==[0]; log.clear()
    fit=pool(fetch,list(range(10)),0,3,False); assert set(log)==set(range(10))-{0,3} and fit[0].shape==(216,128)
    log.clear(); before=embed.clone(); shuffled=anchor_proto(fetch,0,True)
    assert log==[0] and torch.equal(before,embed) and not torch.equal(a,shuffled)
    torch.testing.assert_close(a.sort(dim=0).values,shuffled.sort(dim=0).values)


def test_equal_budget_27_root_splits():
    for offset in (0,10,20):
        ids=list(range(offset,offset+10)); schedules=list(budgets(ids)); assert len(schedules)==30
        for k,i,p,q in schedules:
            assert len(p)==27 and len(set(p[:,0]))==k and not set(p[:,0])&set(q)
            assert set(p[:,1])==set(range(27)) and all((p[:,0]==z).sum()==27//k for z in set(p[:,0]))
        for k in (1,3,9): assert all(sum(z in q for n,_,_,q in schedules if n==k)==10-k for z in ids)
