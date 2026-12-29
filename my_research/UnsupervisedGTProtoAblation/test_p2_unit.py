"""P2 invariants; tests never open an out-of-scope data file."""
import inspect

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
import torch

from eval_and_report import sentinel
from gt_manifold_cluster import cluster_source,cluster_variance,manifold,proper_align,write_back
from p2_io import ALL, ROOM_ID, SUBJECT, check_subject_room, checked_rows, feature_inputs, fold, ground_truth, permutation
from p2_model import build,loss_terms
from train_unsup_proto import fit_source,prepare_source


@pytest.fixture(scope='module')
def gt(): return ground_truth(ALL)


def test_no_e04_guard():
    with pytest.raises(AssertionError): check_subject_room('E04',1)
    with pytest.raises(AssertionError): check_subject_room('E03',31)
    with pytest.raises(AssertionError): check_subject_room('E01',20)
    with pytest.raises(AssertionError): checked_rows([810])
    with pytest.raises(AssertionError): fold('E04')


def test_constant_sentinel(gt):
    assert abs(sentinel(gt)['overall']['root_err_mm']-183.267)<.05


def test_scale_and_yaw_invariance():
    rng=np.random.default_rng(119); poses=rng.normal(size=(2,17,3)); poses[:,0]=0
    poses[0,1:5,1]+=4; poses[1,5:12,1]+=4
    y=[]; side=[]; who=[]
    for s,scale in enumerate((.8,.97,1.18,1.3)):
        for k in range(2):
            t=rng.uniform(0,2*np.pi); c=np.cos(t); q=np.sin(t)
            yaw=np.array([[c,0,q],[0,1,0],[-q,0,c]])
            y.append(scale*(poses[k]@yaw)+rng.normal(size=3)); side.append(k); who.append(s)
    mean=np.stack(y); frames=np.repeat(mean[:,None],50,axis=1)
    fit=cluster_source(frames,k=2)
    assert adjusted_rand_score(side,fit.ids)==1.
    assert normalized_mutual_info_score(who,fit.ids)<.01
    aligned,ref=manifold(mean)
    for a in range(2): np.testing.assert_allclose(aligned[a::2],np.repeat(aligned[a:a+1],4,axis=0),atol=1e-10)
    reflected=aligned[:1].copy(); reflected[:,:,0]*=-1
    # No accidental reflection, which would align a chiral pose to itself exactly.
    assert np.linalg.norm(proper_align(reflected,aligned[0])[0]-aligned[0])>.1


def test_cluster_zero_leakage(gt):
    src,held=fold('E01'); room,person=ROOM_ID[src],SUBJECT[src]
    first,groups,a=prepare_source(gt[src],room,person)
    fake=gt.copy(); fake[held]=np.random.default_rng(8).normal(size=fake[held].shape)*1e7
    second,other,b=prepare_source(fake[src],room,person)
    for x,y in ((first.ids,second.ids),(first.bank.rel,second.bank.rel),(first.bank.offsets,second.bank.offsets),(first.bank.distance,second.bank.distance)):
        np.testing.assert_array_equal(x,y)
    assert a==b
    for x,y in zip(groups,other):
        np.testing.assert_array_equal(x.bank.rel,y.bank.rel)
        assert not np.intersect1d(x.train,x.val).size


def test_zero_action_label_dependency(gt):
    src,_=fold('E02'); source=gt[src]
    original=np.arange(len(src))%27; shuffled=np.random.default_rng(6).permutation(original)
    assert not np.array_equal(original,shuffled)
    a=cluster_source(source)
    # The would-be label sidecar is neither accepted by fit/cluster nor used by the tensor-only API.
    for labels in (original,shuffled):
        with pytest.raises(TypeError): cluster_source(source,action_ids=labels)
        with pytest.raises(TypeError): inspect.signature(fit_source).bind(None,None,source,None,None,2,None,'test',action_ids=labels)
    b=cluster_source(source)
    np.testing.assert_array_equal(a.ids,b.ids)
    np.testing.assert_array_equal(a.bank.rel,b.bank.rel)
    np.testing.assert_array_equal(a.bank.offsets,b.bank.offsets)
    assert abs(float(np.mean(a.bank.distance-a.bank.distance.T)))<1e-12


def test_perm_hash():
    p,h=permutation(); assert h==4923349
    np.testing.assert_array_equal(np.sort(p),np.arange(270))


def test_known_feature_artifacts():
    spec,tf=feature_inputs()
    assert spec.shape==(810,5,24,50) and tf.shape==(810,105)


def test_eval_is_independent_of_batch_statistics():
    torch.set_num_threads(1); torch.manual_seed(3)
    m=build(.4).eval(); x=torch.randn((3,5,24,50)); x[1:]*=20
    with torch.inference_mode(): torch.testing.assert_close(m(x[:1]),m(x)[:1],atol=2e-6,rtol=2e-6)


def test_missing_inner_cluster_uses_only_constant_and_zero_offset(gt):
    s,_=fold('E03'); a=gt[s[:5]]; bank=write_back(a,np.array([1,2,2,4,4]))
    assert not bank.present[0] and bank.present[1]
    np.testing.assert_array_equal(bank.rel[0],bank.const_rel)
    np.testing.assert_array_equal(bank.offsets[0],np.zeros(3))
