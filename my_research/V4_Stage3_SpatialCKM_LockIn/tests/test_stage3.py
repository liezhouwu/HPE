"""Stage 3 protocol and numerical integration gates (E01–E03 only)."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import ROOMS, audit, guard, subject
import numpy as np
import pytest
import torch

from data_reuse import check, load
from spatial_ckm_eval import BUDGETS, Scores, check_support, episodes, gp_solver, permute_labels, predict
from stats_utils import family, holm
from temporal_shrinkage import GRID, SOURCE_BUDGETS, inner_records, select, shuffled_frames, transform

sys.addaudithook(audit)
torch.set_num_threads(1)


@pytest.mark.parametrize('name',['E04/S01/test.mat','E03/S31/test.npy','foo/S40','env_lag4/data','legacy_csi_cache.npz'])
def test_scope_rejects(name):
    with pytest.raises(ValueError):
        guard(name)
    with pytest.raises(ValueError):
        subject(30)


def test_supports_all_subjects_and_budgets():
    for q in range(30):
        for b,(k,m,n) in BUDGETS.items():
            trials = list(episodes(q,b))
            assert len(trials)==n
            assert len({tuple(sorted(set(p[:,0]))) for p in trials})==(n if k<9 else 1)
            assert len({tuple(map(tuple,p)) for p in trials})==n
            counts = np.bincount(np.concatenate(trials)[:,0],minlength=30)[q//10*10:q//10*10+10]
            counts = np.delete(counts,q%10)//m
            assert counts.max()-counts.min()<=1
            for p in trials:
                assert q not in p[:,0] and len(set(p[:,1]))==k*m
                assert all(len(set(p[p[:,0]==s,1]//9))==3 for s in set(p[:,0]))
    with pytest.raises(ValueError):
        check_support(0,np.array([[0,a] for a in range(27)]),1,27)
    with pytest.raises(ValueError):
        check_support(0,np.array([[10,a] for a in range(27)]),1,27)


def test_loro_selection_does_not_access_held():
    class NoHeldReads(dict):
        def __getitem__(self,k):
            assert k!='E01'
            return super().__getitem__(k)
    rows = {(m,p):(abs(p-(4. if m=='T2' else .5)),0.) for m,params in GRID.items() for p in params}
    data = NoHeldReads({r:{b:rows for b in SOURCE_BUDGETS} for r in ROOMS})
    result = select('E01',data)
    assert result['source_rooms']==['E02','E03']
    assert [result['operators'][k]['p'] for k in ('T2','T3')]==[4.,.5]


def test_shuffle_pairing_and_invariance():
    y = torch.arange(150,dtype=torch.float64).reshape(1,50,3)**2
    v = torch.arange(1,51,dtype=torch.float64)[None,:]/51.
    for m,p in [('T0',0.),('T1',0.),('T3',.5)]:
        torch.testing.assert_close(shuffled_frames(y,v,m,p,np.random.default_rng(42)),transform(y,v,m,p))
    assert not torch.allclose(shuffled_frames(y,v,'T2',4.,np.random.default_rng(42)),transform(y,v,'T2',4.))
    x = torch.arange(90).reshape(6,5,3)
    z = permute_labels(x,np.random.default_rng(42))
    assert not torch.equal(x,z)
    assert {tuple(a.flatten().tolist()) for a in x}=={tuple(a.flatten().tolist()) for a in z}


def test_sign_flip_holm():
    a = np.zeros((30,2)); b = np.column_stack((np.ones(30), np.zeros(30)))
    test = family([('A','B',('abs','root'),a,b)])
    assert test[0]['wins']==30 and test[0]['raw_p']==1/10001 and test[0]['holm_p']==2/10001
    assert test[1]['raw_p']==1 and test[1]['wins']==0
    np.testing.assert_allclose(holm([.04,.01,.03]),[.06,.03,.06])
    with pytest.raises(ValueError):
        family([('A','B',('root',),a[:10,:1],b[:10,:1])])


@pytest.fixture(scope='module')
def history():
    return load(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))


def test_historical_replay(history):
    for key in ('ours_v2','GPR_1x27','GPR_9x3','A3_K9_Root'):
        assert history['replay'][key]['max_delta_mm']<.001
    with pytest.raises(ValueError):
        check('wrong',2.,3.)


def test_gpr_variance_preserves_gated_mean(history):
    from algebra import gpr
    gen = torch.Generator().manual_seed(42)
    x,y,q = [torch.randn(*s,generator=gen) for s in ((50,20),(50,3),(10,20))]
    cfg = dict(length=1.5,noise=.3,beta=6.)
    mean, var = gp_solver(x,y,cfg)(q)
    torch.testing.assert_close(mean,gpr(x,y,30.,.3)(q,6.),atol=0,rtol=0)
    assert var.shape==(10,) and ((var>=0)&(var<=1)).all()


def test_upper_root_replay(history):
    vals = []
    for q in range(30):
        pairs = np.array([(s,a) for s in range(q//10*10,q//10*10+10) if s!=q for a in range(27)])
        y = predict(history,q,pairs,upper=True)
        vals.append((y-history['gt'][q,...,0,:]).norm(dim=-1).mean().item())
    check('Upper Nyström Root',np.mean(vals),history['historical_upper']['overall']['root_err_mm'])


def test_frozen_rel_and_pa_under_retargeted_root(history):
    s = Scores(history); q=0
    y = history['root'][q]
    np.testing.assert_array_equal(s.measure(q,y)[2:4],s.measure(q,y+500)[2:4])


def test_archived_inner_trajectories_do_not_use_outer_root_or_gt(history):
    from pose import geometry, history as source_history, views
    _, source = views(source_history.load(),np.arange(810),'E01',history['root'].device)
    # Deliberately poison the entire outer evaluation cache. The temporal inner
    # scores must be computed from cross-fitted source views, not global OOF.
    poisoned = history | {k:torch.full_like(history[k],float('nan')) for k in ('root','gt')}
    data = inner_records(poisoned,'E01',source,geometry,repeats=1)
    result = select('E01',data)
    assert set(data)=={'E02','E03'} and np.isfinite(result['operators']['T2']['source_abs_mm'])
