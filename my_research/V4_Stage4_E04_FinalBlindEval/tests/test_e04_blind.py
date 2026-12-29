from pathlib import Path
from itertools import product
import sys

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import ARCHIVE, DATA_ROOT, LOCK, LOCK_SHA, METRICS, OUT, PERSONS, SOURCE_EB, Guard, frozen
from e04_data_and_f3 import historical, source_eb
from exact_stats import SIGNS, exact_flip, family, holm
from run_e04_blind_eval import engine, form_upper, tensor_history
import numpy as np
import pytest
import torch


def test_source_freeze_and_guard():
    from hashlib import sha256
    guard=Guard()
    with pytest.raises(PermissionError):
        guard('open',(str(ARCHIVE),'r',0))
    with pytest.raises(PermissionError):
        guard('open',(str(OUT/'cache'/'f3_E04.npz'),'r',0))
    cfg=frozen(); assert cfg['operator']=='T0_Raw'
    assert cfg['stage3']['status']=='no_safe_candidate' and cfg['waiver']['authorized']
    assert dict(cfg['gpr'])==dict(length=1.5,noise=.3,beta=3.)
    assert cfg['ridge']['alpha']==1e5 and cfg['nystrom']['alpha']==10 and cfg['nystrom']['length']==1.5
    with pytest.raises(TypeError):
        cfg['gpr']['length']=2
    import os
    for path in (LOCK,SOURCE_EB,ARCHIVE):
        with pytest.raises(PermissionError):
            guard('open',(str(path),'w',os.O_WRONLY))
    assert sha256(LOCK.read_bytes()).hexdigest()==LOCK_SHA
    assert source_eb()['df']==27
    guard.unlock()
    for path in (DATA_ROOT/'E04/S01/A01/ground_truth.npy',DATA_ROOT/'E03/S31/A01/ground_truth.npy',
                 DATA_ROOT/'E04/S31/A01/other/x.mat',OUT/'env_lag4'/'foo'):
        with pytest.raises(PermissionError):
            guard('open',(str(path),'r',0))


def test_isolation_and_counts():
    cfg=frozen(); e=engine(cfg)
    for q in range(30,40):
        for b,(k,n,reps) in cfg['budgets'].items():
            pairs=list(e.episodes(q,b)); assert len(pairs)==reps
            for p in pairs:
                assert q not in p[:,0] and np.all((30<=p[:,0])&(p[:,0]<40))
                e.check_support(q,p,k,n)
        upper=form_upper(q); e.check_upper(q,upper); assert upper.shape==(243,2)
    with pytest.raises(ValueError):
        e.check_support(30,np.array([(30,a) for a in range(27)]),1,27)
    with pytest.raises(ValueError):
        list(e.episodes(29,'9x3'))


def test_exact_boundary_and_bruteforce():
    assert SIGNS.shape==(1024,10) and len(np.unique(SIGNS,axis=0))==1024
    assert exact_flip(np.arange(1,11))==2/1024
    assert exact_flip(np.zeros(10))==1
    d=np.arange(-4,6); obs=abs(np.mean(d)); raw=sum(abs(np.mean(np.array(s)*d))>=obs-1e-12 for s in product((-1,1),repeat=10))/1024
    assert exact_flip(d)==raw
    with pytest.raises(ValueError):
        exact_flip(np.ones(9))
    np.testing.assert_array_equal(holm([.01,.02,.04]),[.03,.04,.04])


def test_family_has_all_16_registered_tests():
    from exact_stats import PAIRS
    ids=PERSONS[30:]; book={a:{s:{k:float(i) for k in METRICS[:2]} for s in ids}
                           for i,a in enumerate(sorted({a for pair in PAIRS for a in pair}))}
    result=family(book,ids); assert len(result)==16
    assert all(r['exact_p']==2/1024 and r['holm_p']==16*2/1024 for r in result)


def test_shuffle_marks_wrong_trajectory_without_query_gt():
    torch.set_num_threads(1)
    cfg=frozen(); m=engine(cfg); q=30; rng=np.random.default_rng(42)
    ranks=rng.normal(size=(10,27,50,17,3)).astype('float32'); x=rng.normal(size=(270,50,168)).astype('float32')
    pred=np.zeros_like(ranks); eb=dict(prior_mm=[0,0,0],variance_mm2=[1,1,1])
    h=tensor_history(ranks,pred,x,eb,cfg,torch.device('cpu')); pairs=next(m.episodes(q,'9x3'))
    y=m.predict(h,q,pairs); h['gt'][q]=float('nan')
    s=m.predict(h,q,pairs,shuffle=np.random.default_rng([42,q,0,27,123]))
    assert torch.isfinite(s['GPR']).all() and not torch.allclose(s['GPR'],y['GPR'])
    torch.testing.assert_close(y['EB'],s['EB'],rtol=0,atol=1e-5)
    before=np.arange(12).reshape(4,3); after=m.permute_labels(before,rng)
    assert not np.array_equal(before,after) and {tuple(x) for x in before}=={tuple(x) for x in after}


def test_frozen_historical_replay():
    guard=Guard(); sys.addaudithook(guard)
    guard.unlock()
    gt,models,by,replay=historical(guard)
    assert gt.shape==(10,27,50,17,3) and {v.shape for v in models.values()}=={gt.shape}
    assert set(by)=={'ours_v2','const_sentinel'}
    assert all(x['max_delta_mm']<.001 for x in replay.values())
