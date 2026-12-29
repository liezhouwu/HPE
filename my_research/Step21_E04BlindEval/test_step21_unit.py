import ast
from pathlib import Path
import numpy as np
import pytest
from e04_io import (Access, DATA, FIT, SELECT, HELD, KEYS, MODELS, WORK, FRAMES, FrameStore,
                    data_dir, install_data_guard, source_pose, spectrum_ops, target_features,
                    tf_and_spectrum, write_json, VERSION)
from stats_exact_n10 import EXACT_SIGNS, METRICS, SUBJECTS, families, holm, permutation, sign_flip
from run_ours_v2_e04 import geo_modules, physical


def test_exact_1024_enum():
    assert len(np.unique(EXACT_SIGNS,axis=0))==1024
    p=sign_flip(np.arange(1.,11.)); assert p['exact_count']==2 and p['exact_p']==2/1024
    assert abs(p['mc_p']-p['exact_p'])<.0015
    assert sign_flip(np.zeros(10))['exact_p']==1.
    with pytest.raises(ValueError): sign_flip(np.ones(30))


def test_hierarchical_holm():
    np.testing.assert_allclose(holm([.01,.04,.03,.002]),[.03,.06,.06,.008])
    np.testing.assert_allclose(holm([.002,.01,.03,.04,.2]),[.01,.04,.09,.09,.2])
    names=('ours_v2','const_sentinel','e04_permuted',*MODELS)
    s={n:dict(by_subject={p:{m:float(i) for m in METRICS} for p in SUBJECTS}) for i,n in enumerate(names)}
    groups=families(s,MODELS)
    assert [g['size'] for g in groups]==[4,4,5,5,4,4,4,4,4]
    assert all(g['status']=='complete' for g in groups)
    assert groups[0]['tests'][0]['exact_p_holm']==8/1024
    assert groups[2]['tests'][0]['exact_p_holm']==10/1024
    assert families(s,['hpeli'])[2]['status']=='incomplete'


def test_no_bn_in_ours_v2():
    train,_,_=geo_modules(); m=train.model_for(.2).eval()
    assert not any(isinstance(a,train.torch.nn.modules.batchnorm._BatchNorm) for a in m.modules())


def test_strategy_a_split():
    assert (len(FIT),len(SELECT),len(HELD))==(648,162,270)
    a,b,c=map(lambda t:set(KEYS[t,1]),(FIT,SELECT,HELD))
    assert not a&b and not a&c and not b&c
    assert a=={f'S{i:02d}' for i in range(1,31) if (i-1)%10<8}
    assert b=={f'S{i:02d}' for i in range(1,31) if (i-1)%10>=8}
    assert c==set(SUBJECTS)


def test_zero_e04_gt_leakage():
    a=Access('full')
    with pytest.raises(PermissionError): source_pose(810,a)
    with pytest.raises(PermissionError): data_dir(810,a,'wifi-csi')
    with pytest.raises(PermissionError): next(target_features(a))
    with pytest.raises(PermissionError): data_dir(810,Access('full','inference'),'ground_truth.npy')
    with pytest.raises(PermissionError): next(target_features(Access('full','evaluation')))
    for fname in ('run_ours_v2_e04.py','run_baselines_e04.py'):
        content=(WORK/fname).read_text(encoding='utf-8'); tree=ast.parse(content)
        assert 'ground_truth.npy' not in content
        assert not any(isinstance(n,ast.ImportFrom) and n.module=='eval_e04_final' for n in ast.walk(tree))


def test_synthetic_guards_and_shapes():
    a=Access('smoke'); install_data_guard(a)
    # Audit exception must occur before trying to enumerate/open even a missing real path.
    with pytest.raises(PermissionError): list(DATA.iterdir())
    with pytest.raises(PermissionError): (DATA/'E04'/'S31'/'A01'/'ground_truth.npy').open('rb')
    tag='test_guard'; write_json(a.out/'logs'/f'{tag}_frozen.json',dict(tag=tag,mode='smoke',version=VERSION,status='source_frozen'))
    a.frozen(tag); x,t=next(target_features(a)); assert x.shape==(5,24,50) and t.shape==(105,)
    with pytest.raises(PermissionError): data_dir(810,a,'wifi-csi')
    assert len(FRAMES)==50 and permutation()[1]==4923349


def test_signal_transforms_synthetic():
    from run_baselines_e04 import baseline_modules
    _,_,wifi=baseline_modules(); rng=np.random.default_rng(4)
    a=rng.random((2,3,114,10),dtype=np.float32); a[0,1,2,3]=np.nan
    np.testing.assert_array_equal(wifi.normalize_frames(a)[0],wifi.normalize_frames(a[:1])[0])
    amp=np.nan_to_num(a[0]); phase=rng.random((3,114,10),dtype=np.float32); phase[1,2,3]=np.nan
    s,t=tf_and_spectrum(lambda i:(amp+i/1000,phase),spectrum_ops())
    assert s.shape==(5,24,50) and t.shape==(105,) and np.isfinite(t).all()


def test_rule_a_uses_three_source_rooms():
    action=np.tile(np.linspace(-50.,50.,27),30); room=np.repeat(np.arange(3),270)
    r=np.stack((50*room+.01*action,room+action,.1*room+action),axis=1)
    out=physical(r)
    assert out['threshold']==5. and out['locked_xyz']==[True,False,False]
