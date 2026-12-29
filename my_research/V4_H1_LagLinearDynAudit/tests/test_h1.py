from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import torch
from torch import nn
from config import assert_allowed_path,DATA,LAGS
from features import decode,fold_power,check_overlap,FIT,QUERY,windows
from metrics import temporal
from neural import b_model,CProbe,fit_norm


def test_path_guard():
    for item in ('E04','S31','S40','env_lag4','old_csi_cache_v1','notes_E04.txt'):
        with pytest.raises(RuntimeError):assert_allowed_path(DATA/item/'ground_truth.npy')
    assert_allowed_path(DATA/'E03/S30/A27/wifi-csi/frame297.mat')
    assert_allowed_path(DATA/'E03/S30/A27/wifi-csi/frame040.mat')


def test_packet_zero_overlap():
    check_overlap()
    for l in LAGS:
        for width in (31,64):
            a=windows(l,width); assert not np.intersect1d(a[FIT],a[QUERY]).size
    x=windows(-4,128); assert (x.min(),x.max()+1)==(81,2959)


def test_linear_amp_float64_and_neginf():
    rng=np.random.default_rng(42); a=10**(53/20)*rng.uniform(.7,1.4,(3,114,128)); ph=rng.normal(size=a.shape)
    db=20*np.log10(a); db[0,3,12]=-np.inf; a[0,3,12]=0; ph[1,0,2]=np.nan; ph[2,20,4]=np.inf
    amp,h,c=decode(db,ph,True); ref=a*np.exp(1j*np.where(np.isfinite(ph),ph,0)); ref[~np.isfinite(ph)]=0
    assert amp.dtype==np.float64 and h.dtype==c.dtype==np.complex128 and amp[0,3,12]==0 and h[1,0,2]==h[2,20,4]==0
    np.testing.assert_allclose(fold_power(h),fold_power(ref),atol=1e-5,rtol=0.)
    repaired,_,_=decode(np.where(np.indices(a.shape)[2]==0,np.nan,db),ph,True)
    assert np.isfinite(repaired).all()


def test_anti_leak_and_controls():
    rng=np.random.default_rng(42); x=rng.normal(size=(10,5,24,50)); fit=np.arange(8); q=np.arange(8,10)
    p=x.copy(); p[q]=np.nan
    for a,b in zip(fit_norm(x,fit,q),fit_norm(p,fit,q)):np.testing.assert_array_equal(a,b)
    with pytest.raises(ValueError):fit_norm(x,fit,np.arange(7,10))
    for m in ('time_reverse','half_roll','recording_frame_shuffle'):
        z=temporal(x,m); assert z.shape==x.shape and np.isfinite(z).all() and not np.array_equal(z,x)
        np.testing.assert_array_equal(np.sort(z,axis=-1),np.sort(x,axis=-1))


def test_bn_free_in_free():
    for net in (b_model(),CProbe()):
        assert not any(isinstance(m,(nn.modules.batchnorm._BatchNorm,nn.modules.instancenorm._InstanceNorm)) for m in net.modules())
    with torch.inference_mode():
        x=torch.randn(2,5,24,50); assert b_model().eval()(x).shape==(2,27)
        p,d=CProbe().eval()(x)
        assert p.shape==(2,50,17,3) and d.shape==(2,50,3) and p[:,:,0].abs().max()==0 and d.mean(1).abs().max()<1e-6



def test_history_native_spectrum_parity():
    import ast
    from scipy import fft
    from config import GEMINI,safe
    from features import NATIVE_START,spectra,spectral_constants
    name=safe(GEMINI/'SpecCNNProtoProbe/run_probe.py'); tree=ast.parse(name.read_text(encoding='utf8'))
    tree.body=[node for node in tree.body if (isinstance(node,ast.FunctionDef) and node.name=='spectrogram')
               or (isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EDGES' for t in node.targets))
               or (isinstance(node,ast.For) and 'EDGES.append' in ast.unparse(node))]
    w,k,ed,_=spectral_constants(128,24)
    ns=dict(np=np,fft=fft,SHAPE=(5,24,50),PACKETS=2970,NFFT=128,STARTS=NATIVE_START,WINDOW=w,K=k)
    exec(compile(tree,str(name),'exec'),ns)
    np.testing.assert_array_equal(ed,ns['EDGES'][:-1])
    rng=np.random.default_rng(42); a=rng.uniform(10,53,(3,114,2970)).astype(np.float32)
    h=(a*np.exp(1j*rng.uniform(-np.pi,np.pi,a.shape))).astype(np.complex64); c=np.stack([h[i]*h[j].conj() for i,j in ((0,1),(1,2),(0,2))])
    new=spectra((a,h,c),NATIVE_START[:,None]+np.arange(128)); ref=ns['spectrogram'](a,h,c)
    print(f'native spectrogram max_abs_error={abs(new-ref).max():.12g}')
    np.testing.assert_allclose(new,ref,atol=1e-6,rtol=0)
