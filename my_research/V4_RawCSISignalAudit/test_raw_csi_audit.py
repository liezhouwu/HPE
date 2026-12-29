import numpy as np
import pytest
from audit_guard import guard, recording
from signal_pipelines import amplines, centered, ratio, projection, spectra, summarize_power, concentration, bands, IDX, PAIR_A, PAIR_B
from stats_utils import paired, holm


def test_no_e04_and_legacy_guard():
    for p in ('d:/data/E04/S31','x/S31/a','x_S40.mat','x/env_lag4/x','legacy/csi_cache.npz'):
        with pytest.raises(ValueError): guard(p)
    with pytest.raises(ValueError): recording(('E03','S31','A01'))


def test_agc_step_removal():
    rng=np.random.default_rng(42); t=np.arange(2970)/100
    pattern=np.linspace(-1,1,342).reshape(3,114)
    wanted=np.sin(2*np.pi*3*t)[:,None,None]*pattern*.035
    gain=rng.choice([-.45,.35],size=(2970,1,1)); a=np.exp(wanted+gain)
    p0,p1,_,_=amplines(a)
    def score(estimated):
        y=centered(estimated).ravel(); x=wanted.ravel()
        fit=(x@y)/(x@x)*x
        return 10*np.log10((fit@fit)/max(np.sum((y-fit)**2),1.e-20))
    assert score(p1)-score(p0)>10


def test_conjugate_mirror_vs_csi_ratio_polarity():
    rng=np.random.default_rng(42); t=np.arange(2970)/100
    w=.1*np.exp(2j*np.pi*3*t); common=np.exp(1j*rng.uniform(-np.pi,np.pi,len(t)))
    x=np.ones((len(t),3,114),complex); x[:,0]+=w[:,None]; x[:,1]+=w[:,None]*.6
    def inspect(h):
        c=centered(h[:,PAIR_A]*h[:,PAIR_B].conj()).mean(-1)
        # 0/1 genuinely have dynamics on both antennas; 0/2 is easier.
        p2=summarize_power(spectra(c))['signed'][:,0]
        r=ratio(h); p3=summarize_power(spectra(r))['signed'][:,0]
        z,_=projection(r.reshape(len(r),-1)); p4=summarize_power(spectra(z))['signed'][:,0]
        return np.stack((p2,p3,p4))
    plus=inspect(x*common[:,None,None]); minus=inspect(x.conj()*common[:,None,None]); interior=slice(25,-25)
    assert np.abs(plus[0,interior]).mean()<.8
    assert np.all(plus[1:,interior].mean(1)>.85)
    np.testing.assert_allclose(plus,-minus,atol=1e-7,rtol=0)


def test_complex_svd_phase_invariance():
    rng=np.random.default_rng(42); x=rng.normal(size=(512,342))+1j*rng.normal(size=(512,342))
    from scipy import signal
    from signal_pipelines import BP
    filt=signal.sosfiltfilt(BP,x,axis=0)
    _,v=np.linalg.eigh(filt.conj().T@filt/len(x)); v=v[:,-6:]
    power=lambda z:np.abs(np.fft.fft(z,axis=0,norm="ortho"))**2
    np.testing.assert_allclose(power(filt@v),power(filt@(v*np.exp(1j*np.arange(6)))),rtol=0,atol=1e-10)


def test_subcarrier_concentration_metric():
    rng=np.random.default_rng(42); t=np.arange(2970)/100
    x=rng.normal(0,.15,(len(t),3,114)).astype('float32')
    x[:,:,:15]+=np.sin(2*np.pi*3*t)[:,None,None]
    p=spectra(x); _,u,w=bands(p); top,gini,share=concentration(u,w)
    assert set(range(15))<=set(top) and gini>.65 and share>.70
    assert summarize_power(p,top)['metrics']['snr_db']>summarize_power(p)['metrics']['snr_db']+4


def test_sign_flip_holm_reproducible():
    rng=np.random.default_rng(42); data=[(str(i),rng.normal(i,1,30),1) for i in range(4)]
    rows=paired(data)
    assert rows==paired(data) and all(r['n']==30 for r in rows)
    rows.sort(key=lambda r:r['p'])
    assert np.all(np.diff([r['holm_p'] for r in rows])>=0)
    np.testing.assert_allclose(holm([.04,.01,.03]),[.06,.03,.06])

