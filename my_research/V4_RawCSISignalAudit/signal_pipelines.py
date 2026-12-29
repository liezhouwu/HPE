"""Direct raw MAT ingestion and recording-local signal analysis."""
from time import perf_counter
from pathlib import Path
import os
import re
import numpy as np
from scipy import fft, io, signal
from audit_guard import exact, guard, recording

N=297
FS=100
WIN=128
F=fft.fftfreq(WIN,1/FS)
LOW=(F>=.4)&(F<=10)
NEG=(F<=-.4)&(F>=-10)
NOISE=(np.abs(F)>=25)&(np.abs(F)<=48)
EPS=1e-12
HANN=np.hanning(WIN).astype('float32')
IDX=np.arange(6,N-6)*10+5
PAIR_A=(0,1,0)
PAIR_B=(1,2,2)
HP=signal.butter(2,.3,fs=FS,btype='highpass',output='sos').astype('float32')
BP=signal.butter(2,[.3,15],fs=FS,btype='bandpass',output='sos').astype('float32')
PIPES=('P0_RawAmp','P1_DeAGC_Amp','P2_ConjProd_Mean','P3_CSIRatio_PerSub','P4_CSIRatio_ComplexSVD','P3_Top20Sub')


def read(key):
    folder=recording(key)
    wifi=exact(folder/'wifi-csi')
    found={}
    with os.scandir(wifi) as entries:
        for e in entries:
            guard(e.path)
            m=re.fullmatch(r'frame(\d+)\.mat',e.name,re.I)
            if m:
                t=int(m[1]); p=Path(e.path)
                if t in found or e.is_symlink() or getattr(e.stat(follow_symlinks=False),'st_file_attributes',0)&1024:
                    raise ValueError(f'Redirected or duplicate frame: {p}')
                found[t]=p
    amp=np.full((N,10,3,114),np.nan,dtype='float32')
    phase=amp.copy()
    malformed=0; nonstd=0; packet_count=0; observed=np.zeros((N,10),bool)
    for i,p in sorted(found.items()):
        if not 1<=i<=N: continue
        data=io.loadmat(p,variable_names=('CSIamp','CSIphase'))
        a,b=data.get('CSIamp'),data.get('CSIphase')
        if a is None or b is None or a.ndim!=3 or a.shape[:2]!=(3,114) or a.shape!=b.shape:
            malformed+=1
            continue
        count=min(10,a.shape[-1]); packet_count+=a.shape[-1]
        nonstd+=a.shape[-1]!=10
        amp[i-1,:count]=a[...,:count].transpose(2,0,1)
        phase[i-1,:count]=b[...,:count].transpose(2,0,1)
        observed[i-1,:count]=True
    gt=np.load(exact(folder/'ground_truth.npy'),allow_pickle=False).astype('float32')
    if gt.shape!=(N,17,3) or not np.isfinite(gt).all():
        raise ValueError(f'Invalid pose: {key}')
    body=float(np.median(np.linalg.norm(gt[:,1:]-gt[:,:1],axis=-1)))
    if not .10<body<2.0:
        raise ValueError(f'Expected historical metres, got median root-relative radius {body}: {key}')
    return amp.reshape(-1,3,114),phase.reshape(-1,3,114),gt*1000,observed.ravel(),dict(
        nonstandard_recording=float(set(found)!=set(range(1,N+1)) or nonstd>0 or malformed>0),
        frame_file_count=len(found),packet_count=packet_count,nonstandard_packet_frames_fraction=nonstd/N,
        missing_frame_fraction=(N-len(set(found)&set(range(1,N+1))))/N,malformed_frame_fraction=malformed/N)


def centered(x):
    return x-x.mean(axis=0)


def amplines(a):
    log=np.log(np.maximum(a,0)+1e-6)
    gain=np.median(log,axis=(1,2))
    return centered(a),centered(log-gain[:,None,None]),log,gain


def ratio(h):
    a,b=h[:,PAIR_A],h[:,PAIR_B]
    den=b.real*b.real+b.imag*b.imag
    q=a*b.conj()/(den+.01*np.median(den,axis=0)+1e-8)
    mag=np.abs(q)
    # Exact linear percentile per link; clipping preserves complex phase.
    clip=np.quantile(mag,.995,axis=0).astype(mag.dtype)
    q*=np.minimum(1,clip/np.maximum(mag,EPS))
    return signal.sosfiltfilt(HP,centered(q),axis=0)


def projection(x):
    filt=signal.sosfiltfilt(BP,x,axis=0)
    cov=filt.conj().T@filt/len(filt)
    _,v=np.linalg.eigh(cov)
    return filt@v[:,-6:], x@v[:,-6:]


def spectra(x):
    x=np.asarray(x).reshape(len(x),-1)
    # One batched FFT per recording; strided windows indexed by packet clock.
    w=np.lib.stride_tricks.sliding_window_view(x,WIN,axis=0)[IDX-WIN//2]
    if np.iscomplexobj(w):
        z=fft.fft(w*HANN,workers=1,axis=-1)
    else:
        z=fft.rfft(w*HANN,workers=1,axis=-1)
    return (z.real*z.real+z.imag*z.imag)/(FS*np.dot(HANN,HANN))


def bands(p):
    neg=p[...,NEG] if p.shape[-1]==WIN else None
    pos=p[...,LOW[:p.shape[-1]]]
    low=pos if neg is None else pos+neg[...,::-1]
    noise=p[...,NOISE[:p.shape[-1]]].mean(axis=(0,2))
    if neg is not None: low_density=low.mean((0,2))/2
    else: low_density=low.mean((0,2))
    return low,low_density,noise


def concentration(low,noise):
    energy=low.reshape(3,114).mean(0)
    ratios=energy/np.maximum(noise.reshape(3,114).mean(0),EPS)
    sorted_ratio=np.sort(ratios); total=sorted_ratio.sum()
    gini=(np.arange(-113,115,2)@sorted_ratio)/(114*total) if total>0 else 0.
    top=np.argsort(ratios,kind='stable')[-23:]
    return top, float(gini), float(energy[top].sum()/max(energy.sum(),EPS))


def summarize_power(p, sub=None):
    if sub is not None:
        p=p.reshape(len(p),3,114,-1)[:,:,sub].reshape(len(p),-1,p.shape[-1])
    low,a,b=bands(p)
    env=low.mean((1,2)); nchan=p.shape[1]
    ns=p.mean(1)
    signed=p.shape[-1]==WIN
    spectral_f=F[1:25]
    pos=ns[:,1:25]
    neg=ns[:,-1:-25:-1] if signed else pos
    sum_band=pos+neg if signed else pos
    diff_band=pos-neg
    def pool(x): return x.reshape(len(x),12,2).mean(-1)
    sym=np.log1p(pool(sum_band)); anti=pool(diff_band)/(pool(sum_band)+1.e-8)
    per_group=low.reshape(len(p),3,nchan//3,-1).mean((0,2,3))
    group=per_group/max(per_group.sum(),EPS)
    center=env-env.mean()
    rhythm=np.abs(fft.rfft(center*np.hanning(len(center))))**2
    rf=fft.rfftfreq(len(center),.1)
    rhythm=[np.log1p(rhythm[(rf>=l)&(rf<r)].sum()/len(center)**2) for l,r in zip((.5,1,2,3),(1,2,3,4.01))]
    def feat(ant): return np.r_[sym.mean(0),sym.std(0),ant.mean(0),ant.std(0),group,rhythm]
    features={'clean':feat(anti)}
    m=dict(snr_db=10*np.log10(max(a.mean(),EPS)/max(b.mean(),EPS)))
    series=None
    if signed:
        pos=ns[:,LOW]; neg=ns[:,NEG][:,::-1]; sum_=pos+neg; diff=pos-neg
        denom=sum_.sum(1)+1e-8
        dai=diff.sum(1)/denom; centroid=diff@F[LOW]/denom
        series=np.stack([dai,centroid],axis=1)
        m.update(mean_abs_dai=np.abs(dai).mean(),sd_dai=dai.std())
        features.update(doppler_flip=feat(-anti),time_reverse=feat(-anti))
        # Sym/anti moments are invariant to frame reversal alone. Add signed
        # lag correlation and early-vs-late energy to separate both controls.
    k=len(center)//3
    early_late=(env[-k:].mean()-env[:k].mean())/(env.mean()+1e-8)
    for name in features:
        features[name]=np.r_[features[name],-early_late if name=='time_reverse' else early_late]
    return dict(metrics=m,envelope=env,features=features,signed=series)


def circular_step(x,good):
    q=x[1:]*x[:-1].conj()
    mag=np.abs(q); valid=(mag>EPS)&good[1:]&good[:-1]
    return float(np.abs((q[valid]/mag[valid]).mean())) if valid.any() else np.nan


def analyze(key):
    start=perf_counter(); a,p,gt,observed,hw=read(key); t=perf_counter()
    finite=np.isfinite(a)&np.isfinite(p)&(a>=0)
    complete=finite.all((1,2))&observed
    nobs=max(1,observed.sum())
    all_zero=(a==0).all((1,2))&complete
    hw.update(invalid_packet_fraction=(observed&~complete).sum()/nobs,
              nan_inf_packet_fraction=((~(np.isfinite(a)&np.isfinite(p))).any((1,2))&observed).sum()/nobs,
              zero_packet_fraction=all_zero.sum()/nobs,missing_packet_fraction=1-observed.mean())
    h=np.asarray(np.where(finite,a,0)*np.exp(1j*np.where(finite,p,0)),dtype='complex64')
    valid_pairs=complete[1:]&complete[:-1]
    hw['duplicate_fraction']=np.mean(np.max(np.abs(h[1:]-h[:-1]),axis=(1,2))[valid_pairs]<1e-8) if valid_pairs.any() else np.nan
    # Diagnostics use real observed pairs; isolated invalid samples are replaced
    # by each link's observed mean for fixed-clock spectral processing.
    def repaired(x):
        base=np.where(finite,x,0).sum(0)/np.maximum(finite.sum(0),1)
        return np.where(finite,x,base).astype(x.dtype)
    ar=repaired(a)
    x0,x1,log,gain=amplines(ar)
    dagc=np.median(np.diff(log,axis=0),axis=(1,2))[valid_pairs]
    for limit in (.05,.10,.20): hw[f'agc_gt_{limit:.2f}']=np.mean(np.abs(dagc)>limit) if len(dagc) else np.nan
    hw['gain_variance_ratio']=np.var(gain[complete])/max(np.var(log[complete],axis=0).mean(),EPS) if complete.any() else np.nan
    cc=h[:,PAIR_A]*h[:,PAIR_B].conj()
    hw['r_raw']=circular_step(h,finite)
    hw['r_conj']=circular_step(cc,finite[:,PAIR_A]&finite[:,PAIR_B])
    phase_sub=np.unwrap(np.where(finite,p,0),axis=-1)
    k=np.arange(114,dtype='float32')-56.5
    slopes=phase_sub@k/(k@k)
    hw['sfo_slope_sd_rad_per_bin']=slopes[complete].std(0).mean() if complete.any() else np.nan
    hr=repaired(h)
    x2=centered(hr[:,PAIR_A]*hr[:,PAIR_B].conj()).mean(-1)
    x3=ratio(hr)
    x4,broad=projection(x3.reshape(len(x3),-1))
    p0=spectra(x0); p1=spectra(x1); p2=spectra(x2); p3=spectra(x3)
    p4=spectra(x4)
    results=dict(zip(PIPES,[summarize_power(pw) for pw in (p0,p1,p2,p3,p4)]))
    # Broadband check holds the learned projection fixed without giving it an
    # artificially low 25–48 Hz noise floor from the 15 Hz low-pass.
    _,u,w=bands(spectra(broad))
    results[PIPES[4]]['metrics']['broadband_projection_snr_db']=10*np.log10(max(u.mean(),EPS)/max(w.mean(),EPS))
    for name,power in ((PIPES[1],p1),(PIPES[3],p3)):
        _,u,w=bands(power); top,gini,share=concentration(u,w)
        results[name]['metrics'].update(gini_snr=gini,top20_energy_share=share)
        subset=summarize_power(power,top)
        results[name]['top_envelope']=subset['envelope']
        if name==PIPES[3]: results[PIPES[5]]=subset
    gdiff=np.r_[0,np.abs(np.diff(gain))].reshape(N,10).mean(-1)
    return gt,hw,results,gdiff,dict(io_seconds=t-start,compute_seconds=perf_counter()-t)
