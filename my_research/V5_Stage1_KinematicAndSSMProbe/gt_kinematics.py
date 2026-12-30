"""MM-Fi native skeleton and fold-independent 10 Hz pose measurements."""
from dataclasses import dataclass
import numpy as np
from config import DENSE_FRAMES, TARGET_FRAMES
from stats_utils import align_pose, geomed

# Topology confirmed in V4_H1_LagLinearDynAudit/neural.py and SSMTTAScreen/model.py.
JOINTS = ('pelvis','right_hip','right_knee','right_ankle','left_hip','left_knee','left_ankle',
          'spine','thorax','neck','head','left_shoulder','left_elbow','left_wrist',
          'right_shoulder','right_elbow','right_wrist')
PARENTS = (0,1,2,0,4,5,0,7,8,9,8,11,12,8,14,15)
LEFT = (4,5,6,11,12,13)
RIGHT = (1,2,3,14,15,16)
UPPER = (11,12,13,14,15,16)
LOWER = (1,2,3,4,5,6)
ATTRS = ('head_pelvis_y_mean','pelvis_y_rel_room','torso_lean_mag_mean','upper_limb_spread',
         'lower_limb_spread','total_limb_speed_log','upper_vs_lower_ratio','burst_peak_ratio',
         'static_duty_cycle','dom_freq_hz','sym_lr_asymmetry')
ORACLE_DIM = 9
EPS = 1e-9


def anatomy(y):
    heights = -y[..., 1].reshape(-1,17).mean(0)  # native MM-Fi camera Y points down
    lengths = np.linalg.norm(y[...,1:,:]-y[...,PARENTS,:],axis=-1).reshape(-1,16).mean(0)
    lr = lengths[np.array(LEFT)-1]/lengths[np.array(RIGHT)-1].clip(EPS)
    names = ('head','neck','pelvis','right_ankle','left_ankle')
    height_map = dict(zip(names, map(float, heights[[10,9,0,3,6]])))
    ok = (min(heights[9:11]) > heights[0] > max(heights[[3,6]]) and
          np.all((lr > .65) & (lr < 1.55)))
    return dict(mean_y_mm=height_map, left_right_mean_bone_ratios=lr.tolist(), passed=bool(ok))


def envelope_spectrum(v, low=.2, high=4.5):
    centered = v-v.mean(axis=0)
    power = np.abs(np.fft.rfft(centered*np.hanning(len(v)).reshape((-1,)+(1,)*(v.ndim-1)), axis=0))**2
    frequencies = np.fft.rfftfreq(len(v), .1)
    select = (frequencies >= low)&(frequencies <= high)
    return frequencies[select], power[select]


def entropy(power):
    p = power/power.sum(axis=0).clip(EPS)
    return -(p*np.log(p.clip(EPS))).sum(axis=0)/np.log(len(p))


@dataclass
class Pose:
    rel: np.ndarray
    pa: np.ndarray
    root: np.ndarray
    speed: np.ndarray
    dynamic: np.ndarray
    attrs: np.ndarray
    median: np.ndarray
    anatomy: dict
    spectral_entropy: float
    high_band_ratio: float

    @property
    def yrel(self):
        return self.rel  # TARGET_FRAMES, in native root-relative XYZ


def describe(y):
    dense = y[DENSE_FRAMES]
    root = dense[:,0]
    rel = dense-root[:,None]
    limb = np.linalg.norm(np.gradient(rel,.1,axis=0),axis=-1)
    rms = lambda x, axis=None: np.sqrt(np.mean(x*x,axis=axis))
    speed = rms(limb[:,1:],axis=1)
    head = rel[:,[9,10]].mean(1)
    trunk = rel[:,8]-rel[:,0]
    arms = rel[:,[12,13,15,16]]
    axis = trunk/np.linalg.norm(trunk,axis=-1,keepdims=True).clip(EPS)
    upper = np.linalg.norm(arms-(arms*axis[:,None]).sum(-1,keepdims=True)*axis[:,None],axis=-1).mean(1)
    lower = np.linalg.norm(rel[:,[2,3,5,6]][...,[0,2]],axis=-1).mean()
    fs, ps = envelope_spectrum(speed)
    left, right = rms(limb[:,LEFT]), rms(limb[:,RIGHT])
    attrs = np.array([-head[:,1].mean(), -root[:,1].mean(), np.linalg.norm(head[:,[0,2]],axis=-1).mean(),
                      upper.mean(), lower, np.log1p(rms(speed)), np.log((rms(limb[:,UPPER])+EPS)/(rms(limb[:,LOWER])+EPS)),
                      np.quantile(speed,.95)/(np.median(speed)+EPS), 0., fs[ps.argmax()] if ps.sum()>0 else 0.,
                      abs(left-right)/(left+right+EPS)])
    sample = TARGET_FRAMES-DENSE_FRAMES[0]
    yrel = rel[sample]
    med = geomed(rel)
    pa = align_pose(yrel, np.broadcast_to(med, yrel.shape))
    return Pose(yrel, pa, root-root.mean(0), speed, np.column_stack((np.log1p(speed),upper)),
                attrs, med, anatomy(dense), float(entropy(ps)), float(ps[fs>.89].sum()/max(ps.sum(),EPS)))
