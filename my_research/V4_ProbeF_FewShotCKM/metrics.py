"""Exact Step 20 pose endpoints and subject-pair aggregation."""
import numpy as np
import torch

from probe_protocol import METRICS, ROOMS


def pose_metrics(gt, root, rel, include_pa=True):
    truth_root = gt[...,0,:]
    truth_rel = gt-truth_root[...,None,:]
    err_root = root-truth_root
    err_rel = rel-truth_rel
    absolute = (err_rel+err_root[...,None,:]).norm(dim=-1).mean((-1,-2,-3))
    pelvis = err_root.norm(dim=-1).mean((-1,-2))
    pelvis = pelvis.expand_as(absolute)
    relative = err_rel.norm(dim=-1).mean((-1,-2,-3))
    rmse2 = err_root.square().mean((-2,-3))
    if not include_pa:
        return torch.stack((absolute,pelvis,relative),dim=-1)
    a = rel-rel.mean(-2,keepdim=True)
    mu = truth_rel.mean(-2,keepdim=True)
    b = truth_rel-mu
    # Match the historical positive-determinant framewise similarity alignment.
    u, s, vh = torch.linalg.svd(b.mT @ a,full_matrices=False)
    v = vh.mT
    correction = torch.where(torch.linalg.det(v @ u.mT)<0,-1.,1.)
    v = v.clone()
    v[...,-1] *= correction[...,None]
    scale = (s[...,0]+s[...,1]+correction*s[...,2])/a.square().sum((-1,-2)).clamp_min(1.e-24)
    pa = ((a @ (v @ u.mT))*scale[...,None,None]+mu-truth_rel).norm(dim=-1).mean((-1,-2,-3))
    return torch.cat((torch.stack((absolute,pelvis,relative,pa),dim=-1),rmse2.expand(*absolute.shape,3)),dim=-1)


class Results:
    def __init__(self):
        self.rows = {}

    def insert(self, room, name, anchor, ids, values):
        values = values.detach().cpu().numpy()
        if not np.isfinite(values).all() or len(values) != len(ids):
            raise ValueError(f'Invalid metrics for {name}')
        self.rows.setdefault(name,[]).extend((room,int(anchor),int(i),v) for i,v in zip(ids,values))

    @staticmethod
    def metrics(row):
        return dict(zip(METRICS,map(float,row[:4]))) | {'root_rmse_xyz_mm':np.sqrt(row[4:]).tolist()}

    def summary(self):
        output = {}
        for name, rows in self.rows.items():
            subjects = {}
            donors = {}
            for room, anchor, subject, values in rows:
                subjects.setdefault((room,subject),[]).append(values)
                if anchor >= 0:
                    donors.setdefault((room,anchor),[]).append(values)
            averaged = {k:np.mean(v,axis=0) for k,v in subjects.items()}
            output[name] = dict(overall=self.metrics(np.mean(list(averaged.values()),axis=0)),
                                rooms={r:self.metrics(np.mean([v for (room,_),v in averaged.items() if room==r],axis=0)) for r in ROOMS},
                                by_subject={f'S{i+1:02d}':self.metrics(v) for (_,i),v in averaged.items()},
                                trials_by_subject={f'S{i+1:02d}':len(v) for (_,i),v in subjects.items()},
                                by_anchor={f'S{i+1:02d}':self.metrics(np.mean(v,axis=0)) for (_,i),v in donors.items()})
        return output


def compare(harness,scores,pairs):
    if not pairs:
        return []
    rows = harness.paired_holm_tests(scores,[(a,b,METRICS) for a,b in pairs],seed=42,draws=10_000)
    for row in rows:
        a,b = (scores[row[k]]['by_subject'] for k in ('left','right'))
        endpoint = row['metric']
        row['wins'] = sum(a[s][endpoint]<b[s][endpoint] for s in a)
    return rows

