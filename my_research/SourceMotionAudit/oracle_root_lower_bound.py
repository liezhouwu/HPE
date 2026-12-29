"""Oracle absolute-MPJPE lower bounds for perfect root-relative pose.

Only MM-Fi P3 source rooms E01-E03 are read. For each leave-one-room fold,
the predicted pose is the true frame pose after replacing its root by a fixed
prior. Every joint therefore has the same translation error as the root.
"""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT.parents[1] / 'my_dataset'
ROOMS = ('E01','E02','E03')
SUBJECTS = {room: tuple(f'S{i:02d}' for i in range(10*int(room[1:])-9, 10*int(room[1:])+1)) for room in ROOMS}
ACTIONS = tuple(f'A{i:02d}' for i in range(1,28))
FRAMES = 297

def read_room(room):
    rows=[]
    for subject in SUBJECTS[room]:
        for action in ACTIONS:
            path=DATA/room/subject/action/'ground_truth.npy'
            y=np.load(path, allow_pickle=False)
            if y.shape != (FRAMES,17,3): raise ValueError((path,y.shape))
            rows.append(y.astype(np.float64,copy=False))
    return np.stack(rows)

def score(root_prior, held):
    # Perfect relative pose + root_prior: translation error is prior - true root.
    err=held[:,:,0,:]-root_prior
    norms=np.linalg.norm(err,axis=-1)
    return dict(mpjpe_mm=float(norms.mean()*1000), root_mae_mm=float(norms.mean()*1000),
                root_prior_mm=(root_prior*1000).tolist(), frames=int(held.shape[0]*held.shape[1]),
                recordings=int(held.shape[0]))

def main():
    data={r:read_room(r) for r in ROOMS}
    all_roots=np.concatenate([data[r][:,:,0,:].reshape(-1,3) for r in ROOMS])
    report=dict(protocol='P3 E01-E03 leave-one-room; all 297 frames x 27 actions; perfect true root-relative pose',
                data_root=str(DATA),rooms={},global_fixed_priors={
                    'origin':[0.,0.,0.],
                    'pooled_source_mean_all_E01_E03':all_roots.mean(0).tolist(),
                    'pooled_source_median_all_E01_E03':np.median(all_roots,0).tolist()})
    fold_means=[]; fold_origin=[]; fold_global=[]
    for held_room in ROOMS:
        fit_rooms=tuple(r for r in ROOMS if r!=held_room)
        fit_roots=np.concatenate([data[r][:,:,0,:].reshape(-1,3) for r in fit_rooms])
        held=data[held_room]
        priors={
          'fold_source_mean_root':fit_roots.mean(0),
          'fold_source_median_root':np.median(fit_roots,0),
          'fixed_origin':np.zeros(3),
          'fixed_pooled_mean_root_all_E01_E03':all_roots.mean(0),
          'fixed_pooled_median_root_all_E01_E03':np.median(all_roots,0),
        }
        scores={k:score(v,held) for k,v in priors.items()}
        scores['held_room_root_mean_mm']=held[:,:,0,:].mean((0,1)).tolist()
        scores['held_room_root_median_mm']=np.median(held[:,:,0,:].reshape(-1,3),0).tolist()
        report['rooms'][held_room]=dict(fit_rooms=fit_rooms,fit_frames=int(len(fit_roots)),held_frames=int(held.shape[0]*held.shape[1]),scores=scores)
        fold_means.append(scores['fold_source_mean_root']['mpjpe_mm']); fold_origin.append(scores['fixed_origin']['mpjpe_mm']); fold_global.append(scores['fixed_pooled_mean_root_all_E01_E03']['mpjpe_mm'])
    report['equal_weight_fold_means_mm']={
      'fold_source_mean_root':float(np.mean(fold_means)),
      'fixed_origin':float(np.mean(fold_origin)),
      'fixed_pooled_mean_root_all_E01_E03':float(np.mean(fold_global)),
    }
    report['interpretation']='For each frame, relative pose is exact and only the root prior is wrong; absolute MPJPE equals mean Euclidean root-prior error. Fold source means use only the two non-held rooms. Pooled fixed mean uses all three source rooms and is a descriptive global prior, not a strict leave-room training-only estimate.'
    out=ROOT/'my_method/SourceMotionAudit/oracle_root_lower_bound_E01_E03.json'
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(report['equal_weight_fold_means_mm'],indent=2))
    for room,x in report['rooms'].items():
        print(room, {k:round(v['mpjpe_mm'],3) for k,v in x['scores'].items() if isinstance(v,dict) and 'mpjpe_mm' in v})
if __name__=='__main__': main()