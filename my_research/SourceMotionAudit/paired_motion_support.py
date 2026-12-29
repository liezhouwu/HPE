"""Determine support for two source recordings sharing the same pose transition."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from absolute_match_support import FRAMES, ROOMS, base, load

LAGS = (1,3,7,17)


def analyze(q, refs):
    centroid = q.mean(1)
    reference_c = refs.mean(2)
    centered = (q-centroid[:, None, :]).reshape(len(q), -1)/np.sqrt(17)
    reference_z = ((refs-reference_c[:, :, None]).reshape(len(refs)*len(q), -1)/np.sqrt(17))
    left, right = np.array([(a,a+lag) for lag in LAGS for a in range(len(q)-lag)]).T
    gap = centroid[right,0]-centroid[left,0]
    use = np.abs(gap) >= .1
    left, right, gap = left[use], right[use], gap[use]
    if not len(left):
        return np.empty((0,4), dtype=bool)
    matched = ((cdist(centroid,reference_c.reshape(-1,3)) <= .10)
               & (cdist(centered,reference_z) <= .05)).reshape(len(q), len(refs), len(q))
    available = matched.any(axis=2)
    x = reference_c[None, ..., 0]
    matched_high = np.where(matched, x, -np.inf)
    matched_low = np.where(matched, x, np.inf)
    max_x = np.max(matched_high, axis=-1)
    min_x = np.min(matched_low, axis=-1)
    positive_gain = max_x[right] - min_x[left]
    negative_gain = max_x[left] - min_x[right]
    direction = np.where(gap[:, None] > 0, positive_gain, negative_gain) >= .10
    # Evaluate reference transitions with the second candidate strictly later.
    prior_lo = np.minimum.accumulate(matched_low[left, :, :-1], axis=-1)
    prior_hi = np.maximum.accumulate(matched_high[left, :, :-1], axis=-1)
    signed_gain = np.where(gap[:, None, None] > 0, matched_high[right, :, 1:] - prior_lo,
                           prior_hi - matched_low[right, :, 1:])
    ordered = np.any(signed_gain >= .10, axis=(1, 2))
    return np.stack((available[left].any(1) & available[right].any(1),
                     (available[left] & available[right]).any(1), direction.any(1), ordered), axis=1)


def summary(a):
    keys = ('independent_endpoints_pct','same_recording_pct','same_recording_direction_pct','ordered_direction_pct')
    return dict(pairs=len(a), **{k: float(100*np.mean(a[:,i])) if len(a) else None for i,k in enumerate(keys)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,default=base.ROOT.parents[1]/'my_dataset')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists')
    names = [f'S{i:02d}' for i in range(1,31)]
    lookup = load(args.dataset_root,names,base.ALL_ACTIONS)
    report = dict(frames=FRAMES,lags=LAGS,seeds={})
    for seed in (42,43,44):
        fit,val=base.source_split(seed)
        folds={}
        for room in ROOMS:
            refs=np.stack([lookup[s] for s in fit if base.room_of(s)!=room])
            person={s: [analyze(lookup[s][i],refs[:,i]) for i in range(refs.shape[1])]
                    for s in val if base.room_of(s)==room}
            row=summary(np.concatenate([np.concatenate(a) for a in person.values()]))
            row['by_subject']={s:summary(np.concatenate(a)) for s,a in person.items()}
            row['by_action']={act:summary(np.concatenate([a[i] for a in person.values()]))
                              for i,act in enumerate(base.ALL_ACTIONS)}
            folds[room]=row
            print(seed,room,*[row[k] for k in ('pairs','independent_endpoints_pct','same_recording_pct','same_recording_direction_pct','ordered_direction_pct')],flush=True)
        report['seeds'][str(seed)]=folds
    with args.out.open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
