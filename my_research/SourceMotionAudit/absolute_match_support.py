"""Source-only joint support of camera-frame station and centered articulation."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from graph_transfer_control import FRAMES, ROOMS, base


def analyze(query, reference):
    if not len(reference):
        raise ValueError('empty reference pool')
    q_position, r_position = [p.mean(1) for p in (query, reference)]
    centered = [(p-m[:, None]).reshape(len(p), -1)/np.sqrt(17) for p,m in
                ((query, q_position), (reference, r_position))]
    pos_tree, shape_tree = cKDTree(r_position), cKDTree(centered[1])
    pos_lists = pos_tree.query_ball_point(q_position, .1)
    shape_lists = shape_tree.query_ball_point(centered[0], .05)
    return np.asarray([[bool(a), bool(b), not set(a).isdisjoint(b)] for a,b in zip(pos_lists,shape_lists)])


def load(root, people, actions):
    result = {}
    for subject in people:
        scene = base.room_of(subject)
        frames = []
        for name in actions:
            pose = np.load(root/scene/subject/name/'ground_truth.npy', allow_pickle=False)
            if pose.shape != (297,17,3) or not np.isfinite(pose).all():
                raise ValueError(f'invalid label data: {scene}/{subject}/{name}')
            frames.append(pose[FRAMES].astype(np.float64))
        result[subject] = np.stack(frames)
    return result


def metrics(result):
    values = dict(samples=len(result))
    for key, value in zip(('position_pct','shape_pct','joint_pct'), result.mean(axis=0)*100):
        values[key] = float(value)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=base.ROOT.parents[1]/'my_dataset')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists')
    people = [f'S{i:02d}' for i in range(1,31)]
    atlas = load(args.dataset_root, people, base.ALL_ACTIONS)
    report = dict(frames=FRAMES, centroid_threshold_mm=100, centered_rms_threshold_mm=50, seeds={})
    for seed in (42,43,44):
        fit, val = base.source_split(seed)
        result = dict(by_room={}, by_subject={})
        for scene in ROOMS:
            peers = [s for s in val if base.room_of(s) == scene]
            for group, subset in [('same_room', [s for s in fit if base.room_of(s)==scene]),
                                  ('cross_room', [s for s in fit if base.room_of(s)!=scene])]:
                buffer = np.stack([atlas[s] for s in subset])
                person_data = {}
                for s in peers:
                    person_data[s] = np.concatenate([analyze(atlas[s][a], buffer[:,a].reshape(-1,17,3))
                                                     for a in range(buffer.shape[1])])
                    result['by_subject'].setdefault(s,{})[group] = metrics(person_data[s])
                result['by_room'].setdefault(scene,{})[group] = metrics(np.concatenate(list(person_data.values())))
            print(seed, scene, result['by_room'][scene], flush=True)
        report['seeds'][str(seed)] = result
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
