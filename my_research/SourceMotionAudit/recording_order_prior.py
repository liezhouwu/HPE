"""Control placement rank for action and subject-level location priors."""

import argparse
import json
from pathlib import Path

import numpy as np

from run import FRAMES, ROOMS

MIN_GAP_MM = 100


def rank_accuracy(prediction, truth, mask, first, second):
    absolute_difference = truth[first[mask]] - truth[second[mask]]
    if len(absolute_difference) == 0:
        return None
    output_difference = prediction[first[mask]] - prediction[second[mask]]
    signed = output_difference * absolute_difference
    return float(100*np.mean((signed > 0)+0.5*(signed == 0)))


def evaluate(prediction, truth, keys):
    room, subject, action = keys.T
    p, y = [value[..., 0].mean(axis=(1, 2), dtype=np.float64)*1000 for value in (prediction, truth)]
    first, second = np.triu_indices(len(p), k=1)
    pair_filter = np.abs(y[first]-y[second]) >= MIN_GAP_MM
    same_subject = subject[first] == subject[second]
    same_action = action[first] == action[second]
    constant_subject = np.asarray([p[subject == name].mean() for name in subject])
    outcome = {}
    for held in ROOMS:
        here = room == held
        scope = (room[first] == held) & (room[second] == held)
        within_subject = pair_filter & scope & same_subject
        within_action = pair_filter & scope & same_action & ~same_subject
        action_prior = np.asarray([y[(action == name) & ~here].mean() for name in action])
        output_prior = np.asarray([p[(action == name) & ~here].mean() for name in action])
        held_truth = y[here]
        result = dict(within_subject_pairs=int(within_subject.sum()), within_action_pairs=int(within_action.sum()),
                      x_mae_mm=float(np.abs(p[here]-held_truth).mean()),
                      held_vs_external_action_mae_mm=float(np.abs(action_prior[here]-held_truth).mean()))
        for name, value in [('graph', p), ('external_truth_action', action_prior), ('external_graph_action', output_prior)]:
            result[name] = rank_accuracy(value, y, within_subject, first, second)
        result['graph_cross_subject'] = rank_accuracy(p, y, within_action, first, second)
        result['identity_average'] = rank_accuracy(constant_subject, y, within_action, first, second)
        if len(np.unique(subject[here])) > 1:
            same_room_action = np.zeros_like(y)
            for index in np.flatnonzero(here):
                reference = here & (subject != subject[index]) & (action == action[index])
                same_room_action[index] = y[reference].mean()
            result['same_room_truth_action'] = rank_accuracy(same_room_action, y, within_subject, first, second)
        outcome[held] = result
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output exists')
    report = dict(min_gap_mm=MIN_GAP_MM, frames=FRAMES, seeds={})
    for seed in (42, 43, 44):
        with np.load(Path(__file__).with_name(f'graph_source_{seed}.npz'), allow_pickle=False) as data:
            prediction, truth, keys = [data[key] for key in ('predictions', 'truth', 'ids')]
        if prediction.shape != truth.shape or prediction.shape != (162, len(FRAMES), 17, 3) or set(keys[:, 0]) != set(ROOMS):
            raise ValueError('invalid source archive')
        report['seeds'][str(seed)] = evaluate(prediction, truth, keys)
        for name, cell in report['seeds'][str(seed)].items():
            print(seed, name, cell['graph'], cell['external_truth_action'], cell.get('same_room_truth_action'),
                  cell['graph_cross_subject'], cell['identity_average'], flush=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
