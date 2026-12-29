"""Synthetic checks for Step 18a (no dataset reads)."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from my_method.GeoRoutingProbe import run_probe as probe


def test_entropy_gate_bounds():
    rng = np.random.default_rng(42)
    p = np.vstack([np.full(27, 1/27), np.eye(27)[4]])
    proto = {'global': rng.normal(size=(16, 3)), 'action': rng.normal(size=(27, 16, 3))}
    conf, gamma = probe.entropy_gate(p, .6)
    np.testing.assert_array_equal(conf, [0., 1.])
    result = probe.apply_gate(p, gamma, proto)
    np.testing.assert_array_equal(result[0], proto['global'])
    np.testing.assert_array_equal(result[1], .4 * proto['global'] + .6 * proto['action'][4])


def test_inner_loro_no_held_leakage():
    rng = np.random.default_rng(19)
    rooms = np.repeat(probe.shared.ROOMS, 27)
    actions = np.tile(probe.shared.ACTIONS, 3)
    x = rng.normal(size=(81, 105))
    y = rng.normal(size=(81, 50, 16, 3)) * .1
    held = rooms == 'E03'
    source = np.flatnonzero(~held)
    fit = source[::2]  # one instance per action across the two rooms
    grid = ((.01, .1), (.5, 2.), (0., 1.))
    options = dict(max_iter=8, max_eval=14)

    def experiment(x, y, norm):
        proto = probe.prior.static_prototypes(y, actions, fit)
        return probe.source_router(x, y, actions, rooms, source, x[held], rooms[held],
                                   proto, norm, 'geo', (True,), grid=grid, options=options)[True]

    x2, y2 = x.copy(), y.copy()
    x2[held], y2[held] = 1e6, 1e6
    for norm in ('source_norm', 'room_norm'):
        before, after = experiment(x, y, norm), experiment(x2, y2, norm)
        assert before['selected'] == after['selected']
        assert before['grid'] == after['grid']
        for key in ('weight', 'bias'):
            np.testing.assert_array_equal(before[key], after[key])
        assert before['scaling']['train'] == after['scaling']['train']
        dirs = [(s['train_rooms'], s['val_rooms']) for s in before['calibration_fits']]
        assert dirs == [(['E01'], ['E02']), (['E02'], ['E01'])]


def test_room_zscore_unlabeled_isolation():
    rng = np.random.default_rng(2)
    rooms = np.repeat(['E01', 'E02', 'E03'], 5)
    x = rng.normal(size=(15, 105))
    original, scale = probe.room_zscore(x, rooms)
    x[rooms != 'E02'] = 1e6
    changed, scale2 = probe.room_zscore(x, rooms)
    np.testing.assert_array_equal(original[rooms == 'E02'], changed[rooms == 'E02'])
    assert scale['E02'] == scale2['E02']
    np.testing.assert_allclose(changed[rooms == 'E02'].mean(0), 0, atol=1e-12)


def test_e04_guard():
    forbidden = [('E04', 'S01', 'A01'), ('E04', 'S31', 'A01'), ('E03', 'S40', 'A27'),
                 ('E01', 'S11', 'A01'), ('E01', 'S01', 'A99')]
    with patch.object(probe.prior, 'read_record') as reader:
        for key in forbidden:
            try:
                probe.read_record(key)
            except ValueError:
                continue
            raise AssertionError(f'Accepted forbidden key: {key}')
        reader.assert_not_called()
        probe.read_record(('E02', 'S20', 'A27'))
        reader.assert_called_once_with(('E02', 'S20', 'A27'))


def test_geometry_loss_and_permutation():
    y = torch.zeros((2, 50, 16, 3), dtype=torch.float64)
    pred = torch.zeros((2, 16, 3), dtype=torch.float64)
    pred[:, 0, 0], pred[:, 1, 1] = 3., 4.
    np.testing.assert_allclose(float(probe.geometry_loss(pred, y)), 7/17)
    rng = np.random.default_rng(42)
    proto = {'global': rng.normal(size=(16, 3)), 'action': rng.normal(size=(27, 16, 3))}
    p, gamma = probe.route(rng.normal(size=(17, 27)), .5, .8, True)
    perm = probe.prior.routing_permutation(len(p))
    assert not np.array_equal(perm, np.arange(len(p)))
    np.testing.assert_allclose(probe.apply_gate(p[perm], gamma[perm], proto),
                               probe.apply_gate(p, gamma, proto)[perm], atol=1e-14)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for name, test in sorted(list(globals().items())):
        if name.startswith('test_'):
            test()
            print('PASS', name)
