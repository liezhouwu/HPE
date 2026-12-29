"""Protocol checks for TemporalDetrendScreen; no dataset access."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from my_method.TemporalDetrendScreen.model import TemporalDetrendPose
from my_method.TemporalDetrendScreen.screen import (
    CENTER_FRAMES, WINDOW_LENGTH, normalize_window, recording_windows, room_of,
    split_fold, shuffle_permutation, transformed, ROOMS,
)


def test_center_windows_are_in_recording():
    assert len(CENTER_FRAMES) == 50
    assert np.all(CENTER_FRAMES >= 10)
    assert np.all(CENTER_FRAMES <= 286)
    for center in CENTER_FRAMES:
        indices = np.arange(center - 10, center + 11)
        assert len(indices) == WINDOW_LENGTH
        assert indices[0] >= 0 and indices[-1] <= 296


def test_windows_use_only_their_own_recording():
    # Distinct time traces identify both the recording and the center alignment.
    for offset in (1, 1000):
        source = np.broadcast_to(np.arange(offset, offset + 297, dtype=np.float32)[:, None, None], (297, 3, 114))
        windows = recording_windows(source, detrend=False)
        assert windows.shape == (50, 3, 114, 21)
        for i, t in enumerate(CENTER_FRAMES):
            expected = normalize_window(source[t-10:t+11].transpose(1, 2, 0), False)
            np.testing.assert_array_equal(windows[i], expected)
    try:
        recording_windows(np.concatenate((source, source)), False)
    except ValueError:
        pass
    else:
        raise AssertionError("concatenated recordings must not be accepted")


def test_shuffle_moves_center():
    x = torch.arange(WINDOW_LENGTH)
    shuffled = transformed(x, "time_shuffle", 42)
    assert torch.equal(shuffled.sort().values, x)
    assert shuffled[10] != x[10] and shuffle_permutation(42)[10] != 10
    assert torch.equal(transformed(x, "time_reverse", 42), x.flip(0))


def test_detrend_normalization():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(6, 114, WINDOW_LENGTH)).astype(np.float32)
    z = normalize_window(x, detrend=True)
    assert np.max(np.abs(z.mean(axis=-1))) < 1e-5
    assert np.isclose(np.sqrt(np.mean(z * z)), 1.0, atol=1e-5)


def test_model_root_is_zero():
    for channels in (3, 6):
        model = TemporalDetrendPose(in_channels=channels)
        assert model.positions.shape == (114, 48)
        y = model(torch.randn(2, channels, 114, 21))
        assert y.shape == (2, 17, 3)
        assert torch.equal(y[:, 0], torch.zeros_like(y[:, 0]))


def test_room_split():
    for held in ROOMS:
        groups = split_fold(42, held)
        assert tuple(groups) == ("fit", "select", "held")
        assert len(groups["fit"]) == 16
        assert len(groups["select"]) == 4
        assert len(groups["held"]) == 10
        assert all(room_of(s) == held for s in groups["held"])
        for room in set(ROOMS) - {held}:
            assert sum(room_of(s) == room for s in groups["fit"]) == 8
            assert sum(room_of(s) == room for s in groups["select"]) == 2
        assert set(groups["fit"]).isdisjoint(groups["select"])
        assert set(groups["fit"]).isdisjoint(groups["held"])
        assert set(groups["select"]).isdisjoint(groups["held"])
        assert all(s.startswith("S") and 1 <= int(s[1:]) <= 30 for group in groups.values() for s in group)


if __name__ == "__main__":
    test_center_windows_are_in_recording()
    test_windows_use_only_their_own_recording()
    test_shuffle_moves_center()
    test_detrend_normalization()
    test_model_root_is_zero()
    test_room_split()
    print("TemporalDetrendScreen protocol checks passed")
