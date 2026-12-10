"""Regression coverage for playback-speed validation and frame boundaries."""

import argparse

import numpy as np
import pytest

from mlx_indextts.audio import time_stretch_wsola
from mlx_indextts.cli import _parse_speed


@pytest.mark.parametrize("rate", [0, -1, 0.49, 2.01, float("inf"), float("nan")])
def test_invalid_speed_is_rejected(rate):
    with pytest.raises(ValueError, match="speed"):
        time_stretch_wsola(np.ones(1024), rate)
    with pytest.raises(argparse.ArgumentTypeError, match="speed"):
        _parse_speed(str(rate))


def test_short_utterance_keeps_its_samples():
    audio = np.ones(720, dtype=np.float32)
    np.testing.assert_array_equal(time_stretch_wsola(audio, 1.5), audio)


@pytest.mark.parametrize("speed", [0.5, 1.5, 2.0])
def test_stretch_keeps_both_endpoints_and_requested_length(speed):
    audio = np.linspace(0.25, 0.75, 2400, dtype=np.float32)
    result = time_stretch_wsola(audio, speed)
    assert len(result) == round(len(audio) / speed)
    np.testing.assert_allclose(result[[0, -1]], audio[[0, -1]])
    assert np.all(result > 0)
