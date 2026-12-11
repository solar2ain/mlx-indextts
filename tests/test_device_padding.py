import mlx.core as mx
import numpy as np
import pytest

from mlx_indextts.models.s2mel.wavenet import _pad1d


@pytest.mark.parametrize("length", [1, 2, 17])
@pytest.mark.parametrize("left,right", [(0, 1), (3, 4), (19, 32)])
def test_device_padding_matches_numpy(length, left, right):
    audio = np.arange(2 * length, dtype=np.float16).reshape(1, length, 2)
    pad = ((0, 0), (left, right), (0, 0))
    x = mx.array(audio)
    np.testing.assert_array_equal(np.asarray(mx.pad(x, pad, mode="edge")), np.pad(audio, pad, mode="edge"))
    np.testing.assert_array_equal(np.asarray(_pad1d(x, left, right)), np.pad(audio, pad, mode="reflect"))
