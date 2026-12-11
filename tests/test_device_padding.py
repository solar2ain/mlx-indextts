import mlx.core as mx
import numpy as np
import pytest

from mlx_indextts.models.padding import pad_time, use_padding
from mlx_indextts.models.s2mel.wavenet import _pad1d


@pytest.mark.parametrize("backend", ["mlx", "numpy"])
@pytest.mark.parametrize("length", [1, 2, 17])
@pytest.mark.parametrize("left,right", [(0, 1), (3, 4), (19, 32)])
def test_padding_backend_matches_numpy(backend, length, left, right):
    audio = np.arange(2 * length, dtype=np.float16).reshape(1, length, 2)
    pad = ((0, 0), (left, right), (0, 0))
    x = mx.array(audio)
    with use_padding(backend):
        edge = pad_time(x, left, right, axis=1, mode="edge")
        reflect = _pad1d(x, left, right)
    assert edge.dtype == reflect.dtype == x.dtype
    np.testing.assert_array_equal(np.asarray(edge), np.pad(audio, pad, mode="edge"))
    np.testing.assert_array_equal(np.asarray(reflect), np.pad(audio, pad, mode="reflect"))
