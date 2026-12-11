"""Choose device or host padding without changing the model or padding values."""

from contextlib import contextmanager
from contextvars import ContextVar

import mlx.core as mx
import numpy as np

from mlx_indextts.generation_options import PADDING_MODES

_mode = ContextVar("indextts_padding", default=PADDING_MODES[0])


@contextmanager
def use_padding(mode: str):
    """Choose the padding backend for the current synthesis call."""
    if mode not in PADDING_MODES:
        raise ValueError(f"Unknown padding backend {mode!r}; choose from {PADDING_MODES}")
    token = _mode.set(mode)
    try:
        yield
    finally:
        _mode.reset(token)


def pad_time(x: mx.array, left: int, right: int, *, axis: int, mode: str) -> mx.array:
    """Pad the time axis of an audio tensor with edge or reflection values."""
    if left == right == 0:
        return x

    widths = [(0, 0)] * x.ndim
    widths[axis] = (left, right)
    if _mode.get() == "numpy":
        # NumPy has no native bfloat16 representation in MLX's array bridge.
        host = np.array(x.astype(mx.float32) if x.dtype == mx.bfloat16 else x)
        return mx.array(np.pad(host, widths, mode=mode), dtype=x.dtype)
    if mode == "edge" or x.shape[axis] < 2:
        return mx.pad(x, widths, mode="edge")

    length = x.shape[axis]
    # Fold indices at both ends, even when padding spans multiple reflections.
    period = 2 * (length - 1)
    indices = mx.arange(-left, length + right) % period
    return mx.take(x, mx.minimum(indices, period - indices), axis=axis)
