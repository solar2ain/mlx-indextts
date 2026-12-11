"""MLX-IndexTTS: IndexTTS for Apple Silicon using MLX."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlx_indextts.generate import IndexTTS
    from mlx_indextts.generate_v25 import IndexTTSv25

__version__ = "0.2.0rc1"
__all__ = ["IndexTTS", "IndexTTSv25"]


def __getattr__(name: str):
    if name == "IndexTTS":
        from mlx_indextts.generate import IndexTTS

        return IndexTTS
    if name == "IndexTTSv25":
        from mlx_indextts.generate_v25 import IndexTTSv25

        return IndexTTSv25
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
