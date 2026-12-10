"""MLX-IndexTTS: IndexTTS for Apple Silicon using MLX."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlx_indextts.generate import IndexTTS

__version__ = "0.1.0"
__all__ = ["IndexTTS"]


def __getattr__(name: str):
    if name == "IndexTTS":
        from mlx_indextts.generate import IndexTTS

        return IndexTTS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
