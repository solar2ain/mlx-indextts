"""Options shared by the CLI and synthesis engines."""

PADDING_MODES = ("mlx", "numpy")


def validate_speed(speed: float) -> float:
    """Return a supported playback speed, including rejection of non-finite values."""
    if not 0.5 <= speed <= 2.0:
        raise ValueError("speed must be between 0.5 and 2.0")
    return speed


def validate_token_limits(max_mel_tokens: int, max_text_tokens: int, mel_capacity: int) -> None:
    """Validate user budgets against the model's configured acoustic limit."""
    if not 1 <= max_mel_tokens <= mel_capacity:
        raise ValueError(f"max_mel_tokens must be between 1 and {mel_capacity}")
    if max_text_tokens < 1:
        raise ValueError("max_text_tokens_per_segment must be positive")
