"""Validation shared by the CLI and synthesis engines."""


def validate_speed(speed: float) -> float:
    """Return a supported playback speed, including rejection of non-finite values."""
    if not 0.5 <= speed <= 2.0:
        raise ValueError("speed must be between 0.5 and 2.0")
    return speed
