"""Waveform post-processing shared by the IndexTTS versions."""

import numpy as np

from mlx_indextts.generation_options import validate_speed


def time_stretch_wsola(
    audio: np.ndarray,
    rate: float,
    frame_ms: int = 30,
    sample_rate: int = 24000,
) -> np.ndarray:
    """Change playback speed by overlapping similar frames without shifting pitch."""
    validate_speed(rate)
    frame_len = int(sample_rate * frame_ms / 1000)
    if frame_len < 4:
        raise ValueError("WSOLA requires a frame of at least four samples")
    if abs(rate - 1.0) < 1e-3 or len(audio) <= frame_len:
        return audio

    target_len = round(len(audio) / rate)
    frame_len = min(frame_len, target_len // 2)
    if frame_len < 4:
        return audio
    hop = frame_len // 2
    search = hop // 2
    input_end = len(audio) - frame_len
    output_end = target_len - frame_len
    output = np.zeros(target_len, dtype=np.float32)
    norm = np.zeros_like(output)
    window = np.hanning(frame_len).astype(np.float32)

    # Anchor the start and end so short utterances keep their leading and trailing sounds.
    positions = [*range(0, output_end, hop), output_end]
    for position in positions:
        weights = window
        if position == 0:
            source = 0
            weights = window.copy()
            weights[:hop] = 1.0
        elif position == output_end:
            source = input_end
            weights = window.copy()
            weights[hop:] = 1.0
        else:
            expected = min(round(position * rate), input_end)
            lo = max(0, expected - search)
            hi = min(input_end, expected + search)
            reference = output[position:position + hop]
            source = max(
                range(lo, hi + 1),
                key=lambda offset: (
                    np.dot(reference, audio[offset:offset + hop]),
                    -abs(offset - expected),
                ),
            )
        end = position + frame_len
        output[position:end] += audio[source:source + frame_len] * weights
        norm[position:end] += weights

    np.divide(output, norm, out=output, where=norm > 1e-8)
    return output
