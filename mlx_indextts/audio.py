"""Waveform post-processing shared by the IndexTTS versions."""

from collections.abc import Callable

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


def pcm16_v15(waveform: np.ndarray) -> np.ndarray:
    """Use the original IndexTTS 1.5 scaling for playback and file output."""
    return (waveform * 32767).astype(np.int16)


class LiveAudio:
    """Emit joined chunks and retain the same samples for the output file."""

    def __init__(
        self,
        on_audio: Callable[[np.ndarray], None],
        sample_rate: int,
        pause_ms: int,
        overlap_ms: int,
        speed: float = 1.0,
    ) -> None:
        self.on_audio = on_audio
        self.sample_rate = sample_rate
        self.speed = speed
        self.pause_samples = max(0, int(sample_rate * pause_ms / 1000))
        self.overlap = 0 if self.pause_samples else max(0, int(sample_rate * overlap_ms / 1000))
        self.tail = np.empty(0, dtype=np.float32)
        self.parts: list[np.ndarray] = []

    def _emit(self, waveform: np.ndarray) -> None:
        if waveform.size:
            self.parts.append(waveform)
            self.on_audio(waveform)

    def add(self, waveform: np.ndarray) -> None:
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if not waveform.size:
            return
        if self.speed != 1.0:
            waveform = time_stretch_wsola(waveform, self.speed, sample_rate=self.sample_rate)
        if self.pause_samples and self.parts:
            waveform = np.concatenate((np.zeros(self.pause_samples, dtype=np.float32), waveform))
        if self.tail.size:
            if self.tail.size == self.overlap and waveform.size >= self.overlap:
                fade = np.linspace(0.0, 1.0, self.overlap, dtype=np.float32)
                mixed = self.tail * (1.0 - fade) + waveform[:self.overlap] * fade
                waveform = np.concatenate((mixed, waveform[self.overlap:]))
            else:
                waveform = np.concatenate((self.tail, waveform))
        if self.overlap:
            self.tail = waveform[-self.overlap:]
            waveform = waveform[:-self.overlap]
        self._emit(waveform)

    def finish(self) -> np.ndarray:
        self._emit(self.tail)
        if not self.parts:
            raise RuntimeError("No audio generated")
        return np.concatenate(self.parts)
