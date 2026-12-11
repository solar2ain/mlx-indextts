"""Check segment delivery and CLI playback without using physical speakers."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_indextts import cli
from mlx_indextts.audio import LiveAudio
from mlx_indextts import playback


@pytest.mark.parametrize("pause", [0, 200])
def test_emits_before_second_segment_and_saves_same_samples(pause):
    chunks = []
    joiner = LiveAudio(chunks.append, 1000, pause, 2)
    joiner.add(np.ones(5))
    assert chunks[0].size == (5 if pause else 3)
    joiner.add(np.full(5, 0.5))
    audio = joiner.finish()
    np.testing.assert_array_equal(audio, np.concatenate(chunks))
    if pause:
        assert len(audio) == 210
        np.testing.assert_array_equal(audio[5:205], np.zeros(200))
    else:
        np.testing.assert_array_equal(audio, [1, 1, 1, 1, 0.5, 0.5, 0.5, 0.5])


def test_play_consumes_chunks_during_generation(tmp_path, monkeypatch, capsys):
    (tmp_path / "model_manifest.json").write_text(json.dumps({"model_version": "2.5"}))
    events = []

    class Engine:
        def __init__(self, **kwargs):
            kwargs["load_progress"]("Loading GPT")

        def generate(self, on_audio, progress, **kwargs):
            progress("Generating segment 1/2")
            on_audio(np.ones(10))
            assert events == ["play", "chunk"]
            events.append("synthesize next segment")

    class Player:
        def __init__(self, rate):
            assert rate == 22050

        def __enter__(self):
            events.append("play")
            return self

        def submit(self, chunk):
            events.append("chunk")

        def __exit__(self, *args):
            events.append("finish")

    monkeypatch.setitem(sys.modules, "mlx_indextts.generate_v25", SimpleNamespace(IndexTTSv25=Engine))
    monkeypatch.setattr(playback, "SegmentPlayer", Player)
    monkeypatch.setattr(sys, "argv", [
        "mlx-indextts", "generate", "-m", str(tmp_path), "-r", "voice.wav", "-t", "Hi", "--play",
    ])
    cli.main()
    assert events == ["play", "chunk", "synthesize next segment", "finish"]
    stdout = capsys.readouterr().out
    for message in ("Loading GPT", "loaded in", "Generating segment 1/2", "Audio saved"):
        assert message in stdout


def test_quiet_suppresses_phase_and_model_messages(tmp_path, monkeypatch, capsys):
    (tmp_path / "model_manifest.json").write_text(json.dumps({"model_version": "2.5"}))

    class Engine:
        def __init__(self, **kwargs):
            print("backend load")

        def generate(self, on_audio, progress, **kwargs):
            assert on_audio is None and progress is None
            print("backend debug")

    monkeypatch.setitem(sys.modules, "mlx_indextts.generate_v25", SimpleNamespace(IndexTTSv25=Engine))
    monkeypatch.setattr(sys, "argv", [
        "mlx-indextts", "generate", "-m", str(tmp_path), "-r", "voice.wav", "-t", "Hi", "--quiet",
    ])
    cli.main()
    assert capsys.readouterr().out == ""


def test_v15_saves_the_same_pcm_it_submits(tmp_path, monkeypatch):
    import soundfile as sf

    from mlx_indextts.generate import IndexTTS

    events = []
    output = tmp_path / "output.wav"
    waveform = np.array([-0.99, -0.1, 0, 0.1, 0.99], dtype=np.float32)

    class Engine:
        sample_rate = 24000
        save_audio = IndexTTS.save_audio

        @classmethod
        def load_model(cls, *args, **kwargs):
            return cls()

        def generate(self, on_audio, **kwargs):
            on_audio(waveform[:2])
            on_audio(waveform[2:])
            return waveform

    class Player:
        def __init__(self, rate):
            assert rate == Engine.sample_rate

        def __enter__(self):
            return self

        def submit(self, chunk):
            events.append(chunk)

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(cli, "detect_mlx_version", lambda model: "1.5")
    monkeypatch.setattr("mlx_indextts.generate.IndexTTS", Engine)
    monkeypatch.setattr(playback, "SegmentPlayer", Player)
    monkeypatch.setattr(sys, "argv", [
        "mlx-indextts", "generate", "-m", str(tmp_path), "-r", "voice.wav", "-t", "Hi",
        "-o", str(output), "--play",
    ])
    cli.main()
    saved, _ = sf.read(output, dtype="int16")
    assert all(chunk.dtype == np.int16 for chunk in events)
    np.testing.assert_array_equal(saved, np.concatenate(events))
