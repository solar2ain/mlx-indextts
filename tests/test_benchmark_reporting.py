from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark as bench


@pytest.mark.parametrize("line", [
    "Generated 1.50s audio in 3.00s (RTF: 2.000)",
    "IndexTTS 2.5 generated 1.50s in 3.00s (RTF 2.000, language=zh)",
])
def test_bench_parses_legacy_and_v25_rtf(line):
    result = bench.TestResult("model", "output.wav")
    bench.parse_mlx_output(f"IndexTTS 2.5 loaded in 1.25s\n{line}\nPeak memory: 1234.5 MiB", result)
    assert result.load_time == 1.25
    assert result.peak_memory_mb == 1234.5
    assert (result.audio_duration, result.total_time, result.rtf) == (1.5, 3.0, 2.0)


def test_bench_labels_prequantized_weights_and_passes_controls(tmp_path, monkeypatch):
    (tmp_path / "model_manifest.json").write_text('{"quantization": {"bits": 8}}')
    output = str(tmp_path / "test.wav")

    def fake_cli(command, **kwargs):
        assert command[1:4] == ["-m", "mlx_indextts.cli", "generate"]
        assert "--quantize" not in command
        assert command[command.index("--language") + 1] == "ja"
        assert command[command.index("--max-text-tokens") + 1] == "16"
        Path(output).touch()
        return SimpleNamespace(returncode=0, stdout="IndexTTS 2.5 generated 1.50s in 3.00s (RTF 2.000, language=ja)", stderr="")

    monkeypatch.setattr(bench.subprocess, "run", fake_cli)
    result = bench.run_mlx(
        "こんにちは", output, version="2.5", model_dir=tmp_path, use_speaker_cache=False,
        language="ja", seed=42, max_text_tokens=16,
    )
    assert result.success and result.rtf == 2.0 and result.name == "MLX v2.5 q8"
    assert not bench.run_mlx(
        "こんにちは", output, quantize="4", version="2.5", model_dir=tmp_path,
        use_speaker_cache=False,
    ).success


def test_bench_prepares_v15_reference_and_forwards_padding(tmp_path, monkeypatch):
    reference = tmp_path / "ref.mp3"
    cached = tmp_path / "speaker15.npz"
    output = tmp_path / "test.wav"
    monkeypatch.setattr(bench, "REF_AUDIO", reference)

    def prepare(path, model_dir, version):
        assert (path, model_dir, version) == (reference, tmp_path, "1.5")
        return cached

    def run(command, **kwargs):
        assert command[command.index("-r") + 1] == str(cached)
        assert command[command.index("--padding") + 1] == "numpy"
        output.touch()
        return SimpleNamespace(returncode=0, stdout="Generated 1.50s audio in 3.00s (RTF: 2.000)", stderr="")

    monkeypatch.setattr(bench, "ensure_speaker_cache", prepare)
    monkeypatch.setattr(bench.subprocess, "run", run)
    assert bench.run_mlx("Hello", str(output), version="1.5", model_dir=tmp_path, padding="numpy").success


def test_quantization_summary_reports_memory_and_speedup(capsys):
    results = [
        bench.TestResult("MLX v2.0", "full.wav", success=True, total_time=3),
        bench.TestResult("MLX v2.0 q8", "q8.wav", success=True, total_time=2, peak_memory_mb=2048),
    ]
    bench.print_quantize_summary(results)
    output = capsys.readouterr().out
    assert "2048 MiB" in output
    assert "8-bit vs unquantized: 1.50x" in output
