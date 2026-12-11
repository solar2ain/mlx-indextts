"""Exercise the CLI's 2.5 dispatch without loading multi-gigabyte weights."""

import json
import sys
from types import ModuleType, SimpleNamespace

from mlx_indextts import cli
from mlx_indextts.model_version import V25_SOURCE_FILES, V25_TEXT_VOCAB_SIZE


def test_generate_and_speaker_dispatch_to_v25(tmp_path, monkeypatch):
    (tmp_path / "model_manifest.json").write_text(json.dumps({"model_version": "2.5"}))
    reference = tmp_path / "reference.wav"
    reference.touch()
    calls = []

    class Engine:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def generate(self, **kwargs):
            calls.append(kwargs)

        def save_speaker(self, reference, output):
            calls.append((reference, output))

    monkeypatch.setitem(sys.modules, "mlx_indextts.generate_v25", SimpleNamespace(IndexTTSv25=Engine))
    common = ["-m", str(tmp_path), "-r", str(reference), "-o", "output.wav"]
    monkeypatch.setattr(sys, "argv", ["mlx-indextts", "generate", *common, "-t", "Hola", "--language", "es"])
    cli.main()
    assert calls[0]["model_dir"] == str(tmp_path)
    assert calls[1]["language"] == "es"
    assert calls[1]["max_mel_tokens"] == 1500

    monkeypatch.setattr(sys, "argv", ["mlx-indextts", "speaker", *common])
    cli.main()
    assert calls[-1] == (str(reference), "output.wav")


def test_convert_dispatch_prefers_v25_codec(tmp_path, monkeypatch):
    for filename in V25_SOURCE_FILES:
        (tmp_path / filename).touch()
    (tmp_path / "config.yaml").write_text(f"gpt:\n  number_text_tokens: {V25_TEXT_VOCAB_SIZE}\n")
    calls = []
    converter = ModuleType("mlx_indextts.convert_v25")
    converter.INDEXTTS_V25_SOURCE_REVISION = "pinned"
    converter.convert_model_v25 = lambda *args, **kwargs: calls.append((args, kwargs))
    monkeypatch.setitem(sys.modules, converter.__name__, converter)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mlx-indextts", "convert", "--model-dir", str(tmp_path), "-o", "converted", "-q", "8"],
    )
    cli.main()
    assert calls == [
        ((tmp_path, "converted"), {
            "dtype": "float16", "quantize_bits": 8, "group_size": 64,
            "source_revision": "pinned", "resume": True, "force": False,
        }),
    ]
