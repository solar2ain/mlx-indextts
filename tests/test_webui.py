"""Check that the browser forwards options and manages only its own speaker caches."""

import json

import pytest

from mlx_indextts.webui import Model, WebUI
from mlx_indextts.webui_options import arguments, emotion_arguments


def test_advanced_flags_follow_model_version():
    settings = {
        "top-p": 0.78, "temperature": 0.7, "top-k": 24, "max-tokens": 900,
        "cfg-rate": 0.65, "language": "zh", "duration-factor": 1.1,
        "memory-limit": 12, "logs": "quiet", "quantize": "8", "padding": "numpy",
    }
    v15 = arguments(settings, "1.5")
    assert v15[:2] == ["--max-tokens", "900"]
    assert "--top-p" in v15 and "--quiet" in v15
    assert v15[v15.index("--padding") + 1] == "numpy"
    assert "--cfg-rate" not in v15 and "--language" not in v15
    v25 = arguments(settings, "2.5")
    assert "--cfg-rate" in v25 and "--language" in v25
    assert arguments(settings, "2.5", speaker=True) == ["--memory-limit", "12"]
    assert emotion_arguments("mix", {"weights": {"calm": .8, "happy": .2}}, "2.5") == [
        "--emotion=happy:0.2,calm:0.8",
    ]
    with pytest.raises(ValueError, match="Top-p"):
        arguments({"top-p": 1.2}, "2.0")


def test_local_cache_deletion_persists_and_is_scoped(tmp_path):
    out = tmp_path / "outputs"
    identifier = "a" * 32
    cache_dir = out / identifier
    cache_dir.mkdir(parents=True)
    cache = cache_dir / "speaker.npz"
    cache.write_bytes(b"speaker")
    cache.with_suffix(".json").write_text(json.dumps({"name": "example", "model": "2.5"}))
    wav = cache_dir / "speech.wav"
    wav.write_bytes(b"audio")
    references = tmp_path / "references"
    references.mkdir()
    original = references / "local.wav"
    original.write_bytes(b"reference")

    app = WebUI(tmp_path / "models", out, references)
    app.models["2.5"] = Model(tmp_path, "2.5", None, None)
    assert app.cache_options() == [{"id": identifier, "name": "example", "model": "2.5"}]
    assert any(sample.path == original and sample.local for sample in app.samples.values())
    app.remove_cache(identifier)
    assert not cache.exists()
    assert wav.read_bytes() == b"audio"
    assert original.read_bytes() == b"reference"
    assert not WebUI(tmp_path / "models", out, references).cache_options()
    with pytest.raises(FileNotFoundError):
        app.remove_cache("../../local")
