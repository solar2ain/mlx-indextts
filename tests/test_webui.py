"""Check that the browser forwards options and manages only its own speaker caches."""

import json
import subprocess
import sys
import time

import pytest

from mlx_indextts.webui import Model, WebUI, discover_samples
from mlx_indextts.webui_options import arguments, emotion_arguments


def test_advanced_flags_follow_model_version():
    settings = {
        "top-p": 0.78, "temperature": 0.7, "top-k": 24, "max-tokens": 900,
        "cfg-rate": 0.65, "language": "zh", "duration-factor": 1.1,
        "memory-limit": 12, "cache-limit": 0, "logs": "quiet", "quantize": "8", "padding": "numpy",
    }
    v15 = arguments(settings, "1.5")
    assert v15[:2] == ["--max-tokens", "900"]
    assert "--top-p" in v15 and "--quiet" in v15
    assert v15[v15.index("--padding") + 1] == "numpy"
    assert v15[v15.index("--cache-limit") + 1] == "0"
    assert "--cfg-rate" not in v15 and "--language" not in v15
    v25 = arguments(settings, "2.5")
    assert "--cfg-rate" in v25 and "--language" in v25
    assert arguments(settings, "2.5", speaker=True) == ["--memory-limit", "12", "--cache-limit", "0"]
    assert emotion_arguments("mix", {"weights": {"calm": .8, "happy": .2}}, "2.5") == [
        "--emotion=happy:0.2,calm:0.8",
    ]
    with pytest.raises(ValueError, match="Top-p"):
        arguments({"top-p": 1.2}, "2.0")
    with pytest.raises(ValueError, match="缓存上限"):
        arguments({"cache-limit": -1}, "2.0")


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


def test_ignored_reference_names_only_hide_local_audio(tmp_path):
    (tmp_path / ".webui-ignore").write_text("hide-me\nvoice_01\n")
    (tmp_path / "hide-me.wav").touch()
    (tmp_path / "keep-me.wav").touch()
    samples = discover_samples(tmp_path).values()
    assert {sample.name for sample in samples if sample.local} == {"keep-me"}
    assert any(sample.name == "Voice 01" and not sample.local for sample in samples)


@pytest.mark.parametrize("resident", [False, True])
def test_stop_job_reaps_worker_and_preserves_saved_audio(tmp_path, monkeypatch, resident):
    app = WebUI(tmp_path / "models", tmp_path / "outputs")
    app.models["2.5"] = Model(tmp_path, "2.5", None, None)

    def launch(command, job, keep_model):
        script = (
            "from pathlib import Path; import sys, time; "
            "Path(sys.argv[1]).write_bytes(b'saved audio'); "
            "print('Audio saved to ' + sys.argv[1], flush=True); time.sleep(60)"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", script, str(job.output)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )
        if keep_model:
            app.resident = process
            app.resident_model = job.model
        return process

    def wait_for(predicate):
        deadline = time.monotonic() + 3
        while not predicate() and time.monotonic() < deadline:
            time.sleep(.01)
        assert predicate()

    monkeypatch.setattr(app, "launch", launch)
    job = app.start({
        "model": "2.5", "action": "generate", "text": "测试", "resident": resident,
        "reference": {"kind": "sample", "id": "girl"},
    })
    process = job.process
    try:
        wait_for(lambda: job.output_ready)
    finally:
        app.stop_job(job.id)
    wait_for(lambda: job.status == "cancelled")
    assert process.poll() is not None
    assert job.output.read_bytes() == b"saved audio"
    assert app.resident is None and app.resident_model is None and not app.active()
    app.stop_job(job.id)
