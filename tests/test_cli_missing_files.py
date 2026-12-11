import pytest

from mlx_indextts import cli
from mlx_indextts.model_version import V25_TOKENIZER


@pytest.mark.parametrize(("markers", "missing"), [
    ({"config.yaml": "{}\n", "bpe.model": ""}, "gpt.pth"),
    ({"config.yaml": "dataset:\n  bpe_model: bpe.model\ns2mel_checkpoint: s2mel.pth\n",
      "gpt.pth": "", "bpe.model": "", "wav2vec2bert_stats.pt": ""}, "s2mel.pth"),
    ({V25_TOKENIZER: ""}, "codec.pth"),
])
def test_convert_reports_missing_checkpoint_before_creating_output(tmp_path, capsys, markers, missing):
    for name, data in markers.items():
        (tmp_path / name).write_text(data)
    output = tmp_path / "converted"
    with pytest.raises(SystemExit) as exc:
        cli.main(["convert", "--model-dir", str(tmp_path), "-o", str(output)])
    assert exc.value.code == 1
    messages = capsys.readouterr()
    assert missing in messages.err and "Traceback" not in messages.err
    assert "Conversion complete" not in messages.out
    assert not output.exists()


def test_generate_reports_missing_reference_before_loading_model(tmp_path, capsys):
    def load_model(*args):
        pytest.fail("A missing reference should fail before loading a model")

    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", "-m", str(tmp_path), "-t", "Test", "-r", str(tmp_path / "missing.wav"),
                  "--quiet"], load_model=load_model)
    assert exc.value.code == 1
    assert "Reference audio or speaker cache not found" in capsys.readouterr().err
