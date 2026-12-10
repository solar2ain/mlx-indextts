"""Auxiliary weights can be resolved without network access."""

import pytest

from mlx_indextts.model_assets import resolve_model_asset, resolve_w2v_bert


@pytest.mark.parametrize("use_env", [False, True])
def test_local_model_asset(tmp_path, monkeypatch, use_env):
    monkeypatch.delenv("INDEXTTS_HF_CACHE", raising=False)
    cache = tmp_path / "cache" if use_env else tmp_path / "hf_cache"
    if use_env:
        monkeypatch.setenv("INDEXTTS_HF_CACHE", str(cache))

    asset = cache / "funasr" / "campplus" / "campplus_cn_common.bin"
    asset.parent.mkdir(parents=True)
    asset.touch()
    assert resolve_model_asset("funasr/campplus", asset.name, tmp_path) == str(asset)

    w2v_dir = cache / "facebook" / "w2v-bert-2.0"
    w2v_dir.mkdir(parents=True)
    (w2v_dir / "config.json").touch()
    assert resolve_w2v_bert(tmp_path) == str(w2v_dir)
