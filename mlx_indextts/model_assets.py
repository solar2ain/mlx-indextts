"""Resolve auxiliary model weights from a local bundle or Hugging Face."""

import os
from pathlib import Path


def local_model_asset(repo_id: str, filename: str, model_dir: Path | None) -> Path | None:
    """Locate an auxiliary file in a Hugging Face repository-shaped directory."""
    roots = []
    if cache := os.environ.get("INDEXTTS_HF_CACHE"):
        roots.append(Path(cache).expanduser())
    if model_dir is not None:
        roots.append(model_dir / "hf_cache")
    for root in roots:
        candidate = root / repo_id / filename
        if candidate.is_file():
            return candidate
    return None


def resolve_model_asset(
    repo_id: str,
    filename: str,
    model_dir: Path | None = None,
    *,
    revision: str | None = None,
) -> str:
    """Use a local bundle or fall back to the standard Hub cache and downloader."""
    if local := local_model_asset(repo_id, filename, model_dir):
        return str(local)
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id, filename=filename, revision=revision, local_files_only=True)
    except FileNotFoundError:
        try:
            return hf_hub_download(repo_id, filename=filename, revision=revision)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Missing model asset {repo_id}/{filename}; provide it in INDEXTTS_HF_CACHE or allow Hugging Face downloads."
            ) from exc


def resolve_w2v_bert(model_dir: Path) -> str:
    """A bundled W2V-BERT directory supplies both the model and feature extractor."""
    config = local_model_asset("facebook/w2v-bert-2.0", "config.json", model_dir)
    return str(config.parent) if config else "facebook/w2v-bert-2.0"
