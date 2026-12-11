from mlx_indextts.performance import BYTES_PER_GB, DEFAULT_CACHE_CAP_GB, configure_mlx_runtime


def test_configure_bounds_reusable_cache_even_with_default_memory_guideline(monkeypatch):
    import mlx.core as mx

    from mlx_indextts import performance

    monkeypatch.setattr(performance, "_system_memory_bytes", lambda: 32 * BYTES_PER_GB)
    for name in ("MLX_INDEXTTS", "MLX_TTS", "MLX"):
        monkeypatch.delenv(f"{name}_MEMORY_LIMIT_GB", raising=False)
        monkeypatch.delenv(f"{name}_CACHE_LIMIT_GB", raising=False)
    applied = []
    monkeypatch.setattr(mx, "set_cache_limit", applied.append)

    assert configure_mlx_runtime().memory_limit_gb is None
    monkeypatch.setenv("MLX_INDEXTTS_CACHE_LIMIT_GB", "1.5")
    configure_mlx_runtime()
    configure_mlx_runtime(cache_limit_gb=0)

    assert applied == [int(DEFAULT_CACHE_CAP_GB * BYTES_PER_GB), int(1.5 * BYTES_PER_GB), 0]
