"""Tests for IndexTTS 2.5 runtime contracts that do not need model weights."""

import numpy as np
import pytest


def test_normalize_emotion_input_accepts_ordered_vector():
    from mlx_indextts.generate_v25 import normalize_emotion_input

    weights = normalize_emotion_input([1.0, 0.2, 0, 0, 0, 0, 0, 0.1])

    assert weights == {
        "happy": 1.0,
        "angry": 0.2,
        "sad": 0.0,
        "afraid": 0.0,
        "disgusted": 0.0,
        "melancholic": 0.0,
        "surprised": 0.0,
        "calm": 0.1,
    }


def test_normalize_emotion_input_rejects_wrong_vector_length():
    from mlx_indextts.generate_v25 import normalize_emotion_input

    with pytest.raises(ValueError, match="eight"):
        normalize_emotion_input([1.0, 0.0])


@pytest.mark.parametrize(
    "values",
    [
        {"emotion_reference_audio": "emo.wav", "emotion": "happy"},
        {"emotion_reference_audio": "emo.wav", "use_emo_text": True},
        {"emotion": "happy", "use_emo_text": True},
    ],
)
def test_emotion_sources_are_mutually_exclusive(values):
    from mlx_indextts.generate_v25 import validate_emotion_sources

    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_emotion_sources(**values)


def test_stream_chunk_reports_segment_completion():
    from mlx_indextts.generate_v25 import StreamChunk

    chunk = StreamChunk(
        audio=np.zeros(12, dtype=np.float32),
        sample_rate=22050,
        segment_index=1,
        segment_count=2,
        completed=False,
        resolved_language="ja",
    )

    assert chunk.audio.dtype == np.float32
    assert chunk.segment_index == 1
    assert chunk.segment_count == 2
    assert not chunk.completed
    assert chunk.resolved_language == "ja"


def test_runtime_class_is_separate_from_v20():
    from mlx_indextts.generate_v2 import IndexTTSv2
    from mlx_indextts.generate_v25 import IndexTTSv25

    assert issubclass(IndexTTSv25, IndexTTSv2)
    assert IndexTTSv25 is not IndexTTSv2


def test_resample_sequence_nearest_matches_codec_rate_change():
    import mlx.core as mx
    from mlx_indextts.generate_v25 import _resample_sequence_nearest

    values = mx.array([[[1.0], [2.0], [3.0]]])
    result = _resample_sequence_nearest(values, target_length=6)
    mx.eval(result)

    np.testing.assert_array_equal(
        np.asarray(result).reshape(-1),
        [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
    )


def test_segment_stream_marks_only_final_chunk_complete():
    from types import SimpleNamespace

    import mlx.core as mx
    import torch

    from mlx_indextts.generate_v25 import IndexTTSv25

    runtime = IndexTTSv25.__new__(IndexTTSv25)
    runtime.model_revision = "revision"
    runtime.last_generation_info = {}
    runtime.text_frontend = SimpleNamespace(
        prepare=lambda *args, **kwargs: SimpleNamespace(
            language="en",
            language_id=0,
            language_ambiguous=True,
            token_ids=((10, 1), (11, 1)),
        )
    )
    runtime.gpt = SimpleNamespace(
        max_mel_tokens=1815,
        text_pos_embedding=SimpleNamespace(
            emb=SimpleNamespace(weight=mx.zeros((602, 4)))
        ),
        prepare_conditioning_latents=lambda *args, **kwargs: mx.zeros((1, 3, 4)),
    )
    reference = {"style": torch.zeros((1, 192))}
    features = {
        "style": mx.zeros((1, 192)),
        "emotion_vec": mx.zeros((1, 4)),
        "prompt_condition": mx.zeros((1, 2, 4)),
        "ref_mel": mx.zeros((1, 80, 2)),
    }
    runtime._process_reference_audio = lambda path: reference
    runtime._mlx_reference_features = lambda value: features
    runtime._emotion_vector = lambda **kwargs: (mx.zeros((1, 4)), "speaker_reference")
    runtime._generate_semantic_codes = lambda *args, **kwargs: [7, 8]
    runtime._synthesize_segment = lambda **kwargs: np.full(
        5,
        int(kwargs["text_tokens"][0, 0].item()),
        dtype=np.float32,
    )

    chunks = list(
        runtime.stream(
            "two segments",
            "speaker.npz",
            language="en",
            interval_silence=0,
            max_mel_tokens=2,
            diffusion_steps=1,
        )
    )

    assert [chunk.segment_index for chunk in chunks] == [0, 1]
    assert [chunk.completed for chunk in chunks] == [False, True]
    assert all(chunk.segment_count == 2 for chunk in chunks)
    assert runtime.last_generation_info["language_ambiguous"] is True


@pytest.mark.parametrize("version", ["2.0", "2.5"])
def test_generation_rejects_over_budget_before_preparing_reference(version):
    from types import SimpleNamespace

    from mlx_indextts.generate_v2 import IndexTTSv2
    from mlx_indextts.generate_v25 import IndexTTSv25

    engine_type = IndexTTSv2 if version == "2.0" else IndexTTSv25
    engine = engine_type.__new__(engine_type)
    engine.gpt = SimpleNamespace(max_mel_tokens=12)
    with pytest.raises(ValueError, match="max_mel_tokens must be between 1 and 12"):
        engine.generate("你好", "unavailable.wav", max_mel_tokens=13)


def test_length_regulator_receives_float32_codec_features():
    from types import SimpleNamespace

    import mlx.core as mx

    from mlx_indextts.generate_v25 import IndexTTSv25

    runtime = IndexTTSv25.__new__(IndexTTSv25)
    runtime.use_gpt_latent = False
    runtime.semantic_codec_mlx = SimpleNamespace(
        decode=lambda codes: mx.zeros((1, 4, 2), dtype=mx.float16),
    )

    def length_regulator(semantic, lengths, **kwargs):
        assert semantic.dtype == mx.float32
        return mx.zeros((1, lengths.item(), 2)), None, None, None, None

    runtime.s2mel_mlx = SimpleNamespace(
        length_regulator=length_regulator,
        cfm=SimpleNamespace(inference=lambda mu, **kwargs: mx.zeros((1, 80, mu.shape[1]))),
    )
    runtime.bigvgan_mlx = lambda mel: mx.zeros((1, 1, mel.shape[-1] * 256))
    audio = runtime._synthesize_segment(
        text_tokens=mx.array([[10]]), codes=[1, 2], conditioning=mx.zeros((1, 3, 4)),
        prompt_condition=mx.zeros((1, 2, 2)), ref_mel=mx.zeros((1, 80, 2)), style=mx.zeros((1, 192)),
        diffusion_steps=1, cfg_rate=0.7, duration_factor=1.0,
    )
    assert audio.shape == (6 * 256,)


def test_cached_decoder_uses_official_mel_positions():
    from types import SimpleNamespace

    import mlx.core as mx

    from mlx_indextts.generate_v25 import IndexTTSv25

    positions = []
    tokens = iter((7, 8, 2))

    def positional_embedding(index):
        positions.append(index)
        return mx.zeros((1, 1, 4))

    runtime = IndexTTSv25.__new__(IndexTTSv25)
    runtime.gpt = SimpleNamespace(
        start_mel_token=1,
        stop_mel_token=2,
        prepare_inputs=lambda *args, **kwargs: (mx.zeros((1, 3, 4)), mx.ones((1, 3), dtype=mx.int32)),
        mel_embedding=lambda ids: mx.zeros((*ids.shape, 4)),
        mel_pos_embedding=SimpleNamespace(get_fixed_embedding=positional_embedding),
        generate_step=lambda *args, **kwargs: (mx.array([next(tokens)]), None, []),
    )

    assert runtime._generate_semantic_codes(
        mx.zeros((1, 3, 4)), mx.array([[42]]), 0,
        max_mel_tokens=4, temperature=0, top_p=.8, top_k=30, repetition_penalty=10,
    ) == [7, 8]
    assert positions == [0, 2, 3]
