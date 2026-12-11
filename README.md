# MLX-IndexTTS

[中文](README.zh-CN.md) ｜ English

IndexTTS for Apple Silicon using MLX. Zero-shot text-to-speech with voice cloning capabilities.

## Features

- Run IndexTTS 1.5, 2.0, and 2.5 on Apple Silicon
- GPU inference benchmarks with separate model loading and synthesis times
- Voice cloning from reference audio
- Emotion control in 2.0 and 2.5
- Five speech languages and model-level duration control in 2.5
- Local WebUI with English and Chinese controls, resident models, and live playback
- Auto-detect model version (1.5/2.0/2.5)

## Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager

## Installation

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and install
git clone https://github.com/solar2ain/mlx-indextts.git
cd mlx-indextts

# IndexTTS 1.5 inference
uv sync

# IndexTTS 1.5 conversion
uv sync --extra convert

# IndexTTS 2.0 inference and conversion (including .npz speaker files)
uv sync --extra v2

# IndexTTS 2.5 inference and conversion
uv sync --extra v25
```

## Quick Start

### 1. Convert Model (auto-detects version)

For 2.5 model download and conversion, see the [IndexTTS 2.5 Quick Start](#indextts-25-quick-start).

```bash
# Convert IndexTTS 1.5
uv run mlx-indextts convert \
    --model-dir /path/to/indexTTS-1.5 \
    -o models/mlx-indexTTS-1.5

# Convert IndexTTS 2.0
uv run mlx-indextts convert \
    --model-dir /path/to/indexTTS-2 \
    -o models/mlx-indexTTS-2.0
```

For offline 2.0 inference and conversion, use an already populated Hugging Face
cache with `HF_HUB_OFFLINE=1`, or put auxiliary weights under `<model-dir>/hf_cache`
or the directory named by `INDEXTTS_HF_CACHE`. Keep the repository and file layout:

- `facebook/w2v-bert-2.0/` with its model, config, and feature extractor
- `amphion/MaskGCT/semantic_codec/model.safetensors`
- `funasr/campplus/campplus_cn_common.bin`
- `nvidia/bigvgan_v2_22khz_80band_256x/bigvgan_generator.pt` for conversion

An existing 2.0 speaker `.npz` skips the auxiliary reference-audio models.

### 2. Generate Speech (auto-detects version)

The examples use the bundled reference `mlx_indextts/webui_static/samples/voice_01.wav`. Set `-r`
to the path of your own reference recording.

```bash
# v1.5
uv run mlx-indextts generate \
    -m models/mlx-indexTTS-1.5 \
    -r "mlx_indextts/webui_static/samples/voice_01.wav" \
    -t "Hello. This is a speech synthesis test." \
    -o output.wav

# v2.0
uv run mlx-indextts generate \
    -m models/mlx-indexTTS-2.0 \
    -r "mlx_indextts/webui_static/samples/voice_01.wav" \
    -t "Hello. This is a speech synthesis test." \
    -o output.wav

# v2.0 with calm delivery
uv run mlx-indextts generate \
    -m models/mlx-indexTTS-2.0 \
    -r "mlx_indextts/webui_static/samples/voice_01.wav" \
    -t "When the wind stopped, the river grew quiet." \
    -o output.wav \
    --emotion calm --emo-alpha 0.65
```

### 3. Pre-compute Speaker (Faster Inference)

Pre-compute speaker conditioning to skip audio preprocessing on subsequent generations.

```bash
# v1.5
uv run mlx-indextts speaker \
    -m models/mlx-indexTTS-1.5 \
    -r "mlx_indextts/webui_static/samples/voice_01.wav" \
    -o speaker_v15.npz

# v2.0
uv run mlx-indextts speaker \
    -m models/mlx-indexTTS-2.0 \
    -r "mlx_indextts/webui_static/samples/voice_01.wav" \
    -o speaker_v20.npz

# Use pre-computed speaker (much faster loading)
uv run mlx-indextts generate \
    -m models/mlx-indexTTS-2.0 \
    -r speaker_v20.npz \
    -t "Hello, world!" \
    -o output.wav
```

Each model version needs its own speaker cache. IndexTTS 2.5 also checks that the cache matches the model revision.

### Local WebUI

Run from the repository root with your project's inference environment installed.

```bash
.venv/bin/python -m mlx_indextts.cli webui --resident
```

Open [the local speech studio](http://127.0.0.1:7860). You can also turn on
**Keep model loaded** in the browser. The first task loads the model into a worker and
subsequent tasks reuse it when the model, quantization, and load options match.
The **Unload model** button releases that worker and its memory. With resident mode
off, each task runs in its own CLI process.

Use the audio library to search and preview the 33 bundled reference recordings
or browse the audio in `ref_audios/`. The interface follows the browser language by default. Use the language selector to switch to English or Chinese. Set `--references-dir` to point to a
different local audio folder. The default voice is a warm young female voice, with a bundled speaker
NPZ for the matching 1.5, 2.0, and 2.5 checkpoints. Four more bundled voices
have speaker NPZ files for 2.5. You can prepare, download, reuse, and delete
your own NPZ files from **My NPZ files**. These
files stay available after restarting the WebUI and are listed for the model
used to prepare them.

The studio uses the CLI for synthesis and speaker preparation. Open
**Advanced settings** for temperature, Top-p, Top-k, repetition penalty, seed,
segmentation, crossfade, speed, memory limit, GPT quantization, and logs. Models
2.0 and 2.5 support named and mixed emotions, emotion strength, diffusion
steps, and CFG. Model 2.5 also supports language, duration factor, and separate
emotion audio. The playback panel lists the voice used for the current run.
Click or drag across the waveform to seek in the saved audio.
Use **Short example** or **Long example** to fill in a sample manuscript.

The server reads `models/` and writes under `test_outputs/webui/` by default.
The launch flags `--models-dir`, `--output-dir`, and `--port` override
those settings.

### Single-line test commands

Run each command from the repository root. The benchmarks use the same text,
reference, seed, segment limit, and 200 ms interval. The 2.5 checkpoint is
already quantized to 8-bit, and `-q 8` selects 8-bit GPT for the older models.

All MLX versions precompute the speaker once by default in the benchmark.
Model loading and speaker preparation are separate from the synthesis RTF.
Use `--padding mlx` (default) or `--padding numpy` in `generate` or under
**Advanced settings** in the WebUI. MLX keeps padding on the device. NumPy moves
edge and reflection padding to the CPU to reduce peak MLX memory. The
benchmark's `--padding both` keeps the model, NPZ, and seed fixed and reports
each mode's synthesis RTF and peak MLX memory.

All three engines default to a 2 GiB limit for reusable MLX buffers. Use
`--cache-limit 1` in `generate` or `speaker`, or adjust **MLX cache limit** between
1 and 8 GiB below the model selector in the WebUI. Use `--cache-limit 0` to
disable caching from the CLI. Model weights, live
tensors, and reference preprocessing also contribute to process memory.
During a WebUI job, **Stop generation** stops both the worker and live playback.

```bash
# Convert the IndexTTS 2.5 source weights to a separate 8-bit checkpoint
.venv/bin/python -m mlx_indextts.cli convert --model-dir models/IndexTTS-2.5-source -o models/mlx-IndexTTS-2.5-q8-test --quantize 8 --dtype float16

# Segment playback using the two bundled references
.venv/bin/python -m mlx_indextts.cli generate -m models/mlx-IndexTTS-2.5-8bit -r "mlx_indextts/webui_static/samples/voice_02.wav" -t "It rained early this morning. The stone path is still wet. We walk slowly along the river. Birds call in the distance." --language en --seed 42 --emotion calm --duration-factor 1.12 --max-text-tokens 40 --interval-silence 250 --play -o output-voice02.wav
.venv/bin/python -m mlx_indextts.cli generate -m models/mlx-IndexTTS-2.5-8bit -r mlx_indextts/webui_static/samples/voice_01.wav -t "It rained early this morning. The stone path is still wet. We walk slowly along the river. Birds call in the distance." --language en --seed 42 --emotion calm --duration-factor 1.12 --max-text-tokens 40 --interval-silence 250 --play -o output-voice01.wav

# Save and reuse an NPZ speaker cache
.venv/bin/python -m mlx_indextts.cli speaker -m models/mlx-IndexTTS-2.5-8bit -r "mlx_indextts/webui_static/samples/voice_01.wav" -o speaker-v25.npz
.venv/bin/python -m mlx_indextts.cli generate -m models/mlx-IndexTTS-2.5-8bit -r speaker-v25.npz -t "It rained early this morning. The stone path is still wet." --language en --seed 42 -o output-npz.wav

# Compare both padding modes across all three MLX versions
.venv/bin/python scripts/test_benchmark.py --v25 --mlx-only -q 8 --padding both --language en --seed 42 --max-text-tokens 96 -r "mlx_indextts/webui_static/samples/voice_01.wav" -t "It rained early this morning. The stone path is still wet. We walk slowly along the river. Birds call in the distance." -o test_outputs/bench-padding-modes

# Benchmarks for 2.5, 2.0 q8, and all three MLX versions
.venv/bin/python scripts/test_benchmark.py --v25-only --language en --seed 42 --max-text-tokens 96 --interval-silence 200 -r "mlx_indextts/webui_static/samples/voice_01.wav" -t "It rained early this morning. The stone path is still wet. We walk slowly along the river. Birds call in the distance." -o test_outputs/bench-v25
.venv/bin/python scripts/test_benchmark.py --v20-only --mlx-only -q 8 --seed 42 --max-text-tokens 96 --interval-silence 200 -r "mlx_indextts/webui_static/samples/voice_01.wav" -t "It rained early this morning. The stone path is still wet. We walk slowly along the river. Birds call in the distance." -o test_outputs/bench-v20-q8
.venv/bin/python scripts/test_benchmark.py --v25 --mlx-only -q 8 --language en --seed 42 --max-text-tokens 96 --interval-silence 200 -r "mlx_indextts/webui_static/samples/voice_01.wav" -t "It rained early this morning. The stone path is still wet. We walk slowly along the river. Birds call in the distance." -o test_outputs/bench-all-q8
```

### IndexTTS 2.5 Quick Start

IndexTTS 2.5 uses a different tokenizer and codec from 2.0. Use a separate
model directory and regenerate any speaker caches for the new model.

```bash
uv sync --extra v25

uv run --extra v25 hf download IndexTeam/IndexTTS-2.5 \
    --revision d0aa86e75bb6f3437f3831e95056fa72842d89ef \
    --local-dir models/IndexTTS-2.5-source
uv run --extra v25 mlx-indextts convert \
    --model-dir models/IndexTTS-2.5-source \
    -o models/mlx-IndexTTS-2.5-8bit --quantize 8
uv run --extra v25 mlx-indextts generate \
    -m models/mlx-IndexTTS-2.5-8bit -r "mlx_indextts/webui_static/samples/voice_01.wav" \
    --language en --emotion calm --emo-alpha 0.65 --cfg-rate 0.65 --duration-factor 1.12 --seed 42 \
    --max-text-tokens 55 -t "The rain stopped, and it grew quiet outside. We walked slowly along the river. A breeze moved through the leaves." \
    -o output.wav
```

Use `--language auto` (the default) or select `zh`, `en`, `ja`, `es`, or
`ar`. The 2.5 Python API is `from mlx_indextts import IndexTTSv25`.
`IndexTTSv25.stream()` yields a waveform after each completed text segment.
Use `speaker` to write a versioned `.npz` cache and pass it to `generate -r`.

For 2.5 emotion control, choose an explicit `--emotion`, a separate
`--emotion-reference-audio`, or text emotion with `--emo-text`. Text emotion
requires the `qwen` extra and converted Qwen emotion weights supplied with
`--qwen-model`. `--duration-factor` controls speech duration in the model.
`--speed` changes playback speed after synthesis.

The upstream weights are distributed under their own model license. See the
[official model card](https://huggingface.co/IndexTeam/IndexTTS-2.5) for its terms.

## Python API

```python
# v1.5
from mlx_indextts.generate import IndexTTS

tts = IndexTTS.load_model("models/mlx-indexTTS-1.5")
audio = tts.generate(text="Hello", ref_audio="mlx_indextts/webui_static/samples/voice_01.wav")
tts.save_audio(audio, "output.wav")

# v2.0
from mlx_indextts.generate_v2 import IndexTTSv2

tts = IndexTTSv2("models/mlx-indexTTS-2.0")
audio = tts.generate(
    text="Hello",
    reference_audio="mlx_indextts/webui_static/samples/voice_01.wav",
    output_path="output.wav",
    emotion="calm",
    emo_alpha=0.65,
)

# v2.5
from mlx_indextts import IndexTTSv25

tts = IndexTTSv25("models/mlx-IndexTTS-2.5-8bit")
audio = tts.generate(
    text="It grew quiet outside.",
    reference_audio="mlx_indextts/webui_static/samples/voice_01.wav",
    language="en",
    output_path="output-v25.wav",
)
```

## CLI Options

```
mlx-indextts generate [OPTIONS]

Required:
  -m, --model        Model directory
  -r, --ref-audio    Reference recording or speaker cache (.npz)
  -t, --text         Text to synthesize
  -o, --output       Output file

Common options:
  --max-tokens       Max mel tokens (default: 800 for v1.5, 1500 for v2.0)
  --temperature      Sampling temperature (default: 1.0 for v1.5, 0.8 for v2.0)
  --seed, -s         Random seed for reproducibility
  -v, --verbose      Verbose output
  -p, --play         Play each completed segment while the next one generates
  --quiet            Suppress loading and generation progress
  --quantize, -q     Runtime quantization: 4, 8, or fp32
  --cache-limit     Reusable MLX buffer cache in GiB (default: 2)

v2.0 and v2.5:
  --emotion          Emotion: happy/sad/angry/afraid/disgusted/melancholic/surprised/calm
  --emo-alpha        Emotion intensity 0.0-1.0 (default: 0.6, recommend ≤ 0.8)
  --diffusion-steps  Diffusion steps (default: 25)
  --cfg-rate         CFG rate (default: 0.7)

v2.5 only:
  --language        auto, zh, en, ja, es, or ar
  --duration-factor Model duration multiplier (default: 1)
  --emotion-reference-audio  Separate emotion reference
```

## Version Comparison

| Feature | 1.5 | 2.0 | 2.5 |
|---|---|---|---|
| Sample rate | 24 kHz | 22.05 kHz | 22.05 kHz |
| Default maximum acoustic tokens per segment | 800 | 1500 | 1500 |
| Default sampling temperature | 1.0 | 0.8 | 0.8 |
| Emotion control | — | 8 emotions | 8 emotions, separate emotion audio |
| Model-level duration control | — | — | Yes |
| Speech languages | Chinese, English | Chinese, English | Chinese, English, Japanese, Spanish, Arabic |
| Speaker NPZ and GPT quantization | Yes | Yes | Yes |

Emotion names: `happy`, `angry`, `sad`, `afraid`, `disgusted`,
`melancholic`, `surprised`, and `calm`.
Mix emotions with `--emotion "happy:0.6,sad:0.4"`.

## Live playback and progress

`generate --play` plays each completed segment in the background and saves the
same joined waveform to the output file. It buffers the first two chunks when
available to reduce interruptions, then plays queued audio while later segments
are generated. It streams PCM through `ffplay` on macOS when available,
with `afplay` as a fallback.
Use `--max-text-tokens` to control segment length. Sentence endings take
priority, with commas used as a fallback before a hard split. With
`--interval-silence 0`, the player retains the overlap tail until the next
segment is ready. Live playback applies `--speed` to each segment as it arrives.
Loading and segment progress are shown by default. Use `--verbose` for detailed
diagnostics and timing or `--quiet` to suppress progress.

## Performance

Apple M2 Max, 32 GiB unified memory, MLX 0.31.1, GPU. The single-pass
comparison uses the same four Chinese sentences, seed 42, a 200 ms
inter-segment pause, version-specific speaker caches, and 8-bit GPT weights.
RTF is synthesis time divided by audio duration.

| Model | Padding | Model load | Audio | Synthesis | RTF | Peak active MLX memory |
|---|---|---:|---:|---:|---:|---:|
| 1.5 | MLX | 0.21 s | 9.13 s | 4.50 s | 0.492 | 4.70 GiB |
| 2.0 | MLX | 1.59 s | 8.68 s | 9.45 s | 1.088 | 6.06 GiB |
| 2.0 | NumPy | 1.56 s | 8.68 s | 9.70 s | 1.116 | 4.40 GiB |
| 2.5 | MLX | 1.30 s | 8.06 s | 8.10 s | 1.006 | 4.54 GiB |

A separate 2.5 test used an original reference recording, seed 42, and
three segments totaling 44.80 s. The table shows the sampled macOS physical
footprint of the Python process over the full run, including preprocessing
and cached buffers.

| Cache limit | Model load | Synthesis (includes reference preprocessing) | RTF | Peak process footprint |
|---|---:|---:|---:|---:|
| 1 GiB | 1.35 s | 35.04 s | 0.782 | 9.09 GiB |
| 2 GiB | 1.31 s | 32.68 s | 0.730 | 10.42 GiB |
| 4 GiB | 1.28 s | 32.51 s | 0.726 | 12.33 GiB |

All three runs produced bit-identical PCM. Timings vary with text, reference
audio, and system load.

Run the synthesis benchmark with the same text, reference, and seed:

```bash
uv run --extra v25 python scripts/test_benchmark.py --v25-only \
    --seed 42 --max-text-tokens 40
```

Use `--v25 --mlx-only` to include 1.5, 2.0, and 2.5. The benchmark reports model load
time and synthesis time separately. RTF is synthesis time divided by audio duration. Use
`--v25-model` to select other converted weights. A prequantized model is measured
at its stored bit width. Supply an unquantized model directory to compare runtime
quantization widths with `--quantize-test`.

## License

MIT License

## Acknowledgments

- [IndexTTS](https://github.com/index-tts/index-tts) - Original PyTorch implementation
- [MLX](https://github.com/ml-explore/mlx) - Apple's ML framework

Thanks to [Jup33Q](https://github.com/Jup33Q/mlx-indextts/commit/4f7e2fd) for the offline model-loading changes, [oc007us](https://github.com/oc007us/mlx-indextts/commit/0840c6a) for identifying the missing dependency, and [samni728](https://github.com/samni728/mlx-indextts2.5/commit/297e303) for the CAMPPlus loading fix.

Thanks to [vanch007 and contributors](https://github.com/vanch007/mlx-indextts2/pull/3) for the 2.5 MLX port, tokenizer, conversion, and speaker-cache work imported from [a766636](https://github.com/vanch007/mlx-indextts2/commit/a7666367b8551656a2029ad75f259cb5e4936b3b). The 2.0 sampling changes also build on the work of [alexthecarp](https://github.com/alexthecarp/mlx-indextts/commit/c610832) and [zjhChester](https://github.com/zjhChester/mlx-indextts/commit/bf9c942).

Thanks to Codex for GPU benchmarking, playback and memory work, WebUI development, and regression testing.
