#!/usr/bin/env python3
"""Benchmark audio generation for MLX and PyTorch IndexTTS.

Usage:
    uv run python scripts/test_benchmark.py                    # Default: Chinese + English
    uv run python scripts/test_benchmark.py --quantize-test    # Quantization benchmark (fp32, 8-bit, 4-bit)
    uv run python scripts/test_benchmark.py --emotion-test     # v2.0 emotion test
    uv run python scripts/test_benchmark.py --speed-test       # Speed benchmark (0.75x-1.5x)
    uv run python scripts/test_benchmark.py -t "Hello" -r voice.wav  # Custom text/audio
    uv run python scripts/test_benchmark.py --v20-only --mlx-only    # Only MLX v2.0
    uv run --extra v25 python scripts/test_benchmark.py --v25-only    # Only MLX v2.5
    uv run --extra v25 python scripts/test_benchmark.py --v25 --mlx-only  # All MLX versions

Output files will be saved to test_benchmark/ directory.
"""

from functools import partial
from hashlib import sha256
import json
import subprocess
import sys
import time
import re
from pathlib import Path
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from typing import Optional, List

# Test texts
CHINESE_TEXT = "人工智能正在深刻改变我们的生活方式。从智能手机的语音助手，到自动驾驶汽车，再到医疗诊断系统，AI技术已经渗透到各个领域。未来，随着技术的不断进步，人工智能将会带来更多令人惊叹的创新应用。"
ENGLISH_TEXT = "Artificial intelligence is profoundly changing how we live. From voice assistants on smartphones to self-driving cars and medical diagnosis systems, AI technology has permeated every field. In the future, as technology continues to advance, artificial intelligence will bring even more amazing innovations."
SHORT_TEXT = "这是一个简短的测试文本，用于快速验证量化效果。"

# Paths
MLX_PROJECT = Path(__file__).resolve().parent.parent
PYTORCH_PROJECT = Path.home() / "Projects/index-tts"
REF_AUDIO = MLX_PROJECT / "mlx_indextts/webui_static/samples/voice_01.wav"
OUTPUT_DIR = MLX_PROJECT / "test_benchmark"
MODEL_V15 = MLX_PROJECT / "models/mlx-indexTTS-1.5"
MODEL_V20 = MLX_PROJECT / "models/mlx-indexTTS-2.0"
MODEL_V25 = MLX_PROJECT / "models/mlx-IndexTTS-2.5-8bit"


@dataclass
class TestResult:
    """Test result statistics."""
    name: str
    output_file: str
    success: bool = False
    audio_duration: float = 0.0
    total_time: float = 0.0
    rtf: float = 0.0
    gpt_time: float = 0.0
    s2mel_time: float = 0.0
    bigvgan_time: float = 0.0
    peak_memory_mb: float = 0.0
    error: Optional[str] = None
    load_time: float = 0.0


def parse_mlx_output(output: str, result: TestResult):
    """Parse MLX output for statistics."""
    m = re.search(r'IndexTTS [\d.]+ loaded in ([\d.]+)s', output)
    if m:
        result.load_time = float(m.group(1))

    # Audio duration: 15.98s
    m = re.search(r'Audio duration: ([\d.]+)s', output)
    if m:
        result.audio_duration = float(m.group(1))

    # Total time: 22.08s (RTF: 1.38)
    m = re.search(r'Total time: ([\d.]+)s \(RTF: ([\d.]+)\)', output)
    if m:
        result.total_time = float(m.group(1))
        result.rtf = float(m.group(2))

    # GPT gen: 10.94s
    m = re.search(r'GPT gen: ([\d.]+)s', output)
    if m:
        result.gpt_time = float(m.group(1))

    # S2Mel: 4.15s
    m = re.search(r'S2Mel: ([\d.]+)s', output)
    if m:
        result.s2mel_time = float(m.group(1))

    # BigVGAN: 5.60s
    m = re.search(r'BigVGAN: ([\d.]+)s', output)
    if m:
        result.bigvgan_time = float(m.group(1))

    # Older versions include 'audio'; 2.5 adds a language field instead.
    m = re.search(
        r'generated ([\d.]+)s(?: audio)? in ([\d.]+)s \(RTF:?\s+([\d.]+)(?:,[^)]*)?\)',
        output,
        re.IGNORECASE,
    )
    if m:
        result.audio_duration = float(m.group(1))
        result.total_time = float(m.group(2))
        result.rtf = float(m.group(3))

    # Peak memory: 1234.5 MB
    m = re.search(r'Peak memory: ([\d.]+)\s*M(?:i)?B', output)
    if m:
        result.peak_memory_mb = float(m.group(1))


def parse_pytorch_output(output: str, result: TestResult):
    """Parse PyTorch output for statistics."""
    # >> Generated audio length: 16.47 seconds
    m = re.search(r'Generated audio length: ([\d.]+) seconds', output)
    if m:
        result.audio_duration = float(m.group(1))

    # >> Total inference time: 73.63 seconds
    m = re.search(r'Total inference time: ([\d.]+) seconds', output)
    if m:
        result.total_time = float(m.group(1))

    # >> RTF: 4.4708
    m = re.search(r'RTF: ([\d.]+)', output)
    if m:
        result.rtf = float(m.group(1))

    # >> gpt_gen_time: 69.94 seconds
    m = re.search(r'gpt_gen_time: ([\d.]+) seconds', output)
    if m:
        result.gpt_time = float(m.group(1))

    # >> s2mel_time: 8.44 seconds
    m = re.search(r's2mel_time: ([\d.]+) seconds', output)
    if m:
        result.s2mel_time = float(m.group(1))

    # >> bigvgan_time: 2.21 seconds
    m = re.search(r'bigvgan_time: ([\d.]+) seconds', output)
    if m:
        result.bigvgan_time = float(m.group(1))


def model_quantization(model_dir: Path) -> int | None:
    """Read a GPT quantization already stored in a converted model."""
    manifest = model_dir / "model_manifest.json"
    if manifest.is_file():
        return (json.loads(manifest.read_text()).get("quantization") or {}).get("bits")
    config = model_dir / "config.json"
    if config.is_file():
        return json.loads(config.read_text()).get("quantize_bits")
    return None


def run_mlx(
    text: str,
    output: str,
    quantize: str | None = None,
    *,
    version: str,
    model_dir: Path,
    use_speaker_cache: bool = True,
    emotion: str | None = None,
    emo_alpha: float = 1.0,
    speed: float = 1.0,
    language: str = "auto",
    seed: int | None = None,
    max_text_tokens: int = 120,
    interval_silence: int = 200,
    padding: str = "mlx",
) -> TestResult:
    """Run the selected MLX inference CLI and parse its synthesis-only timing."""
    result = TestResult(name=f"MLX v{version}", output_file=output)
    try:
        saved_bits = model_quantization(model_dir)
        if saved_bits and quantize is not None and str(saved_bits) != quantize:
            raise ValueError(f"{model_dir} already has {saved_bits}-bit GPT weights")
        bits = str(saved_bits) if saved_bits else quantize
        if bits:
            result.name += f" q{bits}" if bits != "fp32" else " fp32"
        if emotion:
            result.name += f" {emotion}"
        reference = REF_AUDIO
        if use_speaker_cache and reference.suffix.lower() != ".npz":
            reference = ensure_speaker_cache(reference, model_dir, version)
        cmd = [
            sys.executable, "-m", "mlx_indextts.cli", "generate",
            "-m", str(model_dir), "-r", str(reference), "-t", text, "-o", output, "-v",
            "--max-text-tokens", str(max_text_tokens), "--interval-silence", str(interval_silence),
            "--padding", padding,
        ]
        if quantize and saved_bits is None:
            cmd.extend(["--quantize", quantize])
        if emotion:
            cmd.extend(["--emotion", emotion, "--emo-alpha", str(emo_alpha)])
        if speed != 1.0:
            cmd.extend(["--speed", str(speed)])
        if version == "2.5":
            cmd.extend(["--language", language])
        if seed is not None:
            cmd.extend(["--seed", str(seed)])

        print(f"\n{'='*60}\n{result.name} -> {output}\n{'='*60}", flush=True)
        proc = subprocess.run(cmd, cwd=MLX_PROJECT, capture_output=True, text=True)
        print(proc.stdout)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        if proc.returncode:
            result.error = proc.stderr or f"Exit status {proc.returncode}"
        else:
            parse_mlx_output(proc.stdout + proc.stderr, result)
            result.success = Path(output).is_file() and result.audio_duration > 0 and result.rtf > 0
            if not result.success:
                result.error = "The CLI did not produce both a WAV and valid synthesis timing"
    except Exception as exc:
        result.error = str(exc)
    if result.error:
        print(f"{result.name}: {result.error}", file=sys.stderr)
    return result


def run_pytorch_v15(text: str, output: str) -> TestResult:
    """Generate using PyTorch v1.5."""
    result = TestResult(name="PyTorch v1.5", output_file=output)
    model_dir = PYTORCH_PROJECT / "indexTTS-1.5"
    cfg_path = model_dir / "config.yaml"
    script = f'''
import sys
sys.path.insert(0, "{PYTORCH_PROJECT}")
from indextts.infer import IndexTTS

tts = IndexTTS(cfg_path="{cfg_path}", model_dir="{model_dir}", device="mps")
tts.infer("{REF_AUDIO}", "{text}", "{output}")
print(f"Saved: {output}")
'''
    print(f"\n{'='*60}")
    print(f"PyTorch v1.5 -> {output}")
    print(f"{'='*60}")

    try:
        proc = subprocess.run(
            ["uv", "run", "python", "-c", script],
            cwd=PYTORCH_PROJECT,
            capture_output=True,
            text=True
        )
        print(proc.stdout)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)

        if proc.returncode == 0:
            result.success = True
            parse_pytorch_output(proc.stdout + proc.stderr, result)
        else:
            result.error = proc.stderr or "Unknown error"
    except Exception as e:
        result.error = str(e)

    return result


def run_pytorch_v20(text: str, output: str, emotion: Optional[str] = None, emo_alpha: float = 1.0) -> TestResult:
    """Generate using PyTorch v2.0."""
    name = "PyTorch v2.0" + (f" {emotion}" if emotion else "")
    result = TestResult(name=name, output_file=output)
    model_dir = PYTORCH_PROJECT / "indexTTS-2"
    cfg_path = model_dir / "config.yaml"

    # Build emotion args - PyTorch uses emo_vector as an array of 8 values in fixed order
    # Emotion order: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm
    emotion_args = ""
    if emotion:
        # Convert emotion string to corresponding vector (8 values in order)
        emotion_mapping = {
            "happy": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],      # happy
            "angry": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],      # angry
            "sad": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],        # sad
            "afraid": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],     # afraid
            "disgusted": [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],  # disgusted
            "melancholic": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], # melancholic
            "surprised": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],  # surprised
            "calm": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]        # calm
        }
        if emotion in emotion_mapping:
            emo_vector = emotion_mapping[emotion]
            emotion_args = f', emo_vector={emo_vector}, emo_alpha={emo_alpha}'
        else:
            # For unknown emotions, use calm as default
            emotion_args = f', emo_vector=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], emo_alpha={emo_alpha}'

    script = f'''
import sys
sys.path.insert(0, "{PYTORCH_PROJECT}")
from indextts.infer_v2 import IndexTTS2

tts = IndexTTS2(cfg_path="{cfg_path}", model_dir="{model_dir}", device="mps")
tts.infer("{REF_AUDIO}", "{text}", "{output}"{emotion_args})
print(f"Saved: {output}")
'''
    print(f"\n{'='*60}")
    print(f"{name} -> {output}")
    print(f"{'='*60}")

    try:
        proc = subprocess.run(
            ["uv", "run", "python", "-c", script],
            cwd=PYTORCH_PROJECT,
            capture_output=True,
            text=True
        )
        print(proc.stdout)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)

        if proc.returncode == 0:
            result.success = True
            parse_pytorch_output(proc.stdout + proc.stderr, result)
        else:
            result.error = proc.stderr or "Unknown error"
    except Exception as e:
        result.error = str(e)

    return result


def get_metal_memory() -> float:
    """Get current Metal memory usage in MB."""
    try:
        import mlx.core as mx
        # Force sync to get accurate memory
        mx.eval(mx.zeros(1))
        peak = mx.metal.get_peak_memory() / 1024 / 1024
        return peak
    except Exception:
        return 0.0


def ensure_speaker_cache(ref_audio: Path, model_dir: Path, version: str) -> Path:
    """Reuse the cache for the same model, reference and preprocessing code."""
    identity = f"{ref_audio.resolve()}\n{model_dir.resolve()}"
    digest = sha256(identity.encode()).hexdigest()[:12]
    cache_path = OUTPUT_DIR / f"spk_v{version.replace('.', '')}_{digest}.npz"
    deps = [
        ref_audio,
        model_dir / "config.json",
        model_dir / "config.yaml",
        model_dir / "model_manifest.json",
        model_dir / "gpt.safetensors",
        model_dir / "s2mel.safetensors",
        model_dir / "codec.safetensors",
    ]
    engine_files = {"1.5": ("generate.py",), "2.0": ("generate_v2.py",), "2.5": ("generate_v2.py", "generate_v25.py")}
    deps.extend(MLX_PROJECT / "mlx_indextts" / filename for filename in engine_files[version])
    if cache_path.is_file() and all(
        cache_path.stat().st_mtime_ns >= p.stat().st_mtime_ns for p in deps if p.is_file()
    ):
        print(f"Using cached speaker: {cache_path}")
        return cache_path

    print(f"Pre-computing v{version} speaker conditioning...", flush=True)
    with TemporaryDirectory(dir=OUTPUT_DIR) as staging:
        staged = Path(staging) / cache_path.name
        cmd = [
            sys.executable, "-m", "mlx_indextts.cli", "speaker",
            "-m", str(model_dir), "-r", str(ref_audio), "-o", str(staged),
        ]
        proc = subprocess.run(cmd, cwd=MLX_PROJECT, capture_output=True, text=True)
        if proc.returncode or not staged.is_file():
            print(f"Speaker cache failed, using raw audio: {proc.stderr}", file=sys.stderr)
            return ref_audio
        staged.replace(cache_path)
    return cache_path


def run_quantize_benchmark(runners, model_dirs, text):
    """Compare GPT quantization levels when the supplied weights allow it."""
    results = []
    for version, run in runners.items():
        saved_bits = model_quantization(model_dirs[version])
        levels = (str(saved_bits),) if saved_bits else (None, "8", "4")
        if saved_bits:
            print(f"v{version} has {saved_bits}-bit weights; only that level will be measured.")
        for level in levels:
            output = OUTPUT_DIR / f"test_v{version.replace('.', '')}_q{level or ('full' if version == '2.5' else 'fp32')}.wav"
            results.append(run(text or CHINESE_TEXT, str(output), quantize=level))
    print_quantize_summary(results)
    return results


def run_emotion_benchmark(runners, text, emo_alpha):
    """Run each emotion and a baseline on the selected 2.x engines."""
    results = []
    test_text = text or "今天真是太开心了！我收到了期待已久的礼物，心情特别好！"
    for label, run in runners.items():
        for emotion in ["sad", "happy", "angry", "afraid", "disgusted", "melancholic", "surprised", "calm", None]:
            suffix = f"emotion_{emotion}" if emotion else "no_emotion"
            output = OUTPUT_DIR / f"bench_{label}_{suffix}.wav"
            results.append(run(test_text, str(output), emotion=emotion, emo_alpha=emo_alpha))
    print_summary(results)
    return results


def run_speed_benchmark(runners, text, speed):
    """Generate each base WAV once, then stretch it offline."""
    import soundfile as sf

    from mlx_indextts.audio import time_stretch_wsola

    test_text = text or "人工智能正在深刻改变我们的生活方式，从智能手机到自动驾驶，AI技术已经渗透到各个领域。"
    speeds = sorted({0.75, 0.9, 1.0, 1.1, 1.25, 1.5, speed})
    results = []
    for version, run in runners.items():
        tag = f"v{version.replace('.', '')}"
        base = str(OUTPUT_DIR / f"bench_mlx_{tag}_speed_1.00x.wav")
        result = run(test_text, base)
        results.append(result)
        if not result.success:
            continue
        base_audio, rate = sf.read(base, dtype="float32")
        for multiplier in speeds:
            if abs(multiplier - 1.0) < 1e-3:
                continue
            dest = str(OUTPUT_DIR / f"bench_mlx_{tag}_speed_{multiplier:.2f}x.wav")
            stretched = time_stretch_wsola(base_audio, rate=multiplier, sample_rate=rate)
            sf.write(dest, stretched, rate)
            results.append(TestResult(
                name=f"MLX v{version} {multiplier:.2f}x", output_file=dest,
                success=True, audio_duration=len(stretched) / rate,
            ))
    print_summary(results)
    return results


def print_quantize_summary(results: List[TestResult]):
    """Print quantization comparison summary."""
    print(f"\n{'='*90}")
    print("QUANTIZATION COMPARISON")
    print(f"{'='*90}")

    # Header
    print(f"{'Name':<18} {'Status':<8} {'Audio':<8} {'Load':<8} {'Synthesis':<10} {'RTF':<8} {'GPT':<10} {'Memory':<12}")
    print("-" * 90)

    for r in results:
        status = "✅" if r.success else "❌"
        audio = f"{r.audio_duration:.1f}s" if r.audio_duration else "-"
        load = f"{r.load_time:.2f}s" if r.load_time else "-"
        total = f"{r.total_time:.2f}s" if r.total_time else "-"
        rtf = f"{r.rtf:.3f}" if r.rtf else "-"
        gpt = f"{r.gpt_time:.2f}s" if r.gpt_time else "-"
        memory = f"{r.peak_memory_mb:.0f}MB" if r.peak_memory_mb else "-"

        print(f"{r.name:<25} {status:<8} {audio:<8} {load:<8} {total:<10} {rtf:<8} {peak:<9} {gpt:<10} {memory:<12}")

    print("-" * 90)

    # Only compare against the unquantized result from the same model.
    for version in ("v1.5", "v2.0", "v2.5"):
        version_results = [r for r in results if version in r.name and r.success]
        if len(version_results) >= 2:
            full = next((r for r in version_results if " q" not in r.name), None)
            q8 = next((r for r in version_results if "q8" in r.name), None)
            q4 = next((r for r in version_results if "q4" in r.name), None)

            print(f"\n{version} Speedup:")
            if full and q8 and full.total_time > 0:
                speedup = full.total_time / q8.total_time
                print(f"  8-bit vs unquantized: {speedup:.2f}x")
            if full and q4 and full.total_time > 0:
                speedup = full.total_time / q4.total_time
                print(f"  4-bit vs unquantized: {speedup:.2f}x")


def print_summary(results: List[TestResult]):
    """Print summary table of all results."""
    print(f"\n{'='*90}")
    print("SUMMARY")
    print(f"{'='*90}")

    # Header
    print(f"{'Name':<25} {'Status':<8} {'Audio':<8} {'Load':<8} {'Synthesis':<10} {'RTF':<8} {'Peak GiB':<9} {'GPT':<10} {'S2Mel':<10} {'BigVGAN':<10}")
    print("-" * 90)

    for r in results:
        status = "✅" if r.success else "❌"
        audio = f"{r.audio_duration:.1f}s" if r.audio_duration else "-"
        load = f"{r.load_time:.2f}s" if r.load_time else "-"
        total = f"{r.total_time:.2f}s" if r.total_time else "-"
        rtf = f"{r.rtf:.3f}" if r.rtf else "-"
        peak = f"{r.peak_memory_mb / 1024:.2f}" if r.peak_memory_mb else "-"
        gpt = f"{r.gpt_time:.1f}s" if r.gpt_time else "-"
        s2mel = f"{r.s2mel_time:.1f}s" if r.s2mel_time else "-"
        bigvgan = f"{r.bigvgan_time:.1f}s" if r.bigvgan_time else "-"

        print(f"{r.name:<25} {status:<8} {audio:<8} {load:<8} {total:<10} {rtf:<8} {peak:<9} {gpt:<10} {s2mel:<10} {bigvgan:<10}")

    print("-" * 90)

    # File sizes
    print(f"\n{'Generated Files:'}")
    for r in results:
        if r.success and Path(r.output_file).exists():
            size = Path(r.output_file).stat().st_size / 1024
            print(f"  {Path(r.output_file).name}: {size:.0f}KB")


def main():
    global REF_AUDIO, OUTPUT_DIR

    import argparse

    parser = argparse.ArgumentParser(description="Benchmark IndexTTS synthesis (RTF excludes model loading)")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--mlx-only", action="store_true", help="Only run MLX versions")
    backend.add_argument("--pytorch-only", action="store_true", help="Only run PyTorch versions")
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v15-only", action="store_true", help="Only run v1.5")
    versions.add_argument("--v20-only", action="store_true", help="Only run v2.0")
    versions.add_argument("--v25-only", action="store_true", help="Only run MLX v2.5")
    versions.add_argument("--v25", action="store_true", help="Include MLX v2.5 alongside v1.5 and v2.0")
    parser.add_argument("--v25-model", type=Path, default=MODEL_V25, help="Path to converted 2.5 weights")
    languages = parser.add_mutually_exclusive_group()
    languages.add_argument("--chinese-only", action="store_true", help="Only Chinese default text")
    languages.add_argument("--english-only", action="store_true", help="Only English default text")
    parser.add_argument("--language", choices=("auto", "zh", "en", "ja", "es", "ar"), default="auto",
                        help="Language for custom v2.5 text")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quantize-test", action="store_true", help="Run MLX GPT quantization benchmarks")
    modes.add_argument("--emotion-test", action="store_true", help="Run 2.x emotion benchmarks")
    modes.add_argument("--speed-test", action="store_true", help="Run MLX playback speed benchmarks")
    parser.add_argument("-q", "--quantize", choices=("4", "8", "fp32"))
    parser.add_argument("-t", "--text", help="Custom text to synthesize")
    parser.add_argument("-r", "--ref-audio", type=Path, help="Custom reference audio file")
    parser.add_argument("-o", "--output-dir", type=Path, help="Output directory (default: test_benchmark/)")
    parser.add_argument("--emo-alpha", type=float, default=1.0, help="Emotion intensity (0.0-1.0)")
    parser.add_argument("--no-speaker-cache", action="store_true", help="Use raw reference audio for MLX")
    parser.add_argument("--padding", choices=("mlx", "numpy", "both"), default="mlx",
                        help="MLX padding backend, or compare both with the same model and seed")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed (0.5-2.0)")
    parser.add_argument("--seed", type=int, help="Fixed MLX random seed")
    parser.add_argument("--max-text-tokens", type=int, default=120, help="Maximum text tokens per MLX segment")
    parser.add_argument("--interval-silence", type=int, default=200, help="MLX segment pause in milliseconds")
    args = parser.parse_args()

    if args.pytorch_only and (args.v25 or args.v25_only or args.speed_test or args.quantize_test):
        parser.error("2.5, speed and quantization benchmarks require MLX")
    if args.pytorch_only and args.padding != "mlx":
        parser.error("--padding is only available with MLX")
    if args.padding == "both" and (args.quantize_test or args.emotion_test or args.speed_test):
        parser.error("--padding both requires the standard synthesis benchmark")
    if args.padding == "both" and args.seed is None:
        args.seed = 42
    if not 0.5 <= args.speed <= 2.0:
        parser.error("--speed must be between 0.5 and 2.0")
    if args.max_text_tokens < 1 or args.interval_silence < 0:
        parser.error("--max-text-tokens must be positive and --interval-silence nonnegative")

    if args.ref_audio:
        REF_AUDIO = args.ref_audio.expanduser().resolve()
    if args.output_dir:
        OUTPUT_DIR = args.output_dir.expanduser().resolve()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    requested = ("1.5", "2.0")
    if args.v15_only:
        requested = ("1.5",)
    elif args.v20_only:
        requested = ("2.0",)
    elif args.v25_only:
        requested = ("2.5",)
    elif args.v25:
        requested += ("2.5",)

    model_dirs = {"1.5": MODEL_V15, "2.0": MODEL_V20, "2.5": args.v25_model.expanduser().resolve()}
    if "2.5" in requested and not (model_dirs["2.5"] / "model_manifest.json").is_file():
        parser.error(f"--v25-model must point to converted 2.5 weights: {model_dirs['2.5']}")
    mlx_runners = {
        v: partial(
            run_mlx, version=v, model_dir=model_dirs[v],
            use_speaker_cache=not args.no_speaker_cache, language=args.language,
            seed=args.seed, max_text_tokens=args.max_text_tokens, interval_silence=args.interval_silence,
            padding=args.padding if args.padding != "both" else "mlx",
        )
        for v in requested if not args.pytorch_only
    }
    pytorch_runners = {
        v: run for v, run in {"1.5": run_pytorch_v15, "2.0": run_pytorch_v20}.items()
        if v in requested and not args.mlx_only
    }
    print(f"Reference: {REF_AUDIO}\nOutput: {OUTPUT_DIR}\nIndexTTS versions: {', '.join(requested)}")

    if args.emotion_test:
        emotion_runners = {
            f"{backend_name}_v{v.replace('.', '')}": run
            for backend_name, engines in (("mlx", mlx_runners), ("pytorch", pytorch_runners))
            for v, run in engines.items() if v != "1.5"
        }
        if not emotion_runners:
            parser.error("Emotion benchmarks require a 2.x model")
        results = run_emotion_benchmark(emotion_runners, args.text, args.emo_alpha)
    elif args.speed_test:
        results = run_speed_benchmark(mlx_runners, args.text, args.speed)
    elif args.quantize_test:
        results = run_quantize_benchmark(mlx_runners, model_dirs, args.text)
    else:
        cases = [(args.language, args.text, "")] if args.text else [
            (lang, text, suffix)
            for lang, text, suffix, enabled in (
                ("zh", CHINESE_TEXT, "_chinese", not args.english_only),
                ("en", ENGLISH_TEXT, "_english", not args.chinese_only),
            ) if enabled
        ]
        results = []
        for backend_name, engines in (("mlx", mlx_runners), ("pytorch", pytorch_runners)):
            for v, run in engines.items():
                for language, text, suffix in cases:
                    stem = f"bench_{backend_name}_v{v.replace('.', '')}{suffix}"
                    if backend_name == "pytorch":
                        results.append(run(text, str(OUTPUT_DIR / f"{stem}.wav")))
                        continue
                    padding_modes = ("mlx", "numpy") if args.padding == "both" else (args.padding,)
                    for padding in padding_modes:
                        tag = f"_{padding}" if args.padding == "both" else ""
                        output = str(OUTPUT_DIR / f"{stem}{tag}.wav")
                        result = run(text, output, quantize=args.quantize, speed=args.speed, language=language, padding=padding)
                        if args.padding == "both":
                            result.name += f" ({padding})"
                        results.append(result)
        print_summary(results)
    return 0 if results and all(r.success for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
