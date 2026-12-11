"""Command-line interface for MLX-IndexTTS."""

import argparse
from contextlib import nullcontext, redirect_stdout
from math import isfinite
import os
import sys
import time
from pathlib import Path

from mlx_indextts.generation_options import PADDING_MODES, validate_speed
from mlx_indextts.model_manifest import ManifestError
from mlx_indextts.model_version import (
    ModelFormatError,
    V20_CONVERTED_MARKERS,
    V20_SOURCE_MARKERS,
    V25_LANGUAGES,
    V25_TOKENIZER,
    detect_converted_version,
    detect_source_version,
)
from mlx_indextts.performance import DEFAULT_CACHE_CAP_GB


def detect_pytorch_version(model_dir: Path) -> str:
    """Detect IndexTTS version from PyTorch model directory.

    Check 2.5 markers before the 2.0 S2Mel checkpoint.
    """
    if (model_dir / "codec.pth").exists() or (model_dir / V25_TOKENIZER).exists():
        return detect_source_version(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Source model directory not found: {model_dir}")
    if any((model_dir / name).exists() for name in V20_SOURCE_MARKERS):
        return "2.0"
    return "1.5"


def detect_mlx_version(model_dir: Path) -> str:
    """Detect IndexTTS version from MLX model directory.

    Check 2.5 artifacts before falling back to the legacy model layouts.
    """
    if any(
        (model_dir / name).exists()
        for name in ("model_manifest.json", "codec.safetensors", V25_TOKENIZER)
    ):
        return detect_converted_version(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Converted model directory not found: {model_dir}")
    if any((model_dir / name).exists() for name in V20_CONVERTED_MARKERS):
        return "2.0"
    return "1.5"


def convert_command(args):
    """Handle the convert command (auto-detect version)."""
    model_dir = Path(args.model_dir)
    version = detect_pytorch_version(model_dir)

    # Parse quantize option
    quantize_bits = None
    if args.quantize:
        if args.quantize.lower() == "fp32":
            quantize_bits = None
        else:
            quantize_bits = int(args.quantize)

    print(f"Detected IndexTTS version: {version}")

    if version == "2.5":
        from mlx_indextts.convert_v25 import INDEXTTS_V25_SOURCE_REVISION, convert_model_v25

        if args.config and Path(args.config).resolve() != (model_dir / "config.yaml").resolve():
            raise ValueError("2.5 conversion reads config.yaml from the source model directory")
        convert_model_v25(
            model_dir,
            args.output,
            dtype=args.dtype or "float16",
            quantize_bits=quantize_bits,
            group_size=args.group_size,
            source_revision=args.source_revision or INDEXTTS_V25_SOURCE_REVISION,
            resume=args.resume,
            force=args.force,
        )
        return

    if args.dtype or args.source_revision or args.group_size != 64 or not args.resume or args.force:
        raise ValueError("dtype, group size, source revision, resume and force options require IndexTTS 2.5")

    if version == "2.0":
        from mlx_indextts.convert_v2 import convert_model as convert_model_v2
        convert_model_v2(
            model_dir=args.model_dir,
            output_dir=args.output,
            config_path=args.config,
            quantize_bits=quantize_bits,
        )
    else:
        from mlx_indextts.convert import convert_model

        convert_model(
            model_dir=args.model_dir,
            output_dir=args.output,
            config_path=args.config,
            quantize_bits=quantize_bits,
        )


def _v2_engine(version: str):
    if version == "2.5":
        from mlx_indextts.generate_v25 import IndexTTSv25

        return IndexTTSv25

    from mlx_indextts.generate_v2 import IndexTTSv2

    return IndexTTSv2


def _print_progress(message: str) -> None:
    print(message, flush=True)


def load_engine(version, model, options, progress):
    """Load an inference engine with the same options for CLI and resident jobs."""
    options = dict(options)
    if version == "1.5":
        from mlx_indextts.generate import IndexTTS

        return IndexTTS.load_model(model, load_progress=progress, **options)
    if version == "2.5":
        options["load_progress"] = progress
    return _v2_engine(version)(model_dir=model, **options)


def generate_command(args, load_model=load_engine):
    """Handle synthesis with optional segment playback and quiet output."""
    from mlx_indextts.models.padding import use_padding

    with use_padding(args.padding):
        if args.quiet:
            with open(os.devnull, "w") as sink, redirect_stdout(sink):
                return _generate(args, None, load_model)
        if args.verbose or not sys.stdout.isatty() or os.environ.get("TERM") == "dumb":
            return _generate(args, _print_progress, load_model)

        from mlx_indextts.terminal_progress import TerminalProgress

        progress = TerminalProgress(sys.stdout)
        try:
            return _generate(args, progress, load_model)
        finally:
            progress.finish()


def _generate(args, progress, load_model):
    model_dir = Path(args.model)
    version = detect_mlx_version(model_dir)

    # Check for v2-only parameters used with v1.5 model
    v2_only_params = []
    if getattr(args, 'emotion', None) is not None:
        v2_only_params.append('--emotion')
    if getattr(args, 'emo_alpha', 0.6) != 0.6:
        v2_only_params.append('--emo-alpha')
    if getattr(args, 'diffusion_steps', 25) != 25:
        v2_only_params.append('--diffusion-steps')
    if getattr(args, 'cfg_rate', 0.7) != 0.7:
        v2_only_params.append('--cfg-rate')

    if version == "1.5" and v2_only_params:
        print(f"Error: Parameters {v2_only_params} are available for IndexTTS 2.0 and 2.5 models.", file=sys.stderr)
        print("Detected model version: 1.5", file=sys.stderr)
        sys.exit(1)

    if version != "2.5" and (
        args.language != "auto"
        or args.emotion_reference_audio
        or args.emo_text is not None
        or args.qwen_model
        or args.duration_factor != 1.0
    ):
        raise ValueError("Language, emotion-reference, text emotion and duration controls require IndexTTS 2.5")

    # Default temperature based on version
    if args.temperature is None:
        temperature = 1.0 if version == "1.5" else 0.8
    else:
        temperature = args.temperature

    # Default max_tokens based on version (use config defaults)
    # v1.5: 800, v2.0: 1500 (model supports up to 1815)
    if args.max_tokens is not None:
        max_tokens = args.max_tokens
    else:
        max_tokens = 800 if version == "1.5" else 1500

    # Default memory limit based on version
    memory_limit = args.memory_limit
    if memory_limit is None and version != "2.5":
        memory_limit = 12.0 if version == "2.0" else 8.0

    # Get max_text_tokens_per_segment (default 120)
    max_text_tokens = getattr(args, 'max_text_tokens', 120)

    # Parse quantize option
    quantize_bits = None
    if args.quantize:
        if args.quantize.lower() == "fp32":
            quantize_bits = None
        else:
            quantize_bits = int(args.quantize)

    if progress:
        progress(f"Loading IndexTTS {version} from {args.model}")
    started = time.perf_counter()
    model_options = {"memory_limit_gb": memory_limit, "quantize_bits": quantize_bits}
    if args.cache_limit is not None:
        model_options["cache_limit_gb"] = args.cache_limit
    if version == "2.5" and args.qwen_model:
        model_options["qwen_model_path"] = args.qwen_model
    tts = load_model(version, args.model, model_options, progress)
    sample_rate = tts.sample_rate if version == "1.5" else 22050
    if progress:
        progress(f"IndexTTS {version} loaded in {time.perf_counter() - started:.2f}s")
        progress("Preparing reference audio and text")

    if args.verbose or args.play:
        import mlx.core as mx

    if args.verbose:
        mx.reset_peak_memory()

    player_context = nullcontext(None)
    if args.play:
        from mlx_indextts.playback import SegmentPlayer

        player_context = SegmentPlayer(sample_rate)
        if progress and player_context.command:
            progress(f"Live playback enabled ({Path(player_context.command).name}); waiting for the first audio chunk")

    with player_context as player:
        options = {
            "max_mel_tokens": max_tokens,
            "max_text_tokens_per_segment": max_text_tokens,
            "interval_silence": args.interval_silence,
            "temperature": temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "seed": args.seed,
            "verbose": args.verbose,
            "segment_overlap_ms": args.segment_overlap,
            "speed": args.speed,
            "progress": progress,
            "on_audio": player.submit if player else None,
        }
        if version == "1.5":
            if player:
                from mlx_indextts.audio import pcm16_v15

                options["on_audio"] = lambda waveform: player.submit(pcm16_v15(waveform))
            audio = tts.generate(text=args.text, ref_audio=args.ref_audio, **options)
            tts.save_audio(audio, args.output)
        else:
            options.update({
                "diffusion_steps": args.diffusion_steps,
                "cfg_rate": args.cfg_rate,
                "emotion": args.emotion,
                "emo_alpha": args.emo_alpha,
            })
            if version == "2.5":
                options.update({
                    "language": args.language,
                    "emotion_reference_audio": args.emotion_reference_audio,
                    "use_emo_text": args.emo_text is not None,
                    "emo_text": args.emo_text,
                    "duration_factor": args.duration_factor,
                })
            tts.generate(text=args.text, reference_audio=args.ref_audio, output_path=args.output, **options)
        if args.verbose:
            print(f"Peak memory: {mx.get_peak_memory() / 2**20:.2f} MiB (MLX synthesis, padding={args.padding})")
        if progress:
            progress(f"Audio saved to {args.output}")
        if args.play:
            # The player only consumes PCM now. Release free MLX buffers before it drains.
            mx.clear_cache()


def speaker_command(args, load_model=load_engine):
    """Handle the speaker command - save pre-computed speaker conditioning."""
    model_dir = Path(args.model)
    version = detect_mlx_version(model_dir)
    print(f"Using IndexTTS {version}")
    print(f"Loading model from {args.model}...")
    options = {"memory_limit_gb": args.memory_limit} if version == "1.5" or args.memory_limit is not None else {}
    if args.cache_limit is not None:
        options["cache_limit_gb"] = args.cache_limit
    tts = load_model(version, args.model, options, None)
    print(f"Computing speaker conditioning from {args.ref_audio}...")
    start = time.perf_counter()
    tts.save_speaker(args.ref_audio, args.output)
    elapsed = time.perf_counter() - start
    print(f"Speaker saved to {args.output} ({elapsed:.2f}s)")


def _parse_speed(value: str) -> float:
    try:
        return validate_speed(float(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("speed must be a number between 0.5 and 2.0") from exc


def _parse_cache_limit(value: str) -> float:
    limit = float(value)
    if not isfinite(limit) or limit < 0:
        raise argparse.ArgumentTypeError("cache limit must be a finite, nonnegative number")
    return limit


def main(argv=None, *, load_model=None):
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        prog="mlx-indextts",
        description="IndexTTS for Apple Silicon using MLX (supports v1.5, v2.0 and v2.5)",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Convert command (auto-detect version)
    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert PyTorch model to MLX format (auto-detects v1.5/v2.0/v2.5)",
    )
    convert_parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Directory containing PyTorch checkpoints",
    )
    convert_parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=True,
        help="Output directory for MLX weights",
    )
    convert_parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml (default: model_dir/config.yaml)",
    )
    convert_parser.add_argument(
        "--quantize",
        "-q",
        type=str,
        default="fp32",
        help="Quantization bits: 4, 8, or fp32 (GPT only, default: fp32)",
    )
    convert_parser.add_argument("--dtype", choices=("float16", "float32"), help="[2.5] Weight type (default: float16)")
    convert_parser.add_argument("--group-size", type=int, default=64, help="[2.5] GPT quantization group size")
    convert_parser.add_argument("--source-revision", help="[2.5] Record the source snapshot revision")
    convert_parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="[2.5] Reuse a matching partial conversion")
    convert_parser.add_argument("--force", action="store_true", help="[2.5] Archive an existing conversion before replacing it")
    convert_parser.set_defaults(func=convert_command)

    # Generate command (auto-detect version)
    generate_parser = subparsers.add_parser(
        "generate",
        help="Generate speech from text (auto-detects v1.5/v2.0/v2.5)",
    )
    generate_parser.add_argument(
        "--model",
        "-m",
        type=str,
        required=True,
        help="Path to converted MLX model directory",
    )
    generate_parser.add_argument(
        "--ref-audio",
        "-r",
        type=str,
        required=True,
        help="Reference audio file for voice cloning",
    )
    generate_parser.add_argument(
        "--text",
        "-t",
        type=str,
        required=True,
        help="Text to synthesize",
    )
    generate_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="output.wav",
        help="Output audio file path (default: output.wav)",
    )
    generate_parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum mel tokens to generate per segment (default: 800 for v1.5, 1500 for v2.0)",
    )
    generate_parser.add_argument(
        "--max-text-tokens",
        type=int,
        default=120,
        help="Maximum text tokens per segment for long text splitting (default: 120)",
    )
    generate_parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: 1.0 for v1.5, 0.8 for v2.0)",
    )
    generate_parser.add_argument(
        "--top-k",
        type=int,
        default=30,
        help="Top-k sampling (default: 30)",
    )
    generate_parser.add_argument(
        "--top-p",
        type=float,
        default=0.8,
        help="Top-p (nucleus) sampling (default: 0.8)",
    )
    generate_parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=10.0,
        help="Repetition penalty to avoid repeated tokens (default: 10.0)",
    )
    generate_parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=None,
        help="Random seed for reproducible generation",
    )
    logging_options = generate_parser.add_mutually_exclusive_group()
    logging_options.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed timing and generation diagnostics",
    )
    logging_options.add_argument("--quiet", action="store_true", help="Suppress model and generation progress")
    generate_parser.add_argument(
        "--play",
        "-p",
        action="store_true",
        help="Play each completed segment while generating (macOS/Linux)",
    )
    generate_parser.add_argument(
        "--memory-limit",
        type=float,
        default=None,
        help="MLX graph memory guideline in GiB (default: 8 for v1.5, 12 for v2.0)",
    )
    generate_parser.add_argument(
        "--quantize",
        "-q",
        type=str,
        default="fp32",
        help="Runtime quantization (GPT only): 4, 8, or fp32 (default: fp32)",
    )
    generate_parser.add_argument(
        "--segment-overlap",
        type=int,
        default=50,
        help="Overlap duration (ms) for crossfade between segments (default: 50, 0 to disable)",
    )
    # v2.0 specific options
    generate_parser.add_argument(
        "--interval-silence",
        type=int,
        default=200,
        help="Silence duration (ms) between segments (default: 200)",
    )
    generate_parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=25,
        help="[v2.0/2.5] S2Mel diffusion/CFM sampling steps (default: 25)",
    )
    generate_parser.add_argument(
        "--cfg-rate",
        type=float,
        default=0.7,
        help="[v2.0/2.5] Classifier-Free Guidance rate (default: 0.7)",
    )
    generate_parser.add_argument(
        "--emotion",
        type=str,
        default=None,
        help="[v2.0/2.5] Emotion: happy/sad/angry/afraid/disgusted/melancholic/surprised/calm, or 'happy:0.8,sad:0.2'",
    )
    generate_parser.add_argument(
        "--emo-alpha",
        type=float,
        default=0.6,
        help="[v2.0/2.5] Emotion intensity 0.0-1.0 (0=reference audio, 1=full specified, default: 0.6)",
    )
    generate_parser.add_argument(
        "--speed",
        type=_parse_speed,
        default=1.0,
        help="Playback speed 0.5-2.0 (default: 1.0). Time-stretch without pitch change.",
    )
    generate_parser.add_argument(
        "--padding", choices=PADDING_MODES, default="mlx",
        help="Acoustic/vocoder padding: mlx keeps work on the device; numpy trades speed for lower MLX peak memory",
    )
    generate_parser.add_argument("--language", choices=("auto", *V25_LANGUAGES), default="auto", help="[2.5] Synthesis language")
    generate_parser.add_argument("--emotion-reference-audio", help="[2.5] Separate audio reference for emotion")
    generate_parser.add_argument("--emo-text", nargs="?", const="", help="[2.5] Infer emotion from the supplied text or the synthesis text")
    generate_parser.add_argument("--qwen-model", help="[2.5] Path to converted Qwen emotion weights")
    generate_parser.add_argument("--duration-factor", type=float, default=1.0, help="[2.5] Scale the generated speech duration")
    generate_parser.set_defaults(func=generate_command)

    # Speaker command (save pre-computed conditioning)
    speaker_parser = subparsers.add_parser(
        "speaker",
        help="Save pre-computed speaker conditioning for faster inference",
    )
    speaker_parser.add_argument(
        "--model",
        "-m",
        type=str,
        required=True,
        help="Path to converted MLX model directory",
    )
    speaker_parser.add_argument(
        "--ref-audio",
        "-r",
        type=str,
        required=True,
        help="Reference audio file",
    )
    speaker_parser.add_argument(
        "--output",
        "-o",
        type=str,
        required=True,
        help="Output .npz file path for speaker conditioning",
    )
    speaker_parser.add_argument(
        "--memory-limit",
        type=float,
        default=8.0,
        help="MLX graph memory guideline in GiB (default: 8)",
    )
    speaker_parser.set_defaults(func=speaker_command)

    for command in (generate_parser, speaker_parser):
        command.add_argument(
            "--cache-limit", type=_parse_cache_limit, metavar="GIB",
            help=f"MLX reusable buffer cache limit in GiB (default: {DEFAULT_CACHE_CAP_GB:g}, 0 disables caching)",
        )

    from mlx_indextts.webui import webui_command

    webui_parser = subparsers.add_parser("webui", help="Serve the local speech generation WebUI")
    webui_parser.add_argument("--models-dir", type=Path, default=Path("models"), help="Directory containing converted models")
    webui_parser.add_argument("--output-dir", type=Path, default=Path("test_outputs/webui"), help="Directory for generated WAV and NPZ files")
    webui_parser.add_argument("--port", type=int, default=7860, help="Local port (default: 7860)")
    webui_parser.add_argument("--references-dir", type=Path, default=Path("ref_audios"), help="Additional local audio presets")
    webui_parser.add_argument("--resident", action="store_true", help="Keep the current model loaded between jobs by default")
    webui_parser.set_defaults(func=webui_command)

    # Parse arguments
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    try:
        if args.command in {"generate", "speaker"}:
            if not Path(args.ref_audio).is_file():
                raise FileNotFoundError(f"Reference audio or speaker cache not found: {args.ref_audio}")
            emotion_reference = getattr(args, "emotion_reference_audio", None)
            if emotion_reference and not Path(emotion_reference).is_file():
                raise FileNotFoundError(f"Emotion reference audio not found: {emotion_reference}")
            if load_model is not None:
                return args.func(args, load_model)
        return args.func(args)
    except (FileNotFoundError, ModelFormatError, ManifestError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
