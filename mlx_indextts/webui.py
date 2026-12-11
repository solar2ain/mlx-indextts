"""Serve a local browser interface for the existing MLX-IndexTTS commands."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import quote, urlsplit
from uuid import uuid4

from mlx_indextts.qwen_emotion import EMOTION_ORDER
from mlx_indextts.webui_options import arguments, emotion_arguments, schema
from mlx_indextts.webui_worker import DONE

ASSETS = Path(__file__).with_name("webui_static")
SAMPLES = {
    "girl": ("温暖少女", "温暖少女.mp3"),
    "friend": ("温暖闺蜜", "温暖闺蜜.mp3"),
    "voice01": ("Voice 01", "voice_01.wav"),
}
MAX_REFERENCE_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = 2 * (MAX_REFERENCE_BYTES * 4 // 3) + 512 * 1024
MAX_TEXT_LENGTH = 10_000
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aiff"}
STATIC_FILES = {
    "/": "index.html",
    "/styles.css": "styles.css",
    "/app.js": "app.js",
    "/i18n.js": "i18n.js",
    "/favicon.png": "favicon.png",
}
MIME_TYPES = {".wav": "audio/wav", ".npz": "application/octet-stream"}


@dataclass(frozen=True)
class Model:
    path: Path
    version: str
    quantize_bits: int | None
    revision: str | None
    max_mel_tokens: int | None = None


@dataclass(frozen=True)
class Sample:
    name: str
    path: Path
    local: bool = False


@dataclass
class Job:
    id: str
    action: str
    model: str
    output: Path
    name: str = ""
    lines: deque[str] = field(default_factory=lambda: deque(maxlen=120))
    status: str = "running"
    process: subprocess.Popen | None = field(default=None, repr=False)
    output_ready: bool = False


def stop_process(process: subprocess.Popen, sig: signal.Signals = signal.SIGTERM) -> None:
    """Stop the generation worker and any system playback it started."""
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def legacy_preset_signature(model_dir: Path, version: str) -> str | None:
    """Identify the reference encoder behind a bundled legacy NPZ."""
    filenames = ("config.json", "gpt.safetensors") if version == "1.5" else (
        "config.yaml", "s2mel.safetensors", "vq2emb.safetensors", "wav2vec2bert_stats.pt",
    )
    digest = sha256()
    for filename in filenames:
        path = model_dir / filename
        if not path.is_file():
            return None
        with path.open("rb") as source:
            digest.update(f"{filename}:{path.stat().st_size}:".encode())
            digest.update(source.read(65536))
    return digest.hexdigest()


def discover_models(root: Path) -> dict[str, Model]:
    from mlx_indextts.cli import detect_mlx_version

    if not root.is_dir():
        return {}
    found = {}
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path / "gpt.safetensors").is_file():
            try:
                version = detect_mlx_version(path)
                config = json.loads((path / "config.json").read_text())
                manifest = json.loads((path / "model_manifest.json").read_text()) if version == "2.5" else {}
                bits = (manifest.get("quantization") or {}).get("bits") or config.get("quantize_bits")
                revision = manifest.get("source_revision") if version == "2.5" else legacy_preset_signature(path, version)
                gpt = config.get("gpt")
                max_mel_tokens = gpt.get("max_mel_tokens") if isinstance(gpt, dict) else None
                if type(max_mel_tokens) is not int or max_mel_tokens < 1:
                    max_mel_tokens = None
                found[path.name] = Model(path.resolve(), version, bits, revision, max_mel_tokens)
            except (OSError, ValueError):
                continue
    return dict(sorted(found.items(), key=lambda item: item[1].version, reverse=True))


def discover_samples(local_root: Path) -> dict[str, Sample]:
    bundled = ASSETS / "samples"
    samples = {identifier: Sample(name, bundled / file) for identifier, (name, file) in SAMPLES.items()}
    names = {unicodedata.normalize("NFC", sample.path.stem) for sample in samples.values()}
    try:
        ignored_names = {
            unicodedata.normalize("NFC", name.strip())
            for name in (local_root / ".webui-ignore").read_text(encoding="utf-8").splitlines()
        }
    except (OSError, UnicodeError):
        ignored_names = set()
    for directory, local in ((bundled, False), (local_root, True)):
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir(), key=lambda file: file.stem.casefold()):
            name = unicodedata.normalize("NFC", path.stem)
            if (
                path.is_symlink() or not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS
                or name.startswith(("output_", ".")) or name in names or (local and name in ignored_names)
            ):
                continue
            identifier = sha256(name.encode()).hexdigest()[:18]
            samples[identifier] = Sample(name, path, local)
            names.add(name)
    return samples


class WebUI:
    def __init__(
        self, models_dir: Path, output_dir: Path, references_dir: Path = Path("ref_audios"),
        *, resident: bool = False,
    ):
        self.models_dir = models_dir.resolve()
        self.models = discover_models(self.models_dir)
        self.output_dir = output_dir.resolve()
        self.samples = discover_samples(references_dir.resolve())
        self.resident_default = resident
        self.resident: subprocess.Popen | None = None
        self.resident_key: tuple | None = None
        self.resident_model: str | None = None
        self.jobs: dict[str, Job] = {}
        self.lock = Lock()
        self.presets = self.load_presets()
        for sidecar in self.output_dir.glob("*/speaker.json"):
            try:
                data = json.loads(sidecar.read_text())
                identifier = sidecar.parent.name
                path = sidecar.with_name("speaker.npz")
                if (
                    re.fullmatch(r"[0-9a-f]{32}", identifier) and not sidecar.parent.is_symlink()
                    and path.is_file() and not path.is_symlink()
                ):
                    self.jobs[identifier] = Job(
                        identifier, "speaker", data["model"], path, data["name"], status="done",
                    )
            except (KeyError, OSError, ValueError):
                continue

    def load_presets(self) -> dict[tuple[str, str, str], Path]:
        root = ASSETS / "presets"
        if not (root / "manifest.json").is_file():
            return {}
        info = json.loads((root / "manifest.json").read_text())
        samples = {sample.name: identifier for identifier, sample in self.samples.items() if not sample.local}
        presets = {
            ("2.5", info["revision"], samples[name]): root / (name + ".npz")
            for name in info["speakers"] if name in samples
        }
        for record in info.get("legacy", []):
            if record["speaker"] not in samples:
                continue
            for revision in record["signatures"]:
                presets[record["version"], revision, samples[record["speaker"]]] = root / record["file"]
        return {key: path for key, path in presets.items() if path.is_file()}

    def cache_options(self) -> list[dict]:
        with self.lock:
            return [
                {"id": job.id, "name": job.name, "model": job.model}
                for job in reversed(list(self.jobs.values()))
                if job.action == "speaker" and job.status == "done"
            ]

    def stop_resident(self) -> None:
        if self.resident is not None:
            if self.resident.poll() is None:
                stop_process(self.resident)
            if self.resident.stdin is not None:
                try:
                    self.resident.stdin.close()
                except BrokenPipeError:
                    pass
            if self.resident.stdout is not None:
                self.resident.stdout.close()
        self.resident = None
        self.resident_key = None
        self.resident_model = None

    def active(self) -> bool:
        return any(job.status in {"running", "stopping"} for job in self.jobs.values())

    def stop_job(self, identifier: str) -> None:
        with self.lock:
            job = self.jobs.get(identifier)
            if job is None:
                raise FileNotFoundError("找不到这个合成任务。")
            if job.status == "running" and job.process is not None:
                job.status = "stopping"
                stop_process(job.process, signal.SIGINT)

    def launch(self, command: list[str], job: Job, resident: bool) -> subprocess.Popen:
        settings = dict(
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", start_new_session=True,
        )
        if not resident:
            self.stop_resident()
            return subprocess.Popen([sys.executable, "-u", "-m", "mlx_indextts.cli", *command], **settings)
        model = self.models[job.model]
        defaults = {
            "--memory-limit": {"1.5": "8.0", "2.0": "12.0", "2.5": None}[model.version],
            "--quantize": "fp32",
        }
        if job.action == "speaker":
            defaults["--memory-limit"] = "8.0"
        # The model is shared only when all load-related CLI options agree.
        for flag in defaults:
            if flag in command:
                defaults[flag] = command[command.index(flag) + 1]
        if model.quantize_bits:
            defaults["--quantize"] = str(model.quantize_bits)
        key = (model.path, tuple(defaults.values()))
        if self.resident is None or self.resident.poll() is not None or key != self.resident_key:
            self.stop_resident()
            self.resident = subprocess.Popen(
                [sys.executable, "-u", "-m", "mlx_indextts.webui_worker"], stdin=subprocess.PIPE, **settings,
            )
            self.resident_key = key
        assert self.resident.stdin is not None
        self.resident.stdin.write(json.dumps([job.id, command]) + "\n")
        self.resident.stdin.flush()
        return self.resident

    def remove_cache(self, identifier: str) -> None:
        with self.lock:
            if self.active():
                raise RuntimeError("等当前任务完成后再删除音色。")
            job = self.jobs.get(identifier)
            if job is None or job.action != "speaker" or job.status != "done":
                raise FileNotFoundError("找不到这份预制音色。")
            job.output.unlink()
            del self.jobs[identifier]
            job.output.with_suffix(".json").unlink(missing_ok=True)

    def start(self, request: dict) -> Job:
        label = request.get("model")
        if not isinstance(label, str) or label not in self.models:
            raise ValueError("请选择可用的已转换模型。")
        action = request.get("action")
        if action not in ("generate", "speaker"):
            raise ValueError("无效的合成操作。")

        with self.lock:
            if self.active():
                raise RuntimeError("已有任务正在运行，请等它完成。")
            job_id = uuid4().hex
            directory = self.output_dir / job_id
            directory.mkdir(parents=True)
            output = directory / ("speech.wav" if action == "generate" else "speaker.npz")
            job = Job(job_id, action, label, output)
            try:
                reference, job.name = self.reference(request.get("reference"), job)
                version = self.models[label].version
                command = [job.action, "-m", str(self.models[label].path), "-r", str(reference), "-o", str(output)]
                settings = request.get("settings", {})
                if not isinstance(settings, dict):
                    raise ValueError("合成参数格式无效。")
                if self.models[label].quantize_bits:
                    settings = {**settings, "quantize": "fp32"}
                command.extend(arguments(settings, version, speaker=action == "speaker"))
                if action == "generate":
                    command.extend(self.generation_args(request, job, version))
                resident = request.get("resident", self.resident_default) is True
                process = self.launch(command, job, resident)
            except (ValueError, OSError):
                shutil.rmtree(directory)
                raise
            self.jobs[job.id] = job
            job.process = process
            Thread(target=self.collect, args=(process, job, resident), daemon=True).start()
            return job

    def reference(self, value: object, job: Job, *, emotion: bool = False) -> tuple[Path, str]:
        if not isinstance(value, dict):
            raise ValueError("请选择一个参考音频或 NPZ。")
        kind, identifier = value.get("kind"), value.get("id")
        if kind in ("sample", "preset") and isinstance(identifier, str) and identifier in self.samples:
            sample = self.samples[identifier]
            if kind == "sample":
                return sample.path, sample.name
            model = self.models[job.model]
            preset = self.presets.get((model.version, model.revision, identifier))
            if not emotion and job.action == "generate" and preset:
                return preset, sample.name
            raise ValueError("当前模型不适用这份内置预制音色。")
        if kind == "cache" and isinstance(identifier, str):
            cache = self.jobs.get(identifier)
            if (
                not emotion and job.action == "generate" and cache is not None and cache.action == "speaker"
                and cache.status == "done" and cache.model == job.model and cache.output.is_file()
            ):
                return cache.output, cache.name
            raise ValueError("请选择用当前模型预制的 NPZ。")
        if kind == "upload":
            name, encoded = value.get("name"), value.get("data")
            if not isinstance(name, str) or not isinstance(encoded, str):
                raise ValueError("上传的文件无效。")
            suffix = Path(name).suffix.lower()
            allowed = AUDIO_EXTENSIONS | {".npz"} if job.action == "generate" and not emotion else AUDIO_EXTENSIONS
            if suffix not in allowed:
                raise ValueError("请选择受支持的参考音频或用于合成的 NPZ。")
            try:
                data = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise ValueError("无法读取上传的文件。") from exc
            if not data or len(data) > MAX_REFERENCE_BYTES:
                raise ValueError("参考文件须小于或等于 16 MB，且不能为空。")
            path = job.output.with_name(("emotion" if emotion else "reference") + suffix)
            path.write_bytes(data)
            return path, Path(name).stem[:120]
        raise ValueError("请选择一个参考音频或 NPZ。")

    def generation_args(self, request: dict, job: Job, version: str) -> list[str]:
        text = request.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_LENGTH or "\0" in text:
            raise ValueError("请输入 1–10,000 字符的合成文本。")
        args = [f"--text={text.strip()}"]
        mode = request.get("emotion", "reference")
        if version == "2.5" and mode == "audio":
            reference, _ = self.reference(request.get("emotionReference"), job, emotion=True)
            args.extend(["--emotion-reference-audio", str(reference)])
        else:
            args.extend(emotion_arguments(mode, request, version))
        if request.get("play") is True:
            args.append("--play")
        return args

    def collect(self, process: subprocess.Popen, job: Job, resident: bool) -> None:
        assert process.stdout is not None
        prefix = f"{DONE}{job.id}:"
        code, loaded = 1, 0
        for line in process.stdout:
            if resident and line.startswith(prefix):
                code, loaded = map(int, line.removeprefix(prefix).split(":"))
                break
            if line.strip():
                with self.lock:
                    job.lines.append(line.strip()[:1000])
                    if job.action == "generate" and line.startswith("Audio saved"):
                        job.output_ready = True
        if not resident:
            process.stdout.close()
            code = process.wait()
        succeeded = code == 0 and job.output.is_file()
        with self.lock:
            if job.status == "stopping":
                job.status = "cancelled"
            else:
                if succeeded and job.action == "speaker":
                    try:
                        temporary = job.output.with_suffix(".json.tmp")
                        temporary.write_text(json.dumps({"name": job.name, "model": job.model}, ensure_ascii=False))
                        temporary.replace(job.output.with_suffix(".json"))
                    except OSError as exc:
                        succeeded = False
                        job.lines.append(str(exc))
                job.status = "done" if succeeded else "failed"
            if resident and self.resident is process:
                self.resident_model = job.model if loaded else None
                if process.poll() is not None:
                    self.stop_resident()
            job.process = None


class Handler(BaseHTTPRequestHandler):
    server: LocalServer

    def log_request(self, code="-", size="-") -> None:
        if str(code).startswith(("4", "5")):
            super().log_request(code, size)

    def reply_json(self, data: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def file(self, path: Path, *, download: bool = False) -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        start, end = 0, path.stat().st_size - 1
        length = end + 1
        header = self.headers.get("Range")
        if header:
            byte_range = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", header)
            if byte_range and byte_range[1]:
                start = int(byte_range[1])
                end = min(end, int(byte_range[2])) if byte_range[2] else end
            elif byte_range and byte_range[2]:
                start = max(0, length - int(byte_range[2]))
            if not byte_range or start > end or not (byte_range[1] or byte_range[2]):
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{length}")
                self.end_headers()
                return
        self.send_response(HTTPStatus.PARTIAL_CONTENT if header else HTTPStatus.OK)
        self.send_header("Content-Type", MIME_TYPES.get(path.suffix) or mimetypes.guess_type(path)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        if header:
            self.send_header("Content-Range", f"bytes {start}-{end}/{length}")
        if download:
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(path.name)}")
        self.end_headers()
        try:
            with path.open("rb") as source:
                source.seek(start)
                remaining = end - start + 1
                while remaining:
                    chunk = source.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def local_request(self) -> bool:
        port = self.server.server_port
        host = self.headers.get("Host")
        if host in (f"127.0.0.1:{port}", f"localhost:{port}"):
            if self.headers.get("Origin") in (None, f"http://{host}"):
                return True
        self.reply_json({"error": "请通过本机 WebUI 地址访问。"}, HTTPStatus.FORBIDDEN)
        return False

    def do_GET(self) -> None:
        if not self.local_request():
            return
        url = urlsplit(self.path)
        path, app = url.path, self.server.app
        if path in STATIC_FILES:
            self.file(ASSETS / STATIC_FILES[path])
        elif path == "/api/options":
            self.reply_json({
                "models": [
                    {"id": label, "version": model.version, "quantize": model.quantize_bits,
                     "maxMelTokens": model.max_mel_tokens,
                     "presets": [
                         key for version, revision, key in app.presets
                         if (version, revision) == (model.version, model.revision)
                     ]}
                    for label, model in app.models.items()
                ],
                "modelsDir": str(app.models_dir),
                "samples": [{"id": key, "name": sample.name, "local": sample.local} for key, sample in app.samples.items()],
                "caches": app.cache_options(),
                "parameters": schema(),
                "emotions": EMOTION_ORDER,
                "residentDefault": app.resident_default,
                "residentModel": app.resident_model,
                "referenceLimit": MAX_REFERENCE_BYTES,
                "textLimit": MAX_TEXT_LENGTH,
            })
        elif path.startswith("/samples/") and path.removeprefix("/samples/") in app.samples:
            self.file(app.samples[path.removeprefix("/samples/")].path)
        elif match := re.fullmatch(r"/api/jobs/([0-9a-f]{32})(/file)?", path):
            with app.lock:
                job = app.jobs.get(match[1])
                if job and not match[2]:
                    payload = {
                        "status": job.status, "lines": list(job.lines), "residentModel": app.resident_model,
                        "voice": job.name, "outputReady": job.output_ready,
                    }
            if not job:
                self.send_error(HTTPStatus.NOT_FOUND)
            elif not match[2]:
                self.reply_json(payload)
            elif job.status == "done" or (job.status == "cancelled" and job.output_ready):
                self.file(job.output, download=url.query == "download=1")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:
        if not self.local_request():
            return
        app = self.server.app
        try:
            if self.path == "/api/resident":
                with app.lock:
                    if app.active():
                        raise RuntimeError("等当前任务完成后再释放模型。")
                    app.stop_resident()
            elif match := re.fullmatch(r"/api/caches/([0-9a-f]{32})", self.path):
                app.remove_cache(match[1])
            elif match := re.fullmatch(r"/api/jobs/([0-9a-f]{32})", self.path):
                app.stop_job(match[1])
            else:
                raise FileNotFoundError("找不到资源。")
        except FileNotFoundError as exc:
            self.reply_json({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        except RuntimeError as exc:
            self.reply_json({"error": str(exc)}, HTTPStatus.CONFLICT)
        except OSError as exc:
            self.reply_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            self.reply_json({"removed": True})

    def do_POST(self) -> None:
        if not self.local_request():
            return
        if self.path != "/api/jobs":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if self.headers.get_content_type() != "application/json":
            self.reply_json({"error": "请求须使用 JSON。"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_REQUEST_BYTES:
            self.reply_json({"error": "请求为空或超过上传限制。"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        try:
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict):
                raise ValueError("请求格式无效。")
            job = self.server.app.start(request)
        except (json.JSONDecodeError, UnicodeError):
            self.reply_json({"error": "无法读取请求。"}, HTTPStatus.BAD_REQUEST)
        except ValueError as exc:
            self.reply_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self.reply_json({"error": str(exc)}, HTTPStatus.CONFLICT)
        except OSError as exc:
            self.reply_json({"error": f"无法启动合成任务。{exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            self.reply_json({"id": job.id}, HTTPStatus.ACCEPTED)


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port: int, app: WebUI):
        self.app = app
        super().__init__(("127.0.0.1", port), Handler)


def webui_command(args) -> None:
    app = WebUI(
        args.models_dir, args.output_dir, args.references_dir,
        resident=args.resident,
    )
    with LocalServer(args.port, app) as server:
        print(f"MLX IndexTTS WebUI: http://127.0.0.1:{server.server_port}", flush=True)
        if not app.models:
            print(f"No converted models found in {app.models_dir}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with app.lock:
                for job in app.jobs.values():
                    if job.process is not None and job.process is not app.resident:
                        stop_process(job.process)
                app.stop_resident()
