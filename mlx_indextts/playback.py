"""Play completed speech segments while the synthesis thread keeps working."""

import shutil
import subprocess
import sys
import threading
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf


class SegmentPlayer:
    """Feed a local player on a worker thread, in generation order."""

    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        command = {"darwin": "afplay", "linux": "aplay"}.get(sys.platform)
        self.command = shutil.which(command) if command else None
        self.queue: Queue[np.ndarray | None] = Queue()
        self.stopped = threading.Event()
        self.process: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.error: str | None = None

    def __enter__(self):
        if self.command:
            self.thread = threading.Thread(target=self._play, name="mlx-indextts-playback", daemon=True)
            self.thread.start()
        else:
            print("Live playback requires afplay on macOS or aplay on Linux.", file=sys.stderr)
        return self

    def submit(self, waveform: np.ndarray) -> None:
        if self.thread is not None and not self.stopped.is_set():
            self.queue.put(waveform)

    def _play(self) -> None:
        try:
            with TemporaryDirectory(prefix="mlx-indextts-play-") as temp:
                path = str(Path(temp) / "segment.wav")
                while not self.stopped.is_set():
                    waveform = self.queue.get()
                    if waveform is None or self.stopped.is_set():
                        break
                    sf.write(path, waveform, self.sample_rate)
                    with subprocess.Popen(
                        [self.command, path], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
                    ) as process:
                        self.process = process
                        if self.stopped.is_set():
                            process.terminate()
                        _, stderr = process.communicate()
                        if process.returncode and not self.stopped.is_set():
                            raise RuntimeError(stderr.decode(errors="replace").strip() or "Audio player failed")
        except (OSError, RuntimeError) as exc:
            self.error = str(exc)
            self.stopped.set()
        finally:
            self.process = None

    def _cancel(self) -> None:
        self.stopped.set()
        process = self.process
        if process is not None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass

    def __exit__(self, exc_type, exc_value, traceback):
        if self.thread is None:
            return
        if exc_type is not None:
            self._cancel()
        self.queue.put(None)
        try:
            self.thread.join()
        except KeyboardInterrupt:
            self._cancel()
            self.thread.join()
            raise
        if self.error:
            print(f"Live playback failed: {self.error}", file=sys.stderr)
