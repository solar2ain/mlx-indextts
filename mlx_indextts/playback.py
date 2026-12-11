"""Play completed speech segments while the synthesis thread keeps working."""

import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from io import BytesIO
from itertools import chain
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf


class SegmentPlayer:
    """Feed a local player on a worker thread, in generation order."""

    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.command = None
        self.pipe_args = None
        if sys.platform == "darwin":
            self.command = shutil.which("ffplay")
            if self.command:
                self.pipe_args = [
                    "-nodisp", "-autoexit", "-loglevel", "error", "-probesize", "32",
                    "-f", "s16le", "-sample_rate", str(sample_rate), "-i", "pipe:0",
                ]
            else:
                self.command = shutil.which("afplay")
        elif sys.platform == "linux":
            self.command = shutil.which("aplay")
            self.pipe_args = ["-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(sample_rate)]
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
            print("Live playback requires ffplay or afplay on macOS, or aplay on Linux.", file=sys.stderr)
        return self

    def submit(self, waveform: np.ndarray) -> None:
        if self.thread is not None and not self.stopped.is_set():
            self.queue.put(waveform)

    def _batches(self) -> Iterator[np.ndarray]:
        """Start with two ready chunks, then coalesce any audio already queued."""
        first_batch = True
        finished = False
        while not finished and not self.stopped.is_set():
            waveform = self.queue.get()
            if waveform is None:
                break
            chunks = [waveform]
            if first_batch:
                first_batch = False
                waveform = self.queue.get()
                if waveform is None:
                    finished = True
                else:
                    chunks.append(waveform)
            while not finished:
                try:
                    waveform = self.queue.get_nowait()
                except Empty:
                    break
                if waveform is None:
                    finished = True
                else:
                    chunks.append(waveform)
            if not self.stopped.is_set():
                yield chunks[0] if len(chunks) == 1 else np.concatenate(chunks)

    def _play(self) -> None:
        try:
            if self.pipe_args is not None:
                self._play_stream()
                return
            with TemporaryDirectory(prefix="mlx-indextts-play-") as temp:
                path = str(Path(temp) / "segment.wav")
                for waveform in self._batches():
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

    def _play_stream(self) -> None:
        batches = self._batches()
        first = next(batches, None)
        if first is None:
            return
        with subprocess.Popen(
            [self.command, *self.pipe_args], stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        ) as process:
            self.process = process
            assert process.stdin is not None
            if self.stopped.is_set():
                process.terminate()
            else:
                try:
                    for waveform in chain((first,), batches):
                        pcm = BytesIO()
                        sf.write(pcm, waveform, self.sample_rate, format="RAW", subtype="PCM_16", endian="LITTLE")
                        process.stdin.write(pcm.getbuffer())
                        process.stdin.flush()
                except BrokenPipeError:
                    pass  # Report the player's stderr after reaping it.
            _, stderr = process.communicate()
            if process.returncode and not self.stopped.is_set():
                raise RuntimeError(stderr.decode(errors="replace").strip() or "Audio player failed")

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
