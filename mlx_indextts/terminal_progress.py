"""Render interactive CLI progress on a single terminal line."""

import os
import re
from shutil import get_terminal_size
from typing import TextIO

_STEP = re.compile(r"^(?:Generating segment (\d+)/(\d+)|Segment (\d+)/(\d+) ready)$")
_LOAD = re.compile(r"^\[(\d+)/(\d+)\] (Loading .+)$")


class TerminalProgress:
    def __init__(self, stream: TextIO):
        self.stream = stream
        self.active = False
        self.color = "NO_COLOR" not in os.environ

    def __call__(self, message: str) -> None:
        if match := _STEP.fullmatch(message):
            if match[1]:
                index, total = int(match[1]), int(match[2])
                self.bar(index - 1, total, f"Segment {index}/{total}")
            else:
                index, total = int(match[3]), int(match[4])
                self.bar(index, total, f"{index}/{total} segments ready")
        elif match := _LOAD.fullmatch(message):
            index, total = int(match[1]), int(match[2])
            self.bar(index - 1, total, f"{index}/{total} {match[3]}")
        else:
            self.finish()
            print(message, file=self.stream, flush=True)

    def bar(self, complete: int, total: int, label: str) -> None:
        columns = get_terminal_size().columns
        label = label[:max(columns - 4, 0)]
        width = min(28, max(columns - len(label) - 4, 0))
        complete_width = complete * width // total
        filled, empty = "━" * complete_width, "─" * (width - complete_width)
        if self.color and width:
            filled = f"\x1b[38;5;141m{filled}\x1b[0m"
            empty = f"\x1b[2m{empty}\x1b[0m"
        self.stream.write(f"\r\x1b[2K{filled}{empty}  {label}")
        self.stream.flush()
        self.active = True

    def finish(self) -> None:
        if self.active:
            self.stream.write("\n")
            self.stream.flush()
            self.active = False
