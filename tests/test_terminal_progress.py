from io import StringIO

from mlx_indextts.terminal_progress import TerminalProgress


def test_terminal_overwrites_progress_and_leaves_a_completed_line(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "80")
    stream = StringIO()
    progress = TerminalProgress(stream)
    progress("Generating segment 1/2")
    progress("Segment 1/2 ready")
    progress("Generating segment 2/2")
    progress("Segment 2/2 ready")
    progress("Audio saved to output.wav")
    progress.finish()
    log = stream.getvalue()
    assert log.count("\r\x1b[2K") == 4
    assert "━" * 28 + "  2/2 segments ready\nAudio saved to output.wav\n" in log
