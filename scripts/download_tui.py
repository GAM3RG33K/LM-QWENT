#!/usr/bin/env python3
"""Interactively download the pinned Qwen4 checkpoint."""

import argparse
import curses
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from verify_qwen4 import FILES, ROOT, partial_path


def file_progress(directory):
    progress = []
    for name, (total, _) in FILES.items():
        final = directory / name
        partial = partial_path(final)
        # Rename can happen between the two stat calls.
        sizes = []
        for path in (partial, final):
            try:
                sizes.append(path.stat().st_size)
            except FileNotFoundError:
                continue
        progress.append((Path(name).name, min(max(sizes, default=0), total), total))
    return progress


def render(screen, directory, status, details):
    height, width = screen.getmaxyx()
    screen.erase()
    progress = file_progress(directory)
    done = sum(size for _, size, _ in progress)
    total = sum(size for _, _, size in progress)
    bar_width = max(1, min(48, width - 10))
    filled = done * bar_width // total
    lines = [
        "Qwen4-35B-A3B  ·  Unsloth UD-IQ1_S",
        str(directory),
        "",
        f"{status}  ·  {done / 1e9:.2f} / {total / 1e9:.2f} GB",
        f"[{'=' * filled}{'-' * (bar_width - filled)}] {done / total:.1%}",
        "",
        *[f"{size / 1e9:5.2f} / {limit / 1e9:5.2f} GB  {name}"
          for name, size, limit in progress],
        "",
        "Space  Start / Pause / Resume    Q  Quit",
        "",
        *details,
    ]
    for row, line in enumerate(lines[:height - 1]):
        screen.addnstr(row, 0, line, max(0, width - 1))
    screen.refresh()


def run(screen, directory):
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    screen.timeout(250)
    worker = None
    status = "Ready"
    stopping = None
    quitting = False
    with tempfile.TemporaryDirectory(prefix="lmq-download-") as temp:
        output_path = Path(temp) / "status.log"
        with output_path.open("ab") as output:
            try:
                while True:
                    if worker is not None and worker.poll() is not None:
                        code = worker.returncode
                        status = ("Verified" if code == 0 else
                                  "Paused" if stopping is not None else "Failed · Space to retry")
                        worker = None
                        stopping = None
                    if quitting and worker is None:
                        break
                    if stopping is not None and time.monotonic() - stopping > 5:
                        worker.kill()
                        stopping = time.monotonic()
                    details = output_path.read_text(errors="replace").splitlines()[-4:]
                    render(screen, directory, status, details)
                    key = screen.getch()
                    if key in (ord("q"), ord("Q")):
                        quitting = True
                    if quitting or key == ord(" "):
                        if worker is not None:
                            if stopping is None:
                                try:
                                    worker.send_signal(signal.SIGINT)
                                except ProcessLookupError:
                                    pass
                                stopping = time.monotonic()
                                status = "Pausing"
                        elif not quitting and status != "Verified":
                            output.truncate(0)
                            worker = subprocess.Popen(
                                [sys.executable, "-u", str(ROOT / "scripts/verify_qwen4.py"),
                                 str(directory), "--download-only"],
                                stdin=subprocess.DEVNULL, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True,
                            )
                            status = "Downloading / verifying"
            finally:
                if worker is not None and worker.poll() is None:
                    worker.send_signal(signal.SIGINT)
                    try:
                        worker.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait()
            return output_path.read_text(errors="replace").splitlines()[-4:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, metavar="MODEL_DIR")
    directory = parser.parse_args().model_dir.expanduser().resolve()
    if directory.is_relative_to(ROOT):
        parser.error("Choose a model directory outside the repository.")
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("Run the downloader in an interactive terminal.")
    try:
        details = curses.wrapper(run, directory)
    except KeyboardInterrupt:
        return 130
    if details:
        print("\n".join(details))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
