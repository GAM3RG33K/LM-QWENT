#!/usr/bin/env python3
"""Interactively download a pinned Qwen4 checkpoint (default: Unsloth UD-IQ1_S; --uncensored: OpenUncensored IQ1_M; --4bit: both IQ4_XS ones)."""

import argparse
import curses
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import verify_qwen4 as vq
from verify_qwen4 import ROOT, partial_path

PROFILE = "standard"


def file_progress(directory):
    progress = []
    for name, (total, _) in vq.FILES.items():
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
        vq.PROFILES[PROFILE]["label"],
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
        *vq.PROFILES[PROFILE]["notice"],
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
                                 str(directory), "--download-only", "--profile", PROFILE],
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
    parser.add_argument("--uncensored", "--unsensored", dest="uncensored", action="store_true",
                        help="download the OpenUncensored IQ1_M fine-tune (21.8 GB) instead of the Unsloth checkpoint")
    parser.add_argument("--4bit", dest="four_bit", action="store_true",
                        help="download the 4-bit checkpoints instead of the 1-bit ones: Unsloth UD-IQ4_XS and OpenUncensored IQ4_XS "
                             "(about 66 GB in all; with --uncensored only the uncensored one, about 33 GB)")
    args = parser.parse_args()
    global PROFILE
    if args.four_bit:
        profiles = ["uncensored-iq4xs"] if args.uncensored else list(vq.FOUR_BIT_PROFILES)
    else:
        profiles = ["uncensored" if args.uncensored else "standard"]
    directory = args.model_dir.expanduser().resolve()
    if directory.is_relative_to(ROOT):
        parser.error("Choose a model directory outside the repository.")
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        parser.error("Run the downloader in an interactive terminal.")
    for PROFILE in profiles:
        vq.select_profile(PROFILE)
        print(f"== {vq.PROFILES[PROFILE]['label']}", flush=True)
        try:
            details = curses.wrapper(run, directory)
        except KeyboardInterrupt:
            return 130
        if details:
            print("\n".join(details))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
