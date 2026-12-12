#!/usr/bin/env python3
"""Download Qwen4 resumably and collect evidence from a llama.cpp reference run."""
import argparse
import fcntl
import hashlib
import http.client
import json
from pathlib import Path
import platform
import shutil
import socket
import struct
import subprocess
import time
from datetime import datetime, timezone
from urllib.error import URLError
from urllib.request import Request, urlopen
import zlib

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c"
FILES = {
    "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf":
        (9752076384, "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee"),
    "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf":
        (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
    "mmproj-F16.gguf":
        (899283200, "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6"),
}
REMOTE_PREFIX = ""     # local sub-folder that is not part of the remote file name

# Checkpoints the downloader can fetch. Sizes and SHA-256 come from the Hugging Face file listing at the pinned revision.
PROFILES = {
    "standard": {
        "label": "Qwen4-35B-A3B  ·  Unsloth UD-IQ1_S",
        "repo": REPO, "revision": REVISION, "files": dict(FILES), "prefix": "",
        "notice": [],
    },
    "uncensored": {
        "label": "Qwen4-35B-A3B Uncensored  ·  OpenUncensored IQ1_M (bartowski)",
        "repo": "bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF",
        "revision": "e5f9144f581c49e996fcd679039991ca77d894e1",
        "files": {
            "uncensored/OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ1_M.gguf":
                (21796426624, "3d09b2d11353620abe4855c65fdeb810bf50d696223349d2c4ccbcbfad7b0c61"),
            "uncensored/mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf":
                (899283680, "7535e90d61ebe72f0e81594ca37bb68f18ff0ddd45cfe7cb295bb7126f2f1186"),
        },
        "prefix": "uncensored/",
        "notice": ["Community fine-tune with refusals removed (Apache-2.0).",
                   "Not evaluated by this project. Run it with: lmq chat MODEL_DIR/uncensored -i"],
    },
    "standard-iq4xs": {
        "label": "Qwen4-35B-A3B  ·  Unsloth UD-IQ4_XS, larger and closer to the original",
        "repo": REPO, "revision": REVISION,
        "files": {
            "standard-iq4xs/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf":
                (20516282464, "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"),
            "standard-iq4xs/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf":
                (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
            "standard-iq4xs/mmproj-F16.gguf":
                (899283200, "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6"),
        },
        "prefix": "standard-iq4xs/",
        "notice": ["4-bit mix: about 32 GB, slower than UD-IQ1_S but closer to the original model.",
                   "Run it with: lmq chat MODEL_DIR/standard-iq4xs -i"],
    },
    "uncensored-iq4xs": {
        "label": "Qwen4-35B-A3B Uncensored  ·  OpenUncensored IQ4_XS (bartowski), larger and closer to the original",
        "repo": "bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF",
        "revision": "e5f9144f581c49e996fcd679039991ca77d894e1",
        "files": {
            "uncensored-iq4xs/OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf":
                (32227349376, "487379b7dffdb9c6b802c392b6f59fb04398a4045a20750fcae8ad106b16ce4f"),
            "uncensored-iq4xs/mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf":
                (899283680, "7535e90d61ebe72f0e81594ca37bb68f18ff0ddd45cfe7cb295bb7126f2f1186"),
        },
        "prefix": "uncensored-iq4xs/",
        "notice": ["Community fine-tune with refusals removed (Apache-2.0), 4-bit mix: about 32 GB, slower than IQ1_M.",
                   "Not evaluated by this project. Run it with: lmq chat MODEL_DIR/uncensored-iq4xs -i"],
    },
}


def select_profile(name):
    """Point REPO, REVISION and FILES at a profile (FILES is updated in place so importers see it)."""
    global REPO, REVISION, REMOTE_PREFIX
    profile = PROFILES[name]
    REPO, REVISION, REMOTE_PREFIX = profile["repo"], profile["revision"], profile["prefix"]
    FILES.clear()
    FILES.update(profile["files"])
    return profile


ROOT = Path(__file__).resolve().parents[1]
HEADROOM = 2 * 1024**3


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def partial_path(path):
    return path.with_name(path.name + ".part")


def download_file(path, name, size, digest, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = partial_path(path)
    remote = name[len(REMOTE_PREFIX):] if REMOTE_PREFIX and name.startswith(REMOTE_PREFIX) else name
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{remote}"
    with partial.open("ab") as output:
        start = output.tell()
        record("download_start", file=name, offset=start, bytes=size)
        while start < size:
            end = min(start + 64 * 1024**2, size) - 1
            # A distinct query per range avoids cached partial responses.
            request = Request(f"{url}?slice={start}-{end}",
                              headers={"Range": f"bytes={start}-{end}"})
            with urlopen(request, timeout=60) as response:
                expected = f"bytes {start}-{end}/{size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Invalid HTTP range for {name} at byte {start}")
                remaining = end - start + 1
                while remaining:
                    data = response.read(min(1024**2, remaining))
                    if not data:
                        raise ValueError(f"Incomplete response for {name} at byte {output.tell()}")
                    output.write(data)
                    remaining -= len(data)
            output.flush()
            start = end + 1
            record("download_progress", file=name, bytes_written=start, bytes=size)
    if partial.stat().st_size != size or sha256(partial) != digest:
        raise ValueError(f"Checksum mismatch for {partial}. Move it aside and retry.")
    partial.replace(path)


def verify_or_download(directory, offline, record):
    pending = []
    remaining = 0
    for name, (size, digest) in FILES.items():
        path = directory / name
        if path.is_file():
            if path.stat().st_size != size or sha256(path) != digest:
                raise ValueError(f"Invalid completed file: {path}. Move it aside and retry.")
            record("file_verified", file=name, bytes=size, sha256=digest)
            continue
        pending.append(name)
        partial = partial_path(path)
        partial_bytes = partial.stat().st_size if partial.exists() else 0
        if partial_bytes > size:
            raise ValueError(f"Oversized partial file: {partial}. Move it aside and retry.")
        remaining += size - partial_bytes
    if not pending:
        return
    if offline:
        raise ValueError(f"Offline mode needs these files: {', '.join(pending)}")
    free = shutil.disk_usage(directory).free
    record("download_preflight", free_bytes=free, remaining_bytes=remaining,
           reserve_bytes=HEADROOM, files=pending)
    if free < remaining + HEADROOM:
        raise ValueError(f"Free {remaining + HEADROOM - free} more bytes, then rerun with the same directory.")
    for name in pending:
        size, digest = FILES[name]
        download_file(directory / name, name, size, digest, record)
        record("file_verified", file=name, bytes=size, sha256=digest)


def api(url, payload=None, timeout=20):
    request = Request(url, data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def red_image():
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data)))

    pixels = (b"\x00" + b"\xff\x00\x00" * 224) * 224
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def reference_run(directory, server, report_dir, record):
    import base64
    import re

    version = subprocess.run([server, "--version"], capture_output=True, text=True, timeout=30)
    record("reference_version", output=version.stdout + version.stderr)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    command = [server, "-m", str(directory / next(iter(FILES))),
               "--mmproj", str(directory / "mmproj-F16.gguf"),
               "--host", "127.0.0.1", "--port", str(port),
               "-c", "1024", "-np", "1", "-b", "128", "-ub", "64",
               "-ngl", "0", "--no-mmproj-offload", "--reasoning", "off"]
    record("reference_start", command=command)
    url = f"http://127.0.0.1:{port}"
    with (report_dir / "reference.log").open("wb") as output:
        with subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT) as process:
            try:
                deadline = time.monotonic() + 900
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise ValueError(f"Reference server exited {process.returncode}. See reference.log.")
                    try:
                        if api(url + "/health", timeout=2).get("status") == "ok":
                            break
                    except (URLError, TimeoutError):
                        pass
                    time.sleep(1)
                else:
                    raise ValueError("Reference server readiness timed out. See reference.log.")

                image_url = "data:image/png;base64," + base64.b64encode(red_image()).decode()
                cases = {
                    "text": ("What is the capital of France? Reply with the city name only.", "Paris"),
                    "vision": ([
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": "Name the dominant color in one word."},
                    ], "red"),
                }
                passed = True
                for name, (prompt, expected) in cases.items():
                    response = api(url + "/v1/chat/completions", {
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0, "seed": 42, "max_tokens": 24,
                    }, timeout=300)
                    answer = response["choices"][0]["message"].get("content") or ""
                    ok = re.search(r"\b" + expected + r"\b", answer, re.IGNORECASE) is not None
                    record("reference_case", case=name, passed=ok, expected=expected,
                           response=response)
                    passed &= ok
                if not passed:
                    raise ValueError("One or more reference outputs did not match expected answers.")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


FOUR_BIT_PROFILES = ("standard-iq4xs", "uncensored-iq4xs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="standard", help="which checkpoint to fetch")
    parser.add_argument("--4bit", dest="four_bit", action="store_true",
                        help="fetch both 4-bit checkpoints (Unsloth UD-IQ4_XS and OpenUncensored IQ4_XS, about 65 GB) "
                             "instead of one 1-bit one; needs --download-only")
    parser.add_argument("--offline", action="store_true", help="Require already downloaded weights")
    parser.add_argument("--server", default="llama-server")
    args = parser.parse_args()
    if args.four_bit:
        if not args.download_only:
            parser.error("--4bit only downloads: add --download-only")
        status = 0
        for name in FOUR_BIT_PROFILES:
            args.profile = name
            print(f"== {PROFILES[name]['label']}", flush=True)
            status = run(parser, args) or status
        return status
    return run(parser, args)


def run(parser, args):
    select_profile(args.profile)
    directory = args.model_dir.expanduser().resolve()
    if directory.is_relative_to(ROOT):
        parser.error("Choose a model directory outside the repository.")
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_dir = directory / "verification" / stamp
    report_dir.mkdir(parents=True)
    report_path = report_dir / "report.jsonl"
    print(f"Report directory: {report_dir}", flush=True)

    def record(event, **details):
        with report_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                                     "event": event, **details}) + "\n")

    record("start", repository=REPO, revision=REVISION, machine=platform.machine(),
           macos=platform.mac_ver()[0], model_dir=str(directory),
           scope="llama.cpp reference only")
    try:
        with (directory / ".verification.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            verify_or_download(directory, args.offline, record)
        if not args.download_only:
            server = shutil.which(args.server)
            if not server:
                raise ValueError("A Qwen4-compatible llama-server is required for the reference tests.")
            reference_run(directory, server, report_dir, record)
        record("finish", status="passed", mode="download" if args.download_only else "reference",
               lm_quant_checklist_closures=[])
        print(f"Passed. Report: {report_path}")
        return 0
    except KeyboardInterrupt:
        record("finish", status="interrupted")
        print(f"Interrupted. Rerun with the same model directory. Report: {report_path}")
        return 130
    except (OSError, ValueError, KeyError, IndexError, http.client.HTTPException, subprocess.SubprocessError) as error:
        record("finish", status="failed", error=str(error))
        print(f"Failed: {error}\nReport: {report_path}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
