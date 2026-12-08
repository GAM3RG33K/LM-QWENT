"""Capture selected expert IDs from a local, instrumented llama-server."""
import argparse
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError

from verify_qwen4 import FILES, REPO, REVISION, ROOT, api, red_image

CASES = ("text", "image", "tool")


def workload(name):
    if name == "text":
        prompt = "What is the capital of France? Reply with the city name only."
        return prompt, {}, 8
    if name == "image":
        encoded = base64.b64encode(red_image()).decode()
        prompt = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
            {"type": "text", "text": "Name the dominant color in one word."},
        ]
        return prompt, {}, 8
    function = {
        "name": "get_city",
        "description": "Look up a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }
    return "Call get_city with the city name Paris.", {
        "tools": [{"type": "function", "function": function}],
        "tool_choice": "required",
    }, 48


def wait_for_server(process, url):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"reference server exited {process.returncode}")
        try:
            if api(url + "/health", timeout=2).get("status") == "ok":
                return
        except (URLError, TimeoutError):
            time.sleep(1)
    raise RuntimeError("reference server never became ready")


def capture_case(name, output, trace, url):
    prompt, extras, limit = workload(name)
    start = trace.stat().st_size if trace.exists() else 0
    result = api(url + "/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": limit,
        "temperature": 0,
        "seed": 42,
        "cache_prompt": False,
        **extras,
    }, timeout=300)
    with trace.open("rb") as source:
        source.seek(start)
        routes = source.read()
    if not routes:
        raise RuntimeError(f"{name}: no route callback data")
    (output / f"{name}.routes").write_bytes(routes)
    (output / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{name}: {len(routes.splitlines())} route rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--hook", type=Path, required=True)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    args = parser.parse_args()
    models = args.model_dir.resolve(strict=True)
    server = args.server.resolve(strict=True)
    hook = args.hook.resolve(strict=True)
    if models.is_relative_to(ROOT):
        parser.error("choose a model directory outside the repository")
    for relative, (size, _) in FILES.items():
        if (models / relative).stat().st_size != size:
            parser.error(f"unexpected size for {relative}")

    output = models / "verification" / f"routes-{time.time_ns()}"
    output.mkdir(parents=True)
    print(output, flush=True)
    trace = output / "capture.txt"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        str(server), "-m", str(models / next(iter(FILES))),
        "--mmproj", str(models / "mmproj-F16.gguf"),
        "--host", "127.0.0.1", "--port", str(port),
        "-c", "1024", "-np", "1", "-b", "16", "-ub", "16",
        "-ngl", "0", "--no-mmproj-offload", "--reasoning", "off", "--no-warmup",
    ]
    version = subprocess.run([server, "--version"], capture_output=True, text=True, check=True, timeout=30)
    (output / "capture.json").write_text(json.dumps({
        "repository": REPO, "revision": REVISION, "command": command, "hook": str(hook),
        "version": version.stdout + version.stderr, "cases": args.cases,
    }, indent=2) + "\n")
    env = dict(os.environ, DYLD_INSERT_LIBRARIES=str(hook), LMQ_CAPTURE_PATH=str(trace))
    with (output / "server.log").open("wb") as log:
        with subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                wait_for_server(process, url)
                for case in args.cases:
                    capture_case(case, output, trace, url)
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()


if __name__ == "__main__":
    main()
