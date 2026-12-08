"""Fetch selected pinned Qwen4 experts and verify its BF16 and INT8 Metal projections."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
from urllib.request import Request, urlopen

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
URL = (f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REVISION}/"
       "model-00012-of-00033.safetensors")
KEY = "model.language_model.layers.0.mlp.experts.down_proj"


def read_range(start, size):
    end = start + size - 1
    request = Request(f"{URL}?slice={start}-{end}",
                      headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=40) as response:
        if (response.status != 206 or
                not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/")):
            raise ValueError("Server did not return the exact requested byte range")
        data = response.read(size + 1)
    if len(data) != size:
        raise ValueError("Unexpected byte range length")
    return data


def main():
    header_size, = struct.unpack("<Q", read_range(0, 8))
    if not 0 < header_size <= 65536:
        raise ValueError("Unexpected safetensors header size")
    tensor = json.loads(read_range(8, header_size))[KEY]
    if (tensor["dtype"], tensor["shape"]) != ("BF16", [256, 2048, 512]):
        raise ValueError("Unexpected expert tensor layout")
    start, end = tensor["data_offsets"]
    if start < 0 or end - start != 256 * 2048 * 512 * 2:
        raise ValueError("Unexpected expert tensor span")
    expert_bytes = 2048 * 512 * 2
    tensor_start = 8 + header_size + start
    # Cover the first and last legal offsets without downloading the shard.
    experts = (0, 255)
    with tempfile.TemporaryDirectory() as directory:
        pack = Path(directory) / "experts.bf16"
        trace = Path(directory) / "trace.txt"
        with pack.open("wb") as stream:
            for expert in experts:
                print(f"Verifying layer 0 down projection for expert {expert}", flush=True)
                raw = read_range(tensor_start + expert * expert_bytes, expert_bytes)
                stream.write(raw)
                path = Path(directory) / "expert.bf16"
                path.write_bytes(raw)
                subprocess.run(["build/lmq-projection", "--bf16", path], check=True)
                subprocess.run(["build/lmq-projection", path], check=True)
        trace.write_text("0\n1\n0\n")
        result = subprocess.check_output(
            ["build/lmq-replay", pack, trace, str(expert_bytes), "2"], text=True
        )
        report = json.loads(result)
        expected = (1, 2, 2 * expert_bytes)
        actual = (report["hits"], report["misses"], report["read_bytes"])
        if actual != expected:
            raise ValueError(f"Expert cache replay returned {actual}, expected {expected}")
        print(f"Real-weight replay passed: {report['hits']} hit, "
              f"{report['misses']} misses, {report['read_bytes']} bytes read")


if __name__ == "__main__":
    main()
