"""Integration checks for fixed-block replay. Requires no model downloads."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def check_replay(executable, directory):
    block_size = 4096
    pack = directory / "pack"
    trace = directory / "trace"
    pack.write_bytes(b"A" * block_size + b"B" * block_size + b"C" * block_size)

    def replay(routes, slots=2):
        trace.write_bytes(routes)
        return subprocess.run(
            [executable, pack, trace, str(block_size), str(slots)],
            capture_output=True, text=True, timeout=10,
        )

    # Touch block 0 again before eviction. An insertion-order cache would evict it.
    result = replay(b"0\n1\n0\n2\n0")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (report["hits"], report["misses"], report["read_bytes"]) == (2, 3, 12288)
    assert report["elapsed_seconds"] >= 0
    for bad in (b"", b"-1\n", b"3\n", b"0\x00bad\n", b"9" * 1024):
        assert replay(bad).returncode != 0, bad
    assert replay(b"0\n", slots=2**63).returncode != 0
    with pack.open("r+b") as stream:
        stream.truncate(2 * block_size + 1)
    assert replay(b"2\n").returncode != 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        check_replay(sys.argv[1], Path(temp))
    print("Replay checks passed")
