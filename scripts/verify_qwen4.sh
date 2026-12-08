#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ "${1:-}" = "--tui" ]; then
    shift
    exec python3 "$script_dir/download_tui.py" "$@"
fi
exec python3 "$script_dir/verify_qwen4.py" "$@"
