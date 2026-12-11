#!/bin/sh
# Prints the CHANGELOG.md section of one release (without its heading) to stdout.
#   scripts/release-notes.sh 0.2.3 [CHANGELOG.md]
# A leading "v" is accepted. Fails when the section is missing or empty, so a release never goes out with blank notes.
set -eu
V="${1:-}"; [ -n "$V" ] || { echo "usage: scripts/release-notes.sh VERSION [CHANGELOG.md]" >&2; exit 2; }
V="${V#v}"; F="${2:-CHANGELOG.md}"
[ -f "$F" ] || { echo "release-notes: $F not found" >&2; exit 1; }
N=$(awk -v v="$V" 'index($0, "## " v " - ") == 1 {f=1; next} f && /^## /{exit} f' "$F" | sed -e :a -e '/^[[:space:]]*$/{$d;N;ba' -e '}' | sed '/./,$!d')
[ -n "$N" ] || { echo "release-notes: $F has no non-empty '## $V - date' section" >&2; exit 1; }
printf '%s\n' "$N"
