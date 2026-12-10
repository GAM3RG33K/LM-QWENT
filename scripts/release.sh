#!/bin/sh
# Release lmq: tag the repository, update the Homebrew tap.
#   scripts/release.sh VERSION [--tap DIR] [--yes] [--skip-tests]
# Before running: set VERSION to the number, give CHANGELOG.md a "## VERSION - YYYY-MM-DD" section, commit both and push main.
# The script checks that, runs the tests, tags vVERSION and pushes the tag, waits for GitHub's source tarball, writes Formula/lmq.rb in the tap
# checkout (default /Users/w1n/project/homebrew-tap) with the tarball's SHA-256, and commits and pushes the tap. Without --yes it asks before each push.
set -eu
V="${1:-}"; [ -n "$V" ] || { echo "usage: scripts/release.sh VERSION [--tap DIR] [--yes] [--skip-tests]" >&2; exit 2; }
shift
TAP=/Users/w1n/project/homebrew-tap; YES=0; TESTS=1
while [ $# -gt 0 ]; do case "$1" in --tap) TAP="$2"; shift 2;; --yes) YES=1; shift;; --skip-tests) TESTS=0; shift;; *) echo "unknown option $1" >&2; exit 2;; esac; done
cd "$(dirname "$0")/.."
REPO=GAM3RG33K/LM-QWENT
ask() { [ "$YES" = 1 ] && return 0; printf '%s [y/N] ' "$1"; read a; [ "$a" = y ] || [ "$a" = Y ]; }
die() { echo "release: $*" >&2; exit 1; }

[ "$(cat VERSION)" = "$V" ] || die "VERSION contains $(cat VERSION), not $V"
grep -q "^## $V - " CHANGELOG.md || die "CHANGELOG.md has no '## $V - date' section"
[ -z "$(git status --porcelain)" ] || die "the working tree is not clean; commit first"
[ "$(git rev-parse --abbrev-ref HEAD)" = main ] || die "not on main"
git fetch -q origin; [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] || die "main differs from origin/main; push or pull first"
git rev-parse "v$V" >/dev/null 2>&1 && die "tag v$V exists already"
[ -d "$TAP/.git" ] || die "no tap checkout at $TAP (git clone git@github.com:GAM3RG33K/homebrew-tap.git)"
[ -z "$(git -C "$TAP" status --porcelain)" ] || die "the tap checkout is not clean"
git -C "$TAP" pull -q --ff-only || die "cannot update the tap checkout"

if [ "$TESTS" = 1 ]; then echo "== make test"; make test >/dev/null 2>&1 || die "make test failed (run it to see why)"; fi

ask "Tag v$V and push it to $REPO?" || die "stopped before tagging"
git tag -a "v$V" -m "lmq $V"
git push -q origin "v$V"
echo "== tag v$V pushed; waiting for GitHub's source tarball"
URL="https://github.com/$REPO/archive/refs/tags/v$V.tar.gz"; SHA=""
for i in 1 2 3 4 5 6; do
  curl -fsSL "$URL" -o /tmp/lmq-$V.tar.gz && SHA=$(shasum -a 256 /tmp/lmq-$V.tar.gz | cut -d' ' -f1) && break
  sleep 5
done
[ -n "$SHA" ] || die "could not download $URL"
echo "   sha256 $SHA"

mkdir -p "$TAP/Formula"
sed -e "s/@VERSION@/$V/" -e "s/@SHA256@/$SHA/" packaging/homebrew/lmq.rb > "$TAP/Formula/lmq.rb"
if ! grep -q "Formulae" "$TAP/README.md"; then
  printf '\n## Available formulae\n\n| Formula | Description |\n| --- | --- |\n| [`lmq`](https://github.com/%s) | Local Qwen4-35B-A3B inference engine for 16 GB Apple silicon (`brew install GAM3RG33K/tap/lmq`) |\n' "$REPO" >> "$TAP/README.md"
fi
git -C "$TAP" add Formula/lmq.rb README.md
git -C "$TAP" commit -q -m "lmq $V" -m "Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
ask "Push the tap?" || die "tap committed locally in $TAP but not pushed"
git -C "$TAP" push -q origin HEAD
awk -v v="$V" '$0 ~ "^## "v" - "{f=1; next} f && /^## /{exit} f' CHANGELOG.md > /tmp/lmq-release-notes-$V.md
echo "== released lmq $V"
echo "   brew install GAM3RG33K/tap/lmq    (or: brew upgrade lmq / lmq update)"
echo "   GitHub release notes text: /tmp/lmq-release-notes-$V.md (paste it into a release for tag v$V on the web, if you want a Releases entry)"
