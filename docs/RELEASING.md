# Releasing lmq

Releases are Git tags (`v0.2.0`) of this repository. The Homebrew tap [GAM3RG33K/homebrew-tap](https://github.com/GAM3RG33K/homebrew-tap) holds `Formula/lmq.rb`, which builds the tagged source tarball with `make install`. There are no prebuilt binaries: Homebrew users compile on their own machine (the Xcode command line tools are enough; the Metal shaders are compiled at run time), which also avoids Gatekeeper warnings for unsigned binaries.

## For users

    brew install GAM3RG33K/tap/lmq     # first install
    lmq update                         # later: asks Homebrew and upgrades (lmq update --check only reports)
    brew upgrade lmq                   # the same thing without lmq

`lmq update` only works for copies installed by Homebrew and downloads nothing itself. Homebrew also shows new versions in `brew outdated` after `brew update`. Apple silicon only (the formula refuses other machines).

## For the maintainer

1. Pick the number (semantic versioning: patch for fixes, minor for features, major for breaking changes of the command line or the server API).
2. Write `VERSION`, and give `CHANGELOG.md` a section `## X.Y.Z - YYYY-MM-DD` (move the entries from `## Unreleased`).
3. Update the "Latest release" note near the top of `README.md` (the version badge follows the newest tag by itself), commit and push `main`.
4. `scripts/release.sh X.Y.Z` checks the above, runs `make test`, tags `vX.Y.Z`, pushes the tag, downloads GitHub's tarball for it, writes `Formula/lmq.rb` in the tap checkout (default `/Users/w1n/project/homebrew-tap`; `--tap DIR`) with the tarball's SHA-256, then commits and pushes the tap. It asks before each push unless `--yes` is given.
5. `release.sh` pushes the tag, which starts `.github/workflows/release.yml`, which creates the GitHub release for the tag with that version's `CHANGELOG.md` section as its notes (`scripts/release-notes.sh X.Y.Z` prints the same text; `release.sh` also saves it to `/tmp/lmq-release-notes-X.Y.Z.md`). The workflow fails, and no release is made, when the tag does not match `VERSION` or the changelog section is missing or empty. A tag with a suffix such as `v0.3.0-rc1` becomes a pre-release.

### Development tags

A tag ending in `-dev` (for example `v0.3.0-dev`) marks a checkpoint: the workflow does not run, no release item is created, and the Homebrew tap is not touched (do not run `scripts/release.sh` for these; tag and push by hand with `git tag -a v0.3.0-dev -m "..." && git push origin v0.3.0-dev`).

The formula template is `packaging/homebrew/lmq.rb` (the source of truth; the tap's copy is overwritten on each release).

## Check an install

    brew install GAM3RG33K/tap/lmq && lmq --version && brew test lmq
