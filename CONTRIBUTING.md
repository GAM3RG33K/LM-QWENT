# Contributing to LM-QWENT

Thanks for helping. LM-QWENT is a small C / Objective-C / Metal code base; the bar for changes is that they are measured and verified.

## Setup

- Apple silicon Mac, macOS with the Xcode command-line tools, Python 3.
- `make build/lmq && make test` must pass before and after your change.
- For model-level work you need the `UD-IQ1_S` checkpoint; for reference comparisons a llama.cpp checkout and build (see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)).

## What a good change looks like

- **Correctness first.** Numerical changes are compared against the CPU path (`make test-mtl-ops`, `build/lmq-gpuparity`) and against llama.cpp (`build/lmq-longctx`: top-1 agreement at every checked position, mean KL below 0.05).
- **Performance claims come with numbers.** Measure on an idle machine (close games, browsers with heavy tabs), report chip, memory, macOS version, checkpoint and settings, and add a row to [docs/PERFORMANCE.md](docs/PERFORMANCE.md) or [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **Memory stays inside the budget.** Anything that allocates must be charged to the ledger; peak footprint is part of the result.
- **Heavy runs go through the watchdog** (`scripts/guarded_run.sh`).
- **Code style.** C11, `-Wall -Wextra -Werror` clean, no new dependencies. Keep modules in their layer (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)); comments explain why, not what. New source files must be added to the Makefile and, if needed, to the `.gitignore` allowlist.
- **No weights, traces, caches or personal paths** in commits.

## Commits and pull requests

- Conventional commit messages (`feat:`, `fix:`, `perf:`, `docs:`, `refactor:`, `test:`, `chore:`).
- One topic per pull request; describe what changed, how you verified it and the measured effect.
- Use the pull request template.

## Reporting bugs

Open an issue with the bug report template: the command line, the checkpoint, your Mac model and memory, macOS version, the output (the loading feed and `/status` help) and whether `make test` passes.

## Code of conduct

Participation is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
