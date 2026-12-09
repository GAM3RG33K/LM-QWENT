# Third-party notices

LM-QWENT contains code and data derived from the projects below. Their licenses apply to those parts.

## llama.cpp / ggml (MIT License)

Copyright (c) 2023-2026 The ggml authors. https://github.com/ggml-org/llama.cpp

Used in:
- `src/gpu/shaders/llama_mv.metal` and the generated `src/gpu/metal_src.h`: matrix-vector, expert-indexed and matrix-matrix Metal kernels, flattened from llama.cpp's Metal backend by `scripts/gen_metal_source.py`.
- `src/compute/qdot.c`: integer dot-product kernels ported from ggml's CPU quantization code.
- `src/format/iq_tables.h`, `src/format/iq1_grid.h`: lookup tables for the IQ codecs, extracted from `ggml-common.h` by `scripts/gen_iq_tables.py`.
- `src/text/unicode_tables.h`: Unicode category tables, extracted from llama.cpp's `unicode-data.cpp` by `scripts/gen_unicode_tables.py` (the underlying data is from the Unicode Character Database, Unicode License v3).
- `scripts/qwen4_route_hook.c` links against ggml for route capture.

The MIT License text is the same as in this repository's `LICENSE`, with the copyright line above.

## Unicode Character Database (Unicode License v3)

Copyright (c) 1991-2026 Unicode, Inc. https://www.unicode.org/license.txt
Category data in `src/text/unicode_tables.h`.

## Qwen chat template and model (Apache License 2.0)

The chat template renderer in `src/text/chat.c` reproduces the behaviour of the Qwen4 checkpoint's Jinja template; no template text is copied. Model weights are not included in this repository; Qwen4-35B-A3B is released by the Qwen team under the Apache License 2.0 and the `UD-IQ1_S` quantization is published by Unsloth. Check the model card for the current terms.
