CC := xcrun clang
VERSION ?= $(shell cat VERSION)
COMMIT ?= $(shell git rev-parse --short HEAD 2>/dev/null)
PREFIX ?= /usr/local
VERSION_FLAGS := -DLMQ_VERSION='"$(VERSION)"' -DLMQ_COMMIT='"$(COMMIT)"'
WARN := -Wall -Wextra -Werror
# Extra preprocessor defines for the lmq binary, e.g. make build/lmq DEFS=-DLMQ_PREFILL_BLOCK=2048
DEFS ?=
METAL_LIBS := -framework Foundation -framework Metal
CFLAGS := -std=c11 -O2 $(WARN)
BUILD := build
INC := -Isrc/base -Isrc/format -Isrc/text -Isrc/compute -Isrc/model -Isrc/gpu -Isrc/vision -Isrc/agent -Isrc/app

.PHONY: all test install uninstall
all: $(BUILD)/lmq-probe $(BUILD)/lmq-replay

$(BUILD):
	mkdir -p $@

$(BUILD)/budget.o: src/base/budget.c src/base/budget.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/lmq-probe: dev/probe.m $(BUILD)/budget.o | $(BUILD)
	$(CC) -O2 $(WARN) -fobjc-arc $(INC) $^ -framework Foundation -framework Metal -o $@

$(BUILD)/lmq-replay: dev/replay.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@

$(BUILD)/test-budget: tests/unit/budget.c src/base/budget.c src/base/budget.h | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/budget.c src/base/budget.c -o $@

test: all $(BUILD)/test-kvpage $(BUILD)/test-json $(BUILD)/test-toolstream $(BUILD)/test-sampler $(BUILD)/test-snapshots $(BUILD)/test-agent $(BUILD)/test-tools $(BUILD)/test-mcp $(BUILD)/test-budget $(BUILD)/test-ngram $(BUILD)/test-kv $(BUILD)/test-routing $(BUILD)/test-iquant $(BUILD)/test-qwen4-ops $(BUILD)/test-moe $(BUILD)/test-gdn $(BUILD)/test-attn $(BUILD)/test-linear $(BUILD)/test-ecache
	$(BUILD)/test-ecache
	$(BUILD)/test-linear
	$(BUILD)/test-iquant
	$(BUILD)/test-qwen4-ops
	$(BUILD)/test-moe
	$(BUILD)/test-gdn
	$(BUILD)/test-attn
	$(BUILD)/test-kvpage
	$(BUILD)/test-json tests/fixtures/json_cases.txt
	$(BUILD)/test-toolstream
	$(BUILD)/test-sampler
	$(BUILD)/test-snapshots
	$(BUILD)/test-agent
	$(BUILD)/test-tools tests/fixtures/mock_server.py
	$(BUILD)/test-mcp tests/fixtures/mock_server.py tests/fixtures/mock_mcp_stdio.py
	$(BUILD)/test-routing
	$(BUILD)/test-kv
	$(BUILD)/test-ngram
	$(BUILD)/test-budget
	$(BUILD)/lmq-probe
	python3 tests/unit/replay.py $(BUILD)/lmq-replay

.PHONY: test-qwen4
$(BUILD)/lmq-projection: dev/projection.m | $(BUILD)
	$(CC) -O2 $(WARN) -fobjc-arc $< -framework Foundation -framework Metal -o $@

test-qwen4: $(BUILD)/lmq-projection $(BUILD)/lmq-replay
	python3 dev/qwen4_projection.py

$(BUILD)/test-ngram: tests/unit/ngram.c src/text/ngram.c src/text/ngram.h | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/ngram.c src/text/ngram.c -o $@

$(BUILD)/test-kv: tests/unit/kv.c src/model/kv.c src/model/kv.h src/base/budget.h $(BUILD)/budget.o | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/kv.c src/model/kv.c $(BUILD)/budget.o -o $@

$(BUILD)/test-routing: tests/unit/routing.c src/compute/routing.c src/compute/routing.h | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/routing.c src/compute/routing.c -o $@

# Parser/codec checks against local checkpoint files and the pinned llama.cpp
# ggml library. Usage: make test-gguf GGML_LIB=/path/libggml-base.dylib MODEL_DIR=/path
GGUF_SRC := src/format/gguf.c src/format/iquant.c src/compute/linear.c src/compute/qdot.c src/compute/qwen4_ops.c src/model/moe.c src/model/gdn.c src/model/attn.c src/compute/routing.c src/model/qwen4.c src/format/gguf.h src/format/iquant.h src/model/qwen4.h src/format/iq1_grid.h

$(BUILD)/test-iquant: tests/unit/iquant.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/iquant.c src/format/gguf.c src/format/iquant.c -o $@

$(BUILD)/lmq-iq1-gpu: dev/iq1_kernel.m $(GGUF_SRC) | $(BUILD)
	$(CC) -O2 $(WARN) -fobjc-arc $(INC) dev/iq1_kernel.m src/format/gguf.c src/format/iquant.c -framework Foundation -framework Metal -o $@

$(BUILD)/test-qwen4-ops: tests/unit/qwen4_ops.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/qwen4_ops.c src/compute/qwen4_ops.c src/base/debug.c src/compute/linear.c src/compute/qdot.c src/format/gguf.c src/format/iquant.c -lm -o $@

$(BUILD)/test-attn: tests/unit/attn.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/attn.c src/model/attn.c src/model/kv.c src/base/budget.c src/base/debug.c src/compute/linear.c src/compute/qdot.c src/format/gguf.c src/format/iquant.c -lm -o $@

$(BUILD)/test-gdn: tests/unit/gdn.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/gdn.c src/model/gdn.c src/base/debug.c src/compute/linear.c src/compute/qdot.c src/format/gguf.c src/format/iquant.c -lm -o $@

$(BUILD)/test-moe: tests/unit/moe.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/moe.c src/model/moe.c src/base/debug.c src/compute/routing.c src/compute/linear.c src/compute/qdot.c src/format/gguf.c src/format/iquant.c -lm -o $@

$(BUILD)/test-qwen4-config: tests/model/qwen4_config.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/model/qwen4_config.c src/format/gguf.c src/model/qwen4.c -o $@

.PHONY: test-gguf
test-gguf: $(BUILD)/test-iquant $(BUILD)/lmq-iq1-gpu $(BUILD)/test-qwen4-config $(BUILD)/test-qwen4-ops $(BUILD)/test-moe $(BUILD)/test-gdn $(BUILD)/test-attn $(BUILD)/test-model
	$(BUILD)/test-model $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)
	$(BUILD)/test-attn $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf))
	$(BUILD)/test-gdn $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf))
	$(BUILD)/test-qwen4-ops $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)
	$(BUILD)/test-moe $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf))
	$(BUILD)/test-qwen4-config $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)
	$(BUILD)/test-iquant $(GGML_LIB) $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)
	$(BUILD)/lmq-iq1-gpu $(MODEL_DIR)/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf

# Tokenizer differential test against the llama.cpp reference library (vocabulary
# only, no weights). Usage: make test-tokenizer LLAMA_SRC=<llama.cpp checkout>
# LLAMA_LIB=<dir with libllama.dylib> MODEL_DIR=<dir> [FUZZ=20000] [BENCH_FILE=<text>]
FUZZ ?= 20000
$(BUILD)/test-tokenizer: tests/reference/tokenizer.c src/text/tokenizer.c src/text/tokenizer.h src/format/gguf.c src/text/unicode_tables.h | $(BUILD)
	$(CC) $(CFLAGS) -Wno-visibility $(INC) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include tests/reference/tokenizer.c src/format/gguf.c src/text/tokenizer.c \
		-L$(LLAMA_LIB) -lllama -Wl,-rpath,$(LLAMA_LIB) -o $@

.PHONY: test-tokenizer
test-tokenizer: $(BUILD)/test-tokenizer
	$(BUILD)/test-tokenizer $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)) $(FUZZ) $(BENCH_FILE)

MODEL_SRC := src/base/json.c src/model/kv.c src/model/model.c src/base/debug.c src/gpu/mtl.m src/gpu/mtl_ops.c src/model/ecache.c src/base/budget.c src/format/gguf.c src/format/iquant.c src/compute/linear.c src/compute/qdot.c src/compute/qwen4_ops.c src/model/moe.c src/model/gdn.c src/model/attn.c src/compute/routing.c src/text/ngram.c src/model/qwen4.c src/text/tokenizer.c
$(BUILD)/test-model: tests/model/model.c $(MODEL_SRC) src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc $(INC) tests/model/model.c $(MODEL_SRC) $(METAL_LIBS) -lm -o $@

.PHONY: test-model
test-model: $(BUILD)/test-model
	$(BUILD)/test-model $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)

# Chat template renderer vs fixtures rendered by the checkpoint's own Jinja template, and
# token ids vs the llama.cpp tokenizer. Same variables as test-tokenizer.
$(BUILD)/test-chat: tests/reference/chat.c src/text/chat.c src/text/chat.h src/text/tokenizer.c src/format/gguf.c tests/fixtures/chat_cases.txt | $(BUILD)
	$(CC) $(CFLAGS) -Wno-visibility $(INC) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include tests/reference/chat.c src/text/chat.c src/base/json.c src/format/gguf.c src/text/tokenizer.c \
		-L$(LLAMA_LIB) -lllama -Wl,-rpath,$(LLAMA_LIB) -o $@

.PHONY: test-chat
test-chat: $(BUILD)/test-chat
	$(BUILD)/test-chat $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)) tests/fixtures/chat_cases.txt

# defined before the rules that list it: prerequisites are expanded when a rule is read
TOOLS_SRC := src/agent/tools.c src/agent/tools_net.m src/agent/http.m src/agent/mcp.c src/agent/tools_config.c src/base/json.c

$(BUILD)/lmq: VERSION src/gpu/metal_src.h src/app/main.c src/app/update.c src/app/update.h src/app/setup.c src/app/setup.h src/app/tui.c src/app/tui.h src/app/sessions.c src/app/sessions.h src/app/sampler.c src/app/sampler.h src/app/snapshots.c src/app/snapshots.h src/app/serve.c src/app/serve.h src/app/toolstream.c src/app/toolstream.h src/app/launch.c src/app/launch.h src/app/warmup.c src/app/warmup.h src/app/modelfile.c src/app/modelfile.h src/agent/agent.c src/vision/vision.c src/vision/image.m $(MODEL_SRC) $(TOOLS_SRC) src/text/chat.c src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -D_DARWIN_C_SOURCE $(DEFS) $(VERSION_FLAGS) $(INC) src/app/main.c src/app/update.c src/app/setup.c src/app/tui.c src/app/sessions.c src/app/sampler.c src/app/snapshots.c src/app/serve.c src/app/toolstream.c src/app/launch.c src/app/warmup.c src/app/modelfile.c src/agent/agent.c src/vision/vision.c src/vision/image.m src/text/chat.c $(MODEL_SRC) $(filter-out src/base/json.c,$(TOOLS_SRC)) $(METAL_LIBS) -framework Accelerate -framework ImageIO -framework CoreGraphics -framework AVFoundation -framework CoreMedia -lm -o $@

# Reference comparison tool for the scheduled full-model session (loads the whole model twice).
$(BUILD)/lmq-compare: tests/reference/compare.c src/text/chat.c $(MODEL_SRC) src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Wno-visibility -Wno-deprecated-declarations $(INC) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include tests/reference/compare.c src/text/chat.c $(MODEL_SRC) $(METAL_LIBS) -lm \
		-L$(LLAMA_LIB) -lllama -lggml-base -Wl,-rpath,$(LLAMA_LIB) -o $@

$(BUILD)/test-linear: tests/unit/linear.c src/compute/linear.c src/compute/qdot.c src/compute/linear.h src/format/gguf.c src/format/iquant.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/linear.c src/compute/linear.c src/compute/qdot.c src/format/gguf.c src/format/iquant.c -lm -o $@

.PHONY: test-linear
test-linear: $(BUILD)/test-linear
	$(BUILD)/test-linear $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf))

$(BUILD)/test-ecache: tests/unit/ecache.c src/model/ecache.c src/model/ecache.h src/base/budget.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/ecache.c src/model/ecache.c src/base/budget.c -o $@

$(BUILD)/lmq-session: tests/reference/session.c src/text/chat.c $(MODEL_SRC) src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Wno-visibility -Wno-deprecated-declarations $(INC) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include tests/reference/session.c src/text/chat.c $(MODEL_SRC) $(METAL_LIBS) -lm \
		-L$(LLAMA_LIB) -lllama -lggml-base -Wl,-rpath,$(LLAMA_LIB) -o $@

$(BUILD)/lmq-layerwise: tests/model/layerwise.c $(MODEL_SRC) src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc $(INC) tests/model/layerwise.c $(MODEL_SRC) $(METAL_LIBS) -lm -o $@

$(BUILD)/test-mtp: tests/model/mtp.c src/text/chat.c $(MODEL_SRC) src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc $(INC) tests/model/mtp.c src/text/chat.c $(MODEL_SRC) $(METAL_LIBS) -lm -o $@

$(BUILD)/test-sampler: tests/unit/sampler.c src/app/sampler.c src/app/sampler.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc/app tests/unit/sampler.c src/app/sampler.c -lm -o $@

$(BUILD)/test-toolstream: tests/unit/toolstream.c src/app/toolstream.c src/app/toolstream.h src/text/chat.c src/base/json.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/toolstream.c src/app/toolstream.c src/text/chat.c src/text/tokenizer.c src/format/gguf.c src/base/json.c -lm -o $@

$(BUILD)/test-snapshots: tests/unit/snapshots.c src/app/snapshots.c src/app/snapshots.h | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/snapshots.c src/app/snapshots.c -o $@

$(BUILD)/test-json: tests/unit/json.c src/base/json.c src/base/json.h tests/fixtures/json_cases.txt | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/json.c src/base/json.c -lm -o $@

$(BUILD)/test-tools: tests/unit/tools.c $(TOOLS_SRC) src/agent/tools.h src/agent/http.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -D_DARWIN_C_SOURCE $(INC) tests/unit/tools.c $(TOOLS_SRC) -framework Foundation -lm -o $@

.PHONY: test-tools
test-tools: $(BUILD)/test-tools
	$(BUILD)/test-tools tests/fixtures/mock_server.py

$(BUILD)/test-mcp: tests/unit/mcp.c $(TOOLS_SRC) src/agent/tools.h src/agent/http.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -D_DARWIN_C_SOURCE $(INC) tests/unit/mcp.c $(TOOLS_SRC) -framework Foundation -lm -o $@

.PHONY: test-mcp
test-mcp: $(BUILD)/test-mcp
	$(BUILD)/test-mcp tests/fixtures/mock_server.py tests/fixtures/mock_mcp_stdio.py

$(BUILD)/test-agent: tests/unit/agent.c src/agent/agent.c src/text/chat.c $(TOOLS_SRC) src/agent/agent.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -D_DARWIN_C_SOURCE $(INC) tests/unit/agent.c src/agent/agent.c src/text/chat.c src/text/tokenizer.c src/format/gguf.c $(TOOLS_SRC) -framework Foundation -lm -o $@

$(BUILD)/test-kvpage: tests/unit/kvpage.c src/model/attn.c src/model/kv.c src/base/budget.c src/base/debug.c src/compute/linear.c src/compute/qdot.c src/format/gguf.c src/format/iquant.c src/model/attn.h | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/unit/kvpage.c src/model/attn.c src/model/kv.c src/base/budget.c src/base/debug.c src/compute/linear.c src/compute/qdot.c src/format/gguf.c src/format/iquant.c -lm -o $@

# Vision encoder vs libmtmd. Usage: make test-vision LLAMA_SRC=<checkout> LLAMA_LIB=<dir with libllama/libmtmd>
# MODEL_DIR=<dir> MMPROJ=<mmproj.gguf> (synthetic image, no weights in the repo)
VISION_SRC := src/vision/vision.c src/vision/image.m src/format/gguf.c src/format/iquant.c src/compute/linear.c src/compute/qdot.c
$(BUILD)/test-vision: tests/reference/vision.c $(VISION_SRC) src/vision/vision.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Wno-visibility -Wno-deprecated-declarations $(INC) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include -I$(LLAMA_SRC)/tools/mtmd \
		tests/reference/vision.c $(VISION_SRC) -framework Accelerate -framework Foundation -framework ImageIO -framework CoreGraphics -framework AVFoundation -framework CoreMedia -lm \
		-L$(LLAMA_LIB) -lllama -lmtmd -lggml-base -Wl,-rpath,$(LLAMA_LIB) -o $@

.PHONY: test-vision
test-vision: $(BUILD)/test-vision
	$(BUILD)/test-vision $(MMPROJ) $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf))

# Integer-dot kernels against the rounded-activation path on real tensors: make test-qdot MODEL_DIR=<dir>
$(BUILD)/test-qdot: tests/model/qdot.c src/compute/linear.c src/compute/qdot.c src/format/gguf.c src/format/iquant.c | $(BUILD)
	$(CC) $(CFLAGS) $(INC) tests/model/qdot.c src/compute/linear.c src/compute/qdot.c src/format/gguf.c src/format/iquant.c -lm -o $@

.PHONY: test-qdot
test-qdot: $(BUILD)/test-qdot
	$(BUILD)/test-qdot $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)

# Long-context comparison with llama.cpp (positions beyond 2048 use the sparse indexer):
# make build/lmq-longctx LLAMA_SRC=... LLAMA_LIB=...; build/lmq-longctx MODEL_DIR TEXT N
$(BUILD)/lmq-longctx: tests/reference/longctx.c $(MODEL_SRC) src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Wno-visibility -Wno-deprecated-declarations $(INC) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include tests/reference/longctx.c $(MODEL_SRC) $(METAL_LIBS) -lm \
		-L$(LLAMA_LIB) -lllama -lggml-base -Wl,-rpath,$(LLAMA_LIB) -o $@

# Image prompt logits vs llama.cpp + libmtmd: build/lmq-visionref MODEL_DIR MMPROJ IMAGE [IMAGE_TOKENS] [TEXT]
$(BUILD)/lmq-visionref: tests/reference/visionref.c src/vision/vision.c src/vision/image.m $(MODEL_SRC) src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Wno-visibility -Wno-deprecated-declarations $(INC) -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include -I$(LLAMA_SRC)/tools/mtmd \
		tests/reference/visionref.c src/vision/vision.c src/vision/image.m $(MODEL_SRC) $(METAL_LIBS) -framework Accelerate -framework ImageIO -framework CoreGraphics -framework AVFoundation -framework CoreMedia -lm \
		-L$(LLAMA_LIB) -lllama -lmtmd -lggml-base -Wl,-rpath,$(LLAMA_LIB) -o $@

# Metal runtime: kernels from llama.cpp compiled at run time (regenerate with scripts/gen_metal_source.py + embed_metal.py)
MTL_SRC := src/gpu/mtl.m
$(BUILD)/test-mtl: tests/model/mtl.c src/gpu/mtl.m src/gpu/mtl.h src/gpu/metal_src.h src/format/gguf.c src/format/iquant.c src/compute/linear.c src/compute/qdot.c | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc $(INC) tests/model/mtl.c src/gpu/mtl.m src/format/gguf.c src/format/iquant.c src/compute/linear.c src/compute/qdot.c -framework Foundation -framework Metal -lm -o $@

.PHONY: test-mtl
test-mtl: $(BUILD)/test-mtl
	$(BUILD)/test-mtl $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)

$(BUILD)/test-mtl-ops: tests/unit/mtl_ops.c src/gpu/mtl_ops.c src/gpu/mtl_ops.h src/gpu/mtl.m src/gpu/mtl.h src/gpu/metal_src.h src/compute/qwen4_ops.c src/model/gdn.c src/model/moe.c src/compute/routing.c src/model/attn.c src/model/kv.c src/base/budget.c src/base/debug.c src/format/gguf.c src/format/iquant.c src/compute/linear.c src/compute/qdot.c | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc $(INC) tests/unit/mtl_ops.c src/gpu/mtl_ops.c src/gpu/mtl.m src/model/moe.c src/compute/routing.c src/model/attn.c src/model/kv.c src/base/budget.c src/compute/qwen4_ops.c src/model/gdn.c src/base/debug.c src/format/gguf.c src/format/iquant.c src/compute/linear.c src/compute/qdot.c -framework Foundation -framework Metal -lm -o $@

.PHONY: test-mtl-ops
test-mtl-ops: $(BUILD)/test-mtl-ops
	$(BUILD)/test-mtl-ops

# GPU token path vs CPU path logits on the real model: build/lmq-gpuparity MODEL_DIR [N_PROMPT] [N_GEN]
$(BUILD)/lmq-gpuparity: tests/model/gpuparity.c $(MODEL_SRC) src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc $(INC) tests/model/gpuparity.c $(MODEL_SRC) $(METAL_LIBS) -lm -o $@

# Accuracy cost of fewer routed experts (--experts): build/lmq-expertkl MODEL_DIR TEXT_FILE K [N_TOKENS]
$(BUILD)/lmq-expertkl: tests/model/expertkl.c $(MODEL_SRC) src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc $(INC) tests/model/expertkl.c $(MODEL_SRC) $(METAL_LIBS) -lm -o $@

# make install PREFIX=/usr/local   (Homebrew passes its own prefix)
install: $(BUILD)/lmq
	install -d $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(PREFIX)/share/lmq
	install -m 755 $(BUILD)/lmq $(DESTDIR)$(PREFIX)/bin/lmq
	install -m 644 scripts/download_tui.py scripts/verify_qwen4.py $(DESTDIR)$(PREFIX)/share/lmq/

uninstall:
	rm -f $(DESTDIR)$(PREFIX)/bin/lmq
	rm -rf $(DESTDIR)$(PREFIX)/share/lmq

# Cost of a K-token verify batch against one decode step: build/lmq-verifycost MODEL_DIR TEXT_FILE [CONTEXT] [ROUNDS]
$(BUILD)/lmq-verifycost: tests/model/verifycost.c $(MODEL_SRC) src/model/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc $(INC) tests/model/verifycost.c $(MODEL_SRC) $(METAL_LIBS) -lm -o $@
