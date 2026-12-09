CC := xcrun clang
WARN := -Wall -Wextra -Werror
METAL_LIBS := -framework Foundation -framework Metal
CFLAGS := -std=c11 -O2 $(WARN)
BUILD := build

.PHONY: all test
all: $(BUILD)/lmq-probe $(BUILD)/lmq-replay

$(BUILD):
	mkdir -p $@

$(BUILD)/budget.o: src/budget.c src/budget.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/lmq-probe: src/probe.m $(BUILD)/budget.o | $(BUILD)
	$(CC) -O2 $(WARN) -fobjc-arc $^ -framework Foundation -framework Metal -o $@

$(BUILD)/lmq-replay: src/replay.c | $(BUILD)
	$(CC) $(CFLAGS) $< -o $@

$(BUILD)/test-budget: tests/budget.c src/budget.c src/budget.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/budget.c src/budget.c -o $@

test: all $(BUILD)/test-kvpage $(BUILD)/test-json $(BUILD)/test-agent $(BUILD)/test-tools $(BUILD)/test-mcp $(BUILD)/test-budget $(BUILD)/test-ngram $(BUILD)/test-kv $(BUILD)/test-routing $(BUILD)/test-iquant $(BUILD)/test-qwen4-ops $(BUILD)/test-moe $(BUILD)/test-gdn $(BUILD)/test-attn $(BUILD)/test-linear $(BUILD)/test-ecache
	$(BUILD)/test-ecache
	$(BUILD)/test-linear
	$(BUILD)/test-iquant
	$(BUILD)/test-qwen4-ops
	$(BUILD)/test-moe
	$(BUILD)/test-gdn
	$(BUILD)/test-attn
	$(BUILD)/test-kvpage
	$(BUILD)/test-json tests/fixtures/json_cases.txt
	$(BUILD)/test-agent
	$(BUILD)/test-tools tests/fixtures/mock_server.py
	$(BUILD)/test-mcp tests/fixtures/mock_server.py tests/fixtures/mock_mcp_stdio.py
	$(BUILD)/test-routing
	$(BUILD)/test-kv
	$(BUILD)/test-ngram
	$(BUILD)/test-budget
	$(BUILD)/lmq-probe
	python3 tests/replay.py $(BUILD)/lmq-replay

.PHONY: test-qwen4
$(BUILD)/lmq-projection: src/projection.m | $(BUILD)
	$(CC) -O2 $(WARN) -fobjc-arc $< -framework Foundation -framework Metal -o $@

test-qwen4: $(BUILD)/lmq-projection $(BUILD)/lmq-replay
	python3 tests/qwen4_projection.py

$(BUILD)/test-ngram: tests/ngram.c src/ngram.c src/ngram.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/ngram.c src/ngram.c -o $@

$(BUILD)/test-kv: tests/kv.c src/kv.c src/kv.h src/budget.h $(BUILD)/budget.o | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/kv.c src/kv.c $(BUILD)/budget.o -o $@

$(BUILD)/test-routing: tests/routing.c src/routing.c src/routing.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/routing.c src/routing.c -o $@

# Parser/codec checks against local checkpoint files and the pinned llama.cpp
# ggml library. Usage: make test-gguf GGML_LIB=/path/libggml-base.dylib MODEL_DIR=/path
GGUF_SRC := src/gguf.c src/iquant.c src/linear.c src/qdot.c src/qwen4_ops.c src/moe.c src/gdn.c src/attn.c src/routing.c src/qwen4.c src/gguf.h src/iquant.h src/qwen4.h src/iq1_grid.h

$(BUILD)/test-iquant: tests/iquant.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/iquant.c src/gguf.c src/iquant.c -o $@

$(BUILD)/lmq-iq1-gpu: src/iq1_kernel.m $(GGUF_SRC) | $(BUILD)
	$(CC) -O2 $(WARN) -fobjc-arc -Isrc src/iq1_kernel.m src/gguf.c src/iquant.c -framework Foundation -framework Metal -o $@

$(BUILD)/test-qwen4-ops: tests/qwen4_ops.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/qwen4_ops.c src/qwen4_ops.c src/debug.c src/linear.c src/qdot.c src/gguf.c src/iquant.c -lm -o $@

$(BUILD)/test-attn: tests/attn.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/attn.c src/attn.c src/kv.c src/budget.c src/debug.c src/linear.c src/qdot.c src/gguf.c src/iquant.c -lm -o $@

$(BUILD)/test-gdn: tests/gdn.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/gdn.c src/gdn.c src/debug.c src/linear.c src/qdot.c src/gguf.c src/iquant.c -lm -o $@

$(BUILD)/test-moe: tests/moe.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/moe.c src/moe.c src/debug.c src/routing.c src/linear.c src/qdot.c src/gguf.c src/iquant.c -lm -o $@

$(BUILD)/test-qwen4-config: tests/qwen4_config.c $(GGUF_SRC) | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/qwen4_config.c src/gguf.c src/qwen4.c -o $@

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
$(BUILD)/test-tokenizer: tests/tokenizer.c src/tokenizer.c src/tokenizer.h src/gguf.c src/unicode_tables.h | $(BUILD)
	$(CC) $(CFLAGS) -Wno-visibility -Isrc -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include tests/tokenizer.c src/gguf.c src/tokenizer.c \
		-L$(LLAMA_LIB) -lllama -Wl,-rpath,$(LLAMA_LIB) -o $@

.PHONY: test-tokenizer
test-tokenizer: $(BUILD)/test-tokenizer
	$(BUILD)/test-tokenizer $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)) $(FUZZ) $(BENCH_FILE)

MODEL_SRC := src/json.c src/kv.c src/model.c src/debug.c src/mtl.m src/mtl_ops.c src/ecache.c src/budget.c src/gguf.c src/iquant.c src/linear.c src/qdot.c src/qwen4_ops.c src/moe.c src/gdn.c src/attn.c src/routing.c src/ngram.c src/qwen4.c src/tokenizer.c
$(BUILD)/test-model: tests/model.c $(MODEL_SRC) src/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Isrc tests/model.c $(MODEL_SRC) $(METAL_LIBS) -lm -o $@

.PHONY: test-model
test-model: $(BUILD)/test-model
	$(BUILD)/test-model $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)

# Chat template renderer vs fixtures rendered by the checkpoint's own Jinja template, and
# token ids vs the llama.cpp tokenizer. Same variables as test-tokenizer.
$(BUILD)/test-chat: tests/chat.c src/chat.c src/chat.h src/tokenizer.c src/gguf.c tests/fixtures/chat_cases.txt | $(BUILD)
	$(CC) $(CFLAGS) -Wno-visibility -Isrc -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include tests/chat.c src/chat.c src/json.c src/gguf.c src/tokenizer.c \
		-L$(LLAMA_LIB) -lllama -Wl,-rpath,$(LLAMA_LIB) -o $@

.PHONY: test-chat
test-chat: $(BUILD)/test-chat
	$(BUILD)/test-chat $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)) tests/fixtures/chat_cases.txt

# defined before the rules that list it: prerequisites are expanded when a rule is read
TOOLS_SRC := src/tools.c src/tools_net.m src/http.m src/mcp.c src/tools_config.c src/json.c

$(BUILD)/lmq: src/main.c src/tui.c src/tui.h src/agent.c src/vision.c src/image.m $(MODEL_SRC) $(TOOLS_SRC) src/chat.c src/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -D_DARWIN_C_SOURCE -Isrc src/main.c src/tui.c src/agent.c src/vision.c src/image.m src/chat.c $(MODEL_SRC) $(filter-out src/json.c,$(TOOLS_SRC)) $(METAL_LIBS) -framework Accelerate -framework ImageIO -framework CoreGraphics -framework AVFoundation -framework CoreMedia -lm -o $@

# Reference comparison tool for the scheduled full-model session (loads the whole model twice).
$(BUILD)/lmq-compare: tests/compare.c src/chat.c $(MODEL_SRC) src/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Wno-visibility -Wno-deprecated-declarations -Isrc -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include tests/compare.c src/chat.c $(MODEL_SRC) $(METAL_LIBS) -lm \
		-L$(LLAMA_LIB) -lllama -lggml-base -Wl,-rpath,$(LLAMA_LIB) -o $@

$(BUILD)/test-linear: tests/linear.c src/linear.c src/qdot.c src/linear.h src/gguf.c src/iquant.c | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/linear.c src/linear.c src/qdot.c src/gguf.c src/iquant.c -lm -o $@

.PHONY: test-linear
test-linear: $(BUILD)/test-linear
	$(BUILD)/test-linear $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf))

$(BUILD)/test-ecache: tests/ecache.c src/ecache.c src/ecache.h src/budget.c | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/ecache.c src/ecache.c src/budget.c -o $@

$(BUILD)/lmq-session: tests/session.c src/chat.c $(MODEL_SRC) src/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Wno-visibility -Wno-deprecated-declarations -Isrc -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include tests/session.c src/chat.c $(MODEL_SRC) $(METAL_LIBS) -lm \
		-L$(LLAMA_LIB) -lllama -lggml-base -Wl,-rpath,$(LLAMA_LIB) -o $@

$(BUILD)/lmq-layerwise: tests/layerwise.c $(MODEL_SRC) src/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Isrc tests/layerwise.c $(MODEL_SRC) $(METAL_LIBS) -lm -o $@

$(BUILD)/test-mtp: tests/mtp.c src/chat.c $(MODEL_SRC) src/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Isrc tests/mtp.c src/chat.c $(MODEL_SRC) $(METAL_LIBS) -lm -o $@

$(BUILD)/test-json: tests/json.c src/json.c src/json.h tests/fixtures/json_cases.txt | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/json.c src/json.c -lm -o $@

$(BUILD)/test-tools: tests/tools.c $(TOOLS_SRC) src/tools.h src/http.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -D_DARWIN_C_SOURCE -Isrc tests/tools.c $(TOOLS_SRC) -framework Foundation -lm -o $@

.PHONY: test-tools
test-tools: $(BUILD)/test-tools
	$(BUILD)/test-tools tests/fixtures/mock_server.py

$(BUILD)/test-mcp: tests/mcp.c $(TOOLS_SRC) src/tools.h src/http.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -D_DARWIN_C_SOURCE -Isrc tests/mcp.c $(TOOLS_SRC) -framework Foundation -lm -o $@

.PHONY: test-mcp
test-mcp: $(BUILD)/test-mcp
	$(BUILD)/test-mcp tests/fixtures/mock_server.py tests/fixtures/mock_mcp_stdio.py

$(BUILD)/test-agent: tests/agent.c src/agent.c src/chat.c $(TOOLS_SRC) src/agent.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -D_DARWIN_C_SOURCE -Isrc tests/agent.c src/agent.c src/chat.c src/tokenizer.c src/gguf.c $(TOOLS_SRC) -framework Foundation -lm -o $@

$(BUILD)/test-kvpage: tests/kvpage.c src/attn.c src/kv.c src/budget.c src/debug.c src/linear.c src/qdot.c src/gguf.c src/iquant.c src/attn.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/kvpage.c src/attn.c src/kv.c src/budget.c src/debug.c src/linear.c src/qdot.c src/gguf.c src/iquant.c -lm -o $@

# Vision encoder vs libmtmd. Usage: make test-vision LLAMA_SRC=<checkout> LLAMA_LIB=<dir with libllama/libmtmd>
# MODEL_DIR=<dir> MMPROJ=<mmproj.gguf> (synthetic image, no weights in the repo)
VISION_SRC := src/vision.c src/image.m src/gguf.c src/iquant.c src/linear.c src/qdot.c
$(BUILD)/test-vision: tests/vision.c $(VISION_SRC) src/vision.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Wno-visibility -Wno-deprecated-declarations -Isrc -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include -I$(LLAMA_SRC)/tools/mtmd \
		tests/vision.c $(VISION_SRC) -framework Accelerate -framework Foundation -framework ImageIO -framework CoreGraphics -framework AVFoundation -framework CoreMedia -lm \
		-L$(LLAMA_LIB) -lllama -lmtmd -lggml-base -Wl,-rpath,$(LLAMA_LIB) -o $@

.PHONY: test-vision
test-vision: $(BUILD)/test-vision
	$(BUILD)/test-vision $(MMPROJ) $(firstword $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf))

# Integer-dot kernels against the rounded-activation path on real tensors: make test-qdot MODEL_DIR=<dir>
$(BUILD)/test-qdot: tests/qdot.c src/linear.c src/qdot.c src/gguf.c src/iquant.c | $(BUILD)
	$(CC) $(CFLAGS) -Isrc tests/qdot.c src/linear.c src/qdot.c src/gguf.c src/iquant.c -lm -o $@

.PHONY: test-qdot
test-qdot: $(BUILD)/test-qdot
	$(BUILD)/test-qdot $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)

# Long-context comparison with llama.cpp (positions beyond 2048 use the sparse indexer):
# make build/lmq-longctx LLAMA_SRC=... LLAMA_LIB=...; build/lmq-longctx MODEL_DIR TEXT N
$(BUILD)/lmq-longctx: tests/longctx.c $(MODEL_SRC) src/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Wno-visibility -Wno-deprecated-declarations -Isrc -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include tests/longctx.c $(MODEL_SRC) $(METAL_LIBS) -lm \
		-L$(LLAMA_LIB) -lllama -lggml-base -Wl,-rpath,$(LLAMA_LIB) -o $@

# Image prompt logits vs llama.cpp + libmtmd: build/lmq-visionref MODEL_DIR MMPROJ IMAGE [IMAGE_TOKENS] [TEXT]
$(BUILD)/lmq-visionref: tests/visionref.c src/vision.c src/image.m $(MODEL_SRC) src/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Wno-visibility -Wno-deprecated-declarations -Isrc -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include -I$(LLAMA_SRC)/tools/mtmd \
		tests/visionref.c src/vision.c src/image.m $(MODEL_SRC) $(METAL_LIBS) -framework Accelerate -framework ImageIO -framework CoreGraphics -framework AVFoundation -framework CoreMedia -lm \
		-L$(LLAMA_LIB) -lllama -lmtmd -lggml-base -Wl,-rpath,$(LLAMA_LIB) -o $@

# Metal runtime: kernels from llama.cpp compiled at run time (regenerate with scripts/gen_metal_source.py + embed_metal.py)
MTL_SRC := src/mtl.m
$(BUILD)/test-mtl: tests/mtl.c src/mtl.m src/mtl.h src/metal_src.h src/gguf.c src/iquant.c src/linear.c src/qdot.c | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Isrc tests/mtl.c src/mtl.m src/gguf.c src/iquant.c src/linear.c src/qdot.c -framework Foundation -framework Metal -lm -o $@

.PHONY: test-mtl
test-mtl: $(BUILD)/test-mtl
	$(BUILD)/test-mtl $(wildcard $(MODEL_DIR)/UD-IQ1_S/*.gguf)

$(BUILD)/test-mtl-ops: tests/mtl_ops.c src/mtl_ops.c src/mtl_ops.h src/mtl.m src/mtl.h src/metal_src.h src/qwen4_ops.c src/gdn.c src/moe.c src/routing.c src/attn.c src/kv.c src/budget.c src/debug.c src/gguf.c src/iquant.c src/linear.c src/qdot.c | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Isrc tests/mtl_ops.c src/mtl_ops.c src/mtl.m src/moe.c src/routing.c src/attn.c src/kv.c src/budget.c src/qwen4_ops.c src/gdn.c src/debug.c src/gguf.c src/iquant.c src/linear.c src/qdot.c -framework Foundation -framework Metal -lm -o $@

.PHONY: test-mtl-ops
test-mtl-ops: $(BUILD)/test-mtl-ops
	$(BUILD)/test-mtl-ops

# GPU token path vs CPU path logits on the real model: build/lmq-gpuparity MODEL_DIR [N_PROMPT] [N_GEN]
$(BUILD)/lmq-gpuparity: tests/gpuparity.c $(MODEL_SRC) src/model.h | $(BUILD)
	$(CC) -std=c11 -O2 $(WARN) -fobjc-arc -Isrc tests/gpuparity.c $(MODEL_SRC) $(METAL_LIBS) -lm -o $@
