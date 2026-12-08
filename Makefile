CC := xcrun clang
WARN := -Wall -Wextra -Werror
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

test: all $(BUILD)/test-budget $(BUILD)/test-ngram $(BUILD)/test-kv $(BUILD)/test-routing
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

