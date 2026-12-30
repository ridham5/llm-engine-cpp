ifeq ($(origin CXX),default)
CXX := c++
endif
CXXFLAGS ?= -O3
override CXXFLAGS += -std=c++20 -Wall -Wextra -Wpedantic -pthread -MMD -MP -Isrc
override LDFLAGS += -pthread

# Linux compilers need to be told that the ARM chip has int8 dot products.
ifeq ($(shell uname -s)-$(shell uname -m),Linux-aarch64)
override CXXFLAGS += -march=armv8.2-a+dotprod
endif

BUILD := build
LIB   := $(addprefix $(BUILD)/,model.o ops.o thread_pool.o transformer.o scheduler.o \
         tokenizer.o llama2c_tokenizer.o bpe_tokenizer.o json.o http.o)
CHAT  := models/SmolLM2-360M-Instruct

.PHONY: all test bench serve chat models clean
all: $(BUILD)/engine $(BUILD)/server $(BUILD)/bench $(BUILD)/tests

$(BUILD)/engine: $(BUILD)/main.o $(LIB)
	$(CXX) $^ $(LDFLAGS) -o $@
$(BUILD)/server: $(BUILD)/server.o $(LIB)
	$(CXX) $^ $(LDFLAGS) -o $@
$(BUILD)/bench: $(BUILD)/bench.o $(LIB)
	$(CXX) $^ $(LDFLAGS) -o $@
$(BUILD)/tests: $(BUILD)/tests.o $(LIB)
	$(CXX) $^ $(LDFLAGS) -o $@

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(BUILD)/%.o: tests/%.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(BUILD):
	mkdir -p $@

models:
	./scripts/download_models.sh
test: $(BUILD)/tests
	$(BUILD)/tests
serve: $(BUILD)/server
	$(BUILD)/server models/stories15M.bin
chat: $(BUILD)/server
	$(BUILD)/server $(CHAT)
bench: $(BUILD)/bench
	./scripts/benchmark.sh
clean:
	rm -rf $(BUILD)

-include $(wildcard $(BUILD)/*.d)
