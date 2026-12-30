# llm-engine-cpp

[![CI](https://github.com/ridham5/llm-engine-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/ridham5/llm-engine-cpp/actions/workflows/ci.yml)

**[Try the live demo](https://18-191-130-26.sslip.io)**, a 360M-parameter chat model on a 2-core ARM server with no GPU.

A language model inference engine and server in C++20 with no dependencies. It loads a Llama-style model straight from its Hugging Face files, runs the transformer math itself, and answers many people at once.

- **Engine:** KV cache, thread pool, NEON SIMD for ARM chips, int8 weights. Each speedup can be switched off, so its effect can be measured.
- **Server:** continuous batching, prefix caching, streaming HTTP API, live metrics.
- **Measured on an M1:** 16.9x faster than plain loops, and with 8 users the first token arrives in 5 ms instead of 721 ms.

## Try it

You need a C++20 compiler and `make`.

```bash
make models   # download the 15M-parameter story model (about 60 MB)
make
./build/engine models/stories15M.bin -p "Once upon a time"
./build/engine models/stories15M.bin -p "Once upon a time" --int8
```

Run `./build/engine` with no arguments to see every option.

### Server

```bash
./scripts/download_models.sh chat   # SmolLM2 135M and 360M (about 1 GB)
make chat                           # then open http://localhost:8080
make serve                          # or: write up to 16 stories side by side

# the plain and the fast engine side by side, at http://localhost:8080/race
./build/server models/stories15M.bin --race models/stories15M.bin
```

The API follows OpenAI's format for `/v1/chat/completions` and `/v1/completions` (`max_tokens`, `temperature`, `top_p`, `n`, `seed` and `stream`):

```bash
curl localhost:8080/v1/chat/completions \
  -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}]}'
```

`/metrics` serves Prometheus metrics and `/health` is for uptime checks. By default only this computer can connect.

### Public demo

On a small ARM server with Docker, 2 GB of memory and a domain name pointing at it:

```bash
./scripts/download_models.sh chat
DOMAIN=your.domain docker compose up -d --build
```

## Benchmarks

Measured on a MacBook with an Apple M1 (macOS 27.2.1, Apple clang 21, `-O3`) with the 15M-parameter story model.

### One text

256 tokens per run, median of 5 runs.

| Version | Tokens/sec | Speedup | Weights |
|---|---:|---:|---:|
| Plain loops, 1 thread | 115 | 1.0x | 60.8 MB |
| + SIMD | 728 | 6.3x | 60.8 MB |
| + 4 threads | 799 | 6.9x | 60.8 MB |
| + int8 weights | **1,948** | **16.9x** | **17.1 MB** |

- "Plain loops" is the same code with SIMD off, built with the same flags.
- For reference, llama2.c reaches 722 tokens/sec on the same machine with 1 thread and float32 (`-O3 -ffast-math`). This engine reaches 710 to 728 in that setup.
- int8 costs little quality: over 435 tokens the loss goes from 1.7153 to 1.7166, and the top choice is the same 98.4% of the time.
- More threads stop helping early. int8 speed is 1,457 with 1 thread, 1,938 with 4 and 1,182 with 8.

### Many users

Each user sends 5 requests of up to 200 tokens, one after another. "Batched" runs up to 8 texts together, "one at a time" is the same server with `--slots 1`.

| Users | Batched, tokens/sec | One at a time, tokens/sec | Batched, first token | One at a time, first token |
|---:|---:|---:|---:|---:|
| 1 | 1,541 | 1,677 | 1 ms | 1 ms |
| 2 | 2,041 | 1,715 | 2 ms | 105 ms |
| 4 | 2,108 | 1,714 | 4 ms | 303 ms |
| 8 | **2,775** | 1,718 | **5 ms** | 721 ms |
| 16 | 2,882 | 1,715 | 509 ms | 1,596 ms |

First-token times are medians. With 16 users, half of them wait for one of the 8 slots.

### Run them yourself

`make bench` runs the first set, including [llama2.c](https://github.com/karpathy/llama2.c), and saves a report in `results/`. For the second, start `./build/server models/stories15M.bin --slots 8` and run `./scripts/load_test.py`.

## How it works

```
text -> tokenizer -> [ attention -> feed-forward ] x layers -> scores -> sampler -> next token
                            ^ KV cache                                                    |
          ^-------------------------------------------------------------------------------+
```

| File | What it does |
|---|---|
| `src/model.cpp` | Reads and checks model files (safetensors and llama2.c), converts weights to int8 |
| `src/bpe_tokenizer.cpp` | Turns text into tokens and back, and lays out a chat |
| `src/llama2c_tokenizer.cpp` | The same for the story model |
| `src/transformer.cpp` | Grouped attention with RoPE and the KV cache, and the feed-forward layer |
| `src/ops.cpp` | Matrix multiply, softmax and RMSNorm, in plain and NEON versions |
| `src/thread_pool.cpp` | Shares the rows of each matrix between threads |
| `src/sampler.h` | Picks the next token (temperature and top-p) |
| `src/scheduler.cpp` | Decides which texts move forward in each step |
| `src/http.cpp`, `src/json.cpp` | HTTP/1.1 server and JSON parser |
| `src/server.cpp`, `web/` | The API and the demo page |

### Design choices

- **KV cache.** Keys and values of past tokens are kept, so each step only processes the new token. The cost is memory that grows with the longest text allowed.
- **Continuous batching.** Every step reads the next token of every active text. A finished text frees its slot at once, so nobody waits for a whole group to finish.
- **Writing comes before reading.** Texts in progress go first in each step, and long new prompts are read in pieces in the space left over. A long prompt can't freeze everyone else.
- **Prefix caching.** When a prompt starts like an earlier one, the server reuses or copies the work already done.
- **Same text, busy or not.** A request gets exactly the same tokens alone or alongside others. The tests check this.
- **Threads take small chunks.** Apple chips mix fast and slow cores. With equal shares, every step would wait for the slowest core.
- **Threads wait in a short loop before sleeping.** Jobs arrive microseconds apart, and waking a sleeping thread takes longer than most of them.
- **int8 in groups of 32.** Each group has its own scale, so one large weight only affects its own group. Norm weights stay float32 because they are tiny and sensitive.

## Tests

```bash
make test                      # unit tests, no download needed
./scripts/check_reference.sh   # output must match llama2.c word for word
```

CI runs both on x86 Linux, ARM Linux and macOS, plus the unit tests under AddressSanitizer, UBSan and ThreadSanitizer.

## Limits

- It runs on the CPU only.
- The server has no accounts or HTTPS of its own. `compose.yaml` puts Caddy in front for HTTPS, and `--public` limits each visitor.
- SIMD is ARM only. Other chips use the plain loops.
- It reads Llama models in safetensors (float32 or bfloat16, one file) and llama2.c format, not GGUF.
- The chat models are small, so they often get facts wrong.

## Credits

- Chat models: [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) by Hugging Face (Apache 2.0).
- Story model, its file format and reference output: [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy (MIT).
- Built with AI assistance (Claude).
