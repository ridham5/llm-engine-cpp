# llm-engine-cpp

[![CI](https://github.com/ridham5/llm-engine-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/ridham5/llm-engine-cpp/actions/workflows/ci.yml)

A language model inference engine and server in C++20 with no dependencies. It loads a Llama-style chat model straight from its Hugging Face files, runs the transformer math itself, and answers many people at once.

**[Chat with it](https://18-191-130-26.sslip.io)** · **[Watch it race plain code](https://18-191-130-26.sslip.io/race)** (both run on a 2-core ARM server with no GPU)

![Eight stories written by plain code and by this engine, side by side](docs/race.gif)

*One real run on a MacBook Air (M1) with a 15M-parameter story model, played back at its real speed.*

## Results

Apple M1, no GPU, 360M-parameter chat model:

| | Before | After | |
|---|---:|---:|---:|
| Writing speed: plain loops, then SIMD, threads and int8 | 3.3 tokens/sec | **117 tokens/sec** | **35x** |
| Wait for the first word with 8 users: one at a time, then batched | 9.4 s | **43 ms** | **219x shorter** |
| Total speed with 8 users: one at a time, then batched | 76 tokens/sec | **246 tokens/sec** | **3.2x** |
| Weights in memory: float32, then int8 | 1,447 MB | **407 MB** | **72% smaller** |

Next to [llama.cpp](https://github.com/ggml-org/llama.cpp) on the same model, chip and thread count, both on the CPU with 8-bit weights, it writes at **85%** of the speed and reads prompts at **60%**. [Full results](#benchmarks)

## What's inside

- **Engine:** KV cache, thread pool, NEON SIMD for ARM chips, int8 weights. Each speedup can be switched off, so its effect can be measured.
- **Server:** continuous batching, prefix caching, streaming HTTP API in OpenAI's format, Prometheus metrics, visitor limits.
- **Checked against others:** the same words as llama2.c on 5 prompts, and the same tokens as Hugging Face's tokenizer on 8,972 texts.
- **Deployed:** Docker and Caddy (HTTPS) on AWS.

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

Measured on a MacBook Air with an Apple M1 (macOS 27.2.1, Apple clang 21.0.0, `-O3`), using its 4 fast cores and no GPU. The complete output is in [`results/`](results).

This laptop has no fan and slows down as it warms up, so later tables show lower speeds than earlier ones. Comparisons inside the first three tables take turns to keep that fair. In "Many users" the batched runs came first, which favours them by a few percent.

### One text

SmolLM2-360M-Instruct, 64 tokens per run, median of 3 runs:

| Version | Tokens/sec | Speedup | Weights |
|---|---:|---:|---:|
| Plain loops, 1 thread | 3.3 | 1.0x | 1447.3 MB |
| + SIMD | 34 | 10.3x | 1447.3 MB |
| + 4 threads | 39 | 12.0x | 1447.3 MB |
| + int8 weights | 117 | 35.5x | 407.2 MB |

The 15M-parameter story model, 256 tokens per run, median of 5 runs:

| Version | Tokens/sec | Speedup | Weights |
|---|---:|---:|---:|
| Plain loops, 1 thread | 115 | 1.0x | 60.8 MB |
| + SIMD | 710 | 6.2x | 60.8 MB |
| + 4 threads | 812 | 7.1x | 60.8 MB |
| + int8 weights | 2,089 | 18.2x | 17.1 MB |

- "Plain loops" is the same code with SIMD off, built with the same flags.
- llama2.c reaches 687 tokens/sec with the story model on 1 thread with float32 (`-O3 -ffast-math`). This engine reaches 710 in that setup.
- int8 costs little quality: over 435 tokens of stories the loss goes from 1.7153 to 1.7160, and the top choice is the same 98.4% of the time.
- More threads stop helping early. int8 speed on the story model is 1,879 with 1 thread, 2,003 with 2 and 815 with all 8 cores, where the 4 slow cores hold the others back.

### Against llama.cpp

Same model, both on the CPU with 8-bit weights and 4 threads, llama.cpp b13843. The two take turns, median of 5 rounds:

| | This engine | llama.cpp | Ratio |
|---|---:|---:|---:|
| Writing 128 tokens, tokens/sec | 94 | 111 | 85% |
| Reading a 128-token prompt, tokens/sec | 458 | 758 | 60% |

llama.cpp is ahead on both. Part of the gap is memory traffic: its 8-bit format stores the scales at half size, so there is about 6% less to read for every token.

### Many users

"Batched" runs up to 8 texts together. "One at a time" is the same server with `--slots 1`. First-token times are medians.

SmolLM2-360M-Instruct, each user sends 3 requests for up to 128 tokens, one after another:

| Users | Batched, tokens/sec | One at a time, tokens/sec | Batched, first token | One at a time, first token |
|---:|---:|---:|---:|---:|
| 1 | 87 | 81 | 20 ms | 21 ms |
| 4 | 158 | 82 | 30 ms | 3.6 s |
| 8 | 246 | 76 | 43 ms | 9.4 s |

The story model, each user sends 5 requests for up to 200 tokens:

| Users | Batched, tokens/sec | One at a time, tokens/sec | Batched, first token | One at a time, first token |
|---:|---:|---:|---:|---:|
| 1 | 1,072 | 1,095 | 2 ms | 2 ms |
| 2 | 1,449 | 1,030 | 3 ms | 176 ms |
| 4 | 1,531 | 1,169 | 3 ms | 414 ms |
| 8 | 2,142 | 1,103 | 4 ms | 1.1 s |
| 16 | 2,005 | 1,153 | 678 ms | 2.3 s |

### Run them yourself

`./scripts/benchmark_all.sh` runs everything above and saves the report in `results/`. It downloads the models, and builds llama.cpp for the comparison. `make bench` runs only the story model.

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
- **Eight dot products at a time.** A single one mostly waits for its own running total. Working on two rows and four texts together keeps the chip busy, and each row is loaded once for all four.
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
