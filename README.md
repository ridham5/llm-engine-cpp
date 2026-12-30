# llm-engine-cpp

[![CI](https://github.com/ridham5/llm-engine-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/ridham5/llm-engine-cpp/actions/workflows/ci.yml)

A language model inference engine and server in C++20 with no dependencies. It loads a Llama-style model, runs the transformer math itself, and writes text for many people at once.

- **Engine:** KV cache, thread pool, NEON SIMD for ARM chips, int8 weights. Each speedup can be switched off, so its effect can be measured.
- **Server:** continuous batching, prefix caching, streaming HTTP API, live metrics.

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
make serve    # then open http://localhost:8080
```

The page writes up to 16 stories side by side. The API follows OpenAI's completions format (`prompt`, `max_tokens`, `temperature`, `top_p`, `n`, `seed` and `stream`):

```bash
curl localhost:8080/v1/completions -d '{"prompt": "Once upon a time", "max_tokens": 50}'
```

`/metrics` serves Prometheus metrics and `/health` is for uptime checks. By default only this computer can connect.

## Benchmarks

`make bench` measures speed, thread scaling, memory and int8 quality on your machine, runs [llama2.c](https://github.com/karpathy/llama2.c) for comparison, and saves the report in `results/`.

"Plain loops" is the same code with SIMD off, built with the same flags. Setups take turns, so a laptop that slows down as it warms up doesn't favour whichever ran first.

`./scripts/load_test.py` measures the running server with 1 to 16 users. Compare it with `./build/server models/stories15M.bin --slots 1`, which serves one person at a time.

## How it works

```
text -> tokenizer -> [ attention -> feed-forward ] x 6 layers -> scores -> sampler -> next token
                            ^ KV cache                                                    |
          ^-------------------------------------------------------------------------------+
```

| File | What it does |
|---|---|
| `src/model.cpp` | Reads and checks the model file, converts weights to int8 |
| `src/tokenizer.cpp` | Turns text into tokens and back (byte-pair encoding) |
| `src/transformer.cpp` | Attention with RoPE and the KV cache, and the feed-forward layer |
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
- The server has no accounts, rate limits or HTTPS. Put a proxy in front of it before opening it to the internet.
- SIMD is ARM only. Other chips use the plain loops.
- It reads the llama2.c file format, not GGUF.

## Credits

- Model, file format and reference output: [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy (MIT).
- Built with AI assistance (Claude).
