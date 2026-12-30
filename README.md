# llm-engine-cpp

[![CI](https://github.com/ridham5/llm-engine-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/ridham5/llm-engine-cpp/actions/workflows/ci.yml)

A language model inference engine in C++20 with no dependencies. It loads a Llama-style model, runs the transformer math itself, and writes text one token at a time.

It has a KV cache, a thread pool, NEON SIMD for ARM chips and int8 weights. Each speedup can be switched on or off, so its effect can be measured.

## Try it

You need a C++20 compiler and `make`.

```bash
make models   # download the 15M-parameter story model (about 60 MB)
make
./build/engine models/stories15M.bin -p "Once upon a time"
./build/engine models/stories15M.bin -p "Once upon a time" --int8
```

Run `./build/engine` with no arguments to see every option.

## Benchmarks

`make bench` measures speed, thread scaling, memory and int8 quality on your machine, runs [llama2.c](https://github.com/karpathy/llama2.c) for comparison, and saves the report in `results/`.

"Plain loops" is the same code with SIMD off, built with the same flags. Setups take turns, so a laptop that slows down as it warms up doesn't favour whichever ran first.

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

### Design choices

- **KV cache.** Keys and values of past tokens are kept, so each step only processes the new token. The cost is memory that grows with the longest text allowed.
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

- It runs one text at a time, on the CPU.
- SIMD is ARM only. Other chips use the plain loops.
- It reads the llama2.c file format, not GGUF.

## Credits

- Model, file format and reference output: [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy (MIT).
- Built with AI assistance (Claude).
