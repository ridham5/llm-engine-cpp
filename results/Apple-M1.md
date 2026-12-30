# Apple M1

- System: macOS 27.2.1
- Compiler: Apple clang version 21.0.0 (clang-2100.4.1.1), -O3
- Model: stories15M, 256 tokens per run, median of 5 runs

### Speed

| Version | Tokens/sec | Speedup | Weights |
|---|---:|---:|---:|
| Plain loops, 1 thread | 115 | 1.0x | 60.8 MB |
| + SIMD | 710 | 6.2x | 60.8 MB |
| + 4 threads | 812 | 7.1x | 60.8 MB |
| + int8 weights | 2089 | 18.2x | 17.1 MB |

### Threads

| Threads | float32 tokens/sec | int8 tokens/sec |
|---:|---:|---:|
| 1 | 697 | 1879 |
| 2 | 792 | 2003 |
| 3 | 797 | 1937 |
| 4 | 761 | 1882 |
| 5 | 723 | 1723 |
| 6 | 698 | 1637 |
| 7 | 649 | 1339 |
| 8 | 595 | 815 |

### int8 quality (435 tokens)

| | float32 | int8 |
|---|---:|---:|
| Loss | 1.7153 | 1.7160 |
| Perplexity | 5.558 | 5.562 |
| Same top choice | | 98.4% |

### llama2.c on the same machine

1 thread, float32, -O3 -ffast-math: 687 tokens/sec

# SmolLM2-360M-Instruct on the same machine

64 tokens per run, median of 3 runs.

### Speed

| Version | Tokens/sec | Speedup | Weights |
|---|---:|---:|---:|
| Plain loops, 1 thread | 3.3 | 1.0x | 1447.3 MB |
| + SIMD | 34 | 10.3x | 1447.3 MB |
| + 4 threads | 39 | 12.0x | 1447.3 MB |
| + int8 weights | 117 | 35.5x | 407.2 MB |

### Against llama.cpp

SmolLM2-360M-Instruct, 8-bit weights, 4 threads, no GPU, llama.cpp b13843, median of 5 rounds.

| | This engine | llama.cpp | Ratio |
|---|---:|---:|---:|
| Writing 128 tokens, tokens/sec | 94 | 111 | 85% |
| Reading a 128-token prompt, tokens/sec | 458 | 758 | 60% |

### Many users: stories15M, 8 at a time

| Users | Total tokens/sec | Per user | First token, median | First token, p95 |
|---:|---:|---:|---:|---:|
| 1 | 1072 | 1074 | 2 ms | 2 ms |
| 2 | 1449 | 841 | 3 ms | 4 ms |
| 4 | 1531 | 407 | 3 ms | 10 ms |
| 8 | 2142 | 293 | 4 ms | 8 ms |
| 16 | 2005 | 132 | 678 ms | 910 ms |

### Many users: stories15M, 1 at a time

| Users | Total tokens/sec | Per user | First token, median | First token, p95 |
|---:|---:|---:|---:|---:|
| 1 | 1095 | 1104 | 2 ms | 2 ms |
| 2 | 1030 | 532 | 176 ms | 215 ms |
| 4 | 1169 | 294 | 414 ms | 584 ms |
| 8 | 1103 | 151 | 1085 ms | 1416 ms |
| 16 | 1153 | 79 | 2282 ms | 2562 ms |

### Many users: SmolLM2-360M-Instruct, 8 at a time

| Users | Total tokens/sec | Per user | First token, median | First token, p95 |
|---:|---:|---:|---:|---:|
| 1 | 87 | 89 | 20 ms | 20 ms |
| 4 | 158 | 43 | 30 ms | 98 ms |
| 8 | 246 | 34 | 43 ms | 83 ms |

### Many users: SmolLM2-360M-Instruct, 1 at a time

| Users | Total tokens/sec | Per user | First token, median | First token, p95 |
|---:|---:|---:|---:|---:|
| 1 | 81 | 84 | 21 ms | 21 ms |
| 4 | 82 | 25 | 3554 ms | 4889 ms |
| 8 | 76 | 11 | 9435 ms | 10701 ms |
