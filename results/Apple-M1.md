# Apple M1

- System: macOS 27.2.1
- Compiler: Apple clang version 21.0.0 (clang-2100.4.1.1), -O3
- Model: stories15M, 256 tokens per run, median of 5 runs

### Speed

| Version | Tokens/sec | Speedup | Weights |
|---|---:|---:|---:|
| Plain loops, 1 thread | 115 | 1.0x | 60.8 MB |
| + SIMD | 728 | 6.3x | 60.8 MB |
| + 4 threads | 799 | 6.9x | 60.8 MB |
| + int8 weights | 1948 | 16.9x | 17.1 MB |

### Threads

| Threads | float32 tokens/sec | int8 tokens/sec |
|---:|---:|---:|
| 1 | 710 | 1457 |
| 2 | 808 | 1880 |
| 3 | 828 | 1869 |
| 4 | 813 | 1938 |
| 5 | 758 | 1824 |
| 6 | 752 | 1593 |
| 7 | 707 | 1394 |
| 8 | 678 | 1182 |

### int8 quality (435 tokens)

| | float32 | int8 |
|---|---:|---:|
| Loss | 1.7153 | 1.7166 |
| Perplexity | 5.558 | 5.566 |
| Same top choice | | 98.4% |

### llama2.c on the same machine

1 thread, float32, -O3 -ffast-math: 722 tokens/sec
