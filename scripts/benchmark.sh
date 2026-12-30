#!/usr/bin/env bash
# Benchmarks this machine, including llama2.c for comparison, and saves the report.
set -euo pipefail
cd "$(dirname "$0")/.."
make -s build/bench
mkdir -p results
[ -f build/llama2.c ] || curl -fsSL -o build/llama2.c \
    https://raw.githubusercontent.com/karpathy/llama2.c/master/run.c
${CC:-cc} -O3 -ffast-math -w -o build/llama2_fast build/llama2.c -lm

if [ "$(uname -s)" = Darwin ]; then
    chip=$(sysctl -n machdep.cpu.brand_string)
    system="macOS $(sw_vers -productVersion)"
else
    chip=$(uname -m)
    system=$(uname -sr)
fi
out="results/$(echo "$chip" | tr ' ' '-' | tr -cd 'A-Za-z0-9-').md"

{
    echo "# $chip"
    echo
    echo "- System: $system"
    echo "- Compiler: $(${CXX:-c++} --version | head -1), -O3"
    echo "- Model: stories15M, 256 tokens per run, median of 5 runs"
    echo
    build/bench models/stories15M.bin models/tokenizer.bin tests/data/stories.txt
    echo
    echo "### llama2.c on the same machine"
    echo
    speeds=$(for _ in 1 2 3 4 5; do
        build/llama2_fast models/stories15M.bin -z models/tokenizer.bin -t 0 -n 256 \
            -i "Lily and Ben went to the park" 2>&1 > /dev/null | awk '/tok\/s/ {print $3}'
    done | sort -n)
    echo "1 thread, float32, -O3 -ffast-math: $(echo "$speeds" | sed -n 3p | cut -d. -f1) tokens/sec"
} | tee "$out"
echo >&2
echo "Saved to $out" >&2
