#!/usr/bin/env bash
# Compares this engine with llama.cpp on the same chat model: CPU only, 8-bit weights,
# the same number of threads. The two take turns for 5 rounds, and the medians are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
version=b13843
threads=${THREADS:-4}
model=models/SmolLM2-360M-Instruct
gguf=${GGUF:-models/smollm2-360m-instruct-q8_0.gguf}
llama=build/llama.cpp

make -s build/bench
[ -f "$model/model.safetensors" ] || ./scripts/download_models.sh chat
if [ ! -f "$gguf" ]; then
    curl -fL -o "$gguf.part" \
        https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf
    mv "$gguf.part" "$gguf"
fi

bench=${LLAMA_BENCH:-$llama/build/bin/llama-bench}
if [ ! -x "$bench" ]; then
    if ! command -v cmake > /dev/null; then
        python3 -m venv build/tools
        build/tools/bin/pip install -q cmake
        PATH="$PWD/build/tools/bin:$PATH"
    fi
    [ -d "$llama" ] || git clone -q --depth 1 --branch "$version" \
        https://github.com/ggml-org/llama.cpp "$llama"
    echo "Building llama.cpp $version, this takes a few minutes..." >&2
    cmake -S "$llama" -B "$llama/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF \
        -DLLAMA_OPENSSL=OFF > build/llama_build.log
    cmake --build "$llama/build" --target llama-bench -j 8 >> build/llama_build.log
fi

their_speed() {  # their_speed <test>, reading the table in $theirs
    echo "$theirs" | awk -F'|' -v test="$1" '$0 ~ test { split($(NF - 1), n, " "); print n[1] }'
}
rounds=$(for _ in 1 2 3 4 5; do
    ours=$(build/bench --once "$model" "$threads")
    theirs=$("$bench" -m "$gguf" -t "$threads" -p 128 -n 128 -r 1 2> /dev/null)
    echo "$ours $(their_speed pp128) $(their_speed tg128)"
done)
median() { echo "$rounds" | awk -v c="$1" '{ print $c }' | sort -n | sed -n 3p; }

awk -v op="$(median 1)" -v on="$(median 2)" -v lp="$(median 3)" -v ln="$(median 4)" \
    -v threads="$threads" -v version="$version" 'BEGIN {
    print "### Against llama.cpp"
    print ""
    print "SmolLM2-360M-Instruct, 8-bit weights, " threads " threads, no GPU, llama.cpp " version ", median of 5 rounds."
    print ""
    print "| | This engine | llama.cpp | Ratio |"
    print "|---|---:|---:|---:|"
    printf "| Writing 128 tokens, tokens/sec | %.0f | %.0f | %.0f%% |\n", on, ln, 100 * on / ln
    printf "| Reading a 128-token prompt, tokens/sec | %.0f | %.0f | %.0f%% |\n", op, lp, 100 * op / lp
}'
