#!/usr/bin/env bash
# Runs every benchmark behind the numbers in the README. Close other programs first.
set -euo pipefail
cd "$(dirname "$0")/.."
make -s
port=8099

load_test() {  # load_test <model> <slots> [load test options]
    build/server "$1" --port "$port" --slots "$2" --context 512 > /dev/null 2>&1 &
    server=$!
    trap 'kill "$server" 2> /dev/null || true' EXIT
    for _ in $(seq 60); do
        curl -sf "localhost:$port/health" > /dev/null && break
        sleep 0.5
    done
    python3 scripts/load_test.py --port "$port" "${@:3}"
    kill "$server"
    wait "$server" 2> /dev/null || true
}

./scripts/benchmark.sh
out=$(ls -t results/*.md | head -1)
{
    echo
    echo "# SmolLM2-360M-Instruct on the same machine"
    echo
    echo "64 tokens per run, median of 3 runs."
    echo
    build/bench --steps models/SmolLM2-360M-Instruct
    echo
    ./scripts/compare_llamacpp.sh
    for model in models/stories15M.bin models/SmolLM2-360M-Instruct; do
        options=(--users 1 2 4 8 16)
        [ -f "$model" ] || options=(--users 1 4 8 --requests 3 --tokens 128)
        for slots in 8 1; do
            echo
            echo "### Many users: $(basename "$model" .bin), $slots at a time"
            echo
            load_test "$model" "$slots" "${options[@]}"
        done
    done
} | tee -a "$out"
echo >&2
echo "All done. Saved to $out" >&2
