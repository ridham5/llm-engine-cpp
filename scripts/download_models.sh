#!/usr/bin/env bash
# Downloads the 15M-parameter story model. Add "chat" to get the chat models too (1 GB).
set -euo pipefail
cd "$(dirname "$0")/.."

get() {  # get <file> <address>
    [ -f "$1" ] && return
    mkdir -p "$(dirname "$1")"
    curl -fL -o "$1.part" "$2"
    mv "$1.part" "$1"
}

get models/stories15M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
get models/tokenizer.bin https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin
if [ "${1:-}" = chat ]; then
    for model in SmolLM2-135M-Instruct SmolLM2-360M-Instruct; do
        for file in config.json tokenizer.json model.safetensors; do
            get "models/$model/$file" "https://huggingface.co/HuggingFaceTB/$model/resolve/main/$file"
        done
    done
fi
ls -lh models
