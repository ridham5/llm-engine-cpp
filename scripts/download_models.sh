#!/usr/bin/env bash
# Downloads the 15M-parameter story model and its tokenizer.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
[ -f models/stories15M.bin ] || curl -fL -o models/stories15M.bin \
    https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
[ -f models/tokenizer.bin ] || curl -fL -o models/tokenizer.bin \
    https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin
ls -lh models
