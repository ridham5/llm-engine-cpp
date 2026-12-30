#!/usr/bin/env bash
# Checks that the engine writes exactly what llama2.c writes, word for word.
set -euo pipefail
cd "$(dirname "$0")/.."
make -s build/engine
[ -f build/llama2.c ] || curl -fsSL -o build/llama2.c \
    https://raw.githubusercontent.com/karpathy/llama2.c/master/run.c
${CC:-cc} -O2 -w -o build/llama2 build/llama2.c -lm

prompts=("" "Once upon a time" "Lily and Ben went to the park"
         "The little dog saw a big red ball" "Zoë said: \"I like naïve cats!\"")
for prompt in "${prompts[@]}"; do
    build/llama2 models/stories15M.bin -z models/tokenizer.bin -t 0 -n 256 -i "$prompt" \
        > build/expected.txt 2> /dev/null
    for options in "-j 1 --no-simd" "-j 1" "-j 4"; do
        # shellcheck disable=SC2086
        build/engine models/stories15M.bin -t 0 -p "$prompt" $options > build/actual.txt 2> /dev/null
        cmp build/expected.txt build/actual.txt
    done
    echo "ok    \"$prompt\""
done
echo "All ${#prompts[@]} prompts match llama2.c"
