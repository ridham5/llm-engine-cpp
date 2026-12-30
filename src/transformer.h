#pragma once

#include <vector>

#include "model.h"
#include "ops.h"
#include "thread_pool.h"

struct Options {
    int threads = 1;
    Kernel kernel = Kernel::Simd;
};

// Runs a Llama-style model one token at a time.
class Transformer {
public:
    // `model` must outlive this object.
    Transformer(const Model& model, Options options);

    // Reads `token` at position `pos` and returns a score for every possible next
    // token. Positions must be fed in order from 0; starting again at 0 starts a
    // new text. The result stays valid until the next call.
    std::vector<float>& forward(int token, int pos);

private:
    void attention(const Layer& layer, int layer_index, int pos);
    void feed_forward(const Layer& layer);
    void rotate(float* x, int heads, int pos) const;

    const Model& model_;
    const Config& c_;
    Kernel kernel_;
    ThreadPool pool_;

    std::vector<float> x_;       // the token's current description
    std::vector<float> normed_;  // x_ after RMSNorm
    std::vector<float> q_, attended_, projected_;
    std::vector<float> gate_, up_;
    std::vector<float> scores_;  // attention scores: heads x positions
    std::vector<float> logits_;
    Input input_;

    // KV cache: keys and values of every past token, per layer.
    std::vector<float> keys_, values_;

    std::vector<float> cos_, sin_;  // RoPE angles: positions x head_dim / 2
};
