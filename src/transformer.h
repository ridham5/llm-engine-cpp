#pragma once

#include <memory>
#include <vector>

#include "model.h"
#include "ops.h"
#include "thread_pool.h"

struct Options {
    int threads = 1;
    Kernel kernel = Kernel::Simd;
};

// The keys and values of every token read so far in one text, for all layers.
// It grows with the text, so short chats don't pay for the longest one allowed.
class KvCache {
public:
    explicit KvCache(const Config& c)
        : kv_dim_(c.kv_dim()), keys_(c.n_layers), values_(c.n_layers) {}

    // Makes room for `count` tokens. Moves the data, so old pointers stop working.
    void reserve_tokens(int count);

    float* key(int layer, int pos) { return keys_[layer].data() + static_cast<size_t>(pos) * kv_dim_; }
    float* value(int layer, int pos) { return values_[layer].data() + static_cast<size_t>(pos) * kv_dim_; }

    // Takes over the first `count` tokens of another text.
    void copy_from(const KvCache& other, int count);

private:
    int kv_dim_;
    std::vector<std::vector<float>> keys_, values_;  // one per layer
};

// One token to read. A batch can mix tokens from different texts, and can hold
// several tokens of the same text as long as they are in order.
struct Step {
    KvCache* cache;
    int token;
    int pos;
    bool want_scores = true;  // false for prompt tokens before the last one
};

// Runs a Llama-style model.
class Transformer {
public:
    // `model` must outlive this object.
    Transformer(const Model& model, Options options, int max_batch = 1);

    int max_batch() const { return max_batch_; }

    // Reads every token in the batch. Positions in each text must be fed in order
    // from 0; starting again at 0 starts a new text.
    void forward(const std::vector<Step>& batch);

    // Scores for every possible next token after batch[i]. Valid until the next call.
    std::vector<float>& scores(int i) { return scores_[i]; }

    // The simple version: one text, one token at a time.
    std::vector<float>& forward(int token, int pos);

private:
    void attention(const std::vector<Step>& batch, int layer_index);
    void feed_forward(int count, const Layer& layer);
    void rotate(float* x, int heads, int pos) const;
    float* row(std::vector<float>& v, int i, int size) const {
        return v.data() + static_cast<size_t>(i) * size;
    }

    const Model& model_;
    const Config& c_;
    Kernel kernel_;
    int max_batch_;
    ThreadPool pool_;
    std::unique_ptr<KvCache> own_cache_;  // for the simple version

    // Working space, one row per token in the batch.
    std::vector<float> x_;       // each token's current description
    std::vector<float> normed_;  // x_ after RMSNorm
    std::vector<float> query_, key_, value_, attended_, projected_;
    std::vector<float> gate_, up_;
    std::vector<float> relevance_;  // batch x heads x positions
    std::vector<float> logits_;
    std::vector<std::vector<float>> scores_;
    Input input_;

    std::vector<float> cos_, sin_;  // RoPE angles: positions x head_dim / 2
};
