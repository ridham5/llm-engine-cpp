#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// The first 28 bytes of the model file. Slot order must match the file.
struct Config {
    int32_t dim;         // numbers used to describe each token
    int32_t hidden_dim;  // width of the feed-forward layer
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;  // key/value heads (fewer than n_heads = grouped attention)
    int32_t vocab_size;
    int32_t seq_len;     // most tokens the model can look at

    int head_dim() const { return dim / n_heads; }
    int kv_dim() const { return head_dim() * n_kv_heads; }
};

// A read-only view of one weight matrix. The numbers live in Model.
// Either `f32` is set, or `i8` and `scales` are.
struct Matrix {
    int rows = 0;
    int cols = 0;
    const float* f32 = nullptr;
    const int8_t* i8 = nullptr;
    const float* scales = nullptr;  // one per group of kGroupSize values

    bool quantized() const { return i8 != nullptr; }
};

struct Layer {
    const float* attention_norm = nullptr;
    Matrix query, key, value, attention_out;
    const float* ffn_norm = nullptr;
    Matrix gate, down, up;
};

class Model {
public:
    // Throws std::runtime_error if the file is missing, truncated or invalid.
    static Model load(const std::string& path);

    // Converts every matrix to int8 and frees the float32 copy.
    void quantize();

    size_t weight_bytes() const;

    Config config{};
    Matrix embedding;
    Matrix output;  // same numbers as `embedding` when the weights are shared
    std::vector<Layer> layers;
    const float* final_norm = nullptr;

    Model() = default;
    Model(Model&&) = default;
    Model& operator=(Model&&) = default;
    Model(const Model&) = delete;  // copies would point into the original
    Model& operator=(const Model&) = delete;

private:
    std::vector<float> f32_;  // all weights, or just the norms once quantized
    std::vector<int8_t> i8_;
    std::vector<float> scales_;
};
