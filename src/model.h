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
    // Loads a llama2.c file, or a Hugging Face folder holding a Llama model
    // (config.json and model.safetensors). `max_context` caps how many tokens a
    // text can have, 0 means the model's own limit. With `int8`, a Hugging Face
    // model is converted one matrix at a time, so the full-size weights never
    // have to fit in memory. Throws std::exception if anything is missing,
    // truncated or not supported.
    static Model load(const std::string& path, int max_context = 0, bool int8 = false);

    // Converts every matrix to int8 and frees the float32 copy.
    void quantize();

    size_t weight_bytes() const;

    Config config{};
    float rope_theta = 10000.0f;  // how fast positions rotate, see Transformer::rotate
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
    static Model load_llama2c(const std::string& path);
    static Model load_hugging_face(const std::string& folder, bool int8);
    void map_weights(bool shared_output, size_t unused);
    void allocate_int8(bool shared_output);
    std::vector<Matrix*> matrices(bool shared_output);

    std::vector<float> f32_;  // all weights, or just the norms once quantized
    std::vector<int8_t> i8_;
    std::vector<float> scales_;
};
