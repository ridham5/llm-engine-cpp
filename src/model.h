#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

// The first 28 bytes of the model file. Slot order must match the file.
struct Config {
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t vocab_size;
    int32_t seq_len;
};

struct Model {
    Config config{};
    std::vector<float> weights;
};

inline Model load_model(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Could not open " + path);

    Model model;
    file.read(reinterpret_cast<char*>(&model.config), sizeof(Config));
    if (!file) throw std::runtime_error("Could not read the config");

    // Everything after the config is weights, 4 bytes each.
    size_t weight_bytes = std::filesystem::file_size(path) - sizeof(Config);
    model.weights.resize(weight_bytes / sizeof(float));
    file.read(reinterpret_cast<char*>(model.weights.data()),
              model.weights.size() * sizeof(float));
    if (!file) throw std::runtime_error("Could not read the weights");

    return model;
}