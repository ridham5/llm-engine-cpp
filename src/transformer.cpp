#include "transformer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

Transformer::Transformer(const Model& model, Options options)
    : model_(model),
      c_(model.config),
      kernel_(options.kernel),
      pool_(options.threads),
      x_(c_.dim),
      normed_(c_.dim),
      q_(c_.dim),
      attended_(c_.dim),
      projected_(c_.dim),
      gate_(c_.hidden_dim),
      up_(c_.hidden_dim),
      scores_(static_cast<size_t>(c_.n_heads) * c_.seq_len),
      logits_(c_.vocab_size),
      input_(std::max(c_.dim, c_.hidden_dim)),
      keys_(static_cast<size_t>(c_.n_layers) * c_.seq_len * c_.kv_dim()),
      values_(keys_.size()) {
    const int half = c_.head_dim() / 2;
    cos_.resize(static_cast<size_t>(c_.seq_len) * half);
    sin_.resize(cos_.size());
    for (int pos = 0; pos < c_.seq_len; ++pos) {
        for (int i = 0; i < half; ++i) {
            const float speed = 1.0f / std::pow(10000.0f, 2.0f * i / c_.head_dim());
            cos_[static_cast<size_t>(pos) * half + i] = std::cos(pos * speed);
            sin_[static_cast<size_t>(pos) * half + i] = std::sin(pos * speed);
        }
    }
}

std::vector<float>& Transformer::forward(int token, int pos) {
    if (token < 0 || token >= c_.vocab_size) throw std::out_of_range("token out of range");
    if (pos < 0 || pos >= c_.seq_len) throw std::out_of_range("past the model's memory span");

    // Look up the token's starting description.
    const size_t row = static_cast<size_t>(token) * c_.dim;
    if (model_.embedding.quantized()) {
        dequantize_groups(model_.embedding.i8 + row, model_.embedding.scales + row / kGroupSize,
                          c_.dim, x_.data());
    } else {
        std::copy_n(model_.embedding.f32 + row, c_.dim, x_.data());
    }

    // Each layer adds what it learned on top of what was already there.
    for (int l = 0; l < c_.n_layers; ++l) {
        attention(model_.layers[l], l, pos);
        feed_forward(model_.layers[l]);
    }

    rms_norm(normed_.data(), x_.data(), model_.final_norm, c_.dim);
    input_.set(normed_.data(), c_.dim, model_.output.quantized());
    matmul(logits_.data(), model_.output, input_, pool_, kernel_);
    return logits_;
}

// Lets the current token pull in information from the tokens before it.
void Transformer::attention(const Layer& layer, int layer_index, int pos) {
    const int head_dim = c_.head_dim();
    const int kv_dim = c_.kv_dim();
    const int heads_per_kv = c_.n_heads / c_.n_kv_heads;
    const size_t layer_start = static_cast<size_t>(layer_index) * c_.seq_len * kv_dim;
    float* keys = keys_.data() + layer_start;
    float* values = values_.data() + layer_start;
    float* new_key = keys + static_cast<size_t>(pos) * kv_dim;
    float* new_value = values + static_cast<size_t>(pos) * kv_dim;

    // Only this token's key and value are computed. The rest are in the cache.
    rms_norm(normed_.data(), x_.data(), layer.attention_norm, c_.dim);
    input_.set(normed_.data(), c_.dim, layer.query.quantized());
    matmul(q_.data(), layer.query, input_, pool_, kernel_);
    matmul(new_key, layer.key, input_, pool_, kernel_);
    matmul(new_value, layer.value, input_, pool_, kernel_);
    rotate(q_.data(), c_.n_heads, pos);
    rotate(new_key, c_.n_kv_heads, pos);

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    pool_.parallel_for(c_.n_heads, 1, [&](int begin, int end) {
        for (int h = begin; h < end; ++h) {
            const float* query = q_.data() + h * head_dim;
            const int kv_offset = h / heads_per_kv * head_dim;
            float* scores = scores_.data() + static_cast<size_t>(h) * c_.seq_len;

            // How relevant is each earlier token to this one?
            for (int t = 0; t <= pos; ++t) {
                const float* key = keys + static_cast<size_t>(t) * kv_dim + kv_offset;
                scores[t] = dot(query, key, head_dim, kernel_) * scale;
            }
            softmax(scores, pos + 1);

            // Blend their values, weighted by relevance.
            float* out = attended_.data() + h * head_dim;
            std::fill_n(out, head_dim, 0.0f);
            for (int t = 0; t <= pos; ++t) {
                const float* value = values + static_cast<size_t>(t) * kv_dim + kv_offset;
                add_scaled(out, value, scores[t], head_dim, kernel_);
            }
        }
    });

    input_.set(attended_.data(), c_.dim, layer.attention_out.quantized());
    matmul(projected_.data(), layer.attention_out, input_, pool_, kernel_);
    add_scaled(x_.data(), projected_.data(), 1.0f, c_.dim, kernel_);
}

// Processes the token on its own: down(silu(gate(x)) * up(x)).
void Transformer::feed_forward(const Layer& layer) {
    rms_norm(normed_.data(), x_.data(), layer.ffn_norm, c_.dim);
    input_.set(normed_.data(), c_.dim, layer.gate.quantized());
    matmul(gate_.data(), layer.gate, input_, pool_, kernel_);
    matmul(up_.data(), layer.up, input_, pool_, kernel_);
    for (int i = 0; i < c_.hidden_dim; ++i) {
        gate_[i] = gate_[i] / (1.0f + std::exp(-gate_[i])) * up_[i];
    }
    input_.set(gate_.data(), c_.hidden_dim, layer.down.quantized());
    matmul(projected_.data(), layer.down, input_, pool_, kernel_);
    add_scaled(x_.data(), projected_.data(), 1.0f, c_.dim, kernel_);
}

// RoPE: turns each pair of numbers by an angle that depends on the position,
// which is how attention knows how far apart two tokens are.
void Transformer::rotate(float* x, int heads, int pos) const {
    const int half = c_.head_dim() / 2;
    const float* cos = cos_.data() + static_cast<size_t>(pos) * half;
    const float* sin = sin_.data() + static_cast<size_t>(pos) * half;
    for (int h = 0; h < heads; ++h, x += c_.head_dim()) {
        for (int i = 0; i < half; ++i) {
            const float a = x[2 * i];
            const float b = x[2 * i + 1];
            x[2 * i] = a * cos[i] - b * sin[i];
            x[2 * i + 1] = a * sin[i] + b * cos[i];
        }
    }
}
