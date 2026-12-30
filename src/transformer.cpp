#include "transformer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

void KvCache::reserve_tokens(int count) {
    const size_t size = static_cast<size_t>(count) * kv_dim_;
    if (keys_[0].size() >= size) return;
    for (auto& layer : keys_) layer.resize(size);
    for (auto& layer : values_) layer.resize(size);
}

void KvCache::copy_from(const KvCache& other, int count) {
    if (&other == this) return;
    reserve_tokens(count);
    const size_t size = static_cast<size_t>(count) * kv_dim_;
    for (size_t l = 0; l < keys_.size(); ++l) {
        std::copy_n(other.keys_[l].data(), size, keys_[l].data());
        std::copy_n(other.values_[l].data(), size, values_[l].data());
    }
}

Transformer::Transformer(const Model& model, Options options, int max_batch)
    : model_(model),
      c_(model.config),
      kernel_(options.kernel),
      max_batch_(max_batch),
      pool_(options.threads),
      x_(static_cast<size_t>(max_batch) * c_.dim),
      normed_(x_.size()),
      query_(x_.size()),
      key_(static_cast<size_t>(max_batch) * c_.kv_dim()),
      value_(key_.size()),
      attended_(x_.size()),
      projected_(x_.size()),
      gate_(static_cast<size_t>(max_batch) * c_.hidden_dim),
      up_(gate_.size()),
      relevance_(static_cast<size_t>(max_batch) * c_.n_heads * c_.seq_len),
      logits_(static_cast<size_t>(max_batch) * c_.vocab_size),
      scores_(max_batch),
      input_(std::max(c_.dim, c_.hidden_dim), max_batch) {
    const int half = c_.head_dim() / 2;
    cos_.resize(static_cast<size_t>(c_.seq_len) * half);
    sin_.resize(cos_.size());
    for (int pos = 0; pos < c_.seq_len; ++pos) {
        for (int i = 0; i < half; ++i) {
            const float speed = 1.0f / std::pow(model.rope_theta, 2.0f * i / c_.head_dim());
            cos_[static_cast<size_t>(pos) * half + i] = std::cos(pos * speed);
            sin_[static_cast<size_t>(pos) * half + i] = std::sin(pos * speed);
        }
    }
}

std::vector<float>& Transformer::forward(int token, int pos) {
    if (!own_cache_) own_cache_ = std::make_unique<KvCache>(c_);
    forward({Step{own_cache_.get(), token, pos}});
    return scores_[0];
}

void Transformer::forward(const std::vector<Step>& batch) {
    const int count = static_cast<int>(batch.size());
    if (count == 0) return;
    if (count > max_batch_) throw std::length_error("batch is too large");
    for (const Step& s : batch) {
        if (s.token < 0 || s.token >= c_.vocab_size) throw std::out_of_range("token out of range");
        if (s.pos < 0 || s.pos >= c_.seq_len) throw std::out_of_range("past the model's memory span");
    }
    for (const Step& s : batch) s.cache->reserve_tokens(s.pos + 1);

    // Look up each token's starting description.
    for (int i = 0; i < count; ++i) {
        const size_t start = static_cast<size_t>(batch[i].token) * c_.dim;
        if (model_.embedding.quantized()) {
            dequantize_groups(model_.embedding.i8 + start,
                              model_.embedding.scales + start / kGroupSize, c_.dim,
                              row(x_, i, c_.dim));
        } else {
            std::copy_n(model_.embedding.f32 + start, c_.dim, row(x_, i, c_.dim));
        }
    }

    // Each layer adds what it learned on top of what was already there.
    for (int l = 0; l < c_.n_layers; ++l) {
        attention(batch, l);
        feed_forward(count, model_.layers[l]);
    }

    // Scoring all 32,000 words is slow, so only do it where someone needs it.
    int wanted = 0;
    for (int i = 0; i < count; ++i) {
        if (batch[i].want_scores) {
            rms_norm(row(normed_, wanted++, c_.dim), row(x_, i, c_.dim), model_.final_norm, c_.dim);
        }
    }
    if (wanted == 0) return;
    input_.set(normed_.data(), c_.dim, wanted, model_.output.quantized());
    matmul(logits_.data(), model_.output, input_, pool_, kernel_);
    for (int i = count - 1, from = wanted; i >= 0; --i) {
        if (!batch[i].want_scores) continue;
        const float* logits = row(logits_, --from, c_.vocab_size);
        scores_[i].assign(logits, logits + c_.vocab_size);
    }
}

// Lets each token pull in information from the tokens before it in its text.
void Transformer::attention(const std::vector<Step>& batch, int layer_index) {
    const Layer& layer = model_.layers[layer_index];
    const int count = static_cast<int>(batch.size());
    const int head_dim = c_.head_dim();
    const int kv_dim = c_.kv_dim();
    const int heads_per_kv = c_.n_heads / c_.n_kv_heads;

    // Only the new tokens' keys and values are computed. The rest are in the cache.
    for (int i = 0; i < count; ++i) {
        rms_norm(row(normed_, i, c_.dim), row(x_, i, c_.dim), layer.attention_norm, c_.dim);
    }
    input_.set(normed_.data(), c_.dim, count, layer.query.quantized());
    matmul(query_.data(), layer.query, input_, pool_, kernel_);
    matmul(key_.data(), layer.key, input_, pool_, kernel_);
    matmul(value_.data(), layer.value, input_, pool_, kernel_);

    // Store them all before anyone reads, so tokens of one text see each other.
    for (int i = 0; i < count; ++i) {
        const Step& s = batch[i];
        rotate(row(query_, i, c_.dim), c_.n_heads, s.pos);
        rotate(row(key_, i, kv_dim), c_.n_kv_heads, s.pos);
        std::copy_n(row(key_, i, kv_dim), kv_dim, s.cache->key(layer_index, s.pos));
        std::copy_n(row(value_, i, kv_dim), kv_dim, s.cache->value(layer_index, s.pos));
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    pool_.parallel_for(count * c_.n_heads, 1, [&](int begin, int end) {
        for (int job = begin; job < end; ++job) {
            const int i = job / c_.n_heads;
            const int head = job % c_.n_heads;
            const int pos = batch[i].pos;
            const int kv_offset = head / heads_per_kv * head_dim;
            const float* keys = batch[i].cache->key(layer_index, 0) + kv_offset;
            const float* values = batch[i].cache->value(layer_index, 0) + kv_offset;
            const float* query = row(query_, i, c_.dim) + head * head_dim;
            float* relevance = row(relevance_, job, c_.seq_len);

            // How relevant is each earlier token to this one?
            for (int t = 0; t <= pos; ++t) {
                relevance[t] =
                    dot(query, keys + static_cast<size_t>(t) * kv_dim, head_dim, kernel_) * scale;
            }
            softmax(relevance, pos + 1);

            // Blend their values, weighted by relevance.
            float* out = row(attended_, i, c_.dim) + head * head_dim;
            std::fill_n(out, head_dim, 0.0f);
            for (int t = 0; t <= pos; ++t) {
                add_scaled(out, values + static_cast<size_t>(t) * kv_dim, relevance[t], head_dim,
                           kernel_);
            }
        }
    });

    input_.set(attended_.data(), c_.dim, count, layer.attention_out.quantized());
    matmul(projected_.data(), layer.attention_out, input_, pool_, kernel_);
    add_scaled(x_.data(), projected_.data(), 1.0f, count * c_.dim, kernel_);
}

// Processes each token on its own: down(silu(gate(x)) * up(x)).
void Transformer::feed_forward(int count, const Layer& layer) {
    for (int i = 0; i < count; ++i) {
        rms_norm(row(normed_, i, c_.dim), row(x_, i, c_.dim), layer.ffn_norm, c_.dim);
    }
    input_.set(normed_.data(), c_.dim, count, layer.gate.quantized());
    matmul(gate_.data(), layer.gate, input_, pool_, kernel_);
    matmul(up_.data(), layer.up, input_, pool_, kernel_);
    pool_.parallel_for(count, 1, [&](int begin, int end) {
        for (size_t i = static_cast<size_t>(begin) * c_.hidden_dim;
             i < static_cast<size_t>(end) * c_.hidden_dim; ++i) {
            gate_[i] = gate_[i] / (1.0f + std::exp(-gate_[i])) * up_[i];
        }
    });
    input_.set(gate_.data(), c_.hidden_dim, count, layer.down.quantized());
    matmul(projected_.data(), layer.down, input_, pool_, kernel_);
    add_scaled(x_.data(), projected_.data(), 1.0f, count * c_.dim, kernel_);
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
