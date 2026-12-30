#include "model.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "ops.h"

namespace {

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("Invalid model: " + message);
}

void validate(const Config& c) {
    check(c.dim > 0 && c.dim <= 16384, "bad dim");
    check(c.hidden_dim > 0 && c.hidden_dim <= 65536, "bad hidden_dim");
    check(c.n_layers > 0 && c.n_layers <= 256, "bad n_layers");
    check(c.n_heads > 0 && c.n_heads <= c.dim, "bad n_heads");
    check(c.n_kv_heads > 0 && c.n_kv_heads <= c.n_heads, "bad n_kv_heads");
    check(c.vocab_size > 0 && c.vocab_size <= 1 << 20, "bad vocab_size");
    check(c.seq_len > 0 && c.seq_len <= 1 << 20, "bad seq_len");
    check(c.dim % c.n_heads == 0, "dim must divide evenly between heads");
    check(c.head_dim() % 2 == 0, "head size must be even for RoPE");
    check(c.n_heads % c.n_kv_heads == 0, "heads must divide evenly into kv groups");
}

// Hands out consecutive slices of the weight block, refusing to run past the end.
class Reader {
public:
    explicit Reader(const std::vector<float>& data) : data_(data) {}

    const float* take(size_t count) {
        check(count <= data_.size() - used_, "file is too short");
        const float* p = data_.data() + used_;
        used_ += count;
        return p;
    }

    Matrix matrix(int rows, int cols) {
        Matrix m;
        m.rows = rows;
        m.cols = cols;
        m.f32 = take(static_cast<size_t>(rows) * cols);
        return m;
    }

private:
    const std::vector<float>& data_;
    size_t used_ = 0;
};

}  // namespace

Model Model::load(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Could not open " + path);

    Model model;
    Config& c = model.config;
    file.read(reinterpret_cast<char*>(&c), sizeof(Config));
    if (!file) throw std::runtime_error("Could not read the config from " + path);

    // llama2.c marks a separate output matrix with a negative vocab size.
    const bool shared_output = c.vocab_size > 0;
    if (!shared_output) c.vocab_size = -c.vocab_size;
    validate(c);

    // Everything after the config is weights, 4 bytes each.
    const size_t weight_bytes = std::filesystem::file_size(path) - sizeof(Config);
    model.f32_.resize(weight_bytes / sizeof(float));
    file.read(reinterpret_cast<char*>(model.f32_.data()),
              static_cast<std::streamsize>(model.f32_.size() * sizeof(float)));
    if (!file) throw std::runtime_error("Could not read the weights from " + path);

    // The file stores each kind of weight for all layers before the next kind.
    Reader in(model.f32_);
    model.embedding = in.matrix(c.vocab_size, c.dim);
    model.layers.resize(c.n_layers);
    for (Layer& l : model.layers) l.attention_norm = in.take(c.dim);
    for (Layer& l : model.layers) l.query = in.matrix(c.dim, c.dim);
    for (Layer& l : model.layers) l.key = in.matrix(c.kv_dim(), c.dim);
    for (Layer& l : model.layers) l.value = in.matrix(c.kv_dim(), c.dim);
    for (Layer& l : model.layers) l.attention_out = in.matrix(c.dim, c.dim);
    for (Layer& l : model.layers) l.ffn_norm = in.take(c.dim);
    for (Layer& l : model.layers) l.gate = in.matrix(c.hidden_dim, c.dim);
    for (Layer& l : model.layers) l.down = in.matrix(c.dim, c.hidden_dim);
    for (Layer& l : model.layers) l.up = in.matrix(c.hidden_dim, c.dim);
    model.final_norm = in.take(c.dim);
    in.take(static_cast<size_t>(c.seq_len) * c.head_dim());  // old RoPE table, unused
    model.output = shared_output ? model.embedding : in.matrix(c.vocab_size, c.dim);
    return model;
}

void Model::quantize() {
    if (embedding.quantized()) return;
    check(config.dim % kGroupSize == 0 && config.hidden_dim % kGroupSize == 0,
          "int8 needs dim and hidden_dim to be multiples of " + std::to_string(kGroupSize));

    const bool shared_output = output.f32 == embedding.f32;
    std::vector<Matrix*> matrices{&embedding};
    if (!shared_output) matrices.push_back(&output);
    for (Layer& l : layers) {
        for (Matrix* m : {&l.query, &l.key, &l.value, &l.attention_out, &l.gate, &l.down, &l.up}) {
            matrices.push_back(m);
        }
    }

    // Size everything first, so the pointers handed out below stay valid.
    size_t total = 0;
    for (const Matrix* m : matrices) total += static_cast<size_t>(m->rows) * m->cols;
    i8_.resize(total);
    scales_.resize(total / kGroupSize);

    size_t used = 0;
    for (Matrix* m : matrices) {
        const size_t count = static_cast<size_t>(m->rows) * m->cols;
        int8_t* values = i8_.data() + used;
        float* scales = scales_.data() + used / kGroupSize;
        quantize_groups(m->f32, count, values, scales);
        m->f32 = nullptr;
        m->i8 = values;
        m->scales = scales;
        used += count;
    }
    if (shared_output) output = embedding;

    // Norms are tiny and sensitive, so they stay float32.
    std::vector<float> norms;
    norms.reserve((2 * layers.size() + 1) * config.dim);
    auto keep = [&](const float*& p) {
        const size_t at = norms.size();
        norms.insert(norms.end(), p, p + config.dim);
        p = norms.data() + at;
    };
    for (Layer& l : layers) {
        keep(l.attention_norm);
        keep(l.ffn_norm);
    }
    keep(final_norm);
    f32_ = std::move(norms);
}

size_t Model::weight_bytes() const {
    return f32_.size() * sizeof(float) + i8_.size() + scales_.size() * sizeof(float);
}
