#include "model.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "json.h"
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

size_t weight_count(const Config& c, bool shared_output) {
    const size_t dim = c.dim, hidden = c.hidden_dim, kv = c.kv_dim(), vocab = c.vocab_size;
    const size_t per_layer = 2 * dim + 2 * dim * dim + 2 * kv * dim + 3 * hidden * dim;
    return vocab * dim * (shared_output ? 1 : 2) + c.n_layers * per_layer + dim;
}

// Reads tensors out of a .safetensors file: an 8-byte size, a JSON table of
// contents, then the numbers.
class SafeTensors {
public:
    explicit SafeTensors(const std::string& path) : file_(path, std::ios::binary) {
        if (!file_) throw std::runtime_error("Could not open " + path);
        const uint64_t file_size = std::filesystem::file_size(path);
        uint64_t header_size = 0;
        file_.read(reinterpret_cast<char*>(&header_size), sizeof(header_size));
        check(file_ && header_size <= file_size - sizeof(header_size), "bad safetensors header");
        std::string header(header_size, '\0');
        file_.read(header.data(), static_cast<std::streamsize>(header_size));
        contents_ = Json::parse(header);
        data_start_ = sizeof(header_size) + header_size;
        data_size_ = file_size - data_start_;
    }

    void read(const std::string& name, size_t rows, size_t cols, float* out) {
        const Json* entry = contents_.find(name);
        check(entry != nullptr, "missing " + name);
        size_t count = 1;
        for (const Json& n : field(*entry, "shape").array("shape")) {
            count *= static_cast<size_t>(n.number("shape"));
        }
        check(count == rows * cols, name + " has the wrong shape");

        const std::string& type = field(*entry, "dtype").string("dtype");
        check(type == "F32" || type == "BF16", "unsupported number type " + type);
        const size_t width = type == "F32" ? 4 : 2;
        const Json::Array& offsets = field(*entry, "data_offsets").array("data_offsets");
        check(offsets.size() == 2, "bad offsets");
        const auto begin = static_cast<uint64_t>(offsets[0].number("offset"));
        const auto end = static_cast<uint64_t>(offsets[1].number("offset"));
        check(begin <= end && end <= data_size_ && end - begin == count * width,
              name + " has bad offsets");

        file_.seekg(static_cast<std::streamoff>(data_start_ + begin));
        if (width == 4) {
            file_.read(reinterpret_cast<char*>(out), static_cast<std::streamsize>(count * 4));
        } else {
            // A BF16 number is the top half of a float32.
            half_.resize(count);
            file_.read(reinterpret_cast<char*>(half_.data()), static_cast<std::streamsize>(count * 2));
            for (size_t i = 0; i < count; ++i) {
                out[i] = std::bit_cast<float>(static_cast<uint32_t>(half_[i]) << 16);
            }
        }
        check(static_cast<bool>(file_), "could not read " + name);
    }

private:
    static const Json& field(const Json& entry, const char* name) {
        const Json* f = entry.find(name);
        check(f != nullptr, std::string("missing ") + name);
        return *f;
    }

    std::ifstream file_;
    Json contents_;
    uint64_t data_start_ = 0, data_size_ = 0;
    std::vector<uint16_t> half_;
};

// Hugging Face keeps the two numbers RoPE rotates together half a head apart.
// This engine keeps them side by side, so reorder the rows.
void pair_up_rows(float* weights, int rows, int cols, int head_dim) {
    std::vector<float> head(static_cast<size_t>(head_dim) * cols);
    for (int start = 0; start < rows; start += head_dim) {
        float* block = weights + static_cast<size_t>(start) * cols;
        std::copy_n(block, head.size(), head.data());
        for (int i = 0; i < head_dim; ++i) {
            const int from = i / 2 + (i % 2) * (head_dim / 2);
            std::copy_n(head.data() + static_cast<size_t>(from) * cols, cols,
                        block + static_cast<size_t>(i) * cols);
        }
    }
}

}  // namespace

Model Model::load(const std::string& path, int max_context, bool int8) {
    const bool folder = std::filesystem::is_directory(path);
    Model model = folder ? load_hugging_face(path, int8) : load_llama2c(path);
    if (int8) model.quantize();  // does nothing if it already is
    if (max_context > 0) model.config.seq_len = std::min(model.config.seq_len, max_context);
    return model;
}

Model Model::load_llama2c(const std::string& path) {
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
    // The file also stores a table of RoPE angles, which the engine works out itself.
    model.map_weights(shared_output, static_cast<size_t>(c.seq_len) * c.head_dim());
    return model;
}

Model Model::load_hugging_face(const std::string& folder, bool int8) {
    std::ifstream file(folder + "/config.json");
    if (!file) throw std::runtime_error("Could not open " + folder + "/config.json");
    std::stringstream text;
    text << file.rdbuf();
    const Json json = Json::parse(text.str());
    auto field = [&](const char* name) -> const Json& {
        const Json* f = json.find(name);
        check(f != nullptr, std::string("config.json has no ") + name);
        return *f;
    };
    auto integer = [&](const char* name) { return static_cast<int32_t>(field(name).number(name)); };
    check(field("model_type").string("model_type") == "llama", "only Llama models are supported");
    check(field("hidden_act").string("hidden_act") == "silu", "unsupported activation");
    check(std::fabs(field("rms_norm_eps").number("rms_norm_eps") - 1e-5) < 1e-9, "unsupported norm");
    if (const Json* scaling = json.find("rope_scaling")) {
        check(!scaling->is_object(), "scaled RoPE is not supported");
    }

    Model model;
    Config& c = model.config;
    c.dim = integer("hidden_size");
    c.hidden_dim = integer("intermediate_size");
    c.n_layers = integer("num_hidden_layers");
    c.n_heads = integer("num_attention_heads");
    c.n_kv_heads = integer("num_key_value_heads");
    c.vocab_size = integer("vocab_size");
    c.seq_len = integer("max_position_embeddings");
    model.rope_theta = static_cast<float>(field("rope_theta").number("rope_theta"));
    const bool shared_output = field("tie_word_embeddings").boolean("tie_word_embeddings");
    validate(c);

    if (int8) {
        model.allocate_int8(shared_output);
    } else {
        model.f32_.resize(weight_count(c, shared_output));
        model.map_weights(shared_output, 0);
    }

    SafeTensors tensors(folder + "/model.safetensors");
    std::vector<float> full_size;  // one matrix at a time, for int8
    auto writable = [](auto& storage, auto* p) { return storage.data() + (p - storage.data()); };
    auto matrix = [&](const std::string& name, const Matrix& m, bool rotated = false) {
        const size_t count = static_cast<size_t>(m.rows) * m.cols;
        if (int8) full_size.resize(count);
        float* out = int8 ? full_size.data() : writable(model.f32_, m.f32);
        tensors.read(name + ".weight", m.rows, m.cols, out);
        if (rotated) pair_up_rows(out, m.rows, m.cols, c.head_dim());
        if (int8) {
            quantize_groups(out, count, writable(model.i8_, m.i8), writable(model.scales_, m.scales));
        }
    };
    auto norm = [&](const std::string& name, const float* p) {
        tensors.read(name + ".weight", 1, c.dim, writable(model.f32_, p));
    };
    matrix("model.embed_tokens", model.embedding);
    for (int i = 0; i < c.n_layers; ++i) {
        const Layer& l = model.layers[i];
        const std::string name = "model.layers." + std::to_string(i) + ".";
        norm(name + "input_layernorm", l.attention_norm);
        matrix(name + "self_attn.q_proj", l.query, true);
        matrix(name + "self_attn.k_proj", l.key, true);
        matrix(name + "self_attn.v_proj", l.value);
        matrix(name + "self_attn.o_proj", l.attention_out);
        norm(name + "post_attention_layernorm", l.ffn_norm);
        matrix(name + "mlp.gate_proj", l.gate);
        matrix(name + "mlp.down_proj", l.down);
        matrix(name + "mlp.up_proj", l.up);
    }
    norm("model.norm", model.final_norm);
    if (!shared_output) matrix("lm_head", model.output);
    return model;
}

// Points every matrix at its slice of f32_, in llama2.c's order: each kind of
// weight for all layers before the next kind.
void Model::map_weights(bool shared_output, size_t unused) {
    const Config& c = config;
    Reader in(f32_);
    embedding = in.matrix(c.vocab_size, c.dim);
    layers.resize(c.n_layers);
    for (Layer& l : layers) l.attention_norm = in.take(c.dim);
    for (Layer& l : layers) l.query = in.matrix(c.dim, c.dim);
    for (Layer& l : layers) l.key = in.matrix(c.kv_dim(), c.dim);
    for (Layer& l : layers) l.value = in.matrix(c.kv_dim(), c.dim);
    for (Layer& l : layers) l.attention_out = in.matrix(c.dim, c.dim);
    for (Layer& l : layers) l.ffn_norm = in.take(c.dim);
    for (Layer& l : layers) l.gate = in.matrix(c.hidden_dim, c.dim);
    for (Layer& l : layers) l.down = in.matrix(c.dim, c.hidden_dim);
    for (Layer& l : layers) l.up = in.matrix(c.hidden_dim, c.dim);
    final_norm = in.take(c.dim);
    in.take(unused);
    output = shared_output ? embedding : in.matrix(c.vocab_size, c.dim);
}

std::vector<Matrix*> Model::matrices(bool shared_output) {
    std::vector<Matrix*> all{&embedding};
    if (!shared_output) all.push_back(&output);
    for (Layer& l : layers) {
        for (Matrix* m : {&l.query, &l.key, &l.value, &l.attention_out, &l.gate, &l.down, &l.up}) {
            all.push_back(m);
        }
    }
    return all;
}

// Makes room for int8 matrices and float32 norms, and points everything at it.
void Model::allocate_int8(bool shared_output) {
    const Config& c = config;
    check(c.dim % kGroupSize == 0 && c.hidden_dim % kGroupSize == 0,
          "int8 needs dim and hidden_dim to be multiples of " + std::to_string(kGroupSize));
    layers.resize(c.n_layers);
    auto shape = [](Matrix& m, int rows, int cols) { m = Matrix{rows, cols, nullptr, nullptr, nullptr}; };
    shape(embedding, c.vocab_size, c.dim);
    if (!shared_output) shape(output, c.vocab_size, c.dim);
    for (Layer& l : layers) {
        shape(l.query, c.dim, c.dim);
        shape(l.key, c.kv_dim(), c.dim);
        shape(l.value, c.kv_dim(), c.dim);
        shape(l.attention_out, c.dim, c.dim);
        shape(l.gate, c.hidden_dim, c.dim);
        shape(l.down, c.dim, c.hidden_dim);
        shape(l.up, c.hidden_dim, c.dim);
    }

    // Size everything first, so the pointers handed out below stay valid.
    size_t total = 0;
    for (const Matrix* m : matrices(shared_output)) total += static_cast<size_t>(m->rows) * m->cols;
    i8_.resize(total);
    scales_.resize(total / kGroupSize);
    size_t used = 0;
    for (Matrix* m : matrices(shared_output)) {
        m->i8 = i8_.data() + used;
        m->scales = scales_.data() + used / kGroupSize;
        used += static_cast<size_t>(m->rows) * m->cols;
    }
    if (shared_output) output = embedding;

    // Norms are tiny and sensitive, so they stay float32.
    f32_.assign((2 * layers.size() + 1) * c.dim, 0.0f);
    float* next = f32_.data();
    for (Layer& l : layers) {
        l.attention_norm = next;
        l.ffn_norm = next + c.dim;
        next += 2 * c.dim;
    }
    final_norm = next;
}

void Model::quantize() {
    if (embedding.quantized()) return;
    const bool shared_output = output.f32 == embedding.f32;
    Model small;
    small.config = config;
    small.rope_theta = rope_theta;
    small.allocate_int8(shared_output);

    const std::vector<Matrix*> from = matrices(shared_output), to = small.matrices(shared_output);
    for (size_t i = 0; i < from.size(); ++i) {
        const size_t count = static_cast<size_t>(from[i]->rows) * from[i]->cols;
        quantize_groups(from[i]->f32, count, small.i8_.data() + (to[i]->i8 - small.i8_.data()),
                        small.scales_.data() + (to[i]->scales - small.scales_.data()));
    }
    auto copy_norm = [&](const float* source, const float* target) {
        std::copy_n(source, config.dim, small.f32_.data() + (target - small.f32_.data()));
    };
    for (size_t i = 0; i < layers.size(); ++i) {
        copy_norm(layers[i].attention_norm, small.layers[i].attention_norm);
        copy_norm(layers[i].ffn_norm, small.layers[i].ffn_norm);
    }
    copy_norm(final_norm, small.final_norm);
    *this = std::move(small);
}

size_t Model::weight_bytes() const {
    return f32_.size() * sizeof(float) + i8_.size() + scales_.size() * sizeof(float);
}
