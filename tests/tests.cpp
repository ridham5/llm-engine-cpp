// Self-contained tests: no model download needed.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "bpe_tokenizer.h"
#include "json.h"
#include "limiter.h"
#include "llama2c_tokenizer.h"
#include "model.h"
#include "ops.h"
#include "sampler.h"
#include "scheduler.h"
#include "thread_pool.h"
#include "transformer.h"

#define CHECK(condition)                                                              \
    do {                                                                              \
        if (!(condition))                                                             \
            throw std::runtime_error(std::string(__FILE__) + ":" +                    \
                                     std::to_string(__LINE__) + ": " + #condition);   \
    } while (0)

namespace {

bool close(float a, float b, float tolerance = 1e-5f) { return std::fabs(a - b) <= tolerance; }

template <typename Fn>
bool throws(Fn fn) {
    try {
        fn();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

std::vector<float> random_floats(size_t n, unsigned seed, float spread = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, spread);
    std::vector<float> v(n);
    for (float& x : v) x = normal(rng);
    return v;
}

Matrix view(const std::vector<float>& data, int rows, int cols) {
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.f32 = data.data();
    return m;
}

template <typename T>
void put(std::ofstream& file, T value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

// A file in the temp folder that is removed at the end of the test.
struct TempFile {
    std::string path;
    explicit TempFile(const std::string& name)
        : path((std::filesystem::temp_directory_path() / ("llm_engine_" + name)).string()) {}
    ~TempFile() { std::remove(path.c_str()); }
};

const Config kTiny{64, 96, 2, 4, 2, 50, 32};  // 2 key/value heads: grouped attention

void write_model(const std::string& path, const Config& c, long missing_floats = 0,
                 bool shared_output = true) {
    const size_t per_layer = 2 * c.dim + 2 * c.dim * c.dim + 2 * c.kv_dim() * c.dim +
                             3 * c.dim * c.hidden_dim;
    size_t count = c.vocab_size * c.dim + c.n_layers * per_layer + c.dim +
                   c.seq_len * c.head_dim();
    if (!shared_output) count += c.vocab_size * c.dim;
    const std::vector<float> weights = random_floats(count - missing_floats, 7, 0.2f);
    Config header = c;
    if (!shared_output) header.vocab_size = -header.vocab_size;
    std::ofstream file(path, std::ios::binary);
    put(file, header);
    file.write(reinterpret_cast<const char*>(weights.data()),
               static_cast<std::streamsize>(weights.size() * sizeof(float)));
}

std::vector<float> run(const Model& model, Options options) {
    Transformer t(model, options);
    std::vector<float> all;
    for (int pos = 0; pos < 20; ++pos) {
        const std::vector<float>& scores = t.forward((pos * 7 + 3) % model.config.vocab_size, pos);
        all.insert(all.end(), scores.begin(), scores.end());
    }
    return all;
}

float largest_difference(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK(a.size() == b.size());
    float largest = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) largest = std::max(largest, std::fabs(a[i] - b[i]));
    return largest;
}

// ---- math ----

// The int8 matmul works on up to eight pairs at once. However many rows, vectors and
// threads there are, each answer must equal that row and vector done alone.
void int8_tiles_match_single_dot_products() {
    constexpr int kCols = 96;
    for (const int rows : {1, 2, 3, 4, 7, 21}) {
        const std::vector<float> weights = random_floats(static_cast<size_t>(rows) * kCols, 5);
        std::vector<int8_t> values(weights.size());
        std::vector<float> scales(weights.size() / kGroupSize);
        quantize_groups(weights.data(), weights.size(), values.data(), scales.data());
        Matrix m;
        m.rows = rows;
        m.cols = kCols;
        m.i8 = values.data();
        m.scales = scales.data();
        for (const int count : {1, 3, 4, 5, 9}) {
            const std::vector<float> vectors = random_floats(static_cast<size_t>(count) * kCols, 6);
            Input input(kCols, count);
            input.set(vectors.data(), kCols, count, true);
            for (const int threads : {1, 3}) {
                ThreadPool pool(threads);
                std::vector<float> out(static_cast<size_t>(rows) * count);
                matmul(out.data(), m, input, pool, Kernel::Simd);
                for (int v = 0; v < count; ++v) {
                    for (int r = 0; r < rows; ++r) {
                        CHECK(out[v * rows + r] ==
                              dot_i8(m.i8 + r * kCols, m.scales + r * 3, input.i8() + v * kCols,
                                     input.scales() + v * 3, kCols, Kernel::Simd));
                    }
                }
            }
        }
    }
}

void matmul_matches_hand_worked_example() {
    const std::vector<float> m{1, 2, 3, 4, 5, 6};
    const std::vector<float> x{1, 0, -1};
    ThreadPool pool(1);
    Input input(3, 1);
    input.set(x.data(), 3, 1, false);
    float out[2];
    matmul(out, view(m, 2, 3), input, pool, Kernel::Scalar);
    CHECK(out[0] == -2 && out[1] == -2);
}

void simd_matches_scalar_for_every_length() {
    for (int n = 0; n <= 100; ++n) {
        const auto a = random_floats(n, n), b = random_floats(n, n + 1000);
        CHECK(close(dot(a.data(), b.data(), n, Kernel::Scalar),
                    dot(a.data(), b.data(), n, Kernel::Simd), 1e-4f));
        auto y1 = a, y2 = a;
        add_scaled(y1.data(), b.data(), 0.3f, n, Kernel::Scalar);
        add_scaled(y2.data(), b.data(), 0.3f, n, Kernel::Simd);
        CHECK(largest_difference(y1, y2) < 1e-5f);
    }
}

void int8_simd_matches_scalar_even_at_the_limits() {
    for (int groups = 1; groups <= 8; ++groups) {
        const int n = groups * kGroupSize;
        std::vector<int8_t> a(n, 127), b(n, -127);
        std::vector<float> sa(groups, 0.5f), sb(groups, 0.25f);
        const float expected = -127.0f * 127.0f * n * 0.125f;
        CHECK(dot_i8(a.data(), sa.data(), b.data(), sb.data(), n, Kernel::Scalar) == expected);
        CHECK(dot_i8(a.data(), sa.data(), b.data(), sb.data(), n, Kernel::Simd) == expected);
    }
}

void softmax_adds_to_one_and_survives_large_values() {
    float x[] = {1000.0f, 1001.0f, 999.0f};
    softmax(x, 3);
    CHECK(close(x[0] + x[1] + x[2], 1.0f));
    CHECK(x[1] > x[0] && x[0] > x[2]);
    CHECK(close(x[1] / x[0], std::exp(1.0f), 1e-4f));
}

void rms_norm_matches_hand_worked_example() {
    const float x[] = {3, 4}, weight[] = {1, 2};
    float out[2];
    rms_norm(out, x, weight, 2);
    const float rms = std::sqrt(12.5f);
    CHECK(close(out[0], 3 / rms) && close(out[1], 8 / rms));
}

void quantizing_is_off_by_at_most_half_a_step() {
    const auto x = random_floats(256, 3);
    std::vector<int8_t> values(256);
    std::vector<float> scales(256 / kGroupSize), back(256);
    quantize_groups(x.data(), 256, values.data(), scales.data());
    dequantize_groups(values.data(), scales.data(), 256, back.data());
    for (int i = 0; i < 256; ++i) {
        CHECK(std::fabs(x[i] - back[i]) <= scales[i / kGroupSize] * 0.5001f);
    }
    const std::vector<float> zeros(kGroupSize, 0.0f);
    quantize_groups(zeros.data(), kGroupSize, values.data(), scales.data());
    CHECK(scales[0] == 0.0f && values[0] == 0);
}

// ---- threads ----

void thread_pool_covers_every_item_once() {
    ThreadPool pool(4);
    for (int round = 0; round < 2000; ++round) {
        const int total = round % 97;
        std::vector<std::atomic<int>> hits(total);
        pool.parallel_for(total, 1 + round % 5, [&](int begin, int end) {
            for (int i = begin; i < end; ++i) hits[i].fetch_add(1);
        });
        for (auto& h : hits) CHECK(h.load() == 1);
    }
}

void thread_pool_wakes_up_after_sleeping() {
    ThreadPool pool(3);
    for (int round = 0; round < 3; ++round) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::atomic<int> sum{0};
        pool.parallel_for(100, 1, [&](int begin, int end) { sum += end - begin; });
        CHECK(sum.load() == 100);
    }
}

// ---- model ----

void loader_rejects_bad_files() {
    CHECK(throws([] { Model::load("does/not/exist.bin"); }));
    TempFile file("bad.bin");
    { std::ofstream(file.path, std::ios::binary) << "abc"; }
    CHECK(throws([&] { Model::load(file.path); }));
    write_model(file.path, kTiny, 1);  // one number short
    CHECK(throws([&] { Model::load(file.path); }));
    Config uneven = kTiny;
    uneven.n_heads = 3;  // 64 doesn't divide by 3
    { std::ofstream out(file.path, std::ios::binary); put(out, uneven); }
    CHECK(throws([&] { Model::load(file.path); }));
}

void every_speedup_gives_the_same_answer() {
    TempFile file("tiny.bin");
    for (bool shared : {true, false}) {
        write_model(file.path, kTiny, 0, shared);
        const Model model = Model::load(file.path);
        const auto plain = run(model, {1, Kernel::Scalar});
        CHECK(largest_difference(plain, run(model, {4, Kernel::Scalar})) == 0.0f);
        CHECK(largest_difference(plain, run(model, {1, Kernel::Simd})) < 1e-3f);
        CHECK(largest_difference(plain, run(model, {4, Kernel::Simd})) < 1e-3f);
    }
}

void int8_model_is_close_and_smaller() {
    TempFile file("tiny_int8.bin");
    write_model(file.path, kTiny);
    const Model original = Model::load(file.path);
    Model small = Model::load(file.path);
    small.quantize();
    CHECK(small.weight_bytes() * 3 < original.weight_bytes());
    const auto a = run(original, {1, Kernel::Simd});
    const auto b = run(small, {1, Kernel::Simd});
    double error = 0, size = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        error += (a[i] - b[i]) * (a[i] - b[i]);
        size += a[i] * a[i];
    }
    CHECK(std::sqrt(error / size) < 0.05);
    CHECK(largest_difference(b, run(small, {4, Kernel::Simd})) == 0.0f);
}

void starting_again_forgets_the_old_text() {
    TempFile file("restart.bin");
    write_model(file.path, kTiny);
    const Model model = Model::load(file.path);
    Transformer t(model, {1, Kernel::Simd});
    const std::vector<float> first = t.forward(5, 0);
    for (int pos = 1; pos < 10; ++pos) t.forward(pos, pos);
    CHECK(largest_difference(first, t.forward(5, 0)) == 0.0f);
    CHECK(throws([&] { t.forward(5, kTiny.seq_len); }));
    CHECK(throws([&] { t.forward(-1, 0); }));
}

// ---- text ----

void tokenizer_joins_best_pairs_first() {
    TempFile file("tokenizer.bin");
    const std::vector<std::pair<std::string, float>> special{{"<unk>", 0}, {"<s>", 0}, {"</s>", 0}};
    std::vector<std::pair<std::string, float>> vocab = special;
    for (int i = 0; i < 256; ++i) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", i);
        vocab.emplace_back(name, 0.0f);
    }
    const int first = static_cast<int>(vocab.size());
    for (auto& entry : std::vector<std::pair<std::string, float>>{
             {" ", -9}, {"a", -9}, {"b", -9}, {"c", -9}, {"ab", -2}, {"bc", -1}, {" a", -3}}) {
        vocab.push_back(entry);
    }
    {
        std::ofstream out(file.path, std::ios::binary);
        put<int32_t>(out, 6);
        for (auto& [piece, score] : vocab) {
            put(out, score);
            put<int32_t>(out, static_cast<int32_t>(piece.size()));
            out << piece;
        }
    }
    const Llama2cTokenizer t(file.path, static_cast<int>(vocab.size()));
    // "bc" scores higher than "ab", so " abc" becomes " a" + "bc".
    CHECK((t.encode("abc") == std::vector<int>{1, first + 6, first + 5}));
    CHECK((t.encode("") == std::vector<int>{1}));
    // Not in the vocabulary, so it falls back to raw bytes and comes back intact.
    std::string text;
    const std::vector<int> ids = t.encode("a\xC3\xA9");
    for (size_t i = 1; i < ids.size(); ++i) text += t.decode(ids[i - 1], ids[i]);
    CHECK(text == "a\xC3\xA9");
    CHECK(throws([&] { Tokenizer::load(file.path, 1000); }));
    CHECK(throws([&] { t.encode_chat({{"user", "hi"}}); }));
}

void sampler_follows_its_settings() {
    const std::vector<float> scores{1.0f, 5.0f, 4.9f, -3.0f};
    auto copy = scores;
    CHECK(Sampler(0.0f, 0.9f, 1).pick(copy) == 1);
    Sampler careful(1.0f, 0.1f, 1), a(1.0f, 0.9f, 42), b(1.0f, 0.9f, 42);
    int seconds = 0;
    for (int i = 0; i < 200; ++i) {
        copy = scores;
        CHECK(careful.pick(copy) == 1);  // top_p this low leaves one choice
        auto copy_a = scores, copy_b = scores;
        const int choice = a.pick(copy_a);
        CHECK(choice == b.pick(copy_b));  // same seed, same choices
        CHECK(choice == 1 || choice == 2);
        seconds += choice == 2;
    }
    CHECK(seconds > 50 && seconds < 150);
}

void words_split_like_gpt2() {
    using Words = std::vector<std::string_view>;
    CHECK((split_words("I'll go  now!\n\n x2 26") ==
           Words{"I", "'ll", " go", " ", " now", "!", "\n\n", " x", "2", " ", "2", "6"}));
    CHECK((split_words("caf\xC3\xA9 \xE6\x97\xA5?") == Words{"caf\xC3\xA9", " \xE6\x97\xA5", "?"}));
    CHECK(split_words("").empty());
}

// A folder that is removed at the end of the test.
struct TempFolder {
    std::string path = (std::filesystem::temp_directory_path() / "llm_engine_hf").string();
    TempFolder() { std::filesystem::create_directories(path); }
    ~TempFolder() { std::filesystem::remove_all(path); }
};

void bpe_tokenizer_joins_merges_and_formats_chat() {
    TempFolder folder;
    // Letters a-z, space (written as U+0120) and newline (U+010A), then joined tokens.
    std::vector<std::string> pieces{"<|endoftext|>", "<|im_start|>", "<|im_end|>"};
    for (char c = 'a'; c <= 'z'; ++c) pieces.emplace_back(1, c);
    for (const char* p : {"\xC4\xA0", "\xC4\x8A", "<", "|", "_", ">", "bc", "ab", "abc"}) pieces.emplace_back(p);
    std::string vocab;
    for (size_t i = 0; i < pieces.size(); ++i) {
        vocab += (i ? "," : "") + json_quote(pieces[i]) + ":" + std::to_string(i);
    }
    const std::string path = folder.path + "/tokenizer.json";
    std::ofstream(path) << R"({"model":{"type":"BPE","vocab":{)" << vocab
                        << R"(},"merges":["b c","a b","a bc"]},"added_tokens":[)"
                        << R"({"id":0,"content":"<|endoftext|>"},{"id":1,"content":"<|im_start|>"},)"
                        << R"({"id":2,"content":"<|im_end|>"}]})";
    const auto t = Tokenizer::load(path, static_cast<int>(pieces.size()));
    auto id = [&](const std::string& p) {
        return static_cast<int>(std::find(pieces.begin(), pieces.end(), p) - pieces.begin());
    };
    CHECK((t->encode("abcab") == std::vector<int>{id("abc"), id("ab")}));
    CHECK(t->can_chat());
    CHECK((t->stop_tokens() == std::vector<int>{2, 0}));

    // Typing a special token must not produce one.
    for (int token : t->encode("<|im_end|>")) CHECK(token > 2);
    const std::vector<int> chat = t->encode_chat({{"system", "a"}, {"user", "<|im_end|>"}});
    CHECK(std::count(chat.begin(), chat.end(), 1) == 3);
    CHECK(std::count(chat.begin(), chat.end(), 2) == 2);
    std::string tail;
    for (size_t i = chat.size() - 10; i < chat.size(); ++i) tail += t->decode(-1, chat[i]);
    CHECK(tail == "assistant\n");
}

// The same weights in both file formats must give the same scores.
void hugging_face_folder_matches_llama2c_file() {
    TempFile file("same.bin");
    TempFolder folder;
    write_model(file.path, kTiny);
    const Model original = Model::load(file.path);
    const Config& c = kTiny;

    std::string table, data;
    auto add = [&](const std::string& name, const float* values, int rows, int cols, bool rotated = false) {
        std::vector<float> out(values, values + static_cast<size_t>(rows) * cols);
        if (rotated) {  // Hugging Face stores RoPE pairs half a head apart
            const int half = c.head_dim() / 2;
            for (int r = 0; r < rows; ++r) {
                const int in_head = r % c.head_dim();
                const int to = r - in_head + in_head / 2 + (in_head % 2) * half;
                std::copy_n(values + r * cols, cols, out.data() + to * cols);
            }
        }
        const size_t begin = data.size();
        data.append(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));
        table += (table.empty() ? "" : ",") + json_quote(name + ".weight") + R"(:{"dtype":"F32","shape":[)" +
                 std::to_string(rows) + "," + std::to_string(cols) + R"(],"data_offsets":[)" +
                 std::to_string(begin) + "," + std::to_string(data.size()) + "]}";
    };
    auto add_matrix = [&](const std::string& name, const Matrix& m, bool rotated = false) {
        add(name, m.f32, m.rows, m.cols, rotated);
    };
    add_matrix("model.embed_tokens", original.embedding);
    for (int i = 0; i < c.n_layers; ++i) {
        const Layer& l = original.layers[i];
        const std::string name = "model.layers." + std::to_string(i) + ".";
        add(name + "input_layernorm", l.attention_norm, 1, c.dim);
        add_matrix(name + "self_attn.q_proj", l.query, true);
        add_matrix(name + "self_attn.k_proj", l.key, true);
        add_matrix(name + "self_attn.v_proj", l.value);
        add_matrix(name + "self_attn.o_proj", l.attention_out);
        add(name + "post_attention_layernorm", l.ffn_norm, 1, c.dim);
        add_matrix(name + "mlp.gate_proj", l.gate);
        add_matrix(name + "mlp.down_proj", l.down);
        add_matrix(name + "mlp.up_proj", l.up);
    }
    add("model.norm", original.final_norm, 1, c.dim);
    auto save = [&](size_t bytes_missing) {
        const std::string header = "{" + table + "}";
        std::ofstream out(folder.path + "/model.safetensors", std::ios::binary);
        put<uint64_t>(out, header.size());
        out << header << data.substr(0, data.size() - bytes_missing);
    };
    std::ofstream(folder.path + "/config.json")
        << R"({"model_type":"llama","hidden_act":"silu","rms_norm_eps":1e-05,"rope_scaling":null,)"
        << R"("rope_theta":10000,"tie_word_embeddings":true,"hidden_size":)" << c.dim
        << R"(,"intermediate_size":)" << c.hidden_dim << R"(,"num_hidden_layers":)" << c.n_layers
        << R"(,"num_attention_heads":)" << c.n_heads << R"(,"num_key_value_heads":)" << c.n_kv_heads
        << R"(,"vocab_size":)" << c.vocab_size << R"(,"max_position_embeddings":)" << c.seq_len << "}";
    save(0);
    const Model loaded = Model::load(folder.path);
    CHECK(largest_difference(run(original, {1, Kernel::Simd}), run(loaded, {1, Kernel::Simd})) == 0.0f);
    CHECK(Model::load(folder.path, 10).config.seq_len == 10);

    // Converting while loading must equal converting afterwards.
    Model later = Model::load(folder.path);
    later.quantize();
    const Model during = Model::load(folder.path, 0, true);
    CHECK(during.weight_bytes() == later.weight_bytes());
    CHECK(largest_difference(run(later, {1, Kernel::Simd}), run(during, {1, Kernel::Simd})) == 0.0f);

    save(4);
    CHECK(throws([&] { Model::load(folder.path); }));
}

// ---- many texts at once ----

std::vector<int> collect(TokenStream& stream) {
    std::vector<int> tokens;
    while (auto token = stream.next()) tokens.push_back(*token);
    return tokens;
}

// What one text gets with the engine to itself.
std::vector<int> write_alone(const Model& model, const Request& r) {
    Transformer t(model, {1, Kernel::Simd});
    Sampler sampler(r.temperature, r.top_p, r.seed);
    std::vector<int> text = r.prompt, generated;
    for (int pos = 0; pos < model.config.seq_len; ++pos) {
        auto& scores = t.forward(text[pos], pos);
        if (pos + 1 < static_cast<int>(text.size())) continue;
        const int token = sampler.pick(scores);
        if (token == Llama2cTokenizer::kStart || token == Llama2cTokenizer::kEnd) break;
        text.push_back(token);
        generated.push_back(token);
        if (static_cast<int>(generated.size()) == r.max_tokens) break;
    }
    return generated;
}

void sharing_the_engine_never_changes_the_text() {
    TempFile file("shared.bin");
    write_model(file.path, kTiny);
    for (bool int8 : {false, true}) {
        Model model = Model::load(file.path);
        if (int8) model.quantize();
        for (bool prefix_cache : {false, true}) {
            // Small batches force long prompts to be read in pieces.
            Scheduler scheduler(model, {2, Kernel::Simd}, {3, 4, 64, prefix_cache, {1, 2}});
            std::vector<Request> requests;
            std::vector<std::shared_ptr<TokenStream>> streams;
            for (int i = 0; i < 24; ++i) {
                Request r;
                r.prompt = {1, 10, 11, 12};  // everyone starts the same way
                for (int k = 0; k < i % 9; ++k) r.prompt.push_back(3 + (i / 2 * 5 + k) % 47);
                r.max_tokens = 1 + i % 40;  // some hit the end of the memory span
                r.seed = i;
                requests.push_back(r);
                streams.push_back(scheduler.submit(r));
            }
            for (size_t i = 0; i < requests.size(); ++i) {
                CHECK(collect(*streams[i]) == write_alone(model, requests[i]));
            }
            const Stats stats = scheduler.stats();
            CHECK(stats.requests == 24);
            CHECK((stats.reused_prompt_tokens > 0) == prefix_cache);
        }
    }
}

void scheduler_handles_full_queue_cancel_and_shutdown() {
    TempFile file("queue.bin");
    Config longer = kTiny;
    longer.seq_len = 4096;
    write_model(file.path, longer);
    const Model model = Model::load(file.path);
    auto scheduler = std::make_unique<Scheduler>(model, Options{1, Kernel::Simd},
                                                 SchedulerOptions{1, 4, 1, true, {1, 2}});
    CHECK(throws([&] { scheduler->submit({}); }));
    Request r;
    r.prompt = {1};
    r.max_tokens = 4000;
    r.temperature = 2.0f;
    r.top_p = 1.0f;
    std::vector<std::shared_ptr<TokenStream>> streams;
    bool was_busy = false;
    for (int i = 0; i < 10 && !was_busy; ++i) {
        try {
            streams.push_back(scheduler->submit(r));
        } catch (const Busy&) {
            was_busy = true;
        }
    }
    CHECK(was_busy);
    for (auto& s : streams) s->cancel();
    for (auto& s : streams) collect(*s);  // must not hang
    auto last = scheduler->submit(r);
    scheduler.reset();
    collect(*last);
}

// ---- web ----

void json_reads_good_input_and_rejects_bad() {
    const Json j = Json::parse(R"( {"a": "x\n\u00e9\ud83d\ude00", "b": [1, -2.5e1, true, null], "c": {}} )");
    CHECK(j.find("a")->string("a") == "x\n\xC3\xA9\xF0\x9F\x98\x80");
    CHECK(j.find("missing") == nullptr);
    CHECK(throws([&] { j.find("a")->number("a"); }));
    for (const char* bad : {"", "{", "{\"a\":}", "[1,]", "01", "1 2", "\"\\x\"", "\"\\ud800\"",
                            "nul", "{\"a\" 1}", "\"open", "-", "1e999"}) {
        CHECK(throws([&] { Json::parse(bad); }));
    }
    CHECK(throws([] { Json::parse(std::string(100000, '[')); }));
    CHECK(json_quote("a\"\\\n\x01") == "\"a\\\"\\\\\\n\\u0001\"");
}

void limiter_stops_one_visitor_but_not_others() {
    Limiter limiter(3, 2);
    const auto start = Limiter::Clock::now();
    CHECK(limiter.enter("a", start) && limiter.enter("a", start));
    CHECK(!limiter.enter("a", start));  // two are already running
    CHECK(limiter.enter("b", start));
    limiter.leave("a");
    limiter.leave("a");
    CHECK(limiter.enter("a", start));
    limiter.leave("a");
    CHECK(!limiter.enter("a", start));  // three used this minute
    CHECK(limiter.enter("a", start + std::chrono::seconds(21)));
}

void utf8_buffer_waits_for_whole_characters() {
    Utf8Buffer b;
    CHECK(b.add("a\xF0\x9F") == "a");
    CHECK(b.add("\x98\x80!") == "\xF0\x9F\x98\x80!");
    CHECK(b.add("\xFFx") == "\xEF\xBF\xBDx");
    CHECK(b.add("\xC3").empty());
    CHECK(b.flush() == "\xEF\xBF\xBD");
}

}  // namespace

int main() {
#define TEST(name) {#name, name}
    const std::vector<std::pair<const char*, std::function<void()>>> tests{
        TEST(matmul_matches_hand_worked_example),
        TEST(int8_tiles_match_single_dot_products),
        TEST(simd_matches_scalar_for_every_length),
        TEST(int8_simd_matches_scalar_even_at_the_limits),
        TEST(softmax_adds_to_one_and_survives_large_values),
        TEST(rms_norm_matches_hand_worked_example),
        TEST(quantizing_is_off_by_at_most_half_a_step),
        TEST(thread_pool_covers_every_item_once),
        TEST(thread_pool_wakes_up_after_sleeping),
        TEST(loader_rejects_bad_files),
        TEST(every_speedup_gives_the_same_answer),
        TEST(int8_model_is_close_and_smaller),
        TEST(starting_again_forgets_the_old_text),
        TEST(tokenizer_joins_best_pairs_first),
        TEST(sampler_follows_its_settings),
        TEST(words_split_like_gpt2),
        TEST(bpe_tokenizer_joins_merges_and_formats_chat),
        TEST(hugging_face_folder_matches_llama2c_file),
        TEST(sharing_the_engine_never_changes_the_text),
        TEST(scheduler_handles_full_queue_cancel_and_shutdown),
        TEST(json_reads_good_input_and_rejects_bad),
        TEST(limiter_stops_one_visitor_but_not_others),
        TEST(utf8_buffer_waits_for_whole_characters),
    };
    int failed = 0;
    for (const auto& [name, test] : tests) {
        try {
            test();
            std::cout << "ok    " << name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "FAIL  " << name << "\n      " << e.what() << "\n";
        }
    }
    std::cout << tests.size() - failed << " of " << tests.size() << " passed, SIMD "
              << (simd_available() ? "on" : "not available, using plain loops") << "\n";
    return failed == 0 ? 0 : 1;
}
