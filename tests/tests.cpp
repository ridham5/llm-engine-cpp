// Self-contained tests: no model download needed.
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

#include "json.h"
#include "model.h"
#include "ops.h"
#include "sampler.h"
#include "scheduler.h"
#include "thread_pool.h"
#include "tokenizer.h"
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
    const Tokenizer t = Tokenizer::load(file.path, static_cast<int>(vocab.size()));
    // "bc" scores higher than "ab", so " abc" becomes " a" + "bc".
    CHECK((t.encode("abc") == std::vector<int>{1, first + 6, first + 5}));
    CHECK((t.encode("") == std::vector<int>{1}));
    // Not in the vocabulary, so it falls back to raw bytes and comes back intact.
    std::string text;
    const std::vector<int> ids = t.encode("a\xC3\xA9");
    for (size_t i = 1; i < ids.size(); ++i) text += t.decode(ids[i - 1], ids[i]);
    CHECK(text == "a\xC3\xA9");
    CHECK(throws([&] { Tokenizer::load(file.path, 1000); }));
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
        if (token == Tokenizer::kStart || token == Tokenizer::kEnd) break;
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
            Scheduler scheduler(model, {2, Kernel::Simd}, {3, 4, 64, prefix_cache});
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
                                                 SchedulerOptions{1, 4, 1, true});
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
        TEST(sharing_the_engine_never_changes_the_text),
        TEST(scheduler_handles_full_queue_cancel_and_shutdown),
        TEST(json_reads_good_input_and_rejects_bad),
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
