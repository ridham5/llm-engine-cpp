// Measures speed, memory and int8 quality. Prints a Markdown report.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "model.h"
#include "sampler.h"
#include "tokenizer.h"
#include "transformer.h"

namespace {

constexpr int kRounds = 5;

struct Setup {
    std::string name;
    const Model* model;
    Options options;
    std::vector<double> speeds{};

    double median() const {
        auto sorted = speeds;
        std::sort(sorted.begin(), sorted.end());
        return sorted[sorted.size() / 2];
    }
};

// Fills the model's whole memory span, always taking the top choice.
double tokens_per_second(Transformer& t, int tokens) {
    const auto start = std::chrono::steady_clock::now();
    int token = Tokenizer::kStart;
    for (int pos = 0; pos < tokens; ++pos) token = Sampler::best(t.forward(token, pos));
    const std::chrono::duration<double> seconds = std::chrono::steady_clock::now() - start;
    return tokens / seconds.count();
}

// Runs the setups in turn, round after round. A fanless laptop slows down as it
// heats up, and this way every setup gets its share of the slow rounds.
void measure(std::vector<Setup>& setups) {
    for (int round = 0; round < kRounds; ++round) {
        for (Setup& s : setups) {
            Transformer t(*s.model, s.options);
            tokens_per_second(t, 16);  // warm up
            s.speeds.push_back(tokens_per_second(t, s.model->config.seq_len));
        }
    }
}

struct Quality {
    double loss = 0;  // average surprise at the real next token, lower is better
    std::vector<int> choices;
};

Quality read_stories(const Model& model, const Tokenizer& tokenizer,
                     const std::vector<std::string>& stories, int threads) {
    Transformer t(model, {threads, Kernel::Simd});
    Quality q;
    for (const std::string& story : stories) {
        const std::vector<int> tokens = tokenizer.encode(story);
        const int last = std::min(static_cast<int>(tokens.size()) - 1, model.config.seq_len);
        for (int pos = 0; pos < last; ++pos) {
            std::vector<float>& scores = t.forward(tokens[pos], pos);
            q.choices.push_back(Sampler::best(scores));
            softmax(scores.data(), static_cast<int>(scores.size()));
            q.loss -= std::log(std::max(scores[tokens[pos + 1]], 1e-30f));
        }
    }
    q.loss /= static_cast<double>(q.choices.size());
    return q;
}

void run(const std::string& model_path, const std::string& tokenizer_path,
         const std::string& stories_path) {
    const Model f32 = Model::load(model_path);
    Model i8 = Model::load(model_path);
    i8.quantize();
    const int threads = default_thread_count();
    const std::string t = std::to_string(threads);

    std::vector<Setup> steps{
        {"Plain loops, 1 thread", &f32, {1, Kernel::Scalar}},
        {"+ SIMD", &f32, {1, Kernel::Simd}},
        {"+ " + t + " threads", &f32, {threads, Kernel::Simd}},
        {"+ int8 weights", &i8, {threads, Kernel::Simd}},
    };
    if (!simd_available()) std::fprintf(stderr, "Note: no NEON here, SIMD rows use plain loops\n");
    measure(steps);
    std::printf("### Speed\n\n| Version | Tokens/sec | Speedup | Weights |\n|---|---:|---:|---:|\n");
    for (const Setup& s : steps) {
        std::printf("| %s | %.0f | %.1fx | %.1f MB |\n", s.name.c_str(), s.median(),
                    s.median() / steps[0].median(), s.model->weight_bytes() / 1e6);
    }

    const int cores = static_cast<int>(std::thread::hardware_concurrency());
    std::vector<Setup> scaling;
    for (int n = 1; n <= cores; ++n) {
        scaling.push_back({std::to_string(n), &f32, {n, Kernel::Simd}});
        scaling.push_back({std::to_string(n), &i8, {n, Kernel::Simd}});
    }
    measure(scaling);
    std::printf("\n### Threads\n\n| Threads | float32 tokens/sec | int8 tokens/sec |\n|---:|---:|---:|\n");
    for (size_t i = 0; i < scaling.size(); i += 2) {
        std::printf("| %s | %.0f | %.0f |\n", scaling[i].name.c_str(), scaling[i].median(),
                    scaling[i + 1].median());
    }

    const Tokenizer tokenizer = Tokenizer::load(tokenizer_path, f32.config.vocab_size);
    std::ifstream file(stories_path);
    if (!file) throw std::runtime_error("Could not open " + stories_path);
    std::vector<std::string> stories;
    for (std::string line; std::getline(file, line);) {
        if (!line.empty()) stories.push_back(line);
    }
    const Quality a = read_stories(f32, tokenizer, stories, threads);
    const Quality b = read_stories(i8, tokenizer, stories, threads);
    size_t same = 0;
    for (size_t i = 0; i < a.choices.size(); ++i) same += a.choices[i] == b.choices[i];
    std::printf("\n### int8 quality (%zu tokens)\n\n| | float32 | int8 |\n|---|---:|---:|\n",
                a.choices.size());
    std::printf("| Loss | %.4f | %.4f |\n| Perplexity | %.3f | %.3f |\n", a.loss, b.loss,
                std::exp(a.loss), std::exp(b.loss));
    std::printf("| Same top choice | | %.1f%% |\n", 100.0 * same / a.choices.size());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: bench <model> <tokenizer> <stories.txt>\n";
        return 2;
    }
    try {
        run(argv[1], argv[2], argv[3]);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
