#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <iostream>
#include <random>
#include <string>

#include "model.h"
#include "sampler.h"
#include "tokenizer.h"
#include "transformer.h"

namespace {

constexpr const char* kUsage =
    "Usage: engine <model> [options]\n"
    "  <model>      a llama2.c file or a Hugging Face folder\n"
    "  -p <text>    text to continue, or a question for a chat model\n"
    "  -n <count>   most tokens to produce (default: as many as fit)\n"
    "  -t <number>  temperature, 0 = always the top choice (default 0.8)\n"
    "  --top-p <n>  limit choices to this share of probability (default 0.9)\n"
    "  -s <seed>    repeatable output\n"
    "  -j <count>   threads (default: number of fast cores)\n"
    "  -z <file>    tokenizer (default: next to the model)\n"
    "  --int8       use 8-bit weights\n"
    "  --no-simd    use the plain loops\n";

struct Args {
    std::string model;
    std::string prompt;
    std::string tokenizer;
    int steps = 0;
    float temperature = 0.8f;
    float top_p = 0.9f;
    uint64_t seed = std::random_device{}();
    int threads = default_thread_count();
    bool int8 = false;
    bool simd = true;
};

Args parse(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("missing model file");
    Args args;
    args.model = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--int8") { args.int8 = true; continue; }
        if (flag == "--no-simd") { args.simd = false; continue; }
        if (i + 1 >= argc) throw std::invalid_argument("unknown or incomplete option " + flag);
        const std::string value = argv[++i];
        if (flag == "-p") args.prompt = value;
        else if (flag == "-n") args.steps = std::stoi(value);
        else if (flag == "-t") args.temperature = std::stof(value);
        else if (flag == "--top-p") args.top_p = std::stof(value);
        else if (flag == "-s") args.seed = std::stoull(value);
        else if (flag == "-j") args.threads = std::stoi(value);
        else if (flag == "-z") args.tokenizer = value;
        else throw std::invalid_argument("unknown option " + flag);
    }
    if (args.threads < 1) throw std::invalid_argument("-j must be at least 1");
    return args;
}

void generate(const Args& args) {
    const Model model = Model::load(args.model, 0, args.int8);
    const auto tokenizer =
        Tokenizer::load(args.tokenizer.empty() ? tokenizer_for(args.model) : args.tokenizer,
                        model.config.vocab_size);
    Transformer transformer(model, {args.threads, args.simd ? Kernel::Simd : Kernel::Scalar});
    Sampler sampler(args.temperature, args.top_p, args.seed);

    const bool chat = tokenizer->can_chat();
    std::vector<Message> messages;
    messages.push_back({"user", args.prompt});
    const std::vector<int> prompt =
        chat ? tokenizer->encode_chat(messages) : tokenizer->encode(args.prompt);
    const std::vector<int> stops = tokenizer->stop_tokens();
    const int size = static_cast<int>(prompt.size());
    const int limit = args.steps > 0 ? std::min(args.steps, model.config.seq_len)
                                     : model.config.seq_len;

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    int token = prompt[0];
    int pos = 0;
    while (pos < limit) {
        std::vector<float>& scores = transformer.forward(token, pos++);
        const int next = pos < size ? prompt[pos] : sampler.pick(scores);
        if (pos >= size && std::find(stops.begin(), stops.end(), next) != stops.end()) break;
        if (pos >= size || !chat) std::cout << tokenizer->decode(token, next) << std::flush;
        token = next;
    }
    const std::chrono::duration<double> seconds = Clock::now() - start;
    std::cout << "\n";
    std::fprintf(stderr, "\n%d tokens, %.0f tokens/sec, %.1f MB of weights\n", pos,
                 pos / seconds.count(), model.weight_bytes() / 1e6);
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    try {
        args = parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n" << kUsage;
        return 2;
    }
    try {
        generate(args);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
