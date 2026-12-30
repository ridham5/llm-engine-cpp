// Serves the model over HTTP to many people at once.
#include <csignal>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "http.h"
#include "json.h"
#include "model.h"
#include "scheduler.h"
#include "tokenizer.h"

namespace {

constexpr int kMaxTexts = 16;  // per request

constexpr const char* kUsage =
    "Usage: server <model file> [options]\n"
    "  --port <n>         default 8080\n"
    "  --host <address>   default 127.0.0.1 (this computer only)\n"
    "  --slots <n>        texts written at the same time (default 8)\n"
    "  -j <count>         threads (default: number of fast cores)\n"
    "  -z <file>          tokenizer (default models/tokenizer.bin)\n"
    "  --float32          full-size weights instead of int8\n"
    "  --no-prefix-cache  read every prompt from the beginning\n";

struct Args {
    std::string model, host = "127.0.0.1", tokenizer = "models/tokenizer.bin";
    int port = 8080;
    int threads = default_thread_count();
    bool int8 = true;
    SchedulerOptions scheduler;
};

Args parse(int argc, char** argv) {
    if (argc < 2) throw std::invalid_argument("missing model file");
    Args args;
    args.model = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--float32") { args.int8 = false; continue; }
        if (flag == "--no-prefix-cache") { args.scheduler.prefix_cache = false; continue; }
        if (i + 1 >= argc) throw std::invalid_argument("unknown or incomplete option " + flag);
        const std::string value = argv[++i];
        if (flag == "--port") args.port = std::stoi(value);
        else if (flag == "--host") args.host = value;
        else if (flag == "--slots") args.scheduler.slots = std::stoi(value);
        else if (flag == "-j") args.threads = std::stoi(value);
        else if (flag == "-z") args.tokenizer = value;
        else throw std::invalid_argument("unknown option " + flag);
    }
    if (args.port < 0 || args.port > 65535) throw std::invalid_argument("bad port");
    if (args.threads < 1) throw std::invalid_argument("-j must be at least 1");
    if (args.scheduler.slots < 1 || args.scheduler.slots > 256) {
        throw std::invalid_argument("--slots must be between 1 and 256");
    }
    return args;
}

class App {
public:
    App(const Tokenizer& tokenizer, Scheduler& scheduler, std::string page)
        : tokenizer_(tokenizer), scheduler_(scheduler), page_(std::move(page)) {}

    void handle(const HttpRequest& request, HttpResponse& response) {
        if (request.path == "/v1/completions") {
            if (request.method != "POST") return error(response, 405, "use POST");
            return complete(request, response);
        }
        if (request.method != "GET") return error(response, 405, "use GET");
        if (request.path == "/") return response.send(200, "text/html; charset=utf-8", page_);
        if (request.path == "/health") return response.send(200, "text/plain", "ok\n");
        if (request.path == "/stats") return response.send(200, "application/json", stats());
        if (request.path == "/metrics") {
            return response.send(200, "text/plain; version=0.0.4", metrics());
        }
        error(response, 404, "no such page");
    }

private:
    static void error(HttpResponse& response, int status, const std::string& message) {
        response.send(status, "application/json",
                      "{\"error\":{\"message\":" + json_quote(message) + "}}");
    }

    // A subset of OpenAI's completions API, so existing clients can use it.
    void complete(const HttpRequest& http, HttpResponse& response) {
        Request request;
        bool streaming = false;
        std::vector<std::shared_ptr<TokenStream>> streams;  // one per requested text
        auto cancel_all = [&] { for (auto& s : streams) s->cancel(); };
        try {
            const Json body = Json::parse(http.body);
            if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
            auto number = [&](const char* name, double fallback, double low, double high) {
                const Json* field = body.find(name);
                const double value = field ? field->number(name) : fallback;
                if (!(value >= low && value <= high)) {
                    throw std::invalid_argument(std::string(name) + " is out of range");
                }
                return value;
            };
            const Json* prompt = body.find("prompt");
            if (!prompt) throw std::invalid_argument("prompt is missing");
            const std::string& text = prompt->string("prompt");
            if (text.size() > 8192) throw std::invalid_argument("prompt is too long");
            request.prompt = tokenizer_.encode(text);
            request.max_tokens = static_cast<int>(number("max_tokens", 256, 1, 100000));
            request.temperature = static_cast<float>(number("temperature", 0.8, 0, 2));
            request.top_p = static_cast<float>(number("top_p", 0.9, 0, 1));
            request.seed = body.find("seed")
                               ? static_cast<uint64_t>(number("seed", 0, 0, 9007199254740991.0))
                               : std::random_device{}();
            const int texts = static_cast<int>(number("n", 1, 1, kMaxTexts));
            if (const Json* s = body.find("stream")) streaming = s->boolean("stream");
            for (int i = 0; i < texts; ++i) {
                streams.push_back(scheduler_.submit(request));
                ++request.seed;  // a different text each time
            }
        } catch (const std::invalid_argument& e) {
            cancel_all();
            return error(response, 400, e.what());
        } catch (const Busy& e) {
            cancel_all();
            return error(response, 503, e.what());
        }

        const std::string head = "{\"id\":\"cmpl-" + std::to_string(++next_id_) +
                                 "\",\"object\":\"text_completion\",\"choices\":[";
        auto choice = [](size_t index, const std::string& text, const char* finish) {
            return "{\"index\":" + std::to_string(index) + ",\"text\":" + json_quote(text) +
                   ",\"finish_reason\":" + (finish ? json_quote(finish) : std::string("null")) + "}";
        };
        const int before = request.prompt.size() == 1 ? Tokenizer::kStart : -1;

        if (streaming) {
            response.start_stream("text/event-stream");
            // The texts share one connection, and each has a thread passing it on.
            std::mutex writing;
            auto send = [&](const std::string& event) {
                std::lock_guard lock(writing);
                return response.write("data: " + event + "\n\n");
            };
            auto pass_on = [&](size_t i) {
                const Finish reason = read_text(*streams[i], before, [&](const std::string& piece) {
                    if (!send(head + choice(i, piece, nullptr) + "]}")) cancel_all();
                });
                send(head + choice(i, "", name(reason)) + "]}");
            };
            std::vector<std::thread> threads;
            for (size_t i = 1; i < streams.size(); ++i) threads.emplace_back(pass_on, i);
            pass_on(0);
            for (std::thread& t : threads) t.join();
            send("[DONE]");
            return;
        }

        std::string choices;
        size_t generated = 0;
        for (size_t i = 0; i < streams.size(); ++i) {
            std::string text;
            const Finish reason = read_text(
                *streams[i], before, [&](const std::string& piece) { text += piece; }, &generated);
            if (i > 0) choices += ",";
            choices += choice(i, text, name(reason));
        }
        const size_t read = request.prompt.size();
        response.send(200, "application/json",
                      head + choices + "],\"usage\":{\"prompt_tokens\":" + std::to_string(read) +
                          ",\"completion_tokens\":" + std::to_string(generated) +
                          ",\"total_tokens\":" + std::to_string(read + generated) + "}}");
    }

    static const char* name(Finish reason) {
        switch (reason) {
            case Finish::Stop: return "stop";
            case Finish::Length: return "length";
            default: return "cancelled";
        }
    }

    // Calls on_piece with each bit of text until the stream ends.
    template <typename Fn>
    Finish read_text(TokenStream& stream, int previous, Fn on_piece, size_t* count = nullptr) {
        Utf8Buffer utf8;
        while (const std::optional<int> token = stream.next()) {
            const std::string piece = utf8.add(tokenizer_.decode(previous, *token));
            previous = *token;
            if (count) ++*count;
            if (!piece.empty()) on_piece(piece);
        }
        if (const std::string rest = utf8.flush(); !rest.empty()) on_piece(rest);
        return stream.finish_reason();
    }

    std::string stats() const {
        const Stats s = scheduler_.stats();
        std::ostringstream out;
        out << "{\"requests\":" << s.requests << ",\"rejected\":" << s.rejected
            << ",\"generated_tokens\":" << s.generated_tokens
            << ",\"prompt_tokens\":" << s.prompt_tokens
            << ",\"reused_prompt_tokens\":" << s.reused_prompt_tokens << ",\"steps\":" << s.steps
            << ",\"tokens_read\":" << s.tokens_read << ",\"active\":" << s.active
            << ",\"waiting\":" << s.waiting << ",\"slots\":" << s.slots << "}";
        return out.str();
    }

    // Prometheus format.
    std::string metrics() const {
        const Stats s = scheduler_.stats();
        std::ostringstream out;
        auto line = [&](const char* name, const char* type, uint64_t value) {
            out << "# TYPE llm_" << name << " " << type << "\nllm_" << name << " " << value << "\n";
        };
        line("requests_total", "counter", s.requests);
        line("requests_rejected_total", "counter", s.rejected);
        line("generated_tokens_total", "counter", s.generated_tokens);
        line("prompt_tokens_total", "counter", s.prompt_tokens);
        line("prompt_tokens_reused_total", "counter", s.reused_prompt_tokens);
        line("steps_total", "counter", s.steps);
        line("tokens_read_total", "counter", s.tokens_read);
        line("active_requests", "gauge", static_cast<uint64_t>(s.active));
        line("waiting_requests", "gauge", static_cast<uint64_t>(s.waiting));
        return out.str();
    }

    const Tokenizer& tokenizer_;
    Scheduler& scheduler_;
    std::string page_;
    std::atomic<uint64_t> next_id_{0};
};

void serve(const Args& args) {
    // Wait for Ctrl+C in this thread only. Set before any other thread starts.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);

    std::ifstream file("web/index.html");
    std::stringstream page;
    page << file.rdbuf();
    if (page.str().empty()) throw std::runtime_error("Could not read web/index.html");

    Model model = Model::load(args.model);
    if (args.int8) model.quantize();
    const Tokenizer tokenizer = Tokenizer::load(args.tokenizer, model.config.vocab_size);
    auto scheduler =
        std::make_unique<Scheduler>(model, Options{args.threads, Kernel::Simd}, args.scheduler);
    App app(tokenizer, *scheduler, page.str());
    HttpServer server(args.host, args.port,
                      [&](const HttpRequest& q, HttpResponse& r) { app.handle(q, r); });
    std::cout << "Open http://" << (args.host == "0.0.0.0" ? "localhost" : args.host) << ":"
              << server.port() << " (" << args.scheduler.slots << " slots, " << args.threads
              << " threads). Ctrl+C stops it." << std::endl;

    int signal = 0;
    sigwait(&signals, &signal);
    std::cout << "\nFinishing open requests..." << std::endl;
    server.stop();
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
        serve(args);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
