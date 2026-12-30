// Serves the model over HTTP to many people at once.
#include <csignal>
#include <filesystem>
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
#include "limiter.h"
#include "model.h"
#include "scheduler.h"
#include "tokenizer.h"

namespace {

constexpr int kMaxTexts = 16;  // per request

constexpr const char* kUsage =
    "Usage: server <model> [options]\n"
    "  <model>            a llama2.c file or a Hugging Face folder\n"
    "  --port <n>         default 8080\n"
    "  --host <address>   default 127.0.0.1 (this computer only)\n"
    "  --slots <n>        texts written at the same time (default 8)\n"
    "  -j <count>         threads (default: number of fast cores)\n"
    "  --context <n>      most tokens in one text (default 2048)\n"
    "  -z <file>          tokenizer (default: next to the model)\n"
    "  --float32          full-size weights instead of int8\n"
    "  --no-prefix-cache  read every prompt from the beginning\n"
    "  --race <model>     adds /race, a plain and a fast engine side by side. Takes a\n"
    "                     llama2.c file\n"
    "  --public           limit each visitor: 20 requests a minute, 2 at once\n"
    "  --behind-proxy     take visitors' addresses from X-Forwarded-For. Only use\n"
    "                     this when a proxy is the only way in\n";

struct Args {
    std::string model, host = "127.0.0.1", tokenizer, race;
    int port = 8080;
    int context = 2048;
    int threads = default_thread_count();
    bool int8 = true;
    bool limited = false;
    bool behind_proxy = false;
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
        if (flag == "--public") { args.limited = true; continue; }
        if (flag == "--behind-proxy") { args.behind_proxy = true; continue; }
        if (i + 1 >= argc) throw std::invalid_argument("unknown or incomplete option " + flag);
        const std::string value = argv[++i];
        if (flag == "--port") args.port = std::stoi(value);
        else if (flag == "--host") args.host = value;
        else if (flag == "--slots") args.scheduler.slots = std::stoi(value);
        else if (flag == "-j") args.threads = std::stoi(value);
        else if (flag == "--context") args.context = std::stoi(value);
        else if (flag == "-z") args.tokenizer = value;
        else if (flag == "--race") args.race = value;
        else throw std::invalid_argument("unknown option " + flag);
    }
    if (args.port < 0 || args.port > 65535) throw std::invalid_argument("bad port");
    if (args.context < 1) throw std::invalid_argument("--context must be at least 1");
    if (args.threads < 1) throw std::invalid_argument("-j must be at least 1");
    if (args.scheduler.slots < 1 || args.scheduler.slots > 256) {
        throw std::invalid_argument("--slots must be between 1 and 256");
    }
    return args;
}

// One model with its own scheduler.
struct Engine {
    Engine(const std::string& model_path, const std::string& tokenizer_path, int context,
           bool int8, Options options, SchedulerOptions scheduling)
        : model(Model::load(model_path, context, int8)),
          tokenizer(Tokenizer::load(
              tokenizer_path.empty() ? tokenizer_for(model_path) : tokenizer_path,
              model.config.vocab_size)) {
        scheduling.stop_tokens = tokenizer->stop_tokens();
        scheduler = std::make_unique<Scheduler>(model, options, scheduling);
    }

    const Model model;
    const std::unique_ptr<const Tokenizer> tokenizer;
    std::unique_ptr<Scheduler> scheduler;
};

// The two engines on the race page.
struct Race {
    Race(const std::string& path, int threads, SchedulerOptions scheduling)
        : plain(path, "", 2048, false, Options{1, Kernel::Scalar}, one_at_a_time()),
          fast(path, "", 2048, true, Options{threads, Kernel::Simd}, scheduling) {}

    static SchedulerOptions one_at_a_time() {
        SchedulerOptions options;
        options.slots = 1;
        options.prefix_cache = false;
        return options;
    }

    Engine plain, fast;
};

class App {
public:
    App(const Args& args, Engine& engine, Race* race, std::string page, std::string race_page,
        std::string info)
        : limited_(args.limited),
          behind_proxy_(args.behind_proxy),
          engine_(engine),
          race_(race),
          page_(std::move(page)),
          race_page_(std::move(race_page)),
          info_(std::move(info)) {}

    void handle(const HttpRequest& request, HttpResponse& response) {
        const bool chat = request.path == "/v1/chat/completions";
        if (chat || request.path == "/v1/completions") {
            if (request.method != "POST") return error(response, 405, "use POST");
            if (!limited_) return complete(request, response, chat);
            const std::string visitor = visitor_of(request);
            if (!limiter_.enter(visitor)) {
                return error(response, 429, "too many messages, wait a minute and try again");
            }
            struct Leave {
                Limiter& limiter;
                const std::string& visitor;
                ~Leave() { limiter.leave(visitor); }
            } leave{limiter_, visitor};
            return complete(request, response, chat);
        }
        if (request.method != "GET") return error(response, 405, "use GET");
        if (request.path == "/") return response.send(200, "text/html; charset=utf-8", page_);
        if (request.path == "/race" && race_) {
            return response.send(200, "text/html; charset=utf-8", race_page_);
        }
        if (request.path == "/health") return response.send(200, "text/plain", "ok\n");
        if (request.path == "/info") return response.send(200, "application/json", info_);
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

    // The proxy adds the visitor's address at the end. Anything before that was
    // sent by the visitor and can't be trusted.
    std::string visitor_of(const HttpRequest& request) const {
        const auto found = request.headers.find("x-forwarded-for");
        if (!behind_proxy_ || found == request.headers.end()) return request.client;
        const std::string& list = found->second;
        const size_t start = list.find_last_of(", ");
        return start == std::string::npos ? list : list.substr(start + 1);
    }

    static const Json& need(const Json& object, const char* name) {
        const Json* field = object.find(name);
        if (!field) throw std::invalid_argument(std::string(name) + " is missing");
        return *field;
    }

    static std::string valid_utf8(const std::string& text) {
        Utf8Buffer buffer;
        const std::string whole = buffer.add(text);
        return whole + buffer.flush();
    }

    // The race page picks its engine by name. Everyone else gets the main one.
    Engine& engine_for(const Json& body, bool chat) const {
        const Json* field = body.find("engine");
        if (!field) return engine_;
        const std::string& name = field->string("engine");
        if (race_ && !chat && name == "plain") return race_->plain;
        if (race_ && !chat && name == "fast") return race_->fast;
        throw std::invalid_argument("no such engine");
    }

    static std::vector<int> read_prompt(const Tokenizer& tokenizer, const Json& body, bool chat) {
        if (!chat) return tokenizer.encode(valid_utf8(need(body, "prompt").string("prompt")));
        std::vector<Message> messages;
        for (const Json& m : need(body, "messages").array("messages")) {
            const std::string& role = need(m, "role").string("role");
            if (role != "system" && role != "user" && role != "assistant") {
                throw std::invalid_argument("role must be system, user or assistant");
            }
            messages.push_back({role, valid_utf8(need(m, "content").string("content"))});
        }
        if (messages.empty()) throw std::invalid_argument("messages is empty");
        return tokenizer.encode_chat(messages);
    }

    // A subset of OpenAI's completions and chat APIs, so existing clients can use it.
    void complete(const HttpRequest& http, HttpResponse& response, bool chat) {
        Request request;
        Engine* engine = &engine_;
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
            engine = &engine_for(body, chat);
            request.prompt = read_prompt(*engine->tokenizer, body, chat);
            request.max_tokens = static_cast<int>(number("max_tokens", chat ? 512 : 256, 1, limited_ ? 512 : 100000));
            request.temperature = static_cast<float>(number("temperature", chat ? 0.2 : 0.8, 0, 2));
            request.top_p = static_cast<float>(number("top_p", 0.9, 0, 1));
            request.seed = body.find("seed")
                               ? static_cast<uint64_t>(number("seed", 0, 0, 9007199254740991.0))
                               : std::random_device{}();
            const int texts = static_cast<int>(number("n", 1, 1, limited_ ? 4 : kMaxTexts));
            if (const Json* s = body.find("stream")) streaming = s->boolean("stream");
            for (int i = 0; i < texts; ++i) {
                streams.push_back(engine->scheduler->submit(request));
                ++request.seed;  // a different text each time
            }
        } catch (const std::invalid_argument& e) {
            cancel_all();
            return error(response, 400, e.what());
        } catch (const Busy& e) {
            cancel_all();
            return error(response, 503, e.what());
        }

        const std::string head =
            std::string("{\"id\":\"") + (chat ? "chatcmpl-" : "cmpl-") + std::to_string(++next_id_) +
            "\",\"object\":\"" +
            (!chat ? "text_completion" : streaming ? "chat.completion.chunk" : "chat.completion") +
            "\",\"choices\":[";
        auto choice = [&](size_t index, const std::string& text, const char* finish) {
            std::string content = "\"text\":" + json_quote(text);
            if (chat && streaming) content = "\"delta\":{\"content\":" + json_quote(text) + "}";
            else if (chat) content = "\"message\":{\"role\":\"assistant\",\"content\":" + json_quote(text) + "}";
            return "{\"index\":" + std::to_string(index) + "," + content +
                   ",\"finish_reason\":" + (finish ? json_quote(finish) : std::string("null")) + "}";
        };
        const int before = request.prompt.back();

        if (streaming) {
            response.start_stream("text/event-stream");
            // The texts share one connection, and each has a thread passing it on.
            std::mutex writing;
            auto send = [&](const std::string& event) {
                std::lock_guard lock(writing);
                return response.write("data: " + event + "\n\n");
            };
            auto pass_on = [&](size_t i) {
                const Finish reason = read_text(*engine->tokenizer, *streams[i], before, [&](const std::string& piece) {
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
                *engine->tokenizer, *streams[i], before,
                [&](const std::string& piece) { text += piece; }, &generated);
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
    static Finish read_text(const Tokenizer& tokenizer, TokenStream& stream, int previous,
                            Fn on_piece, size_t* count = nullptr) {
        Utf8Buffer utf8;
        while (const std::optional<int> token = stream.next()) {
            const std::string piece = utf8.add(tokenizer.decode(previous, *token));
            previous = *token;
            if (count) ++*count;
            if (!piece.empty()) on_piece(piece);
        }
        if (const std::string rest = utf8.flush(); !rest.empty()) on_piece(rest);
        return stream.finish_reason();
    }

    std::string stats() const {
        const Stats s = engine_.scheduler->stats();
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
        const Stats s = engine_.scheduler->stats();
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

    bool limited_, behind_proxy_;
    Limiter limiter_{20, 2};
    Engine& engine_;
    Race* race_;  // null when there is no race page
    std::string page_, race_page_, info_;
    std::atomic<uint64_t> next_id_{0};
};

std::string read_file(const std::string& path) {
    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    if (text.str().empty()) throw std::runtime_error("Could not read " + path);
    return text.str();
}

std::string model_name(const std::string& path) {
    std::string name = std::filesystem::path(path).lexically_normal().string();
    while (name.ends_with('/')) name.pop_back();
    return std::filesystem::path(name).stem().string();
}

void serve(const Args& args) {
    // Wait for Ctrl+C in this thread only. Set before any other thread starts.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);

    Engine engine(args.model, args.tokenizer, args.context, args.int8,
                  Options{args.threads, Kernel::Simd}, args.scheduler);
    std::unique_ptr<Race> race;
    if (!args.race.empty()) race = std::make_unique<Race>(args.race, args.threads, args.scheduler);

    const bool chat = engine.tokenizer->can_chat();
    const std::string info =
        "{\"model\":" + json_quote(model_name(args.model)) +
        ",\"chat\":" + (chat ? "true" : "false") +
        ",\"weights\":" + json_quote(args.int8 ? "int8" : "float32") +
        ",\"weight_mb\":" + std::to_string(engine.model.weight_bytes() / 1000000) +
        ",\"context\":" + std::to_string(engine.model.config.seq_len) +
        ",\"threads\":" + std::to_string(args.threads) +
        ",\"slots\":" + std::to_string(args.scheduler.slots) +
        ",\"max_texts\":" + std::to_string(args.limited ? 4 : kMaxTexts) +
        ",\"race\":" + (race ? json_quote(model_name(args.race)) : "null") + "}";

    App app(args, engine, race.get(), read_file(chat ? "web/chat.html" : "web/index.html"),
            race ? read_file("web/race.html") : "", info);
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
