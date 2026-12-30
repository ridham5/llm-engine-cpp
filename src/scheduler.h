#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include "model.h"
#include "sampler.h"
#include "transformer.h"

struct Request {
    std::vector<int> prompt;
    int max_tokens = 256;
    float temperature = 0.8f;
    float top_p = 0.9f;
    uint64_t seed = 0;
};

enum class Finish { Stop, Length, Cancelled };

// Where one request's tokens arrive. Safe to use from another thread.
class TokenStream {
public:
    // Waits for the next token. Empty means the text is finished.
    std::optional<int> next();
    // Tells the scheduler nobody is listening any more.
    void cancel() { cancelled_.store(true); }
    Finish finish_reason() const;

private:
    friend class Scheduler;
    void push(int token);
    void finish(Finish reason);

    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<int> tokens_;
    std::optional<Finish> finish_;
    std::atomic<bool> cancelled_{false};
};

struct SchedulerOptions {
    int slots = 8;             // texts written at the same time
    int max_batch = 32;        // tokens read per step, across all slots
    int max_waiting = 64;      // requests allowed to queue
    bool prefix_cache = true;  // reuse work when prompts start the same way
    std::vector<int> stop_tokens{1, 2};  // any of these ends the text
};

struct Stats {
    uint64_t requests = 0, rejected = 0;
    uint64_t generated_tokens = 0;
    uint64_t prompt_tokens = 0, reused_prompt_tokens = 0;
    uint64_t steps = 0, tokens_read = 0;  // tokens_read / steps = average batch size
    int active = 0, waiting = 0, slots = 0;
};

struct Busy : std::runtime_error {
    Busy() : std::runtime_error("too many requests are waiting") {}
};

// Writes many texts at once with continuous batching: every step takes the next
// token of every active text. A finished text gives up its slot straight away,
// and a new one takes it without waiting for the others.
class Scheduler {
public:
    Scheduler(const Model& model, Options engine, SchedulerOptions options);
    ~Scheduler();
    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    // Throws Busy when the queue is full, or std::invalid_argument for a bad request.
    std::shared_ptr<TokenStream> submit(Request request);
    Stats stats() const;

private:
    struct Job {
        Request request;
        std::shared_ptr<TokenStream> stream;
    };
    struct Slot {
        explicit Slot(const Config& c) : cache(c) {}
        KvCache cache;
        std::vector<int> tokens;  // the text so far: prompt, then generated
        int read = 0;             // how many of them are in the cache
        int generated = 0;
        uint64_t last_used = 0;
        std::optional<Job> job;  // empty when the slot is free
        std::optional<Sampler> sampler;
    };

    void loop();
    void admit(Job job);
    void step();
    void release(Slot& slot, Finish reason);
    Slot* free_slot_for(const std::vector<int>& prompt);

    const Config& config_;
    SchedulerOptions options_;
    Transformer transformer_;
    std::vector<std::unique_ptr<Slot>> slots_;  // only touched by thread_
    size_t first_ = 0;                          // which slot gets first pick of prompt space
    uint64_t clock_ = 0;

    mutable std::mutex mutex_;  // guards everything below
    std::condition_variable work_;
    std::deque<Job> waiting_;
    Stats stats_;
    bool stop_ = false;

    std::thread thread_;
};
