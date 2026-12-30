#include "scheduler.h"

#include <algorithm>

std::optional<int> TokenStream::next() {
    std::unique_lock lock(mutex_);
    ready_.wait(lock, [&] { return !tokens_.empty() || finish_; });
    if (tokens_.empty()) return std::nullopt;
    const int token = tokens_.front();
    tokens_.pop_front();
    return token;
}

Finish TokenStream::finish_reason() const {
    std::lock_guard lock(mutex_);
    return finish_.value_or(Finish::Cancelled);
}

void TokenStream::push(int token) {
    {
        std::lock_guard lock(mutex_);
        tokens_.push_back(token);
    }
    ready_.notify_one();
}

void TokenStream::finish(Finish reason) {
    {
        std::lock_guard lock(mutex_);
        if (!finish_) finish_ = reason;
    }
    ready_.notify_all();
}

namespace {

int shared_prefix(const std::vector<int>& a, int a_size, const std::vector<int>& b) {
    const int limit = std::min(a_size, static_cast<int>(b.size()));
    int n = 0;
    while (n < limit && a[n] == b[n]) ++n;
    return n;
}

}  // namespace

Scheduler::Scheduler(const Model& model, Options engine, SchedulerOptions options)
    : config_(model.config),
      options_(options),
      transformer_(model, engine, std::max(options.max_batch, options.slots)) {
    if (options.slots < 1) throw std::invalid_argument("need at least one slot");
    for (int i = 0; i < options.slots; ++i) slots_.push_back(std::make_unique<Slot>(config_));
    stats_.slots = options.slots;
    thread_ = std::thread([this] { loop(); });
}

Scheduler::~Scheduler() {
    {
        std::lock_guard lock(mutex_);
        stop_ = true;
    }
    work_.notify_all();
    thread_.join();
}

std::shared_ptr<TokenStream> Scheduler::submit(Request request) {
    if (request.prompt.empty()) throw std::invalid_argument("prompt is empty");
    if (static_cast<int>(request.prompt.size()) >= config_.seq_len) {
        throw std::invalid_argument("prompt is too long for this model");
    }
    if (request.max_tokens < 1) throw std::invalid_argument("max_tokens must be at least 1");
    auto stream = std::make_shared<TokenStream>();
    {
        std::lock_guard lock(mutex_);
        if (stop_ || static_cast<int>(waiting_.size()) >= options_.max_waiting) {
            ++stats_.rejected;
            throw Busy();
        }
        ++stats_.requests;
        waiting_.push_back({std::move(request), stream});
    }
    work_.notify_one();
    return stream;
}

Stats Scheduler::stats() const {
    std::lock_guard lock(mutex_);
    Stats s = stats_;
    s.waiting = static_cast<int>(waiting_.size());
    return s;
}

void Scheduler::loop() {
    auto active = [&] {
        return std::count_if(slots_.begin(), slots_.end(), [](auto& s) { return s->job.has_value(); });
    };
    while (true) {
        std::vector<Job> arrivals;
        {
            std::unique_lock lock(mutex_);
            if (active() == 0) work_.wait(lock, [&] { return stop_ || !waiting_.empty(); });
            if (stop_) break;
            const size_t room = slots_.size() - active();
            while (!waiting_.empty() && arrivals.size() < room) {
                arrivals.push_back(std::move(waiting_.front()));
                waiting_.pop_front();
            }
        }
        for (Job& job : arrivals) admit(std::move(job));
        for (auto& slot : slots_) {
            if (slot->job && slot->job->stream->cancelled_.load()) release(*slot, Finish::Cancelled);
        }
        step();
        std::lock_guard lock(mutex_);
        stats_.active = static_cast<int>(active());
    }
    for (auto& slot : slots_) {
        if (slot->job) release(*slot, Finish::Cancelled);
    }
    std::lock_guard lock(mutex_);
    for (Job& job : waiting_) job.stream->finish(Finish::Cancelled);
    waiting_.clear();
}

// The free slot that already holds the most of this prompt. Between equals, the
// one unused for longest, so recent texts stay reusable.
Scheduler::Slot* Scheduler::free_slot_for(const std::vector<int>& prompt) {
    Slot* best = nullptr;
    int best_shared = -1;
    for (auto& slot : slots_) {
        if (slot->job) continue;
        const int shared =
            options_.prefix_cache ? shared_prefix(slot->tokens, slot->read, prompt) : 0;
        if (shared > best_shared ||
            (shared == best_shared && slot->last_used < best->last_used)) {
            best = slot.get();
            best_shared = shared;
        }
    }
    return best;
}

void Scheduler::admit(Job job) {
    const std::vector<int>& prompt = job.request.prompt;
    Slot& slot = *free_slot_for(prompt);

    int reused = 0;
    if (options_.prefix_cache) {
        reused = shared_prefix(slot.tokens, slot.read, prompt);
        // A busy slot may hold more of the prompt. Its work can be copied.
        for (auto& other : slots_) {
            const int shared = shared_prefix(other->tokens, other->read, prompt);
            if (shared > reused) {
                slot.cache.copy_from(other->cache, shared);
                reused = shared;
            }
        }
        // The last token must be read again, because its scores weren't kept.
        reused = std::min(reused, static_cast<int>(prompt.size()) - 1);
    }

    slot.tokens = prompt;
    slot.read = reused;
    slot.generated = 0;
    slot.last_used = ++clock_;
    slot.sampler.emplace(job.request.temperature, job.request.top_p, job.request.seed);
    {
        std::lock_guard lock(mutex_);
        stats_.prompt_tokens += prompt.size();
        stats_.reused_prompt_tokens += reused;
    }
    slot.job = std::move(job);
}

void Scheduler::release(Slot& slot, Finish reason) {
    slot.job->stream->finish(reason);
    slot.job.reset();
    // Keep what was read: the next prompt might start the same way.
    slot.tokens.resize(slot.read);
}

void Scheduler::step() {
    std::vector<Step> batch;
    std::vector<std::pair<Slot*, int>> ready;  // slots to pick a token for, and where
    auto add = [&](Slot& slot, int count) {
        const int size = static_cast<int>(slot.tokens.size());
        for (int i = 0; i < count; ++i, ++slot.read) {
            const bool last = slot.read + 1 == size;
            if (last) ready.emplace_back(&slot, static_cast<int>(batch.size()));
            batch.push_back({&slot.cache, slot.tokens[slot.read], slot.read, last});
        }
    };

    // Texts being written go first, so a long new prompt can't freeze them.
    for (auto& slot : slots_) {
        if (slot->job && slot->tokens.size() - slot->read == 1) add(*slot, 1);
    }
    // Then prompts fill the space that's left, taking turns at going first.
    for (size_t i = 0; i < slots_.size(); ++i) {
        Slot& slot = *slots_[(first_ + i) % slots_.size()];
        if (!slot.job) continue;
        const int unread = static_cast<int>(slot.tokens.size()) - slot.read;
        add(slot, std::min(unread, transformer_.max_batch() - static_cast<int>(batch.size())));
    }
    first_ = (first_ + 1) % slots_.size();
    if (batch.empty()) return;

    transformer_.forward(batch);

    uint64_t generated = 0;
    for (auto [slot, at] : ready) {
        const int token = slot->sampler->pick(transformer_.scores(at));
        const auto& stops = options_.stop_tokens;
        if (std::find(stops.begin(), stops.end(), token) != stops.end()) {
            release(*slot, Finish::Stop);
            continue;
        }
        slot->job->stream->push(token);
        slot->tokens.push_back(token);
        ++slot->generated;
        ++generated;
        if (slot->generated >= slot->job->request.max_tokens || slot->read >= config_.seq_len) {
            release(*slot, Finish::Length);
        }
    }
    std::lock_guard lock(mutex_);
    stats_.generated_tokens += generated;
    stats_.tokens_read += batch.size();
    ++stats_.steps;
}
