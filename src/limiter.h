#pragma once

#include <algorithm>
#include <chrono>
#include <mutex>
#include <string>
#include <unordered_map>

// Stops one visitor from taking over a public server. Everyone gets a bucket of
// requests that refills over time, and a cap on how many can run at once.
class Limiter {
public:
    using Clock = std::chrono::steady_clock;

    Limiter(int per_minute, int at_once) : per_minute_(per_minute), at_once_(at_once) {}

    // True if the request may run. Every true must be followed by one leave().
    bool enter(const std::string& visitor, Clock::time_point now = Clock::now()) {
        std::lock_guard lock(mutex_);
        if (visitors_.size() >= kMaxVisitors) forget_idle(now);
        if (visitors_.size() >= kMaxVisitors && !visitors_.contains(visitor)) return false;
        auto [it, is_new] = visitors_.try_emplace(visitor, Visitor{per_minute_, 0, now});
        Visitor& v = it->second;
        refill(v, now);
        if (v.running >= at_once_ || v.tokens < 1.0) return false;
        v.tokens -= 1.0;
        ++v.running;
        return true;
    }

    void leave(const std::string& visitor) {
        std::lock_guard lock(mutex_);
        const auto found = visitors_.find(visitor);
        if (found != visitors_.end() && found->second.running > 0) --found->second.running;
    }

private:
    static constexpr size_t kMaxVisitors = 10000;

    struct Visitor {
        double tokens;
        int running;
        Clock::time_point last;
    };

    void refill(Visitor& v, Clock::time_point now) const {
        const double minutes = std::chrono::duration<double, std::ratio<60>>(now - v.last).count();
        v.tokens = std::min(per_minute_, v.tokens + minutes * per_minute_);
        v.last = now;
    }

    void forget_idle(Clock::time_point now) {
        std::erase_if(visitors_, [&](auto& entry) {
            refill(entry.second, now);
            return entry.second.running == 0 && entry.second.tokens >= per_minute_;
        });
    }

    double per_minute_;
    int at_once_;
    std::mutex mutex_;
    std::unordered_map<std::string, Visitor> visitors_;
};
