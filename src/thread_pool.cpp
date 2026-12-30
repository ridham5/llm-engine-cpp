#include "thread_pool.h"

#include <algorithm>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace {

// Tells the CPU we're waiting in a loop.
inline void relax() {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

constexpr int kSpins = 20000;

}  // namespace

ThreadPool::ThreadPool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard lock(mutex_);
        stop_.store(true);
    }
    wake_.notify_all();
    for (std::thread& t : workers_) t.join();
}

void ThreadPool::run() {
    next_.store(0, std::memory_order_relaxed);
    busy_workers_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
    bool wake = false;
    {
        std::lock_guard lock(mutex_);
        job_id_.fetch_add(1, std::memory_order_release);  // publishes the job
        wake = sleeping_ > 0;
    }
    if (wake) wake_.notify_all();

    work_on_chunks();
    for (int spins = 0; busy_workers_.load(std::memory_order_acquire) != 0; ++spins) {
        if (spins < kSpins) relax();
        else std::this_thread::yield();
    }
}

void ThreadPool::work_on_chunks() {
    while (true) {
        const int begin = next_.fetch_add(grain_, std::memory_order_relaxed);
        if (begin >= total_) return;
        invoke_(context_, begin, std::min(begin + grain_, total_));
    }
}

void ThreadPool::worker_loop() {
    unsigned done = 0;
    while (true) {
        // Jobs arrive microseconds apart, so wait in a short loop before sleeping.
        // Going to sleep and waking up would take longer than most jobs.
        for (int spins = 0; spins < kSpins; ++spins) {
            if (job_id_.load(std::memory_order_acquire) != done || stop_.load()) break;
            relax();
        }
        if (job_id_.load(std::memory_order_acquire) == done) {
            std::unique_lock lock(mutex_);
            ++sleeping_;
            wake_.wait(lock, [&] { return stop_.load() || job_id_.load() != done; });
            --sleeping_;
        }
        if (stop_.load()) return;
        done = job_id_.load(std::memory_order_acquire);
        work_on_chunks();
        busy_workers_.fetch_sub(1, std::memory_order_release);
    }
}

int default_thread_count() {
#if defined(__APPLE__)
    int fast_cores = 0;
    size_t size = sizeof(fast_cores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &fast_cores, &size, nullptr, 0) == 0 &&
        fast_cores > 0) {
        return fast_cores;
    }
#endif
    return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
}
