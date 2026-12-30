#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

// Splits a loop between threads that stay alive for the whole run.
//
// Threads grab small chunks as they finish instead of getting equal shares. On
// Apple chips that lets fast cores do more of the work than slow ones.
class ThreadPool {
public:
    // `threads` includes the caller, so 1 means no extra threads.
    explicit ThreadPool(int threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return static_cast<int>(workers_.size()) + 1; }

    // Calls fn(begin, end) until 0..total is covered, then returns. fn must not throw.
    template <typename Fn>
    void parallel_for(int total, int grain, Fn&& fn) {
        if (workers_.empty() || total <= grain) {
            if (total > 0) fn(0, total);
            return;
        }
        using F = std::remove_reference_t<Fn>;
        context_ = const_cast<void*>(static_cast<const void*>(&fn));
        invoke_ = [](void* f, int begin, int end) { (*static_cast<F*>(f))(begin, end); };
        total_ = total;
        grain_ = grain;
        run();
    }

private:
    void run();
    void work_on_chunks();
    void worker_loop();

    std::vector<std::thread> workers_;

    // The current job. Written by the caller before job_id_ goes up.
    void* context_ = nullptr;
    void (*invoke_)(void*, int, int) = nullptr;
    int total_ = 0;
    int grain_ = 1;

    // Separate cache lines, so threads updating one don't slow down the others.
    alignas(128) std::atomic<int> next_{0};
    alignas(128) std::atomic<int> busy_workers_{0};
    alignas(128) std::atomic<unsigned> job_id_{0};

    std::mutex mutex_;
    std::condition_variable wake_;
    int sleeping_ = 0;
    std::atomic<bool> stop_{false};
};

// Fast cores on Apple chips, every core elsewhere.
int default_thread_count();
