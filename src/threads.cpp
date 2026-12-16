#include "threads.h"

#include <algorithm>
#include <memory>

namespace tw {

ThreadPool::ThreadPool(int threads) {
    for (int i = 1; i < std::max(threads, 1); ++i) workers_.emplace_back(&ThreadPool::worker, this, i);
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
        generation_.fetch_add(1);
    }
    wake_.notify_all();
    for (auto& w : workers_) w.join();
}

void ThreadPool::parallel_for(int64_t n, const std::function<void(int64_t, int64_t)>& fn,
                              int64_t grain) {
    if (n <= 0) return;
    const int64_t threads = size();
    int64_t chunk = (n + threads - 1) / threads;
    chunk = (chunk + grain - 1) / grain * grain;
    if (workers_.empty() || chunk >= n) {
        fn(0, n);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        fn_ = &fn;
        n_ = n;
        chunk_ = chunk;
        pending_.store(static_cast<int>(workers_.size()));
        generation_.fetch_add(1, std::memory_order_release);
    }
    wake_.notify_all();
    fn(0, std::min(chunk, n));  // the caller takes chunk 0
    while (pending_.load(std::memory_order_acquire) != 0) std::this_thread::yield();
}

void ThreadPool::worker(int index) {
    uint64_t seen = 0;
    for (;;) {
        // spin a little: the next task usually arrives within microseconds
        uint64_t g = generation_.load(std::memory_order_acquire);
        for (int spin = 0; g == seen && spin < 20000; ++spin) {
            std::this_thread::yield();
            g = generation_.load(std::memory_order_acquire);
        }
        if (g == seen) {
            std::unique_lock<std::mutex> lock(mu_);
            wake_.wait(lock, [&] { return generation_.load() != seen; });
            g = generation_.load();
        }
        seen = g;
        const std::function<void(int64_t, int64_t)>* fn;
        int64_t n, chunk;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (stop_) return;
            fn = fn_;
            n = n_;
            chunk = chunk_;
        }
        const int64_t begin = index * chunk;
        if (begin < n) (*fn)(begin, std::min(begin + chunk, n));
        pending_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

namespace {
std::unique_ptr<ThreadPool>& pool_ptr() {
    static std::unique_ptr<ThreadPool> p;
    return p;
}
}  // namespace

int default_threads() {
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int>(hw) : 1;
}

ThreadPool& pool() {
    auto& p = pool_ptr();
    if (!p) p = std::make_unique<ThreadPool>(default_threads());
    return *p;
}

void set_threads(int n) {
    auto& p = pool_ptr();
    if (p && p->size() == std::max(n, 1)) return;
    p.reset();
    p = std::make_unique<ThreadPool>(std::max(n, 1));
}

}  // namespace tw
