// A small fixed thread pool for splitting loops across cores.
//
// Decoding a token calls parallel_for a few hundred times (every matrix of every layer),
// so dispatch has to be cheap: workers spin briefly on an atomic before sleeping, and the
// calling thread does a share of the work itself.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace tw {

class ThreadPool {
  public:
    explicit ThreadPool(int threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return static_cast<int>(workers_.size()) + 1; }

    // Runs fn(begin, end) over [0, n) split into one contiguous chunk per thread.
    // Chunks are rounded to multiples of `grain`. The same split every time, so results
    // don't depend on timing.
    void parallel_for(int64_t n, const std::function<void(int64_t, int64_t)>& fn,
                      int64_t grain = 1);

  private:
    void worker(int index);

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable wake_;
    std::atomic<uint64_t> generation_{0};
    std::atomic<int> pending_{0};
    bool stop_ = false;
    const std::function<void(int64_t, int64_t)>* fn_ = nullptr;
    int64_t n_ = 0, chunk_ = 0;
};

// The pool the math kernels use. Threads default to the number of hardware threads (on
// the benchmark laptop, 8 beat 4: see BENCHMARKS.md); set_threads changes it.
ThreadPool& pool();
void set_threads(int n);
int default_threads();

}  // namespace tw
