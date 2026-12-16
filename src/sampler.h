// Picking the next token from logits: greedy, or temperature plus nucleus (top-p)
// sampling with a seeded random generator, so a run can be repeated exactly.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace tw {

struct SamplerOptions {
    float temperature = 0.0f;  // 0 = greedy
    float top_p = 1.0f;        // keep the smallest set of tokens whose probability >= top_p
    uint64_t seed = 42;
};

class Sampler {
  public:
    explicit Sampler(SamplerOptions opts = {}) : opts_(opts), state_(opts.seed ? opts.seed : 1) {}
    int sample(const float* logits, int n);

    static int argmax(const float* logits, int n);

  private:
    float uniform();  // [0, 1)
    SamplerOptions opts_;
    uint64_t state_;
    std::vector<float> probs_;
    std::vector<std::pair<float, int>> sorted_;
};

}  // namespace tw
