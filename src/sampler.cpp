#include "sampler.h"

#include <algorithm>
#include <cmath>

#include "ops.h"

namespace tw {

int Sampler::argmax(const float* logits, int n) {
    return static_cast<int>(std::max_element(logits, logits + n) - logits);
}

float Sampler::uniform() {
    // xorshift64*: small, fast, and identical on every platform
    state_ ^= state_ >> 12;
    state_ ^= state_ << 25;
    state_ ^= state_ >> 27;
    return static_cast<float>((state_ * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

int Sampler::sample(const float* logits, int n) {
    if (opts_.temperature <= 0.0f) return argmax(logits, n);
    probs_.assign(logits, logits + n);
    for (auto& p : probs_) p /= opts_.temperature;
    ops::softmax(probs_.data(), n);

    const float r = uniform();
    if (opts_.top_p >= 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < n; ++i) {
            cum += probs_[i];
            if (r < cum) return i;
        }
        return n - 1;
    }
    // nucleus: sort by probability, keep the head whose mass reaches top_p, sample in it
    sorted_.clear();
    for (int i = 0; i < n; ++i) sorted_.emplace_back(probs_[i], i);
    std::sort(sorted_.begin(), sorted_.end(), [](auto& a, auto& b) { return a.first > b.first; });
    float mass = 0.0f;
    size_t keep = 0;
    while (keep < sorted_.size()) {
        mass += sorted_[keep++].first;
        if (mass >= opts_.top_p) break;
    }
    float cum = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        cum += sorted_[i].first;
        if (r * mass < cum) return sorted_[i].second;
    }
    return sorted_[keep - 1].second;
}

}  // namespace tw
