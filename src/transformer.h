// One forward step of a Llama-style decoder: feed a token at a position, get logits for
// the next one. Keys and values of earlier positions are kept in a cache, so generating
// n tokens costs n steps instead of n^2.
#pragma once

#include <vector>

#include "model.h"

namespace tw {

class Transformer {
  public:
    // context: how many positions to keep keys and values for (0 = min(model's, 4096)).
    explicit Transformer(const Model& model, int context = 0);
    int context() const { return ctx_; }

    // Logits for the token after `token` at position `pos` (vocab_size floats, valid until
    // the next call). Positions must be fed in order, starting at 0.
    const float* forward(int token, int pos);

    // Forget the cached positions (start a new sequence).
    void reset() { next_pos_ = 0; }
    int position() const { return next_pos_; }
    const Model& model() const { return model_; }

  private:
    const Model& model_;
    int next_pos_ = 0;
    int ctx_ = 0;
    // working buffers
    std::vector<float> x_, xb_, xb2_, q_, k_, v_, att_, hb_, hb2_, logits_;
    // [layer][pos][kv_dim]
    std::vector<float> key_cache_, value_cache_;
};

}  // namespace tw
