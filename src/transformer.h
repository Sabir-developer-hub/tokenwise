// A Llama-style decoder. Feed tokens, get logits for the next one. Keys and values of
// earlier positions stay in a cache, so generating n tokens costs n steps, not n^2.
//
// A prompt can go in as one batch (forward_batch): every layer then processes all its
// positions together, reading each weight once per batch instead of once per token.
#pragma once

#include <vector>

#include "model.h"

namespace tw {

class Transformer {
  public:
    // context: how many positions to keep keys and values for (0 = min(model's, 4096)).
    explicit Transformer(const Model& model, int context = 0);

    // Logits for the token after `token` at position `pos` (vocab_size floats, valid until
    // the next call). Positions must be fed in order, starting at 0.
    const float* forward(int token, int pos);

    // Feed n tokens at the next positions; logits for the token after the last one.
    // all_logits: if given, receives [n][vocab] logits, one row per position (for scoring
    // text, as in perplexity).
    const float* forward_batch(const int* tokens, int n, float* all_logits = nullptr);

    // Forget the cached positions (start a new sequence).
    void reset() { next_pos_ = 0; }
    // Keep only the first `pos` cached positions; the next token goes at `pos`. A new
    // prompt that shares a prefix with what is cached only has to process the rest.
    void rewind(int pos);
    int position() const { return next_pos_; }
    int context() const { return ctx_; }
    const Model& model() const { return model_; }

    static constexpr int kMaxBatch = 64;

  private:
    void step(const int* tokens, int n);  // n <= kMaxBatch; leaves the hidden states in x_

    const Model& model_;
    int next_pos_ = 0;
    int ctx_ = 0;
    // working buffers, one row per position in the batch
    std::vector<float> x_, xb_, xb2_, q_, k_, v_, hb_, hb2_, logits_;
    // [layer][pos][kv_dim]
    std::vector<float> key_cache_, value_cache_;
};

}  // namespace tw
