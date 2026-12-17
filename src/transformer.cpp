#include "transformer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels.h"
#include "ops.h"
#include "threads.h"

namespace tw {

Transformer::Transformer(const Model& model, int context) : model_(model) {
    const Config& c = model.config;
    ctx_ = context > 0 ? std::min(context, c.max_seq_len) : std::min(c.max_seq_len, 4096);
    const size_t cache = static_cast<size_t>(c.n_layers) * ctx_ * c.kv_dim();
    const size_t B = kMaxBatch, qdim = static_cast<size_t>(c.n_heads) * c.head_dim();
    x_.resize(B * c.dim);
    xb_.resize(B * std::max<size_t>(c.dim, qdim));
    xb2_.resize(B * c.dim);
    q_.resize(B * qdim);
    k_.resize(B * c.kv_dim());
    v_.resize(B * c.kv_dim());
    hb_.resize(B * c.hidden_dim);
    hb2_.resize(B * c.hidden_dim);
    logits_.resize(c.vocab_size);
    key_cache_.assign(cache, 0.0f);
    value_cache_.assign(cache, 0.0f);
}

const float* Transformer::forward(int token, int pos) {
    if (pos != next_pos_) throw std::logic_error("positions must be fed in order");
    return forward_batch(&token, 1);
}

const float* Transformer::forward_batch(const int* tokens, int n, float* all_logits) {
    const Config& c = model_.config;
    if (n <= 0) throw std::invalid_argument("no tokens to feed");
    for (int i = 0; i < n; ++i)
        if (tokens[i] < 0 || tokens[i] >= c.vocab_size)
            throw std::out_of_range("token " + std::to_string(tokens[i]) + " is outside the vocabulary");
    if (next_pos_ + n > ctx_) throw std::length_error("the sequence is longer than the context");

    int last = 0;
    for (int done = 0; done < n; done += last) {
        last = std::min(kMaxBatch, n - done);
        step(tokens + done, last);
        if (all_logits) {
            for (int t = 0; t < last; ++t)
                ops::rmsnorm(xb_.data() + static_cast<size_t>(t) * c.dim,
                             x_.data() + static_cast<size_t>(t) * c.dim, model_.norm, c.dim, c.norm_eps);
            ops::matmul(all_logits + static_cast<size_t>(done) * c.vocab_size, model_.output, xb_.data(), last);
        }
    }
    if (all_logits) {
        const float* l = all_logits + static_cast<size_t>(n - 1) * c.vocab_size;
        std::copy(l, l + c.vocab_size, logits_.begin());
        return logits_.data();
    }
    // only the last position's logits are needed
    const float* x = x_.data() + static_cast<size_t>(last - 1) * c.dim;
    ops::rmsnorm(xb_.data(), x, model_.norm, c.dim, c.norm_eps);
    ops::matmul(logits_.data(), model_.output, xb_.data(), 1);
    return logits_.data();
}

void Transformer::step(const int* tokens, int n) {
    const Config& c = model_.config;
    const int dim = c.dim, hd = c.head_dim(), kv_dim = c.kv_dim(), hidden = c.hidden_dim;
    const int qdim = c.n_heads * hd;
    const int group = c.n_heads / c.n_kv_heads;  // query heads that share one key/value head
    const int pos0 = next_pos_;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    float *x = x_.data(), *xb = xb_.data(), *xb2 = xb2_.data();

    for (int t = 0; t < n; ++t) ops::row(x + static_cast<size_t>(t) * dim, model_.tok_embeddings, tokens[t]);

    for (int l = 0; l < c.n_layers; ++l) {
        const Layer& L = model_.layers[l];
        float* kc = key_cache_.data() + static_cast<size_t>(l) * ctx_ * kv_dim;
        float* vc = value_cache_.data() + static_cast<size_t>(l) * ctx_ * kv_dim;

        // attention: project all positions at once, then write keys and values to the cache
        for (int t = 0; t < n; ++t)
            ops::rmsnorm(xb + static_cast<size_t>(t) * dim, x + static_cast<size_t>(t) * dim,
                         L.attn_norm, dim, c.norm_eps);
        ops::matmul(q_.data(), L.wq, xb, n);
        ops::matmul(k_.data(), L.wk, xb, n);
        ops::matmul(v_.data(), L.wv, xb, n);
        for (int t = 0; t < n; ++t) {
            float* k = k_.data() + static_cast<size_t>(t) * kv_dim;
            ops::rope(q_.data() + static_cast<size_t>(t) * qdim, c.n_heads, hd, pos0 + t, c.rope_theta);
            ops::rope(k, c.n_kv_heads, hd, pos0 + t, c.rope_theta);
            std::memcpy(kc + static_cast<size_t>(pos0 + t) * kv_dim, k, kv_dim * sizeof(float));
            std::memcpy(vc + static_cast<size_t>(pos0 + t) * kv_dim,
                        v_.data() + static_cast<size_t>(t) * kv_dim, kv_dim * sizeof(float));
        }
        // each (position, head) pair attends to the cache up to its own position
        const auto dot = kernels::active().dot;
        const int ctx = ctx_;
        pool().parallel_for(static_cast<int64_t>(n) * c.n_heads, [&](int64_t begin, int64_t end) {
            thread_local std::vector<float> att;
            if (static_cast<int>(att.size()) < ctx) att.resize(ctx);
            for (int64_t i = begin; i < end; ++i) {
                const int t = static_cast<int>(i / c.n_heads), h = static_cast<int>(i % c.n_heads);
                const int pos = pos0 + t, kvh = h / group;
                const float* q = q_.data() + static_cast<size_t>(t) * qdim + static_cast<size_t>(h) * hd;
                for (int p = 0; p <= pos; ++p)
                    att[p] = dot(q, kc + static_cast<size_t>(p) * kv_dim + kvh * hd, hd) * scale;
                ops::softmax(att.data(), pos + 1);
                float* out = xb + static_cast<size_t>(t) * qdim + static_cast<size_t>(h) * hd;
                std::memset(out, 0, hd * sizeof(float));
                for (int p = 0; p <= pos; ++p) {
                    const float* v = vc + static_cast<size_t>(p) * kv_dim + kvh * hd;
                    const float a = att[p];
                    for (int j = 0; j < hd; ++j) out[j] += a * v[j];
                }
            }
        });
        ops::matmul(xb2, L.wo, xb, n);
        ops::add(x, xb2, n * dim);

        // feed-forward (SwiGLU)
        for (int t = 0; t < n; ++t)
            ops::rmsnorm(xb + static_cast<size_t>(t) * dim, x + static_cast<size_t>(t) * dim,
                         L.ffn_norm, dim, c.norm_eps);
        ops::matmul(hb_.data(), L.w_gate, xb, n);
        ops::matmul(hb2_.data(), L.w_up, xb, n);
        ops::swiglu(hb_.data(), hb_.data(), hb2_.data(), n * hidden);
        ops::matmul(xb2, L.w_down, hb_.data(), n);
        ops::add(x, xb2, n * dim);
    }
    next_pos_ = pos0 + n;
}

void Transformer::rewind(int pos) {
    if (pos < 0 || pos > next_pos_) throw std::out_of_range("rewind past the cached positions");
    next_pos_ = pos;
}

}  // namespace tw
