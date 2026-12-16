#include "transformer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ops.h"

namespace tw {

Transformer::Transformer(const Model& model, int context) : model_(model) {
    const Config& c = model.config;
    ctx_ = context > 0 ? std::min(context, c.max_seq_len) : std::min(c.max_seq_len, 4096);
    const size_t cache = static_cast<size_t>(c.n_layers) * ctx_ * c.kv_dim();
    x_.resize(c.dim);
    xb_.resize(c.dim);
    xb2_.resize(c.dim);
    q_.resize(static_cast<size_t>(c.n_heads) * c.head_dim());
    k_.resize(c.kv_dim());
    v_.resize(c.kv_dim());
    att_.resize(static_cast<size_t>(c.n_heads) * ctx_);
    hb_.resize(c.hidden_dim);
    hb2_.resize(c.hidden_dim);
    logits_.resize(c.vocab_size);
    key_cache_.assign(cache, 0.0f);
    value_cache_.assign(cache, 0.0f);
}

const float* Transformer::forward(int token, int pos) {
    const Config& c = model_.config;
    if (token < 0 || token >= c.vocab_size)
        throw std::out_of_range("token " + std::to_string(token) + " is outside the vocabulary");
    if (pos != next_pos_) throw std::logic_error("positions must be fed in order");
    if (pos >= ctx_) throw std::length_error("the sequence is longer than the context");

    const int dim = c.dim, hd = c.head_dim(), kv_dim = c.kv_dim(), hidden = c.hidden_dim;
    const int group = c.n_heads / c.n_kv_heads;  // query heads that share one key/value head
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    float* x = x_.data();

    std::memcpy(x, model_.tok_embeddings + static_cast<size_t>(token) * dim, dim * sizeof(float));

    for (int l = 0; l < c.n_layers; ++l) {
        const Layer& L = model_.layers[l];
        const size_t layer_off = static_cast<size_t>(l) * ctx_ * kv_dim;

        // attention
        ops::rmsnorm(xb_.data(), x, L.attn_norm, dim, c.norm_eps);
        ops::matvec(q_.data(), L.wq, xb_.data(), c.n_heads * hd, dim);
        ops::matvec(k_.data(), L.wk, xb_.data(), kv_dim, dim);
        ops::matvec(v_.data(), L.wv, xb_.data(), kv_dim, dim);
        ops::rope(q_.data(), c.n_heads, hd, pos, c.rope_theta);
        ops::rope(k_.data(), c.n_kv_heads, hd, pos, c.rope_theta);
        float* kc = key_cache_.data() + layer_off;
        float* vc = value_cache_.data() + layer_off;
        std::memcpy(kc + static_cast<size_t>(pos) * kv_dim, k_.data(), kv_dim * sizeof(float));
        std::memcpy(vc + static_cast<size_t>(pos) * kv_dim, v_.data(), kv_dim * sizeof(float));

        for (int h = 0; h < c.n_heads; ++h) {
            const float* q = q_.data() + static_cast<size_t>(h) * hd;
            const int kvh = h / group;
            float* att = att_.data() + static_cast<size_t>(h) * ctx_;
            for (int t = 0; t <= pos; ++t) {
                const float* k = kc + static_cast<size_t>(t) * kv_dim + kvh * hd;
                float s = 0.0f;
                for (int i = 0; i < hd; ++i) s += q[i] * k[i];
                att[t] = s * scale;
            }
            ops::softmax(att, pos + 1);
            float* out = xb_.data() + static_cast<size_t>(h) * hd;
            std::memset(out, 0, hd * sizeof(float));
            for (int t = 0; t <= pos; ++t) {
                const float* v = vc + static_cast<size_t>(t) * kv_dim + kvh * hd;
                const float a = att[t];
                for (int i = 0; i < hd; ++i) out[i] += a * v[i];
            }
        }
        ops::matvec(xb2_.data(), L.wo, xb_.data(), dim, c.n_heads * hd);
        ops::add(x, xb2_.data(), dim);

        // feed-forward (SwiGLU)
        ops::rmsnorm(xb_.data(), x, L.ffn_norm, dim, c.norm_eps);
        ops::matvec(hb_.data(), L.w_gate, xb_.data(), hidden, dim);
        ops::matvec(hb2_.data(), L.w_up, xb_.data(), hidden, dim);
        ops::swiglu(hb_.data(), hb_.data(), hb2_.data(), hidden);
        ops::matvec(xb2_.data(), L.w_down, hb_.data(), dim, hidden);
        ops::add(x, xb2_.data(), dim);
    }

    ops::rmsnorm(x, x, model_.norm, dim, c.norm_eps);
    ops::matvec(logits_.data(), model_.output, x, c.vocab_size, dim);
    next_pos_ = pos + 1;
    return logits_.data();
}

}  // namespace tw
