#include "ops.h"

#include "kernels.h"
#include "threads.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace tw::ops {

void row(float* out, const Weight& W, int r) {
    const uint8_t* p = W.row(r);
    if (W.type == DType::F32) {
        std::memcpy(out, p, static_cast<size_t>(W.cols) * sizeof(float));
        return;
    }
    // expand through the kernel: a dot product with a one-hot vector would be wasteful, so
    // read the block format directly
    const size_t bb = row_bytes(W.type, kBlock);
    for (int b = 0; b < W.cols / kBlock; ++b, p += bb) {
        float d;
        std::memcpy(&d, p, 4);
        float* o = out + static_cast<size_t>(b) * kBlock;
        if (W.type == DType::Q8_0)
            for (int i = 0; i < kBlock; ++i) o[i] = static_cast<int8_t>(p[4 + i]) * d;
        else
            for (int i = 0; i < kBlock / 2; ++i) {
                o[i] = static_cast<float>((p[4 + i] & 15) - 8) * d;
                o[i + kBlock / 2] = static_cast<float>((p[4 + i] >> 4) - 8) * d;
            }
    }
}

namespace {

// Rows split across threads, each thread streaming its own slice of the weights. Within a
// slice, 2 rows x 4 vectors at a time where possible, single dot products at the edges.
// Tile(r, t, out8) and Dot(r, t) compute for weight row r and input vector t.
template <class Tile, class Dot>
void over_rows(float* out, int rows, int n, const Tile& tile, const Dot& dot) {
    pool().parallel_for(rows, [&](int64_t begin, int64_t end) {
        float tl[8];
        int64_t r = begin;
        for (; n >= 4 && r + 2 <= end; r += 2) {
            int t = 0;
            for (; t + 4 <= n; t += 4) {
                tile(r, t, tl);
                for (int i = 0; i < 2; ++i)
                    for (int j = 0; j < 4; ++j) out[static_cast<size_t>(t + j) * rows + r + i] = tl[i * 4 + j];
            }
            for (; t < n; ++t)
                for (int i = 0; i < 2; ++i) out[static_cast<size_t>(t) * rows + r + i] = dot(r + i, t);
        }
        for (; r < end; ++r)
            for (int t = 0; t < n; ++t) out[static_cast<size_t>(t) * rows + r] = dot(r, t);
    }, 16);
}

}  // namespace

void matmul(float* out, const Weight& W, const float* X, int n) {
    const auto& ks = kernels::active();
    const int rows = W.rows, cols = W.cols;
    const size_t stride = row_bytes(W.type, cols);
    const auto* base = static_cast<const uint8_t*>(W.data);
    if (W.type == DType::F32) {
        const auto* Wf = static_cast<const float*>(W.data);
        over_rows(out, rows, n,
                  [&](int64_t r, int t, float* tl) {
                      ks.tile(Wf + static_cast<size_t>(r) * cols, X + static_cast<size_t>(t) * cols, cols, tl);
                  },
                  [&](int64_t r, int t) {
                      return ks.dot(Wf + static_cast<size_t>(r) * cols, X + static_cast<size_t>(t) * cols, cols);
                  });
        return;
    }
    // quantized weights: round the inputs to int8 blocks once, then integer dot products
    thread_local std::vector<int8_t> xq;
    thread_local std::vector<float> xd;
    const int blocks = cols / kBlock;
    xq.resize(static_cast<size_t>(n) * cols);
    xd.resize(static_cast<size_t>(n) * blocks);
    {
        int8_t* qp = xq.data();
        float* dp = xd.data();
        const auto quantize = ks.quantize;
        auto rows_of = [&](int64_t a, int64_t b) {
            for (int64_t t = a; t < b; ++t)
                quantize(X + static_cast<size_t>(t) * cols, cols, qp + static_cast<size_t>(t) * cols,
                         dp + static_cast<size_t>(t) * blocks);
        };
        if (n > 1) pool().parallel_for(n, rows_of);
        else rows_of(0, 1);
    }
    const int f = W.type == DType::Q8_0 ? kernels::Q8_0 : kernels::Q4_0;
    const auto qdot = ks.qdot[f];
    const auto qtile = ks.qtile[f];
    const int8_t* q = xq.data();
    const float* d = xd.data();
    over_rows(out, rows, n,
              [&](int64_t r, int t, float* tl) {
                  qtile(base + static_cast<size_t>(r) * stride, stride, q + static_cast<size_t>(t) * cols,
                        d + static_cast<size_t>(t) * blocks, cols, tl);
              },
              [&](int64_t r, int t) {
                  return qdot(base + static_cast<size_t>(r) * stride, q + static_cast<size_t>(t) * cols,
                              d + static_cast<size_t>(t) * blocks, cols);
              });
}

void rmsnorm(float* out, const float* x, const float* weight, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float scale = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
}

void rope(float* x, int n_heads, int head_dim, int pos, float theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        // the same frequencies as the reference, computed in double, then rounded
        const double inv = 1.0 / std::pow(static_cast<double>(theta), (2.0 * i) / head_dim);
        const double ang = pos * inv;
        const float c = static_cast<float>(std::cos(ang)), s = static_cast<float>(std::sin(ang));
        for (int h = 0; h < n_heads; ++h) {
            float* v = x + static_cast<size_t>(h) * head_dim;
            const float a = v[i], b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = b * c + a * s;
        }
    }
}

void softmax(float* x, int n) {
    const float mx = *std::max_element(x, x + n);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    for (int i = 0; i < n; ++i) x[i] /= sum;
}

void swiglu(float* out, const float* gate, const float* up, int n) {
    for (int i = 0; i < n; ++i) out[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
}

void add(float* x, const float* y, int n) {
    for (int i = 0; i < n; ++i) x[i] += y[i];
}

}  // namespace tw::ops
