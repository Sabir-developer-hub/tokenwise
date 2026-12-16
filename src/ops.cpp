#include "ops.h"

#include "kernels.h"
#include "threads.h"

#include <algorithm>
#include <cmath>

namespace tw::ops {

void matvec(float* out, const float* W, const float* x, int rows, int cols) {
    matmul(out, W, x, 1, rows, cols);
}

void matmul(float* out, const float* W, const float* X, int n, int rows, int cols) {
    const auto& k = kernels::active();
    // split by rows: each thread streams its own slice of the weights. Within a slice,
    // 2 rows x 4 vectors at a time where possible, single dot products for the edges.
    pool().parallel_for(rows, [&](int64_t begin, int64_t end) {
        float tile[8];
        int64_t r = begin;
        for (; n >= 4 && r + 2 <= end; r += 2) {
            const float* w = W + static_cast<size_t>(r) * cols;
            int t = 0;
            for (; t + 4 <= n; t += 4) {
                k.tile(w, X + static_cast<size_t>(t) * cols, cols, tile);
                for (int i = 0; i < 2; ++i)
                    for (int j = 0; j < 4; ++j) out[static_cast<size_t>(t + j) * rows + r + i] = tile[i * 4 + j];
            }
            for (; t < n; ++t)
                for (int i = 0; i < 2; ++i)
                    out[static_cast<size_t>(t) * rows + r + i] =
                        k.dot(w + static_cast<size_t>(i) * cols, X + static_cast<size_t>(t) * cols, cols);
        }
        for (; r < end; ++r) {
            const float* w = W + static_cast<size_t>(r) * cols;
            for (int t = 0; t < n; ++t)
                out[static_cast<size_t>(t) * rows + r] = k.dot(w, X + static_cast<size_t>(t) * cols, cols);
        }
    }, 16);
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
