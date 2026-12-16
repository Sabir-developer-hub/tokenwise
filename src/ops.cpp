#include "ops.h"

#include <algorithm>
#include <cmath>

namespace tw::ops {

void matvec(float* out, const float* W, const float* x, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* w = W + static_cast<size_t>(r) * cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += w[c] * x[c];
        out[r] = acc;
    }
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
