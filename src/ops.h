// The math of a transformer step. Plain loops for now: correctness first, then speed
// (milestone 3 replaces matvec with threaded SIMD kernels behind the same signature).
#pragma once

#include <cstddef>

namespace tw::ops {

// out[rows] = W[rows, cols] @ x[cols], W row-major.
void matvec(float* out, const float* W, const float* x, int rows, int cols);

// out = x / sqrt(mean(x^2) + eps) * weight
void rmsnorm(float* out, const float* x, const float* weight, int n, float eps);

// In-place rotary position embedding on `n_heads` heads of `head_dim`, Hugging Face's
// rotate-half layout: element i pairs with i + head_dim/2.
void rope(float* x, int n_heads, int head_dim, int pos, float theta);

// In-place softmax over x[0..n).
void softmax(float* x, int n);

// out[i] = silu(gate[i]) * up[i]
void swiglu(float* out, const float* gate, const float* up, int n);

// x[i] += y[i]
void add(float* x, const float* y, int n);

}  // namespace tw::ops
