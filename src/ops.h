// The math of a transformer step. Matrix products run on the thread pool with the SIMD
// kernel chosen for this CPU (kernels.h); the rest is cheap and stays plain.
#pragma once

#include <cstddef>

namespace tw::ops {

// out[rows] = W[rows, cols] @ x[cols], W row-major.
void matvec(float* out, const float* W, const float* x, int rows, int cols);

// out[n, rows] = X[n, cols] @ W[rows, cols]^T: the same weights applied to n vectors.
// Each weight row is read once and used for all n, which is what makes batched prompt
// processing faster than feeding tokens one by one.
void matmul(float* out, const float* W, const float* X, int n, int rows, int cols);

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
