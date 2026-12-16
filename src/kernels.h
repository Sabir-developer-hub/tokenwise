// The innermost loop of the engine: dot products of a weight row with an activation
// vector. Decoding is limited by how fast weights stream from memory, so the kernel's job
// is to keep up with memory: wide SIMD loads, fused multiply-adds, several accumulators.
//
// The best kernel for the CPU is chosen at startup (AVX2 + FMA on x86-64 when the CPU
// and OS support it, else portable C++). TOKENWISE_KERNEL=scalar forces the fallback.
#pragma once

namespace tw::kernels {

using DotFn = float (*)(const float* a, const float* b, int n);
// A 2 x 4 tile of dot products: weight rows w and w + n against activation vectors x,
// x + n, x + 2n, x + 3n. out[r * 4 + t] = dot(row r, vector t). Each loaded value is used
// several times, which is what makes batched prompt processing compute-bound instead of
// load-bound.
using TileFn = void (*)(const float* w, const float* x, int n, float* out);

float dot_scalar(const float* a, const float* b, int n);
void tile_scalar(const float* w, const float* x, int n, float* out);
#if defined(TW_HAVE_AVX2)
float dot_avx2(const float* a, const float* b, int n);
void tile_avx2(const float* w, const float* x, int n, float* out);
#endif

struct Kernels {
    DotFn dot;
    TileFn tile;
    const char* name;
};

const Kernels& active();
// For tests and benchmarks: "scalar" or "avx2". Returns false if not available here.
bool select(const char* name);

}  // namespace tw::kernels
