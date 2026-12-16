// The innermost loops of the engine: a weight row times an activation vector, for each
// weight format.
//
// float32 weights: float dot products with fused multiply-adds.
// Q8_0 / Q4_0 weights: the activations are rounded to int8 too (blocks of 32, one scale
// each, see quantize_row), and each block's dot product is an exact integer sum, scaled
// once at the end. Expanding every weight to float instead costs about four times the
// arithmetic, which on a laptop CPU made quantized models slower than float32 despite
// reading 3.5-6x less memory (see evals/quantization.md).
//
// The best kernels for the CPU are chosen at startup (AVX2 + FMA on x86-64 when the CPU
// and OS support it, else portable C++). TOKENWISE_KERNEL=scalar forces the fallback.
#pragma once

#include <cstddef>
#include <cstdint>

namespace tw::kernels {

constexpr int QK = 32;  // values per quantization block

// Plain float vectors (attention scores).
using DotFn = float (*)(const float* a, const float* b, int n);
// A 2 x 4 tile of float32 rows: rows w and w + n against vectors x, x + n, x + 2n, x + 3n;
// out[r * 4 + t] = row r . vector t. Each loaded value is used several times, which is
// what makes batched prompt processing compute-bound instead of load-bound.
using TileFn = void (*)(const float* w, const float* x, int n, float* out);
// One quantized weight row times quantized activations (xq: n int8 values, xd: n / 32
// block scales).
using QDotFn = float (*)(const void* w, const int8_t* xq, const float* xd, int n);
// A 2 x 4 tile of quantized rows (w and w + row_stride bytes) against 4 quantized vectors
// (xq + t * n, xd + t * n / 32).
using QTileFn = void (*)(const void* w, size_t row_stride, const int8_t* xq, const float* xd,
                         int n, float* out);
// Round n floats (n a multiple of 32) to int8 blocks: d = max|x| / 127, q = round(x / d),
// rounding half to even.
using QuantizeFn = void (*)(const float* x, int n, int8_t* q, float* d);

enum QFormat { Q8_0 = 0, Q4_0 = 1, kQFormats = 2 };

struct Kernels {
    DotFn dot;
    TileFn tile;
    QDotFn qdot[kQFormats];
    QTileFn qtile[kQFormats];
    QuantizeFn quantize;
    const char* name;
};

// The portable version of Kernels::quantize (every version gives identical results).
void quantize_row(const float* x, int n, int8_t* q, float* d);

const Kernels& active();
// For tests and benchmarks: "scalar" or "avx2". Returns false if not available here.
bool select(const char* name);

Kernels scalar_kernels();
#if defined(TW_HAVE_AVX2)
Kernels avx2_kernels();
#endif

}  // namespace tw::kernels
