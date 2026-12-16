// Compiled with AVX2 + FMA enabled (see CMakeLists.txt); only called after the CPU check.
#include <immintrin.h>

#include "kernels.h"

namespace tw::kernels {

namespace {
float hsum(__m256 s) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    return _mm_cvtss_f32(h);
}
}  // namespace

void tile_avx2(const float* w, const float* x, int n, float* out) {
    // 8 accumulators (2 rows x 4 vectors); per 8 floats: 6 loads feed 8 multiply-adds
    const float *w0 = w, *w1 = w + n;
    const float *x0 = x, *x1 = x + n, *x2 = x + 2 * static_cast<size_t>(n), *x3 = x + 3 * static_cast<size_t>(n);
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 r0 = _mm256_loadu_ps(w0 + i), r1 = _mm256_loadu_ps(w1 + i);
        __m256 v = _mm256_loadu_ps(x0 + i);
        a00 = _mm256_fmadd_ps(r0, v, a00);
        a10 = _mm256_fmadd_ps(r1, v, a10);
        v = _mm256_loadu_ps(x1 + i);
        a01 = _mm256_fmadd_ps(r0, v, a01);
        a11 = _mm256_fmadd_ps(r1, v, a11);
        v = _mm256_loadu_ps(x2 + i);
        a02 = _mm256_fmadd_ps(r0, v, a02);
        a12 = _mm256_fmadd_ps(r1, v, a12);
        v = _mm256_loadu_ps(x3 + i);
        a03 = _mm256_fmadd_ps(r0, v, a03);
        a13 = _mm256_fmadd_ps(r1, v, a13);
    }
    float o[8] = {hsum(a00), hsum(a01), hsum(a02), hsum(a03), hsum(a10), hsum(a11), hsum(a12), hsum(a13)};
    for (; i < n; ++i)
        for (int t = 0; t < 4; ++t) {
            o[t] += w0[i] * x[static_cast<size_t>(t) * n + i];
            o[4 + t] += w1[i] * x[static_cast<size_t>(t) * n + i];
        }
    for (int k = 0; k < 8; ++k) out[k] = o[k];
}

float dot_avx2(const float* a, const float* b, int n) {
    // four accumulators of 8 floats: 32 products per iteration, and four FMA chains in
    // flight so the multiply-add latency is hidden
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float r = hsum(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}

}  // namespace tw::kernels
