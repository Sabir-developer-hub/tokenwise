// AVX2 + FMA kernels. This file is compiled with AVX2 enabled (see CMakeLists.txt), and
// its functions are only called after the CPU check in kernels.cpp.
#include <immintrin.h>

#include <cstring>

#include "kernels.h"

namespace tw::kernels {

namespace {

float hsum(__m256 s) {
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    h = _mm_add_ss(h, _mm_shuffle_ps(h, h, 1));
    return _mm_cvtss_f32(h);
}

float hmax(__m256 s) {
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
    return _mm_cvtss_f32(h);
}

float dot_f32(const float* a, const float* b, int n) {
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

void tile_f32(const float* w0, const float* x, int n, float* out) {
    // 8 accumulators (2 rows x 4 vectors); per 8 floats: 6 loads feed 8 multiply-adds
    const size_t sn = static_cast<size_t>(n);
    const float* w1 = w0 + sn;
    const float *x0 = x, *x1 = x + sn, *x2 = x + 2 * sn, *x3 = x + 3 * sn;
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
            o[t] += w0[i] * x[t * sn + i];
            o[4 + t] += w1[i] * x[t * sn + i];
        }
    for (int k = 0; k < 8; ++k) out[k] = o[k];
}

// ---- quantized weights x int8 activations
//
// The integer product of 32 weights with 32 activations in 3 instructions:
// maddubs multiplies unsigned bytes by signed bytes and adds neighbours into int16, so
// it gets |w| and x carrying w's sign; madd with ones adds neighbouring int16s into int32.
// |w| <= 127 and |x| <= 127, so the int16 sums cannot overflow.

inline __m256 block_dot(__m256i w, __m256i x) {
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, _mm256_set1_epi16(1)));
}

inline float scale_of(const uint8_t* b) {
    float d;
    std::memcpy(&d, b, 4);
    return d;
}

struct Q8 {
    static constexpr int kBytes = 4 + QK;
    static __m256i weights(const uint8_t* b) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4));
    }
};

struct Q4 {
    static constexpr int kBytes = 4 + QK / 2;
    static __m256i weights(const uint8_t* b) {
        // low nibbles are values 0..15 of the block, high nibbles values 16..31
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 4));
        const __m128i mask = _mm_set1_epi8(15);
        const __m128i lo = _mm_and_si128(bytes, mask);
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
        const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        return _mm256_sub_epi8(w, _mm256_set1_epi8(8));
    }
};

template <class Q>
float qdot(const void* wp, const int8_t* xq, const float* xd, int n) {
    const auto* b = static_cast<const uint8_t*>(wp);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    const int blocks = n / QK;
    int k = 0;
    for (; k + 2 <= blocks; k += 2, b += 2 * Q::kBytes) {  // two chains in flight
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + k * QK));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + (k + 1) * QK));
        acc0 = _mm256_fmadd_ps(block_dot(Q::weights(b), x0), _mm256_set1_ps(scale_of(b) * xd[k]), acc0);
        acc1 = _mm256_fmadd_ps(block_dot(Q::weights(b + Q::kBytes), x1),
                               _mm256_set1_ps(scale_of(b + Q::kBytes) * xd[k + 1]), acc1);
    }
    if (k < blocks) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + k * QK));
        acc0 = _mm256_fmadd_ps(block_dot(Q::weights(b), x0), _mm256_set1_ps(scale_of(b) * xd[k]), acc0);
    }
    return hsum(_mm256_add_ps(acc0, acc1));
}

template <class Q>
void qtile(const void* wp, size_t stride, const int8_t* xq, const float* xd, int n, float* out) {
    // each weight block is unpacked once and used for all 4 vectors
    const auto* b0 = static_cast<const uint8_t*>(wp);
    const auto* b1 = b0 + stride;
    const size_t sn = static_cast<size_t>(n), sb = sn / QK;
    __m256 acc[2][4];
    for (auto& r : acc)
        for (auto& a : r) a = _mm256_setzero_ps();
    for (int k = 0; k < n / QK; ++k, b0 += Q::kBytes, b1 += Q::kBytes) {
        const __m256i w0 = Q::weights(b0), w1 = Q::weights(b1);
        const float d0 = scale_of(b0), d1 = scale_of(b1);
        for (int t = 0; t < 4; ++t) {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + t * sn + k * QK));
            const float dx = xd[t * sb + k];
            acc[0][t] = _mm256_fmadd_ps(block_dot(w0, x), _mm256_set1_ps(d0 * dx), acc[0][t]);
            acc[1][t] = _mm256_fmadd_ps(block_dot(w1, x), _mm256_set1_ps(d1 * dx), acc[1][t]);
        }
    }
    for (int r = 0; r < 2; ++r)
        for (int t = 0; t < 4; ++t) out[r * 4 + t] = hsum(acc[r][t]);
}

void quantize_avx2(const float* x, int n, int8_t* q, float* d) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < n / QK; ++b, x += QK, q += QK) {
        __m256 v[4], m = _mm256_setzero_ps();
        for (int k = 0; k < 4; ++k) {
            v[k] = _mm256_loadu_ps(x + 8 * k);
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v[k]));
        }
        const float amax = hmax(m);
        const float scale = amax / 127.0f;
        const float inv = scale != 0 ? 1.0f / scale : 0.0f;
        d[b] = scale;
        const __m256 vi = _mm256_set1_ps(inv), lim = _mm256_set1_ps(127.0f);
        __m256i i32[4];
        for (int k = 0; k < 4; ++k) {
            __m256 r = _mm256_round_ps(_mm256_mul_ps(v[k], vi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            r = _mm256_max_ps(_mm256_min_ps(r, lim), _mm256_sub_ps(_mm256_setzero_ps(), lim));
            i32[k] = _mm256_cvtps_epi32(r);
        }
        // pack 4 x 8 int32 into 32 int8, then undo the lane interleaving of the packs
        const __m256i p16a = _mm256_packs_epi32(i32[0], i32[1]), p16b = _mm256_packs_epi32(i32[2], i32[3]);
        __m256i p8 = _mm256_packs_epi16(p16a, p16b);
        p8 = _mm256_permutevar8x32_epi32(p8, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), p8);
    }
}

}  // namespace

Kernels avx2_kernels() {
    return {dot_f32, tile_f32, {qdot<Q8>, qdot<Q4>}, {qtile<Q8>, qtile<Q4>}, quantize_avx2, "avx2"};
}

}  // namespace tw::kernels
