#include "kernels.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(TW_HAVE_AVX2)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace tw::kernels {

void quantize_row(const float* x, int n, int8_t* q, float* d) {
    for (int b = 0; b < n / QK; ++b) {
        const float* xb = x + b * QK;
        float amax = 0;
        for (int i = 0; i < QK; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
        const float scale = amax / 127.0f;
        const float inv = scale != 0 ? 1.0f / scale : 0.0f;
        d[b] = scale;
        for (int i = 0; i < QK; ++i) {
            // round half to even, like numpy and the AVX2 rounding instruction
            const float v = std::nearbyint(xb[i] * inv);
            q[b * QK + i] = static_cast<int8_t>(v > 127 ? 127 : v < -127 ? -127 : v);
        }
    }
}

namespace {

float dot_f32(const float* a, const float* b, int n) {
    // eight independent sums: the compiler can keep them in one vector register, and the
    // additions don't wait on each other
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; ++k) acc[k] += a[i + k] * b[i + k];
    float s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

void tile_f32(const float* w, const float* x, int n, float* out) {
    for (int r = 0; r < 2; ++r)
        for (int t = 0; t < 4; ++t)
            out[r * 4 + t] = dot_f32(w + static_cast<size_t>(r) * n, x + static_cast<size_t>(t) * n, n);
}

// Integer sum of one weight block against 32 int8 activations.
int block_q8(const uint8_t* b, const int8_t* x) {
    const auto* q = reinterpret_cast<const int8_t*>(b + 4);
    int s = 0;
    for (int i = 0; i < QK; ++i) s += q[i] * x[i];
    return s;
}

int block_q4(const uint8_t* b, const int8_t* x) {
    const uint8_t* q = b + 4;
    int s = 0;
    for (int i = 0; i < QK / 2; ++i)
        s += ((q[i] & 15) - 8) * x[i] + ((q[i] >> 4) - 8) * x[i + QK / 2];
    return s;
}

template <int (*Block)(const uint8_t*, const int8_t*), int BlockBytes>
float qdot(const void* w, const int8_t* xq, const float* xd, int n) {
    const auto* b = static_cast<const uint8_t*>(w);
    float s = 0;
    for (int k = 0; k < n / QK; ++k, b += BlockBytes) {
        float d;
        std::memcpy(&d, b, 4);
        s += static_cast<float>(Block(b, xq + k * QK)) * (d * xd[k]);
    }
    return s;
}

template <QDotFn Dot>
void qtile(const void* w, size_t stride, const int8_t* xq, const float* xd, int n, float* out) {
    for (int r = 0; r < 2; ++r)
        for (int t = 0; t < 4; ++t)
            out[r * 4 + t] = Dot(static_cast<const uint8_t*>(w) + r * stride,
                                 xq + static_cast<size_t>(t) * n, xd + static_cast<size_t>(t) * (n / QK), n);
}

#if defined(TW_HAVE_AVX2)
bool cpu_has_avx2_fma() {
#if defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1, osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!(fma && osxsave && avx)) return false;
    if ((_xgetbv(0) & 6) != 6) return false;  // the OS saves the vector registers
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

Kernels choose() {
    const char* force = std::getenv("TOKENWISE_KERNEL");
    const bool scalar_only = force && std::strcmp(force, "scalar") == 0;
#if defined(TW_HAVE_AVX2)
    if (!scalar_only && cpu_has_avx2_fma()) return avx2_kernels();
#else
    (void)scalar_only;
#endif
    return scalar_kernels();
}

Kernels& current() {
    static Kernels k = choose();
    return k;
}

}  // namespace

Kernels scalar_kernels() {
    constexpr QDotFn q8 = qdot<block_q8, 4 + QK>, q4 = qdot<block_q4, 4 + QK / 2>;
    return {dot_f32, tile_f32, {q8, q4}, {qtile<q8>, qtile<q4>}, quantize_row, "scalar"};
}

const Kernels& active() { return current(); }

bool select(const char* name) {
    if (std::strcmp(name, "scalar") == 0) {
        current() = scalar_kernels();
        return true;
    }
#if defined(TW_HAVE_AVX2)
    if (std::strcmp(name, "avx2") == 0 && cpu_has_avx2_fma()) {
        current() = avx2_kernels();
        return true;
    }
#endif
    return false;
}

}  // namespace tw::kernels
