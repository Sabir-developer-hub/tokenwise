#include "kernels.h"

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

float dot_scalar(const float* a, const float* b, int n) {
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

void tile_scalar(const float* w, const float* x, int n, float* out) {
    for (int r = 0; r < 2; ++r)
        for (int t = 0; t < 4; ++t) out[r * 4 + t] = dot_scalar(w + static_cast<size_t>(r) * n, x + static_cast<size_t>(t) * n, n);
}

namespace {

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
    if (!scalar_only && cpu_has_avx2_fma()) return {dot_avx2, tile_avx2, "avx2"};
#else
    (void)scalar_only;
#endif
    return {dot_scalar, tile_scalar, "scalar"};
}

Kernels& current() {
    static Kernels k = choose();
    return k;
}

}  // namespace

const Kernels& active() { return current(); }

bool select(const char* name) {
    if (std::strcmp(name, "scalar") == 0) {
        current() = {dot_scalar, tile_scalar, "scalar"};
        return true;
    }
#if defined(TW_HAVE_AVX2)
    if (std::strcmp(name, "avx2") == 0 && cpu_has_avx2_fma()) {
        current() = {dot_avx2, tile_avx2, "avx2"};
        return true;
    }
#endif
    return false;
}

}  // namespace tw::kernels
