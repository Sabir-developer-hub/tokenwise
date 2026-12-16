// Engine tests: the C++ forward pass must reproduce the NumPy reference
// (python/reference.py) on random models, position by position, and greedy decoding must
// pick the same tokens. Run with the fixture folder as the only argument.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "kernels.h"
#include "model.h"
#include "ops.h"
#include "sampler.h"
#include "threads.h"
#include "transformer.h"

namespace {

int failures = 0, checks = 0;

#define CHECK(cond)                                                                  \
    do {                                                                             \
        ++checks;                                                                    \
        if (!(cond)) {                                                               \
            ++failures;                                                              \
            std::fprintf(stderr, "  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                            \
    } while (0)

struct Expected {
    std::vector<int> tokens;
    int vocab = 0;
    std::vector<float> logits;  // [tokens][vocab]
    std::vector<int> generated;
};

Expected read_expected(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("missing " + path + " (run python/reference.py fixture)");
    uint32_t n, vocab, g;
    f.read(reinterpret_cast<char*>(&n), 4);
    f.read(reinterpret_cast<char*>(&vocab), 4);
    f.read(reinterpret_cast<char*>(&g), 4);
    Expected e;
    e.vocab = static_cast<int>(vocab);
    std::vector<uint32_t> t(n), gen(g);
    f.read(reinterpret_cast<char*>(t.data()), n * 4);
    e.logits.resize(static_cast<size_t>(n) * vocab);
    f.read(reinterpret_cast<char*>(e.logits.data()), e.logits.size() * 4);
    f.read(reinterpret_cast<char*>(gen.data()), g * 4);
    e.tokens.assign(t.begin(), t.end());
    e.generated.assign(gen.begin(), gen.end());
    return e;
}

void test_matches_reference(const std::string& dir, const std::string& name) {
    const tw::Model m = tw::Model::load(dir + "/" + name + ".tw");
    const Expected e = read_expected(dir + "/" + name + ".expected.bin");
    CHECK(m.config.vocab_size == e.vocab);
    tw::Transformer t(m);
    float worst = 0.0f;
    for (size_t p = 0; p < e.tokens.size(); ++p) {
        const float* logits = t.forward(e.tokens[p], static_cast<int>(p));
        const float* want = e.logits.data() + p * e.vocab;
        for (int i = 0; i < e.vocab; ++i) worst = std::fmax(worst, std::fabs(logits[i] - want[i]));
        CHECK(tw::Sampler::argmax(logits, e.vocab) == tw::Sampler::argmax(want, e.vocab));
    }
    std::printf("  %s: %zu positions, max |logit difference| = %.2e\n", name.c_str(),
                e.tokens.size(), worst);
    CHECK(worst < 1e-4f);

    // greedy generation from the first 4 tokens
    t.reset();
    const float* logits = nullptr;
    for (int p = 0; p < 4; ++p) logits = t.forward(e.tokens[p], p);
    std::vector<int> got;
    for (size_t i = 0; i < e.generated.size(); ++i) {
        int next = tw::Sampler::argmax(logits, e.vocab);
        got.push_back(next);
        logits = t.forward(next, t.position());
    }
    CHECK(got == e.generated);
}

void test_ops() {
    float x[4] = {1, 2, 3, 4}, w[4] = {1, 1, 1, 1}, out[4];
    tw::ops::rmsnorm(out, x, w, 4, 0.0f);
    const float rms = std::sqrt((1 + 4 + 9 + 16) / 4.0f);
    CHECK(std::fabs(out[3] - 4 / rms) < 1e-6f);

    float s[3] = {1, 2, 3};
    tw::ops::softmax(s, 3);
    CHECK(std::fabs(s[0] + s[1] + s[2] - 1) < 1e-6f && s[2] > s[1] && s[1] > s[0]);

    // RoPE at position 0 is the identity, and it keeps each pair's length
    float r[4] = {1, 2, 3, 4};
    tw::ops::rope(r, 1, 4, 0, 10000.0f);
    CHECK(r[0] == 1 && r[1] == 2 && r[2] == 3 && r[3] == 4);
    tw::ops::rope(r, 1, 4, 7, 10000.0f);
    CHECK(std::fabs(r[0] * r[0] + r[2] * r[2] - 10) < 1e-4f);

    float W[6] = {1, 2, 3, 4, 5, 6}, v[3] = {1, 0, -1}, mv[2];
    tw::ops::matvec(mv, W, v, 2, 3);
    CHECK(mv[0] == -2 && mv[1] == -2);
}

void test_sampler() {
    std::vector<float> logits = {0.1f, 3.0f, 0.2f, 2.9f};
    CHECK(tw::Sampler::argmax(logits.data(), 4) == 1);
    tw::Sampler greedy;
    CHECK(greedy.sample(logits.data(), 4) == 1);

    // seeded sampling repeats exactly; top-p 0.5 keeps only the two likely tokens
    tw::Sampler a({1.0f, 0.5f, 7}), b({1.0f, 0.5f, 7});
    int counts[4] = {0, 0, 0, 0};
    for (int i = 0; i < 2000; ++i) {
        int x = a.sample(logits.data(), 4);
        CHECK(x == b.sample(logits.data(), 4));
        counts[x]++;
    }
    CHECK(counts[0] == 0 && counts[2] == 0 && counts[1] > 800 && counts[3] > 800);
}

void test_kernels() {
    // every kernel agrees with plain double-precision sums, at lengths that exercise the tails
    std::vector<float> a(300), b(300);
    for (int i = 0; i < 300; ++i) {
        a[i] = std::sin(i * 0.37f);
        b[i] = std::cos(i * 0.11f) * 0.5f;
    }
    for (const char* name : {"scalar", "avx2"}) {
        if (!tw::kernels::select(name)) continue;
        for (int n : {0, 1, 7, 8, 31, 32, 33, 64, 299, 300}) {
            double want = 0;
            for (int i = 0; i < n; ++i) want += static_cast<double>(a[i]) * b[i];
            CHECK(std::fabs(tw::kernels::active().dot(a.data(), b.data(), n) - want) < 1e-4);
        }
        // the 2 x 4 tile equals eight separate dot products (rows of a, vectors of b)
        for (int n : {1, 8, 13, 64}) {
            float tile[8];
            tw::kernels::active().tile(a.data(), b.data(), n, tile);
            for (int r = 0; r < 2; ++r)
                for (int t = 0; t < 4; ++t) {
                    double want = 0;
                    for (int i = 0; i < n; ++i) want += static_cast<double>(a[r * n + i]) * b[t * n + i];
                    CHECK(std::fabs(tile[r * 4 + t] - want) < 1e-4);
                }
        }
    }
}

// Batched prompt processing must give what feeding one token at a time gives, also when
// the prompt is longer than one batch, and threads must not change a single bit.
void test_batch_and_threads(const std::string& dir) {
    const tw::Model m = tw::Model::load(dir + "/tiny.tw");
    const int vocab = m.config.vocab_size, n = 150;  // more than two batches of 64
    std::vector<int> tokens(n);
    for (int i = 0; i < n; ++i) tokens[i] = (i * 37 + 11) % vocab;

    auto run = [&](bool batched, int threads) {
        tw::set_threads(threads);
        tw::Transformer t(m);
        const float* l = nullptr;
        if (batched) l = t.forward_batch(tokens.data(), n);
        else
            for (int i = 0; i < n; ++i) l = t.forward(tokens[i], i);
        std::vector<float> out(l, l + vocab);
        // and one more decoding step on top of the cache
        l = t.forward(5, n);
        out.insert(out.end(), l, l + vocab);
        return out;
    };
    const auto one = run(false, 1);
    const auto batched = run(true, 1);
    float worst = 0;
    for (size_t i = 0; i < one.size(); ++i) worst = std::fmax(worst, std::fabs(one[i] - batched[i]));
    std::printf("  batched vs one at a time (150 tokens): max |logit difference| = %.2e\n", worst);
    CHECK(worst < 1e-5f);
    CHECK(run(true, 4) == batched);   // bit for bit
    CHECK(run(false, 3) == one);
    tw::set_threads(tw::default_threads());
}

void test_errors(const std::string& dir) {
    auto throws = [](std::function<void()> f) {
        try {
            f();
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    CHECK(throws([] { tw::Model::load("no-such-file.tw"); }));
    CHECK(throws([&] { tw::Model::load(dir + "/tiny.expected.bin"); }));  // not a model
    const tw::Model m = tw::Model::load(dir + "/tiny.tw");
    tw::Transformer t(m);
    CHECK(throws([&] { t.forward(m.config.vocab_size, 0); }));  // token out of range
    CHECK(throws([&] { t.forward(1, 3); }));                    // skipped positions
    for (int p = 0; p < m.config.max_seq_len; ++p) t.forward(1, p);
    CHECK(throws([&] { t.forward(1, m.config.max_seq_len); }));  // past the context
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_engine FIXTURE_DIR\n");
        return 2;
    }
    const std::string dir = argv[1];
    try {
        std::printf("ops\n");
        test_ops();
        std::printf("sampler\n");
        test_sampler();
        std::printf("kernels\n");
        test_kernels();
        for (const char* k : {"scalar", "avx2"}) {
            if (!tw::kernels::select(k)) continue;
            std::printf("forward pass against the NumPy reference (%s kernel)\n", k);
            test_matches_reference(dir, "tiny");
            test_matches_reference(dir, "tied");
        }
        std::printf("batching and threads\n");
        test_batch_and_threads(dir);
        std::printf("errors\n");
        test_errors(dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
