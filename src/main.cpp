// tokenwise command line.
//
//   tokenwise info MODEL.tw
//   tokenwise generate MODEL.tw --tokens 1,2,3 [--steps 32] [--temp 0.8] [--top-p 0.9] [--seed 1]
//
// Until the tokenizer lands (milestone 2), prompts and outputs are token ids.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "model.h"
#include "sampler.h"
#include "transformer.h"

namespace {

int usage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  tokenwise info MODEL.tw\n"
                 "  tokenwise generate MODEL.tw --tokens 1,2,3 [--steps N] [--temp T] "
                 "[--top-p P] [--seed S]\n");
    return 2;
}

std::vector<int> parse_tokens(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) out.push_back(std::stoi(item));
    return out;
}

int info(const tw::Model& m) {
    const auto& c = m.config;
    std::printf("parameters    %zu\n", m.parameters());
    std::printf("file size     %.1f MB\n", m.bytes() / 1e6);
    std::printf("dim           %d (head_dim %d)\n", c.dim, c.head_dim());
    std::printf("hidden_dim    %d\n", c.hidden_dim);
    std::printf("layers        %d\n", c.n_layers);
    std::printf("heads         %d query, %d key/value\n", c.n_heads, c.n_kv_heads);
    std::printf("vocab         %d\n", c.vocab_size);
    std::printf("context       %d\n", c.max_seq_len);
    std::printf("rope_theta    %g\n", c.rope_theta);
    std::printf("tied output   %s\n", c.tied_embeddings ? "yes" : "no");
    return 0;
}

int generate(const tw::Model& m, const std::vector<int>& prompt, int steps,
             tw::SamplerOptions opts) {
    if (prompt.empty()) {
        std::fprintf(stderr, "error: give at least one prompt token\n");
        return 2;
    }
    tw::Transformer t(m);
    tw::Sampler sampler(opts);
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    const float* logits = nullptr;
    for (size_t i = 0; i < prompt.size(); ++i) logits = t.forward(prompt[i], static_cast<int>(i));
    const auto t1 = clock::now();
    int generated = 0;
    for (; generated < steps && t.position() < m.config.max_seq_len; ++generated) {
        int next = sampler.sample(logits, m.config.vocab_size);
        std::printf("%s%d", generated ? "," : "", next);
        std::fflush(stdout);
        if (t.position() < m.config.max_seq_len) logits = t.forward(next, t.position());
    }
    const auto t2 = clock::now();
    std::printf("\n");
    const double prefill = std::chrono::duration<double>(t1 - t0).count();
    const double decode = std::chrono::duration<double>(t2 - t1).count();
    std::fprintf(stderr, "prompt: %zu tokens in %.3fs (%.1f tok/s) | generated: %d tokens in %.3fs (%.1f tok/s)\n",
                 prompt.size(), prefill, prompt.size() / prefill, generated, decode,
                 generated / decode);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string cmd = argv[1], path = argv[2];
    std::vector<int> tokens;
    int steps = 32;
    tw::SamplerOptions opts;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
            return argv[++i];
        };
        try {
            if (a == "--tokens") tokens = parse_tokens(value());
            else if (a == "--steps") steps = std::stoi(value());
            else if (a == "--temp") opts.temperature = std::stof(value());
            else if (a == "--top-p") opts.top_p = std::stof(value());
            else if (a == "--seed") opts.seed = std::stoull(value());
            else return usage();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
            return 2;
        }
    }
    try {
        const tw::Model m = tw::Model::load(path);
        if (cmd == "info") return info(m);
        if (cmd == "generate") return generate(m, tokens, steps, opts);
        return usage();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
