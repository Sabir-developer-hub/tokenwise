// tokenwise command line.
//
//   tokenwise info MODEL.tw
//   tokenwise generate MODEL.tw --prompt "Once upon a time" [--chat] [options]
//   tokenwise chat MODEL.tw [options]
//   tokenwise tokenize MODEL.tw --text "Hello"
//   tokenwise logits MODEL.tw --tokens 1,2,3 --out logits.bin   (for checking against HF)
//   tokenwise bench MODEL.tw [--prompt-len N] [--steps N] [--no-batch]
//   tokenwise perplexity MODEL.tw --file TEXT [--window N] [--max-tokens N]
//   tokenwise serve MODEL.tw [--host H] [--port P] [--name ID] [--max-queue N]
//       OpenAI-compatible API; set TOKENWISE_API_KEY to require that key.
//
// options: --steps N  --temp T  --top-p P  --seed S  --ctx N  --system TEXT  --tokens IDS
//          --threads N

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include "http.h"
#include "model.h"
#include "server.h"
#include "sampler.h"
#include "kernels.h"
#include "threads.h"
#include "tokenizer.h"
#include "transformer.h"

namespace {

using clock_type = std::chrono::steady_clock;

struct Args {
    std::string cmd, path, prompt, text, system, out, file, host = "127.0.0.1", name;
    std::vector<int> tokens;
    bool chat = false, has_system = false, no_batch = false;
    int steps = 256, ctx = 0, threads = 0, prompt_len = 128, window = 512, max_tokens = 0;
    int port = 8080, max_queue = 8;
    tw::SamplerOptions sampling;
};

int usage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  tokenwise info MODEL.tw\n"
                 "  tokenwise generate MODEL.tw (--prompt TEXT | --tokens IDS) [--chat] [options]\n"
                 "  tokenwise chat MODEL.tw [options]\n"
                 "  tokenwise tokenize MODEL.tw --text TEXT\n"
                 "  tokenwise logits MODEL.tw --tokens IDS --out FILE\n"
                 "  tokenwise serve MODEL.tw [--host H] [--port P] [--name ID] [--max-queue N] [--ctx N]\n"
                 "  tokenwise bench MODEL.tw [--prompt-len N] [--steps N] [--no-batch]\n"
                 "  tokenwise perplexity MODEL.tw --file TEXT [--window N] [--max-tokens N]\n"
                 "options: --steps N  --temp T  --top-p P  --seed S  --ctx N  --system TEXT\n"
                 "         --threads N (default: %d here)\n", tw::default_threads());
    return 2;
}

std::vector<int> parse_tokens(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) out.push_back(std::stoi(item));
    return out;
}

std::optional<tw::Tokenizer> load_tokenizer(const tw::Model& m) {
    if (!m.has("tokenizer")) return std::nullopt;
    const tw::Tensor& t = m.tensor("tokenizer");
    return tw::Tokenizer::from_blob(static_cast<const uint8_t*>(t.data), t.nbytes());
}

const tw::Tokenizer& need_tokenizer(const std::optional<tw::Tokenizer>& tok) {
    if (!tok) throw std::runtime_error("this model file has no tokenizer; use --tokens");
    return *tok;
}

// One line of user input, as UTF-8 (the Windows console needs the wide-character API).
bool read_line(std::string& line) {
#ifdef _WIN32
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (GetConsoleMode(in, &mode)) {
        std::wstring w;
        wchar_t buf[512];
        DWORD n = 0;
        for (;;) {
            if (!ReadConsoleW(in, buf, 512, &n, nullptr) || n == 0) return !w.empty();
            w.append(buf, n);
            if (w.back() == L'\n') break;
        }
        while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r')) w.pop_back();
        if (w.size() == 1 && w[0] == 26) return false;  // Ctrl+Z
        const int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                                            nullptr, 0, nullptr, nullptr);
        line.assign(len, '\0');
        WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), line.data(), len,
                            nullptr, nullptr);
        return true;
    }
#endif
    if (!std::getline(std::cin, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return true;
}

int info(const tw::Model& m, const std::optional<tw::Tokenizer>& tok) {
    const auto& c = m.config;
    std::printf("parameters    %.1fM\n", m.parameters() / 1e6);
    std::printf("file size     %.1f MB\n", m.bytes() / 1e6);
    std::printf("dim           %d (head_dim %d)\n", c.dim, c.head_dim());
    std::printf("hidden_dim    %d\n", c.hidden_dim);
    std::printf("layers        %d\n", c.n_layers);
    std::printf("heads         %d query, %d key/value\n", c.n_heads, c.n_kv_heads);
    std::printf("vocab         %d\n", c.vocab_size);
    std::printf("context       %d\n", c.max_seq_len);
    std::printf("rope_theta    %g\n", c.rope_theta);
    std::printf("tied output   %s\n", c.tied_embeddings ? "yes" : "no");
    std::printf("weights       %s\n", m.formats().c_str());
    std::printf("tokenizer     %s\n",
                tok ? (tok->has_chat() ? "byte-level BPE, chat format" : "byte-level BPE") : "none");
    return 0;
}

struct Timing {
    size_t prompt_tokens = 0, generated = 0;
    double prefill = 0, decode = 0;
    void print() const {
        std::fprintf(stderr, "\n[prompt %zu tokens, %.1f tok/s | generated %zu tokens, %.1f tok/s]\n",
                     prompt_tokens, prompt_tokens / (prefill > 0 ? prefill : 1e-9), generated,
                     generated / (decode > 0 ? decode : 1e-9));
    }
};

// Feed `prompt` after whatever the transformer already holds, then sample until a stop
// token, the step limit or the end of the context, printing as it goes.
void run(tw::Transformer& t, tw::Sampler& sampler, const std::vector<int>& prompt, int steps,
         const tw::Tokenizer* tok, Timing& timing) {
    const int vocab = t.model().config.vocab_size;
    if (t.position() + static_cast<int>(prompt.size()) >= t.context())
        throw std::length_error("the prompt does not fit in the context (raise --ctx)");
    const auto t0 = clock_type::now();
    const float* logits = t.forward_batch(prompt.data(), static_cast<int>(prompt.size()));
    const auto t1 = clock_type::now();
    std::optional<tw::StreamDecoder> sd;
    if (tok) sd.emplace(*tok);
    int generated = 0;
    while (generated < steps) {
        const int next = sampler.sample(logits, vocab);
        if (tok && tok->is_stop(next)) break;
        ++generated;
        if (sd) std::fputs(sd->push(next).c_str(), stdout);
        else std::printf("%s%d", generated > 1 ? "," : "", next);
        std::fflush(stdout);
        if (t.position() >= t.context()) break;
        logits = t.forward(next, t.position());
    }
    if (sd) std::fputs(sd->flush().c_str(), stdout);
    const auto t2 = clock_type::now();
    timing.prompt_tokens += prompt.size();
    timing.generated += generated;
    timing.prefill += std::chrono::duration<double>(t1 - t0).count();
    timing.decode += std::chrono::duration<double>(t2 - t1).count();
}

int generate(const tw::Model& m, const std::optional<tw::Tokenizer>& tok, const Args& a) {
    std::vector<int> prompt = a.tokens;
    const tw::Tokenizer* text_tok = nullptr;
    if (!a.prompt.empty()) {
        text_tok = &need_tokenizer(tok);
        if (a.chat) {
            std::vector<tw::ChatMessage> msgs;
            if (a.has_system) msgs.push_back({"system", a.system});
            msgs.push_back({"user", a.prompt});
            prompt = text_tok->chat_prompt(msgs);
        } else {
            prompt = text_tok->encode(a.prompt, false);
            if (text_tok->bos() >= 0) prompt.insert(prompt.begin(), text_tok->bos());
            std::fputs(a.prompt.c_str(), stdout);
        }
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "error: give --prompt or --tokens\n");
        return 2;
    }
    tw::Transformer t(m, a.ctx);
    tw::Sampler sampler(a.sampling);
    Timing timing;
    run(t, sampler, prompt, a.steps, text_tok, timing);
    std::printf("\n");
    timing.print();
    return 0;
}

int chat(const tw::Model& m, const std::optional<tw::Tokenizer>& tok, const Args& a) {
    const auto& tk = need_tokenizer(tok);
    if (!tk.has_chat()) throw std::runtime_error("this model has no chat format");
    tw::Transformer t(m, a.ctx);
    tw::Sampler sampler(a.sampling);
#ifdef _WIN32
    const char* quit = "Ctrl+Z then Enter";
#else
    const char* quit = "Ctrl+D";
#endif
    std::fprintf(stderr, "chat with a %.0fM-parameter model, context %d tokens. /reset starts over, %s quits.\n",
                 m.parameters() / 1e6, t.context(), quit);
    std::string line;
    for (;;) {
        std::fprintf(stderr, "\n> ");
        if (!read_line(line)) break;
        if (line == "/reset") {
            t.reset();
            std::fprintf(stderr, "(new conversation)\n");
            continue;
        }
        if (line.empty()) continue;
        // the cache keeps the conversation, so each turn only feeds the new message
        const bool continuing = t.position() > 0;
        std::vector<tw::ChatMessage> msgs;
        if (!continuing && a.has_system) msgs.push_back({"system", a.system});
        msgs.push_back({"user", line});
        try {
            Timing timing;
            run(t, sampler, tk.chat_prompt(msgs, true, continuing), a.steps, &tk, timing);
            for (int id : tk.end_of_turn())
                if (t.position() < t.context()) t.forward(id, t.position());
            timing.print();
        } catch (const std::length_error&) {
            std::fprintf(stderr, "\n(the context is full: /reset to start over)\n");
        }
    }
    return 0;
}

int tokenize(const std::optional<tw::Tokenizer>& tok, const Args& a) {
    const auto ids = need_tokenizer(tok).encode(a.text);
    for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
    std::printf("\n");
    return 0;
}

// Logits at every position of --tokens, float32 [tokens][vocab], for comparing with
// another implementation (python/check_hf.py).
int logits(const tw::Model& m, const Args& a) {
    if (a.tokens.empty() || a.out.empty()) return usage();
    tw::Transformer t(m, static_cast<int>(a.tokens.size()) + 1);
    std::ofstream f(a.out, std::ios::binary);
    for (int id : a.tokens) {
        const float* l = t.forward(id, t.position());
        f.write(reinterpret_cast<const char*>(l),
                static_cast<std::streamsize>(m.config.vocab_size * sizeof(float)));
    }
    return f ? 0 : 1;
}

// Speed on synthetic tokens: prompt processing and generation, separately.
int bench(const tw::Model& m, const Args& a, double load_ms) {
    const int vocab = m.config.vocab_size, n = a.prompt_len;
    std::vector<int> prompt(n);
    uint64_t r = 12345;
    for (auto& id : prompt) {  // fixed pseudo-random tokens, the same every run
        r = r * 6364136223846793005ULL + 1442695040888963407ULL;
        id = static_cast<int>((r >> 33) % static_cast<uint64_t>(vocab));
    }
    tw::Transformer t(m, n + a.steps + 1);
    const auto t0 = clock_type::now();
    const float* logits = nullptr;
    if (a.no_batch)
        for (int id : prompt) logits = t.forward(id, t.position());
    else logits = t.forward_batch(prompt.data(), n);
    const auto t1 = clock_type::now();
    for (int i = 0; i < a.steps; ++i) logits = t.forward(tw::Sampler::argmax(logits, vocab), t.position());
    const auto t2 = clock_type::now();
    const double pre = std::chrono::duration<double>(t1 - t0).count();
    const double dec = std::chrono::duration<double>(t2 - t1).count();
    std::printf("kernel=%s threads=%d batch=%s load_ms=%.1f prompt=%d prefill_tok_s=%.2f "
                "steps=%d decode_tok_s=%.2f\n",
                tw::kernels::active().name, tw::pool().size(), a.no_batch ? "no" : "yes", load_ms,
                n, n / pre, a.steps, a.steps / dec);
    return 0;
}

// How surprised the model is by a text: exp(mean negative log-likelihood of each token
// given the ones before it). Lower is better; it is the standard way to measure what
// quantization costs. The text is scored in independent windows of --window tokens.
int perplexity(const tw::Model& m, const std::optional<tw::Tokenizer>& tok, const Args& a) {
    if (a.file.empty()) return usage();
    std::ifstream f(a.file, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + a.file);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<int> ids = need_tokenizer(tok).encode(text, false);
    if (a.max_tokens > 0 && static_cast<int>(ids.size()) > a.max_tokens) ids.resize(a.max_tokens);
    const int vocab = m.config.vocab_size, window = a.window;
    tw::Transformer t(m, window);
    std::vector<float> logits(static_cast<size_t>(window) * vocab);
    double nll = 0;
    size_t scored = 0;
    const auto t0 = clock_type::now();
    for (size_t start = 0; start + 1 < ids.size(); start += window) {
        const int len = static_cast<int>(std::min<size_t>(window, ids.size() - start));
        if (len < 2) break;
        t.reset();
        t.forward_batch(ids.data() + start, len, logits.data());
        for (int i = 0; i + 1 < len; ++i) {
            const float* l = logits.data() + static_cast<size_t>(i) * vocab;
            const float mx = *std::max_element(l, l + vocab);
            double sum = 0;
            for (int v = 0; v < vocab; ++v) sum += std::exp(static_cast<double>(l[v] - mx));
            nll += std::log(sum) + mx - l[ids[start + i + 1]];
            ++scored;
        }
    }
    const double secs = std::chrono::duration<double>(clock_type::now() - t0).count();
    std::printf("perplexity=%.4f tokens=%zu window=%d formats=%s seconds=%.1f\n",
                std::exp(nll / static_cast<double>(scored)), scored, window, m.formats().c_str(), secs);
    return 0;
}

int serve(const tw::Model& m, const std::optional<tw::Tokenizer>& tok, const Args& a) {
    const auto& tk = need_tokenizer(tok);
    tw::api::Engine engine(m, tk, a.ctx);
    tw::api::Options opts;
    if (!a.name.empty()) {
        opts.model_id = a.name;
    } else {  // the file name without its folder and extension
        std::string id = a.path.substr(a.path.find_last_of("/\\") + 1);
        if (const size_t dot = id.rfind('.'); dot != std::string::npos && dot > 0) id.resize(dot);
        opts.model_id = id;
    }
    opts.max_queue = a.max_queue;
    if (const char* key = std::getenv("TOKENWISE_API_KEY")) opts.api_key = key;
    tw::http::Options ho;
    ho.host = a.host;
    ho.port = a.port;
    tw::http::Server server(ho, tw::api::make_handler(engine, opts));
    server.listen();
    std::fprintf(stderr, "tokenwise: serving %s (%.0fM parameters, %s, context %d, %d threads)%s\n",
                 opts.model_id.c_str(), m.parameters() / 1e6, m.formats().c_str(), engine.context(),
                 tw::pool().size(), opts.api_key.empty() ? "" : ", API key required");
    std::fprintf(stderr, "listening on http://%s:%d/v1\n", a.host.c_str(), server.port());
    std::fflush(stderr);
    server.run();
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    if (argc < 3) return usage();
    Args a;
    a.cmd = argv[1];
    a.path = argv[2];
    for (int i = 3; i < argc; ++i) {
        const std::string s = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(s + " needs a value");
            return argv[++i];
        };
        try {
            if (s == "--tokens") a.tokens = parse_tokens(value());
            else if (s == "--prompt") a.prompt = value();
            else if (s == "--text") a.text = value();
            else if (s == "--out") a.out = value();
            else if (s == "--system") {
                a.system = value();
                a.has_system = true;
            } else if (s == "--chat") a.chat = true;
            else if (s == "--steps") a.steps = std::stoi(value());
            else if (s == "--ctx") a.ctx = std::stoi(value());
            else if (s == "--threads") a.threads = std::stoi(value());
            else if (s == "--prompt-len") a.prompt_len = std::stoi(value());
            else if (s == "--no-batch") a.no_batch = true;
            else if (s == "--file") a.file = value();
            else if (s == "--window") a.window = std::stoi(value());
            else if (s == "--max-tokens") a.max_tokens = std::stoi(value());
            else if (s == "--host") a.host = value();
            else if (s == "--port") a.port = std::stoi(value());
            else if (s == "--name") a.name = value();
            else if (s == "--max-queue") a.max_queue = std::stoi(value());
            else if (s == "--temp") a.sampling.temperature = std::stof(value());
            else if (s == "--top-p") a.sampling.top_p = std::stof(value());
            else if (s == "--seed") a.sampling.seed = std::stoull(value());
            else return usage();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "error: %s\n", e.what());
            return 2;
        }
    }
    try {
        if (a.threads > 0) tw::set_threads(a.threads);
        const auto t0 = clock_type::now();
        const tw::Model m = tw::Model::load(a.path);
        const double load_ms = std::chrono::duration<double, std::milli>(clock_type::now() - t0).count();
        const auto tok = load_tokenizer(m);
        if (a.cmd == "bench") return bench(m, a, load_ms);
        if (a.cmd == "info") return info(m, tok);
        if (a.cmd == "generate") return generate(m, tok, a);
        if (a.cmd == "chat") return chat(m, tok, a);
        if (a.cmd == "tokenize") return tokenize(tok, a);
        if (a.cmd == "logits") return logits(m, a);
        if (a.cmd == "perplexity") return perplexity(m, tok, a);
        if (a.cmd == "serve") return serve(m, tok, a);
        return usage();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
