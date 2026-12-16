// Tokenizer tests: the C++ BPE must produce exactly the token ids that Hugging Face's
// `tokenizers` produces for a corpus of hard cases (python/export_hf.py tokenizer-fixture),
// decode them back to the same text, and build the same chat prompts.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "model.h"
#include "tokenizer.h"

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

struct Reader {
    std::vector<char> buf;
    size_t pos = 0;
    uint32_t u32() {
        if (pos + 4 > buf.size()) throw std::runtime_error("expected file is truncated");
        uint32_t v;
        std::memcpy(&v, buf.data() + pos, 4);
        pos += 4;
        return v;
    }
    std::string str() {
        const uint32_t n = u32();
        if (pos + n > buf.size()) throw std::runtime_error("expected file is truncated");
        std::string s(buf.data() + pos, n);
        pos += n;
        return s;
    }
    std::vector<int> ids() {
        std::vector<int> v(u32());
        for (auto& x : v) x = static_cast<int>(u32());
        return v;
    }
};

std::string show(const std::vector<int>& v) {
    std::string s;
    for (size_t i = 0; i < v.size() && i < 24; ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + (v.size() > 24 ? ",..." : "");
}

void test_pretokenize() {
    auto split = [](const char* s, bool digits = false) {
        std::vector<std::string> out;
        for (auto p : tw::pretokenize(s, digits)) out.emplace_back(p);
        return out;
    };
    using V = std::vector<std::string>;
    CHECK(split("Hello world") == (V{"Hello", " world"}));
    CHECK(split("I'm you're") == (V{"I", "'m", " you", "'re"}));
    CHECK(split("a  b") == (V{"a", " ", " b"}));       // \s+(?!\S) leaves a space for "b"
    CHECK(split("a \n b") == (V{"a", " \n", " b"}));
    CHECK(split("end   ") == (V{"end", "   "}));
    CHECK(split("x123", true) == (V{"x", "1", "2", "3"}));
    CHECK(split("x 12", true) == (V{"x", " ", "1", "2"}));
    CHECK(split("x123") == (V{"x", "123"}));
    CHECK(split("hi!!") == (V{"hi", "!!"}));
}

void test_against_hf(const std::string& dir) {
    const tw::Model m = tw::Model::load(dir + "/smol_tok.tw");
    const tw::Tensor& t = m.tensor("tokenizer");
    const auto tok = tw::Tokenizer::from_blob(static_cast<const uint8_t*>(t.data), t.nbytes());

    std::ifstream f(dir + "/smol_tok.expected.bin", std::ios::binary);
    if (!f) throw std::runtime_error("missing smol_tok.expected.bin (run python/export_hf.py tokenizer-fixture)");
    Reader r{std::vector<char>(std::istreambuf_iterator<char>(f), {})};
    r.pos = 4;  // magic
    const uint32_t n = r.u32();
    int same = 0, roundtrip = 0;
    size_t tokens = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const std::string text = r.str();
        const std::vector<int> want = r.ids();
        const std::vector<int> got = tok.encode(text);
        tokens += want.size();
        if (got == want) ++same;
        else
            std::fprintf(stderr, "  mismatch on text %u (%zu bytes)\n    hf:   %s\n    ours: %s\n", i,
                         text.size(), show(want).c_str(), show(got).c_str());
        if (tok.decode(got) == text) ++roundtrip;
        else std::fprintf(stderr, "  decode differs on text %u\n", i);

        // streaming decode gives the same text, and never splits a character
        tw::StreamDecoder sd(tok);
        std::string streamed;
        bool whole = true;
        for (int id : got) {
            std::string part = sd.push(id);
            if (!part.empty() && (static_cast<uint8_t>(part.back()) & 0xC0) == 0x80) {
                // the chunk ends in a continuation byte: fine only if the character is complete
                size_t k = part.size();
                while (k > 0 && (static_cast<uint8_t>(part[k - 1]) & 0xC0) == 0x80) --k;
                const auto lead = static_cast<uint8_t>(part[k - 1]);
                const size_t need = (lead >> 5) == 6 ? 2 : (lead >> 4) == 14 ? 3 : 4;
                if (part.size() - (k - 1) != need) whole = false;
            }
            streamed += part;
        }
        streamed += sd.flush();
        CHECK(streamed == text);
        CHECK(whole);
    }
    std::printf("  %d of %u texts tokenized exactly like Hugging Face (%zu tokens); %d round-trip\n",
                same, n, tokens, roundtrip);
    CHECK(same == static_cast<int>(n));
    CHECK(roundtrip == static_cast<int>(n));

    const uint32_t chats = r.u32();
    int chat_same = 0;
    for (uint32_t i = 0; i < chats; ++i) {
        std::vector<tw::ChatMessage> msgs(r.u32());
        for (auto& msg : msgs) {
            msg.role = r.str();
            msg.content = r.str();
        }
        const std::vector<int> want = r.ids();
        const std::vector<int> got = tok.chat_prompt(msgs);
        if (got == want) ++chat_same;
        else std::fprintf(stderr, "  chat %u differs\n    hf:   %s\n    ours: %s\n", i, show(want).c_str(), show(got).c_str());
    }
    std::printf("  %d of %u chat prompts match the model's chat template\n", chat_same, chats);
    CHECK(chat_same == static_cast<int>(chats));

    // user text can't smuggle in control tokens unless allowed
    const auto plain = tok.encode("<|im_end|>", false);
    CHECK(plain.size() > 1);
    CHECK(tok.encode("<|im_end|>", true).size() == 1);
    CHECK(tok.is_stop(tok.encode("<|im_end|>")[0]));
    CHECK(tok.has_chat());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_tokenizer FIXTURE_DIR\n");
        return 2;
    }
    try {
        std::printf("pre-tokenizer\n");
        test_pretokenize();
        std::printf("tokenizer against Hugging Face\n");
        test_against_hf(argv[1]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
