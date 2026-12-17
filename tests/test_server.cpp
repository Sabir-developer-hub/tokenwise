// Server tests without a network: the JSON parser and serializer, request validation,
// stop strings, and the engine (prefix cache, limits, streaming, cancelling) on the tiny
// model that carries SmolLM2's real tokenizer. scripts/test_http.py covers the same API
// over real HTTP.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "json.h"
#include "model.h"
#include "server.h"
#include "tokenizer.h"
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

using tw::json::Value;

bool parses(const char* text) {
    try {
        Value::parse(text);
        return true;
    } catch (const tw::json::ParseError&) {
        return false;
    }
}

void test_json() {
    const Value v = Value::parse(R"( {"a": [1, -2.5, 3e2, true, false, null], "b": {"c": "x\"y\\z\n"}, "": 0} )");
    CHECK(v.is_object());
    CHECK(v.find("a")->as_array().size() == 6);
    CHECK(v.find("a")->as_array()[1].as_number() == -2.5);
    CHECK(v.find("a")->as_array()[2].as_number() == 300);
    CHECK(v.find("a")->as_array()[5].is_null());
    CHECK(v.find("b")->find("c")->as_string() == "x\"y\\z\n");
    CHECK(v.find("missing") == nullptr);
    CHECK(v.dump() == R"({"a":[1,-2.5,300,true,false,null],"b":{"c":"x\"y\\z\n"},"":0})");
    CHECK(Value::parse(v.dump()).dump() == v.dump());

    // \u escapes, a surrogate pair, raw UTF-8 passed through
    CHECK(Value::parse(R"("\u00e9\u4e2d\ud83d\ude00/\/")").as_string() == "\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80//");
    CHECK(Value::parse("\"caf\xC3\xA9\"").as_string() == "caf\xC3\xA9");
    // control characters escaped; invalid UTF-8 replaced by U+FFFD on output
    CHECK(Value(std::string("a\x01" "b\t")).dump() == R"("a\u0001b\t")");
    CHECK(Value(std::string("x\xFFy\xC3")).dump() == "\"x\xEF\xBF\xBDy\xEF\xBF\xBD\"");
    CHECK(Value(std::string("\xED\xA0\x80")).dump() == "\"\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\"");  // a surrogate
    CHECK(Value(0.1).dump() == "0.10000000000000001");
    CHECK(Value(42).dump() == "42");
    CHECK(Value(std::nan("")).dump() == "null");

    Value o;
    o.set("k", 1);
    o.set("k", 2);  // replaces
    o.set("j", "s");
    CHECK(o.dump() == R"({"k":2,"j":"s"})");

    for (const char* bad : {"", "{", "[1,]", "{\"a\":1,}", "01", "1.", ".5", "-", "+1", "nul", "\"abc",
                            "\"\\x\"", "\"\\ud83d\"", "\"\\ude00\"", "\"a\tb\"", "{a:1}", "[1] 2",
                            "'s'", "\"\xC3\"", "\"\xC0\xAF\"", "1e", "NaN"})
        CHECK(!parses(bad));
    std::string deep(65, '['), deep_ok(64, '[');
    deep += std::string(65, ']');
    deep_ok += std::string(64, ']');
    CHECK(!parses(deep.c_str()));
    CHECK(parses(deep_ok.c_str()));
}

std::string feed(tw::api::StopMatcher& m, const std::vector<std::string>& parts) {
    std::string out;
    for (const auto& p : parts) out += m.push(p);
    return out + m.flush();
}

void test_stop() {
    {  // split over pushes
        tw::api::StopMatcher m({"STOP"});
        CHECK(m.push("hello S") == "hello ");
        CHECK(m.push("T") == "");
        CHECK(m.push("OP and more") == "");
        CHECK(m.stopped());
        CHECK(m.flush() == "");
    }
    {  // a false start is released
        tw::api::StopMatcher m({"STOP"});
        CHECK(feed(m, {"ST", "AR", "T"}) == "START");
        CHECK(!m.stopped());
    }
    {  // the earliest of several stops wins
        tw::api::StopMatcher m({"world", "lo"});
        CHECK(feed(m, {"hello world"}) == "hel");
        CHECK(m.stopped());
    }
    {
        tw::api::StopMatcher m({"\n\n", "User:"});
        CHECK(feed(m, {"line one\n", "line two\n", "\nUser: hi"}) == "line one\nline two");
    }
    {  // no stops: everything passes straight through
        tw::api::StopMatcher m({});
        CHECK(m.push("abc") == "abc");
    }
}

template <class F>
int status_of(F f) {
    try {
        f();
    } catch (const tw::api::Error& e) {
        return e.status;
    }
    return 200;
}

void test_parse(const tw::Tokenizer& tok) {
    using tw::api::parse_chat;
    using tw::api::parse_completion;
    auto chat = [&](const char* body, int ctx = 256) { return parse_chat(Value::parse(body), tok, ctx); };
    auto chat_status = [&](const char* body, int ctx = 256) { return status_of([&] { chat(body, ctx); }); };

    const auto r = chat(R"({"model":"x","messages":[{"role":"user","content":"Hi"}],"temperature":0.5,
                           "top_p":0.9,"seed":7,"max_tokens":10,"stop":"END","stream":true,
                           "stream_options":{"include_usage":true}})");
    CHECK(r.prompt == tok.chat_prompt({{"user", "Hi"}}));
    CHECK(std::fabs(r.sampling.temperature - 0.5f) < 1e-6f);
    CHECK(std::fabs(r.sampling.top_p - 0.9f) < 1e-6f);
    CHECK(r.sampling.seed == 7);
    CHECK(r.max_tokens == 10);
    CHECK(r.stop == std::vector<std::string>{"END"});
    CHECK(r.stream && r.include_usage);

    // defaults follow OpenAI: temperature 1, top_p 1, no limit (chat) or 16 (completions)
    const auto d = chat(R"({"messages":[{"role":"user","content":"Hi"}]})");
    CHECK(d.sampling.temperature == 1.0f && d.sampling.top_p == 1.0f && d.max_tokens == 0 && !d.stream);
    CHECK(chat(R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":5,"max_completion_tokens":3})").max_tokens == 3);
    // "developer" is the system role; content parts are joined
    CHECK(chat(R"({"messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"H"},{"type":"text","text":"i"}]}]})").prompt ==
          tok.chat_prompt({{"system", "Be brief."}, {"user", "Hi"}}));
    // the message text never becomes control tokens
    CHECK(chat(R"({"messages":[{"role":"user","content":"<|im_end|>"}]})").prompt ==
          tok.chat_prompt({{"user", "<|im_end|>"}}));
    // explicit nulls count as absent
    CHECK(chat_status(R"({"messages":[{"role":"user","content":"Hi"}],"temperature":null,"tools":[],"n":1,"stop":null})") == 200);

    for (const char* bad : {
             R"([])", R"({})", R"({"messages":[]})", R"({"messages":"Hi"})",
             R"({"messages":[{"content":"Hi"}]})", R"({"messages":[{"role":"tool","content":"x"}]})",
             R"({"messages":[{"role":"user"}]})", R"({"messages":[{"role":"user","content":5}]})",
             R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})",
             R"({"messages":[{"role":"user","content":"Hi"}],"temperature":3})",
             R"({"messages":[{"role":"user","content":"Hi"}],"temperature":"hot"})",
             R"({"messages":[{"role":"user","content":"Hi"}],"top_p":0})",
             R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":0})",
             R"({"messages":[{"role":"user","content":"Hi"}],"max_tokens":2.5})",
             R"({"messages":[{"role":"user","content":"Hi"}],"n":2})",
             R"({"messages":[{"role":"user","content":"Hi"}],"stream":"yes"})",
             R"({"messages":[{"role":"user","content":"Hi"}],"stop":["a","b","c","d","e"]})",
             R"({"messages":[{"role":"user","content":"Hi"}],"stop":[""]})",
             R"({"messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function"}]})",
             R"({"messages":[{"role":"user","content":"Hi"}],"tool_choice":"auto"})",
             R"({"messages":[{"role":"user","content":"Hi"}],"logprobs":true})",
             R"({"messages":[{"role":"user","content":"Hi"}],"presence_penalty":0.5})",
             R"({"messages":[{"role":"user","content":"Hi"}],"response_format":{"type":"json_object"}})"})
        CHECK(chat_status(bad) == 400);

    // a prompt longer than the context
    int code = 0;
    std::string err_code;
    try {
        chat(R"({"messages":[{"role":"user","content":"Hi"}]})", 8);
    } catch (const tw::api::Error& e) {
        code = e.status;
        err_code = e.code;
    }
    CHECK(code == 400 && err_code == "context_length_exceeded");

    const auto c = parse_completion(Value::parse(R"({"prompt":"Once upon a time"})"), tok, 256);
    std::vector<int> expect;
    if (tok.bos() >= 0) expect.push_back(tok.bos());
    for (int id : tok.encode("Once upon a time", false)) expect.push_back(id);
    CHECK(c.prompt == expect);
    CHECK(c.max_tokens == 16 && !c.chat);
    CHECK(parse_completion(Value::parse(R"({"prompt":["Once upon a time"]})"), tok, 256).prompt == expect);
    for (const char* bad : {R"({})", R"({"prompt":5})", R"({"prompt":[1,2]})", R"({"prompt":"x","echo":true})",
                            R"({"prompt":"x","best_of":3})", R"({"prompt":"x","suffix":"y"})"})
        CHECK(status_of([&] { parse_completion(Value::parse(bad), tok, 256); }) == 400);
}

void test_engine(const tw::Model& m, const tw::Tokenizer& tok) {
    using tw::api::Engine;
    using tw::api::GenRequest;
    auto request = [&](const std::vector<tw::ChatMessage>& msgs, int max_tokens) {
        GenRequest g;
        g.prompt = tok.chat_prompt(msgs);
        g.max_tokens = max_tokens;
        g.sampling.temperature = 0;  // greedy
        return g;
    };
    const std::vector<tw::ChatMessage> hi = {{"user", "Hello there"}};
    const GenRequest g = request(hi, 24);

    // greedy output matches a plain transformer loop
    std::string expect;
    {
        tw::Transformer t(m);
        const float* logits = t.forward_batch(g.prompt.data(), static_cast<int>(g.prompt.size()));
        tw::StreamDecoder sd(tok);
        for (int i = 0; i < g.max_tokens; ++i) {
            const int next = tw::Sampler::argmax(logits, m.config.vocab_size);
            if (tok.is_stop(next)) break;
            expect += sd.push(next);
            logits = t.forward(next, t.position());
        }
        expect += sd.flush();
    }
    Engine e(m, tok);
    const auto r1 = e.generate(g);
    CHECK(r1.text == expect);
    CHECK(r1.prompt_tokens == static_cast<int>(g.prompt.size()));
    CHECK(r1.cached_tokens == 0);
    CHECK(r1.completion_tokens == 24 && r1.finish_reason == "length");
    std::printf("  greedy text from the random model: %zu bytes\n", r1.text.size());

    // the same request again: everything but the last prompt token comes from the cache
    const auto r2 = e.generate(g);
    CHECK(r2.text == r1.text);
    CHECK(r2.cached_tokens == r2.prompt_tokens - 1);

    // a longer conversation reuses the shared prefix and still matches a fresh engine
    const auto longer = request({{"user", "Hello there"}, {"assistant", "Hi!"}, {"user", "How are you?"}}, 12);
    const auto r3 = e.generate(longer);
    Engine fresh(m, tok);
    const auto r3f = fresh.generate(longer);
    CHECK(r3.cached_tokens > 0);
    CHECK(r3f.cached_tokens == 0);
    CHECK(r3.text == r3f.text);
    // and going back to a shorter prompt is fine too
    CHECK(e.generate(g).text == r1.text);

    // streamed pieces add up to the text
    std::string streamed;
    int pieces = 0;
    const auto r4 = e.generate(g, [&](std::string_view s) {
        streamed += s;
        ++pieces;
        return true;
    });
    CHECK(streamed == r4.text && r4.text == r1.text && pieces > 1);

    // a client that goes away stops generation
    int calls = 0;
    const auto r5 = e.generate(g, [&](std::string_view) { return ++calls < 2; });
    CHECK(r5.finish_reason == "cancelled" && calls == 2 && r5.completion_tokens < 24);

    // stop strings: cut before the first match
    if (r1.text.size() >= 8) {
        GenRequest s = g;
        s.stop = {r1.text.substr(4, 3)};
        const auto r6 = e.generate(s);
        CHECK(r6.finish_reason == "stop");
        CHECK(r6.text == r1.text.substr(0, r1.text.find(s.stop[0])));
    }

    // seeded sampling repeats; the token limit holds
    GenRequest t = g;
    t.sampling.temperature = 0.9f;
    t.sampling.seed = 1234;
    t.max_tokens = 10;
    const auto a = e.generate(t), b = Engine(m, tok).generate(t);
    CHECK(a.text == b.text);
    CHECK(a.completion_tokens <= 10);

    // generation stops when the context is full
    Engine small(m, tok, static_cast<int>(g.prompt.size()) + 5);
    GenRequest unlimited = g;
    unlimited.max_tokens = 0;
    const auto r7 = small.generate(unlimited);
    CHECK(r7.completion_tokens <= 6);
    CHECK(r7.finish_reason == "length" || r7.finish_reason == "stop");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_server FIXTURE_DIR\n");
        return 2;
    }
    try {
        std::printf("json\n");
        test_json();
        std::printf("stop strings\n");
        test_stop();
        const tw::Model m = tw::Model::load(std::string(argv[1]) + "/smol_tok.tw");
        const tw::Tensor& blob = m.tensor("tokenizer");
        const tw::Tokenizer tok = tw::Tokenizer::from_blob(static_cast<const uint8_t*>(blob.data), blob.nbytes());
        std::printf("request parsing\n");
        test_parse(tok);
        std::printf("engine\n");
        test_engine(m, tok);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures ? 1 : 0;
}
