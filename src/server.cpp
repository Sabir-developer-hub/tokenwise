#include "server.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <memory>
#include <random>

namespace tw::api {

using json::Value;

namespace {

uint64_t random_u64() {
    thread_local std::mt19937_64 rng{(static_cast<uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}() ^
                                     static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count())};
    return rng();
}

std::string random_id(const char* prefix) {
    static const char* hex = "0123456789abcdef";
    std::string id = prefix;
    for (int i = 0; i < 2; ++i) {
        uint64_t r = random_u64();
        for (int k = 0; k < 12; ++k, r >>= 4) id += hex[r & 15];
    }
    return id;
}

std::string type_name(const Value& v) {
    switch (v.type()) {
        case Value::Type::Null: return "null";
        case Value::Type::Bool: return "a boolean";
        case Value::Type::Number: return "a number";
        case Value::Type::String: return "a string";
        case Value::Type::Array: return "an array";
        default: return "an object";
    }
}

// A field that is absent or null counts as not given.
const Value* field(const Value& body, const char* name) {
    const Value* v = body.find(name);
    return v && !v->is_null() ? v : nullptr;
}

double number(const Value& body, const char* name, double fallback, double lo, double hi) {
    const Value* v = field(body, name);
    if (!v) return fallback;
    if (!v->is_number()) throw Error(400, std::string(name) + " must be a number, not " + type_name(*v), name);
    const double x = v->as_number();
    if (!(x >= lo && x <= hi))
        throw Error(400, std::string(name) + " must be between " + json::Value(lo).dump() + " and " +
                             json::Value(hi).dump(), name);
    return x;
}

std::optional<int64_t> integer(const Value& body, const char* name, int64_t lo, int64_t hi) {
    const Value* v = field(body, name);
    if (!v) return std::nullopt;
    if (!v->is_number() || v->as_number() != std::floor(v->as_number()))
        throw Error(400, std::string(name) + " must be an integer", name);
    const double x = v->as_number();
    if (x < static_cast<double>(lo) || x > static_cast<double>(hi))
        throw Error(400, std::string(name) + " is out of range", name);
    return static_cast<int64_t>(x);
}

bool boolean(const Value& body, const char* name) {
    const Value* v = field(body, name);
    if (!v) return false;
    if (!v->is_bool()) throw Error(400, std::string(name) + " must be a boolean", name);
    return v->as_bool();
}

// Options that would change what comes back but that tokenwise does not implement are
// refused, rather than ignored, so a client never gets silently different behaviour.
void refuse_unsupported(const Value& body) {
    auto nonempty = [&](const char* name) {
        const Value* v = field(body, name);
        return v && !((v->is_array() && v->as_array().empty()) || (v->is_object() && v->as_object().empty()));
    };
    for (const char* name : {"tools", "functions", "logit_bias"})
        if (nonempty(name)) throw Error(400, std::string(name) + " is not supported by tokenwise", name);
    if (const Value* v = field(body, "tool_choice"); v && !(v->is_string() && v->as_string() == "none"))
        throw Error(400, "tool_choice is not supported by tokenwise", "tool_choice");
    if (boolean(body, "logprobs") || field(body, "top_logprobs"))
        throw Error(400, "logprobs are not supported by tokenwise", "logprobs");
    for (const char* name : {"presence_penalty", "frequency_penalty"})
        if (number(body, name, 0, -2, 2) != 0) throw Error(400, std::string(name) + " is not supported by tokenwise", name);
    if (const Value* rf = field(body, "response_format")) {
        const Value* t = rf->find("type");
        if (!t || !t->is_string() || t->as_string() != "text")
            throw Error(400, "only response_format {\"type\": \"text\"} is supported", "response_format");
    }
    if (const auto n = integer(body, "n", 1, 128); n && *n != 1)
        throw Error(400, "n must be 1: tokenwise generates one choice per request", "n");
}

void common(const Value& body, GenRequest& req, int context, int default_max) {
    refuse_unsupported(body);
    req.stream = boolean(body, "stream");
    if (const Value* so = field(body, "stream_options")) {
        if (!so->is_object()) throw Error(400, "stream_options must be an object", "stream_options");
        req.include_usage = boolean(*so, "include_usage");
    }
    req.sampling.temperature = static_cast<float>(number(body, "temperature", 1.0, 0, 2));
    req.sampling.top_p = static_cast<float>(number(body, "top_p", 1.0, 0, 1));
    if (req.sampling.top_p <= 0) throw Error(400, "top_p must be greater than 0", "top_p");
    const auto seed = integer(body, "seed", INT64_MIN, INT64_MAX);
    req.sampling.seed = seed ? static_cast<uint64_t>(*seed) : random_u64();
    auto max = integer(body, "max_completion_tokens", 1, INT32_MAX);
    if (!max) max = integer(body, "max_tokens", 1, INT32_MAX);
    req.max_tokens = max ? static_cast<int>(*max) : default_max;

    if (const Value* s = field(body, "stop")) {
        std::vector<Value> items = s->is_array() ? s->as_array() : std::vector<Value>{*s};
        if (items.size() > 4) throw Error(400, "stop takes at most 4 strings", "stop");
        for (const auto& item : items) {
            if (!item.is_string() || item.as_string().empty())
                throw Error(400, "stop must be a non-empty string or an array of them", "stop");
            req.stop.push_back(item.as_string());
        }
    }
    const int n = static_cast<int>(req.prompt.size());
    if (n >= context)
        throw Error(400, "This model's maximum context length is " + std::to_string(context) +
                             " tokens, but the prompt has " + std::to_string(n) + " tokens.",
                    "messages", "context_length_exceeded");
}

std::string message_text(const Value& content, size_t index) {
    const std::string param = "messages[" + std::to_string(index) + "].content";
    if (content.is_string()) return content.as_string();
    if (content.is_array()) {  // content parts: only text ones
        std::string text;
        for (const auto& part : content.as_array()) {
            const Value* type = part.find("type");
            const Value* t = part.find("text");
            if (!type || !type->is_string() || type->as_string() != "text" || !t || !t->is_string())
                throw Error(400, "only text content is supported", param);
            text += t->as_string();
        }
        return text;
    }
    throw Error(400, param + " must be a string or an array of text parts", param);
}

}  // namespace

GenRequest parse_chat(const Value& body, const Tokenizer& tok, int context) {
    if (!body.is_object()) throw Error(400, "the request body must be a JSON object");
    if (!tok.has_chat()) throw Error(400, "this model has no chat format: use /v1/completions");
    const Value* msgs = body.find("messages");
    if (!msgs || !msgs->is_array() || msgs->as_array().empty())
        throw Error(400, "messages must be a non-empty array", "messages");
    std::vector<ChatMessage> chat;
    for (size_t i = 0; i < msgs->as_array().size(); ++i) {
        const Value& m = msgs->as_array()[i];
        const Value* role = m.find("role");
        if (!role || !role->is_string()) throw Error(400, "each message needs a role", "messages");
        std::string r = role->as_string();
        if (r == "developer") r = "system";  // OpenAI's newer name for the system role
        if (r != "system" && r != "user" && r != "assistant")
            throw Error(400, "unsupported role '" + r + "' (system, developer, user or assistant)",
                        "messages[" + std::to_string(i) + "].role");
        const Value* content = m.find("content");
        if (!content || content->is_null())
            throw Error(400, "messages[" + std::to_string(i) + "] has no content", "messages");
        chat.push_back({r, message_text(*content, i)});
    }
    GenRequest req;
    req.chat = true;
    req.prompt = tok.chat_prompt(chat);
    common(body, req, context, 0);
    return req;
}

GenRequest parse_completion(const Value& body, const Tokenizer& tok, int context) {
    if (!body.is_object()) throw Error(400, "the request body must be a JSON object");
    const Value* p = body.find("prompt");
    std::string text;
    if (p && p->is_string()) text = p->as_string();
    else if (p && p->is_array() && p->as_array().size() == 1 && p->as_array()[0].is_string())
        text = p->as_array()[0].as_string();
    else throw Error(400, "prompt must be a string", "prompt");
    if (boolean(body, "echo")) throw Error(400, "echo is not supported by tokenwise", "echo");
    if (const auto b = integer(body, "best_of", 1, 128); b && *b != 1)
        throw Error(400, "best_of must be 1", "best_of");
    if (field(body, "suffix")) throw Error(400, "suffix is not supported by tokenwise", "suffix");
    GenRequest req;
    req.chat = false;
    if (tok.bos() >= 0) req.prompt.push_back(tok.bos());
    const auto ids = tok.encode(text, false);
    req.prompt.insert(req.prompt.end(), ids.begin(), ids.end());
    if (req.prompt.empty()) throw Error(400, "the prompt is empty", "prompt");
    common(body, req, context, 16);  // OpenAI's default for completions
    return req;
}

// ---------------------------------------------------------------- stop strings

StopMatcher::StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {}

std::string StopMatcher::push(std::string_view text) {
    if (stopped_) return {};
    pending_.append(text);
    size_t first = std::string::npos;
    for (const auto& s : stops_) first = std::min(first, pending_.find(s));
    if (first != std::string::npos) {
        stopped_ = true;
        std::string out = pending_.substr(0, first);
        pending_.clear();
        return out;
    }
    // hold back the longest tail that a stop string starts with
    size_t hold = 0;
    for (const auto& s : stops_)
        for (size_t k = std::min(s.size() - 1, pending_.size()); k > hold; --k)
            if (pending_.compare(pending_.size() - k, k, s, 0, k) == 0) {
                hold = k;
                break;
            }
    std::string out = pending_.substr(0, pending_.size() - hold);
    pending_.erase(0, pending_.size() - hold);
    return out;
}

std::string StopMatcher::flush() {
    std::string out;
    if (!stopped_) out.swap(pending_);
    return out;
}

// ---------------------------------------------------------------- engine

Engine::Engine(const Model& model, const Tokenizer& tok, int context)
    : model_(model), tok_(tok), t_(model, context) {}

Result Engine::generate(const GenRequest& req, const std::function<bool(std::string_view)>& on_text) {
    using clock = std::chrono::steady_clock;
    std::lock_guard<std::mutex> lock(mu_);
    const auto& p = req.prompt;
    const int n = static_cast<int>(p.size());
    const int ctx = t_.context();
    if (n == 0) throw Error(400, "the prompt is empty");
    if (n >= ctx) throw Error(400, "the prompt does not fit in the context", "", "context_length_exceeded");

    // reuse the cached prefix; at least one token must go through to get logits
    size_t keep = 0;
    while (keep < cached_.size() && keep < p.size() && cached_[keep] == p[keep]) ++keep;
    if (keep == p.size()) --keep;

    Result r;
    r.prompt_tokens = n;
    r.cached_tokens = static_cast<int>(keep);
    try {
        const auto t0 = clock::now();
        t_.rewind(static_cast<int>(keep));
        cached_.resize(keep);
        const float* logits = t_.forward_batch(p.data() + keep, n - static_cast<int>(keep));
        cached_ = p;
        const auto t1 = clock::now();

        // generating token g needs g - 1 generated tokens in the cache after the prompt
        int limit = ctx - n + 1;
        if (req.max_tokens > 0) limit = std::min(limit, req.max_tokens);
        Sampler sampler(req.sampling);
        StreamDecoder decoder(tok_);
        StopMatcher stop(req.stop);
        bool cancelled = false;
        auto emit = [&](const std::string& s) {
            if (s.empty() || cancelled) return;
            r.text += s;
            if (on_text && !on_text(s)) cancelled = true;
        };
        const int vocab = model_.config.vocab_size;
        r.finish_reason = "length";
        for (;;) {
            const int next = sampler.sample(logits, vocab);
            if (tok_.is_stop(next)) {
                r.finish_reason = "stop";
                break;
            }
            ++r.completion_tokens;
            emit(stop.push(decoder.push(next)));
            if (cancelled) break;
            if (stop.stopped()) {
                r.finish_reason = "stop";
                break;
            }
            if (r.completion_tokens >= limit) break;
            logits = t_.forward(next, t_.position());
            cached_.push_back(next);
        }
        if (!stop.stopped()) {
            std::string tail = stop.push(decoder.flush());
            if (stop.stopped()) r.finish_reason = "stop";
            else tail += stop.flush();
            emit(tail);
        }
        if (cancelled) r.finish_reason = "cancelled";
        r.prompt_seconds = std::chrono::duration<double>(t1 - t0).count();
        r.generation_seconds = std::chrono::duration<double>(clock::now() - t1).count();
    } catch (...) {
        t_.reset();  // the cache may be half written
        cached_.clear();
        throw;
    }
    return r;
}

// ---------------------------------------------------------------- HTTP

namespace {

constexpr const char* kJson = "application/json";

std::string error_body(const Error& e) {
    Value err = Value::object();
    err.set("message", e.what());
    err.set("type", e.type);
    err.set("param", e.param.empty() ? Value() : Value(e.param));
    err.set("code", e.code.empty() ? Value() : Value(e.code));
    Value body = Value::object();
    body.set("error", std::move(err));
    return body.dump();
}

Value usage(const Result& r) {
    Value u = Value::object();
    u.set("prompt_tokens", r.prompt_tokens);
    u.set("completion_tokens", r.completion_tokens);
    u.set("total_tokens", r.prompt_tokens + r.completion_tokens);
    Value details = Value::object();
    details.set("cached_tokens", r.cached_tokens);
    u.set("prompt_tokens_details", std::move(details));
    return u;
}

// Not part of OpenAI's format (clients ignore unknown fields): where the time went.
Value timings(const Result& r) {
    auto rate = [](double tokens, double s) { return s > 0 ? std::round(tokens / s * 10) / 10 : 0.0; };
    Value t = Value::object();
    const int processed = r.prompt_tokens - r.cached_tokens;
    t.set("prompt_ms", std::round(r.prompt_seconds * 1e4) / 10);
    t.set("generation_ms", std::round(r.generation_seconds * 1e4) / 10);
    t.set("prompt_per_second", rate(processed, r.prompt_seconds));
    t.set("generation_per_second", rate(r.completion_tokens, r.generation_seconds));
    return t;
}

struct State {
    std::atomic<int> inflight{0};
    std::mutex tokenizer_mu;  // the tokenizer's piece cache is not thread-safe
    int64_t started = static_cast<int64_t>(std::time(nullptr));
};

Value model_entry(const Options& o, int64_t created) {
    Value m = Value::object();
    m.set("id", o.model_id);
    m.set("object", "model");
    m.set("created", created);
    m.set("owned_by", "tokenwise");
    return m;
}

void complete(Engine& engine, const Options& opts, State& state, const http::Request& req,
              http::Responder& res, bool chat) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    Value body;
    try {
        body = Value::parse(req.body);
    } catch (const json::ParseError& e) {
        throw Error(400, std::string("could not parse the body: ") + e.what());
    }
    GenRequest g;
    {
        std::lock_guard<std::mutex> lock(state.tokenizer_mu);
        g = chat ? parse_chat(body, engine.tokenizer(), engine.context())
                 : parse_completion(body, engine.tokenizer(), engine.context());
    }

    // one request runs, up to max_queue wait; past that, say "busy" at once
    struct Slot {
        std::atomic<int>& n;
        ~Slot() { --n; }
    } slot{state.inflight};
    if (++state.inflight > opts.max_queue + 1)
        throw Error(503, "the server is busy: try again shortly", "", "server_busy", "server_error");

    const std::string id = random_id(chat ? "chatcmpl-" : "cmpl-");
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const char* object = chat ? (g.stream ? "chat.completion.chunk" : "chat.completion") : "text_completion";
    auto envelope = [&] {
        Value v = Value::object();
        v.set("id", id);
        v.set("object", object);
        v.set("created", created);
        v.set("model", opts.model_id);
        return v;
    };
    auto choice = [&](const std::string* text, const Value& finish) {
        Value c = Value::object();
        c.set("index", 0);
        if (chat) {
            Value delta = Value::object();
            if (text) delta.set("content", *text);
            c.set(g.stream ? "delta" : "message", std::move(delta));
        } else {
            c.set("text", text ? *text : std::string());
        }
        c.set("logprobs", nullptr);
        c.set("finish_reason", finish);
        return c;
    };

    Result r;
    if (!g.stream) {
        r = engine.generate(g);
        Value v = envelope();
        Value c = choice(&r.text, Value(r.finish_reason));
        if (chat) {
            Value msg = Value::object();
            msg.set("role", "assistant");
            msg.set("content", r.text);
            c.set("message", std::move(msg));
        }
        Value choices = Value::array();
        choices.push(std::move(c));
        v.set("choices", std::move(choices));
        v.set("usage", usage(r));
        v.set("timings", timings(r));
        res.send(200, kJson, v.dump());
    } else {
        res.begin_stream(200, "text/event-stream");
        auto event = [&](const Value& v) { return res.write("data: " + v.dump() + "\n\n"); };
        auto chunk = [&](const std::string* text, const Value& finish) {
            Value v = envelope();
            Value choices = Value::array();
            choices.push(choice(text, finish));
            v.set("choices", std::move(choices));
            return v;
        };
        bool alive = true;
        if (chat) {  // the first chunk names the role, as OpenAI's does
            Value v = envelope();
            Value c = choice(nullptr, Value());
            Value delta = Value::object();
            delta.set("role", "assistant");
            delta.set("content", "");
            c.set("delta", std::move(delta));
            Value choices = Value::array();
            choices.push(std::move(c));
            v.set("choices", std::move(choices));
            alive = event(v);
        }
        try {
            if (alive)
                r = engine.generate(g, [&](std::string_view text) {
                    const std::string s(text);
                    return event(chunk(&s, Value()));
                });
            else
                r.finish_reason = "cancelled";
        } catch (const Error& e) {  // too late for a status code: report it in the stream
            res.write("data: " + error_body(e) + "\n\n");
            res.end_stream();
            throw;
        }
        if (r.finish_reason != "cancelled") {
            event(chunk(nullptr, Value(r.finish_reason)));
            if (g.include_usage) {
                Value v = envelope();
                v.set("choices", Value::array());
                v.set("usage", usage(r));
                v.set("timings", timings(r));
                event(v);
            }
            res.write("data: [DONE]\n\n");
        }
        res.end_stream();
    }
    if (opts.log) {
        const double total = std::chrono::duration<double>(clock::now() - start).count();
        std::fprintf(stderr, "%s %s 200 %s | prompt %d (cached %d) %.0f tok/s | %d tokens %.1f tok/s | %s | %.2f s\n",
                     req.method.c_str(), req.path.c_str(), g.stream ? "stream" : "json", r.prompt_tokens,
                     r.cached_tokens,
                     r.prompt_seconds > 0 ? (r.prompt_tokens - r.cached_tokens) / r.prompt_seconds : 0.0,
                     r.completion_tokens,
                     r.generation_seconds > 0 ? r.completion_tokens / r.generation_seconds : 0.0,
                     r.finish_reason.c_str(), total);
    }
}

bool authorized(const Options& o, const http::Request& req) {
    if (o.api_key.empty()) return true;
    const std::string* h = req.header("authorization");
    const std::string expected = "Bearer " + o.api_key;
    if (!h || h->size() != expected.size()) return false;
    unsigned char diff = 0;  // compare in constant time
    for (size_t i = 0; i < expected.size(); ++i) diff |= static_cast<unsigned char>((*h)[i] ^ expected[i]);
    return diff == 0;
}

}  // namespace

http::Handler make_handler(Engine& engine, Options opts) {
    auto state = std::make_shared<State>();
    return [&engine, opts, state](const http::Request& req, http::Responder& res) {
        const std::string& path = req.path;
        auto method_is = [&](const char* m, const char* allow) {
            if (req.method == m) return true;
            res.send(405, kJson, error_body(Error(405, "use " + std::string(allow) + " for " + path)), {{"Allow", allow}});
            return false;
        };
        try {
            if (path == "/health" || path == "/") {
                if (!method_is("GET", "GET")) return;
                Value v = Value::object();
                v.set("status", "ok");
                v.set("model", opts.model_id);
                res.send(200, kJson, v.dump());
                return;
            }
            if (path.rfind("/v1/", 0) == 0 && !authorized(opts, req))
                throw Error(401, "missing or incorrect API key", "", "invalid_api_key");
            if (path == "/v1/models") {
                if (!method_is("GET", "GET")) return;
                Value v = Value::object();
                v.set("object", "list");
                Value data = Value::array();
                data.push(model_entry(opts, state->started));
                v.set("data", std::move(data));
                res.send(200, kJson, v.dump());
            } else if (path.rfind("/v1/models/", 0) == 0) {
                if (!method_is("GET", "GET")) return;
                if (path.substr(11) != opts.model_id)
                    throw Error(404, "no model named '" + path.substr(11) + "'", "model", "model_not_found");
                res.send(200, kJson, model_entry(opts, state->started).dump());
            } else if (path == "/v1/chat/completions" || path == "/v1/completions") {
                if (!method_is("POST", "POST")) return;
                complete(engine, opts, *state, req, res, path == "/v1/chat/completions");
            } else {
                throw Error(404, "no route for " + req.method + " " + path);
            }
        } catch (const Error& e) {
            if (opts.log) std::fprintf(stderr, "%s %s %d %s\n", req.method.c_str(), path.c_str(), e.status, e.what());
            if (!res.sent()) {
                http::Responder::Headers extra;
                if (e.status == 503) extra.emplace_back("Retry-After", "1");
                res.send(e.status, kJson, error_body(e), extra);
            }
        }
    };
}

}  // namespace tw::api
