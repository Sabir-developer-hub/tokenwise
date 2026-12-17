// The OpenAI-compatible API: POST /v1/chat/completions and /v1/completions (streamed as
// server-sent events or not), GET /v1/models and /health.
//
// One model answers one request at a time; others wait in a short queue, and past its
// length the server answers 503 at once, which a router such as routewise treats as "try
// another provider". The KV cache is kept between requests: a new prompt that starts like
// the previous conversation (the usual case in a chat, where each request repeats the
// history) only processes the tokens after the shared prefix. The usage report counts
// those as cached_tokens, as OpenAI does.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "http.h"
#include "json.h"
#include "model.h"
#include "sampler.h"
#include "tokenizer.h"
#include "transformer.h"

namespace tw::api {

// A request the API refuses, with the HTTP status and OpenAI's error fields.
struct Error : std::runtime_error {
    Error(int status, std::string message, std::string param = "", std::string code = "",
          std::string type = "invalid_request_error")
        : std::runtime_error(message), status(status), param(std::move(param)), code(std::move(code)),
          type(std::move(type)) {}
    int status;
    std::string param, code, type;
};

struct GenRequest {
    bool chat = true;
    std::vector<int> prompt;
    int max_tokens = 0;  // 0 = until the context is full
    SamplerOptions sampling;
    std::vector<std::string> stop;
    bool stream = false;
    bool include_usage = false;
};

// Validate an OpenAI request body and turn it into tokens. Throws Error.
GenRequest parse_chat(const json::Value& body, const Tokenizer& tok, int context);
GenRequest parse_completion(const json::Value& body, const Tokenizer& tok, int context);

// Holds back text that could be the start of a stop string, so a stop string never
// reaches the client, even split across tokens.
class StopMatcher {
  public:
    explicit StopMatcher(std::vector<std::string> stops);
    // Add generated text; returns the part that is now safe to send.
    std::string push(std::string_view text);
    // Whatever is still held back (call at the end, if no stop string matched).
    std::string flush();
    bool stopped() const { return stopped_; }

  private:
    std::vector<std::string> stops_;
    std::string pending_;
    bool stopped_ = false;
};

struct Result {
    std::string text;
    std::string finish_reason;  // stop, length, or cancelled (the client went away)
    int prompt_tokens = 0, completion_tokens = 0, cached_tokens = 0;
    double prompt_seconds = 0, generation_seconds = 0;
};

class Engine {
  public:
    Engine(const Model& model, const Tokenizer& tok, int context = 0);

    // Generate for one request (requests run one at a time). on_text receives text as it
    // becomes final and returns false to cancel.
    Result generate(const GenRequest& req, const std::function<bool(std::string_view)>& on_text = {});

    int context() const { return t_.context(); }
    const Tokenizer& tokenizer() const { return tok_; }
    const Model& model() const { return model_; }

  private:
    const Model& model_;
    const Tokenizer& tok_;
    std::mutex mu_;
    Transformer t_;
    std::vector<int> cached_;  // the tokens whose keys and values are in the cache
};

struct Options {
    std::string model_id = "tokenwise";
    int max_queue = 8;    // requests that may wait while one runs
    std::string api_key;  // if set, /v1 requires "Authorization: Bearer <key>"
    bool log = true;
};

// The HTTP handler for the whole API.
http::Handler make_handler(Engine& engine, Options opts);

}  // namespace tw::api
