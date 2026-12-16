// Byte-level BPE, the tokenizer family of GPT-2, Llama 3, SmolLM and many others.
//
// Encoding: split out special tokens, isolate digits (if the model does), split the rest
// with the GPT-2 pattern (contractions, letter runs, number runs, punctuation runs,
// whitespace), then merge each piece's bytes by the model's merge ranks. The exporter
// stores everything this needs inside the .tw file, as raw bytes per token.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tw {

struct ChatMessage {
    std::string role;  // system, user or assistant
    std::string content;
};

class Tokenizer {
  public:
    static Tokenizer from_blob(const uint8_t* data, size_t size);

    // allow_special: text like "<|im_end|>" becomes that special token (what Hugging Face
    // does by default). Turn it off for untrusted text, such as a user's chat message.
    std::vector<int> encode(std::string_view text, bool allow_special = true) const;
    std::string decode(const std::vector<int>& ids) const;
    const std::string& piece(int id) const { return vocab_.at(id); }

    // Prompt for a conversation in the model's chat format, ending with the assistant's
    // turn opened. Message text never turns into control tokens. default_system: add the
    // model's default system turn when the messages have none. continuing: the messages
    // follow a conversation already in the cache, so no start token or system turn.
    std::vector<int> chat_prompt(const std::vector<ChatMessage>& messages,
                                 bool add_generation_prompt = true,
                                 bool continuing = false) const;
    // Tokens that close an assistant turn, appended after a reply to continue a chat.
    std::vector<int> end_of_turn() const;

    bool has_chat() const { return chat_kind_ == 1; }
    bool is_stop(int id) const;
    int vocab_size() const { return static_cast<int>(vocab_.size()); }
    int bos() const { return bos_; }

  private:
    std::vector<std::string> vocab_;
    std::vector<uint8_t> special_;
    std::vector<std::pair<std::string, int>> specials_;  // longest first
    bool special_first_[256] = {};  // bytes a special token can start with
    int byte_token_[256] = {};
    struct Merge {
        uint32_t rank;
        int result;
    };
    std::unordered_map<uint64_t, Merge> merges_;
    bool split_digits_ = false;
    int bos_ = -1;
    std::vector<int> stop_;
    uint8_t chat_kind_ = 0;
    std::string default_system_;
    int im_start_ = -1, im_end_ = -1;
    mutable std::unordered_map<std::string, std::vector<int>> cache_;

    void encode_ordinary(std::string_view text, std::vector<int>& out) const;
    void bpe(std::string_view piece, std::vector<int>& out) const;
};

// Turns a token stream back into text, holding back bytes until they form whole UTF-8
// characters (one emoji is often split over several tokens).
class StreamDecoder {
  public:
    explicit StreamDecoder(const Tokenizer& tok) : tok_(tok) {}
    std::string push(int id);  // text that is complete so far
    std::string flush();       // whatever is left

  private:
    const Tokenizer& tok_;
    std::string pending_;
};

// Splits text the way the GPT-2 pattern does. Exposed for tests.
std::vector<std::string_view> pretokenize(std::string_view text, bool split_digits);

}  // namespace tw
