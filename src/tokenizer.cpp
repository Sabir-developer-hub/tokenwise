#include "tokenizer.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "unicode_data.h"

namespace tw {

namespace {

template <size_t N>
bool in_table(const unicode::CodeRange (&table)[N], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < table[mid].lo) hi = mid;
        else if (cp > table[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

enum class Cls : uint8_t { Letter, Number, Space, Other };

Cls classify(uint32_t cp) {
    if (cp < 128) {
        if ((cp | 32) - 'a' < 26) return Cls::Letter;
        if (cp - '0' < 10) return Cls::Number;
        if (cp == ' ' || (cp >= 9 && cp <= 13)) return Cls::Space;
        return Cls::Other;
    }
    if (in_table(unicode::kLetters, cp)) return Cls::Letter;
    if (in_table(unicode::kNumbers, cp)) return Cls::Number;
    if (in_table(unicode::kWhitespace, cp)) return Cls::Space;
    return Cls::Other;
}

// One code point of the text: its value, class and byte span.
struct Char {
    uint32_t cp;
    Cls cls;
    size_t begin, end;
};

std::vector<Char> decode_utf8(std::string_view s) {
    std::vector<Char> out;
    size_t i = 0;
    while (i < s.size()) {
        const auto b = static_cast<uint8_t>(s[i]);
        size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
        if (i + len > s.size()) len = 1;
        uint32_t cp = len == 1 ? b : b & (0xFF >> (len + 1));
        bool ok = true;
        for (size_t k = 1; k < len; ++k) {
            const auto c = static_cast<uint8_t>(s[i + k]);
            if ((c >> 6) != 2) ok = false;
            cp = (cp << 6) | (c & 0x3F);
        }
        if (!ok) {  // invalid sequence: treat the byte on its own
            len = 1;
            cp = 0xFFFD;
        }
        out.push_back({cp, classify(cp), i, i + len});
        i += len;
    }
    return out;
}

// The GPT-2 pattern over one span of characters:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
void split_gpt2(std::string_view text, const std::vector<Char>& c, size_t from, size_t to,
                std::vector<std::string_view>& out) {
    size_t i = from;
    auto emit = [&](size_t a, size_t b) {
        out.push_back(text.substr(c[a].begin, c[b - 1].end - c[a].begin));
    };
    while (i < to) {
        // contractions
        if (c[i].cp == '\'' && i + 1 < to) {
            const uint32_t n1 = c[i + 1].cp, n2 = i + 2 < to ? c[i + 2].cp : 0;
            if (n1 == 's' || n1 == 't' || n1 == 'm' || n1 == 'd') {
                emit(i, i + 2);
                i += 2;
                continue;
            }
            if ((n1 == 'r' && n2 == 'e') || (n1 == 'v' && n2 == 'e') || (n1 == 'l' && n2 == 'l')) {
                emit(i, i + 3);
                i += 3;
                continue;
            }
        }
        // an optional single space, then a run of letters / numbers / other symbols
        size_t j = i;
        if (c[j].cp == ' ' && j + 1 < to && c[j + 1].cls != Cls::Space) ++j;
        if (c[j].cls != Cls::Space) {
            const Cls k = c[j].cls;
            size_t e = j + 1;
            while (e < to && c[e].cls == k) ++e;
            emit(i, e);
            i = e;
            continue;
        }
        // whitespace: \s+(?!\S) leaves the last space for the next word; \s+ otherwise
        size_t e = i + 1;
        while (e < to && c[e].cls == Cls::Space) ++e;
        if (e < to && e - i > 1) --e;
        emit(i, e);
        i = e;
    }
}

uint64_t pair_key(int a, int b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
}

struct BlobReader {
    const uint8_t* p;
    size_t n, pos = 0;
    template <typename T>
    T get() {
        if (pos + sizeof(T) > n) throw std::runtime_error("tokenizer data is truncated");
        T v;
        std::memcpy(&v, p + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
    std::string str(size_t len) {
        if (pos + len > n) throw std::runtime_error("tokenizer data is truncated");
        std::string s(reinterpret_cast<const char*>(p + pos), len);
        pos += len;
        return s;
    }
};

}  // namespace

std::vector<std::string_view> pretokenize(std::string_view text, bool split_digits) {
    const auto chars = decode_utf8(text);
    std::vector<std::string_view> out;
    if (!split_digits) {
        split_gpt2(text, chars, 0, chars.size(), out);
        return out;
    }
    // Digits(individual): every number character stands alone; the pattern runs between
    size_t start = 0;
    for (size_t i = 0; i < chars.size(); ++i) {
        if (chars[i].cls != Cls::Number) continue;
        split_gpt2(text, chars, start, i, out);
        out.push_back(text.substr(chars[i].begin, chars[i].end - chars[i].begin));
        start = i + 1;
    }
    split_gpt2(text, chars, start, chars.size(), out);
    return out;
}

Tokenizer Tokenizer::from_blob(const uint8_t* data, size_t size) {
    BlobReader r{data, size};
    if (r.str(4) != "TOK1") throw std::runtime_error("unknown tokenizer format");
    Tokenizer t;
    const auto n = r.get<uint32_t>();
    t.vocab_.resize(n);
    t.special_.resize(n);
    std::fill(std::begin(t.byte_token_), std::end(t.byte_token_), -1);
    for (uint32_t i = 0; i < n; ++i) {
        t.special_[i] = r.get<uint8_t>();
        t.vocab_[i] = r.str(r.get<uint16_t>());
        if (t.special_[i] && !t.vocab_[i].empty()) {
            t.specials_.emplace_back(t.vocab_[i], static_cast<int>(i));
            t.special_first_[static_cast<uint8_t>(t.vocab_[i][0])] = true;
        }
        else if (t.vocab_[i].size() == 1)
            t.byte_token_[static_cast<uint8_t>(t.vocab_[i][0])] = static_cast<int>(i);
    }
    std::sort(t.specials_.begin(), t.specials_.end(),
              [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
    const auto m = r.get<uint32_t>();
    t.merges_.reserve(m);
    for (uint32_t i = 0; i < m; ++i) {
        const auto a = r.get<uint32_t>(), b = r.get<uint32_t>(), res = r.get<uint32_t>();
        if (a >= n || b >= n || res >= n) throw std::runtime_error("merge refers to a missing token");
        t.merges_.emplace(pair_key(a, b), Merge{i, static_cast<int>(res)});
    }
    t.split_digits_ = (r.get<uint32_t>() & 1) != 0;
    t.bos_ = r.get<int32_t>();
    const auto ns = r.get<uint32_t>();
    for (uint32_t i = 0; i < ns; ++i) t.stop_.push_back(r.get<int32_t>());
    t.chat_kind_ = r.get<uint8_t>();
    t.default_system_ = r.str(r.get<uint32_t>());
    for (const auto& [s, id] : t.specials_) {
        if (s == "<|im_start|>") t.im_start_ = id;
        if (s == "<|im_end|>") t.im_end_ = id;
    }
    if (t.chat_kind_ == 1 && (t.im_start_ < 0 || t.im_end_ < 0))
        throw std::runtime_error("chat format needs <|im_start|> and <|im_end|>");
    return t;
}

void Tokenizer::bpe(std::string_view piece, std::vector<int>& out) const {
    const std::string key(piece);
    if (auto it = cache_.find(key); it != cache_.end()) {
        out.insert(out.end(), it->second.begin(), it->second.end());
        return;
    }
    std::vector<int> ids;
    ids.reserve(piece.size());
    // A byte with no token of its own is dropped, as Hugging Face does when the model
    // has no unknown token (SmolLM2 lacks a few control bytes and bytes UTF-8 never uses).
    for (char ch : piece)
        if (const int id = byte_token_[static_cast<uint8_t>(ch)]; id >= 0) ids.push_back(id);
    // repeatedly merge the adjacent pair with the lowest rank (leftmost on ties)
    while (ids.size() > 1) {
        uint32_t best = UINT32_MAX;
        size_t at = 0;
        int result = -1;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            auto it = merges_.find(pair_key(ids[i], ids[i + 1]));
            if (it != merges_.end() && it->second.rank < best) {
                best = it->second.rank;
                at = i;
                result = it->second.result;
            }
        }
        if (result < 0) break;
        ids[at] = result;
        ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(at) + 1);
    }
    if (cache_.size() < 100000) cache_.emplace(key, ids);
    out.insert(out.end(), ids.begin(), ids.end());
}

void Tokenizer::encode_ordinary(std::string_view text, std::vector<int>& out) const {
    for (auto piece : pretokenize(text, split_digits_)) bpe(piece, out);
}

std::vector<int> Tokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int> out;
    if (!allow_special || specials_.empty()) {
        encode_ordinary(text, out);
        return out;
    }
    size_t start = 0, i = 0;
    while (i < text.size()) {
        int hit = -1;
        size_t len = 0;
        if (special_first_[static_cast<uint8_t>(text[i])])
            for (const auto& [s, id] : specials_)  // longest first
                if (text.compare(i, s.size(), s) == 0) {
                    hit = id;
                    len = s.size();
                    break;
                }
        if (hit < 0) {
            ++i;
            continue;
        }
        encode_ordinary(text.substr(start, i - start), out);
        out.push_back(hit);
        i += len;
        start = i;
    }
    encode_ordinary(text.substr(start), out);
    return out;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    std::string s;
    for (int id : ids) s += vocab_.at(id);
    return s;
}

std::vector<int> Tokenizer::chat_prompt(const std::vector<ChatMessage>& messages,
                                        bool add_generation_prompt, bool continuing) const {
    if (chat_kind_ != 1) throw std::runtime_error("this model has no chat format");
    std::vector<int> out;
    auto turn = [&](const std::string& role, const std::string& content) {
        out.push_back(im_start_);
        encode_ordinary(role + "\n" + content, out);
        out.push_back(im_end_);
        encode_ordinary("\n", out);
    };
    if (bos_ >= 0 && !continuing) out.push_back(bos_);
    if (!continuing && !default_system_.empty() &&
        (messages.empty() || messages[0].role != "system"))
        turn("system", default_system_);
    for (const auto& m : messages) turn(m.role, m.content);
    if (add_generation_prompt) {
        out.push_back(im_start_);
        encode_ordinary("assistant\n", out);
    }
    return out;
}

std::vector<int> Tokenizer::end_of_turn() const {
    std::vector<int> out{im_end_};
    encode_ordinary("\n", out);
    return out;
}

bool Tokenizer::is_stop(int id) const {
    return std::find(stop_.begin(), stop_.end(), id) != stop_.end();
}

std::string StreamDecoder::push(int id) {
    pending_ += tok_.piece(id);
    // emit everything up to the last character that is complete
    size_t cut = pending_.size();
    for (size_t back = 1; back <= 4 && back <= pending_.size(); ++back) {
        const auto b = static_cast<uint8_t>(pending_[pending_.size() - back]);
        if ((b & 0xC0) == 0x80) continue;  // continuation byte: keep looking for the lead
        const size_t need = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
        if (need > back) cut = pending_.size() - back;
        break;
    }
    std::string out = pending_.substr(0, cut);
    pending_.erase(0, cut);
    return out;
}

std::string StreamDecoder::flush() {
    std::string out;
    out.swap(pending_);
    return out;
}

}  // namespace tw
