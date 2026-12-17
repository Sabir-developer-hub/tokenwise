#include "json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace tw::json {

bool Value::as_bool() const {
    if (type_ != Type::Bool) throw std::logic_error("json: not a boolean");
    return b_;
}
double Value::as_number() const {
    if (type_ != Type::Number) throw std::logic_error("json: not a number");
    return n_;
}
const std::string& Value::as_string() const {
    if (type_ != Type::String) throw std::logic_error("json: not a string");
    return s_;
}
const Value::Array& Value::as_array() const {
    if (type_ != Type::Array) throw std::logic_error("json: not an array");
    return a_;
}
const Value::Object& Value::as_object() const {
    if (type_ != Type::Object) throw std::logic_error("json: not an object");
    return o_;
}

const Value* Value::find(std::string_view key) const {
    if (type_ != Type::Object) return nullptr;
    for (const auto& [k, v] : o_)
        if (k == key) return &v;
    return nullptr;
}

Value& Value::set(std::string key, Value v) {
    if (type_ == Type::Null) type_ = Type::Object;
    if (type_ != Type::Object) throw std::logic_error("json: set on a non-object");
    for (auto& [k, old] : o_)
        if (k == key) return old = std::move(v);
    o_.emplace_back(std::move(key), std::move(v));
    return o_.back().second;
}

Value& Value::push(Value v) {
    if (type_ == Type::Null) type_ = Type::Array;
    if (type_ != Type::Array) throw std::logic_error("json: push on a non-array");
    a_.push_back(std::move(v));
    return a_.back();
}

// ---------------------------------------------------------------- serializing

namespace {

// Length of the valid UTF-8 sequence at s[i], or 0 if it is not one.
size_t utf8_length(std::string_view s, size_t i) {
    const auto c = static_cast<uint8_t>(s[i]);
    size_t n;
    uint32_t cp;
    if (c < 0x80) return 1;
    if ((c >> 5) == 6) n = 2, cp = c & 0x1F;
    else if ((c >> 4) == 14) n = 3, cp = c & 0x0F;
    else if ((c >> 3) == 30) n = 4, cp = c & 0x07;
    else return 0;
    if (i + n > s.size()) return 0;
    for (size_t k = 1; k < n; ++k) {
        const auto b = static_cast<uint8_t>(s[i + k]);
        if ((b & 0xC0) != 0x80) return 0;
        cp = (cp << 6) | (b & 0x3F);
    }
    // overlong forms, surrogates and values past U+10FFFF are not valid UTF-8
    static const uint32_t min_cp[5] = {0, 0, 0x80, 0x800, 0x10000};
    if (cp < min_cp[n] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
    return n;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

}  // namespace

void write_string(std::string& out, std::string_view s) {
    out += '"';
    for (size_t i = 0; i < s.size();) {
        const char c = s[i];
        const auto u = static_cast<uint8_t>(c);
        if (u >= 0x80) {
            const size_t n = utf8_length(s, i);
            if (n == 0) {
                out += "\xEF\xBF\xBD";  // U+FFFD
                ++i;
            } else {
                out.append(s.data() + i, n);
                i += n;
            }
            continue;
        }
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (u < 0x20 || u == 0x7F) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", u);
                    out += buf;
                } else {
                    out += c;
                }
        }
        ++i;
    }
    out += '"';
}

void Value::dump_to(std::string& out) const {
    switch (type_) {
        case Type::Null: out += "null"; break;
        case Type::Bool: out += b_ ? "true" : "false"; break;
        case Type::Number: {
            if (!std::isfinite(n_)) {
                out += "null";  // JSON has no NaN or infinity
                break;
            }
            char buf[32];
            if (n_ == std::floor(n_) && std::fabs(n_) < 9007199254740992.0)
                std::snprintf(buf, sizeof buf, "%lld", static_cast<long long>(n_));
            else
                std::snprintf(buf, sizeof buf, "%.17g", n_);
            out += buf;
            break;
        }
        case Type::String: write_string(out, s_); break;
        case Type::Array:
            out += '[';
            for (size_t i = 0; i < a_.size(); ++i) {
                if (i) out += ',';
                a_[i].dump_to(out);
            }
            out += ']';
            break;
        case Type::Object:
            out += '{';
            for (size_t i = 0; i < o_.size(); ++i) {
                if (i) out += ',';
                write_string(out, o_[i].first);
                out += ':';
                o_[i].second.dump_to(out);
            }
            out += '}';
            break;
    }
}

std::string Value::dump() const {
    std::string out;
    dump_to(out);
    return out;
}

// ---------------------------------------------------------------- parsing

namespace {

constexpr int kMaxDepth = 64;  // arrays and objects inside each other

class Parser {
  public:
    explicit Parser(std::string_view s) : s_(s) {}

    Value document() {
        Value v = value(0);
        ws();
        if (i_ != s_.size()) fail("unexpected text after the value");
        return v;
    }

  private:
    std::string_view s_;
    size_t i_ = 0;

    [[noreturn]] void fail(const char* what) const {
        throw ParseError(std::string("invalid JSON at byte ") + std::to_string(i_) + ": " + what);
    }
    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
    }
    bool eat(char c) {
        ws();
        if (i_ < s_.size() && s_[i_] == c) {
            ++i_;
            return true;
        }
        return false;
    }
    void literal(std::string_view word) {
        if (s_.substr(i_, word.size()) != word) fail("unknown literal");
        i_ += word.size();
    }

    Value value(int depth) {
        ws();
        if (i_ >= s_.size()) fail("unexpected end");
        const char c = s_[i_];
        if ((c == '{' || c == '[') && depth >= kMaxDepth) fail("nested too deeply");
        if (c == '{') return object(depth);
        if (c == '[') return array(depth);
        if (c == '"') return Value(string());
        if (c == 't') return literal("true"), Value(true);
        if (c == 'f') return literal("false"), Value(false);
        if (c == 'n') return literal("null"), Value(nullptr);
        if (c == '-' || (c >= '0' && c <= '9')) return number();
        fail("unexpected character");
    }

    Value object(int depth) {
        ++i_;
        Value obj = Value::object();
        if (eat('}')) return obj;
        do {
            ws();
            if (i_ >= s_.size() || s_[i_] != '"') fail("expected a key");
            std::string key = string();
            if (!eat(':')) fail("expected ':'");
            obj.set(std::move(key), value(depth + 1));
        } while (eat(','));
        if (!eat('}')) fail("expected ',' or '}'");
        return obj;
    }

    Value array(int depth) {
        ++i_;
        Value arr = Value::array();
        if (eat(']')) return arr;
        do arr.push(value(depth + 1));
        while (eat(','));
        if (!eat(']')) fail("expected ',' or ']'");
        return arr;
    }

    Value number() {
        const size_t start = i_;
        auto digits = [&] {
            const size_t d = i_;
            while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
            return i_ - d;
        };
        if (s_[i_] == '-') ++i_;
        if (i_ < s_.size() && s_[i_] == '0') ++i_;
        else if (digits() == 0) fail("bad number");
        if (i_ < s_.size() && s_[i_] == '.') {
            ++i_;
            if (digits() == 0) fail("bad number");
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
            if (digits() == 0) fail("bad number");
        }
        const std::string text(s_.substr(start, i_ - start));
        return Value(std::strtod(text.c_str(), nullptr));
    }

    uint32_t hex4() {
        if (i_ + 4 > s_.size()) fail("bad \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else fail("bad \\u escape");
        }
        return v;
    }

    std::string string() {
        ++i_;  // opening quote
        std::string out;
        for (;;) {
            if (i_ >= s_.size()) fail("unterminated string");
            const char c = s_[i_];
            const auto u = static_cast<uint8_t>(c);
            if (c == '"') {
                ++i_;
                return out;
            }
            if (u < 0x20) fail("control character in string");
            if (u >= 0x80) {
                const size_t n = utf8_length(s_, i_);
                if (n == 0) fail("invalid UTF-8");
                out.append(s_.data() + i_, n);
                i_ += n;
                continue;
            }
            ++i_;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (i_ >= s_.size()) fail("unterminated string");
            const char e = s_[i_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {  // high surrogate: a low one must follow
                        if (s_.substr(i_, 2) != "\\u") fail("unpaired surrogate");
                        i_ += 2;
                        const uint32_t lo = hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) fail("unpaired surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        fail("unpaired surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unknown escape");
            }
        }
    }
};

}  // namespace

Value Value::parse(std::string_view text) { return Parser(text).document(); }

}  // namespace tw::json
