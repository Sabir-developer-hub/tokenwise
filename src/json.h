// A small JSON value with a strict parser and a serializer, enough for the HTTP API.
//
// Objects keep their keys in insertion order (responses read the way they are built).
// The parser rejects anything RFC 8259 does not allow, limits nesting depth, and turns
// \u escapes (surrogate pairs included) into UTF-8. The serializer replaces invalid UTF-8
// with U+FFFD, so whatever a model generates, the output is valid JSON.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tw::json {

struct ParseError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Value {
  public:
    enum class Type { Null, Bool, Number, String, Array, Object };
    using Array = std::vector<Value>;
    using Object = std::vector<std::pair<std::string, Value>>;

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool b) : type_(Type::Bool), b_(b) {}
    Value(double n) : type_(Type::Number), n_(n) {}
    Value(int n) : type_(Type::Number), n_(n) {}
    Value(int64_t n) : type_(Type::Number), n_(static_cast<double>(n)) {}
    Value(size_t n) : type_(Type::Number), n_(static_cast<double>(n)) {}
    Value(const char* s) : type_(Type::String), s_(s) {}
    Value(std::string s) : type_(Type::String), s_(std::move(s)) {}
    Value(std::string_view s) : type_(Type::String), s_(s) {}
    Value(Array a) : type_(Type::Array), a_(std::move(a)) {}
    Value(Object o) : type_(Type::Object), o_(std::move(o)) {}

    static Value object() { return Value(Object{}); }
    static Value array() { return Value(Array{}); }

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    // These throw std::logic_error on the wrong type.
    bool as_bool() const;
    double as_number() const;
    const std::string& as_string() const;
    const Array& as_array() const;
    const Object& as_object() const;

    // Object member, or nullptr if this is not an object or has no such key.
    const Value* find(std::string_view key) const;
    // Building: set (or replace) an object member; append to an array.
    Value& set(std::string key, Value v);
    Value& push(Value v);

    std::string dump() const;
    static Value parse(std::string_view text);  // throws ParseError

  private:
    Type type_ = Type::Null;
    bool b_ = false;
    double n_ = 0;
    std::string s_;
    Array a_;
    Object o_;

    void dump_to(std::string& out) const;
};

// Append s to out as a JSON string literal (quotes included).
void write_string(std::string& out, std::string_view s);

}  // namespace tw::json
