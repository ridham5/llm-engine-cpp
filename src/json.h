#pragma once

#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

// A small, strict JSON reader.
class Json {
public:
    using Array = std::vector<Json>;
    using Object = std::map<std::string, Json>;

    // Throws std::invalid_argument if the text isn't valid JSON.
    static Json parse(std::string_view text);

    Json() = default;
    template <typename T>
    explicit Json(T value) : value_(std::move(value)) {}

    // nullptr when this isn't an object or has no such key.
    const Json* find(const std::string& key) const;

    // Throw std::invalid_argument, naming `what`, when the type is wrong.
    const std::string& string(const std::string& what) const;
    double number(const std::string& what) const;
    bool boolean(const std::string& what) const;
    const Array& array(const std::string& what) const;
    const Object& object(const std::string& what) const;

    bool is_object() const { return std::holds_alternative<Object>(value_); }

private:
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> value_ = nullptr;
};

// Adds quotes and escapes.
std::string json_quote(std::string_view text);

// Collects bytes and gives back whole UTF-8 characters, since one character can
// be split between two tokens. Invalid bytes become U+FFFD.
class Utf8Buffer {
public:
    std::string add(std::string_view bytes) { pending_ += bytes; return take(false); }
    std::string flush() { return take(true); }

private:
    std::string take(bool everything);
    std::string pending_;
};
