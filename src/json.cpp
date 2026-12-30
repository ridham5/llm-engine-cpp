#include "json.h"

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace {

constexpr int kMaxDepth = 32;

void append_utf8(std::string& out, uint32_t c) {
    if (c < 0x80) {
        out += static_cast<char>(c);
    } else if (c < 0x800) {
        out += static_cast<char>(0xC0 | c >> 6);
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        out += static_cast<char>(0xE0 | c >> 12);
        out += static_cast<char>(0x80 | (c >> 6 & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | c >> 18);
        out += static_cast<char>(0x80 | (c >> 12 & 0x3F));
        out += static_cast<char>(0x80 | (c >> 6 & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    }
}

class Parser {
public:
    explicit Parser(std::string_view text) : text_(text) {}

    Json document() {
        Json value = this->value(0);
        skip_space();
        if (at_ != text_.size()) fail();
        return value;
    }

private:
    [[noreturn]] void fail() const {
        throw std::invalid_argument("invalid JSON at character " + std::to_string(at_));
    }
    void skip_space() {
        while (at_ < text_.size() && std::string_view(" \t\r\n").find(text_[at_]) != std::string_view::npos) ++at_;
    }
    char peek() const { return at_ < text_.size() ? text_[at_] : '\0'; }
    void expect(char c) {
        if (peek() != c || at_ >= text_.size()) fail();
        ++at_;
    }
    bool literal(std::string_view word) {
        if (text_.substr(at_, word.size()) != word) return false;
        at_ += word.size();
        return true;
    }

    Json value(int depth) {
        if (depth > kMaxDepth) fail();
        skip_space();
        switch (peek()) {
            case '{': return object(depth);
            case '[': return array(depth);
            case '"': return Json(string());
            case 't': if (literal("true")) return Json(true); fail();
            case 'f': if (literal("false")) return Json(false); fail();
            case 'n': if (literal("null")) return Json(); fail();
            default: return Json(number());
        }
    }

    Json object(int depth) {
        Json::Object members;
        expect('{');
        skip_space();
        if (peek() == '}') { ++at_; return Json(std::move(members)); }
        while (true) {
            skip_space();
            std::string key = string();
            skip_space();
            expect(':');
            members.insert_or_assign(std::move(key), value(depth + 1));
            skip_space();
            if (peek() == ',') { ++at_; continue; }
            expect('}');
            return Json(std::move(members));
        }
    }

    Json array(int depth) {
        Json::Array items;
        expect('[');
        skip_space();
        if (peek() == ']') { ++at_; return Json(std::move(items)); }
        while (true) {
            items.push_back(value(depth + 1));
            skip_space();
            if (peek() == ',') { ++at_; continue; }
            expect(']');
            return Json(std::move(items));
        }
    }

    double number() {
        const size_t start = at_;
        auto digits = [&] {
            if (peek() < '0' || peek() > '9') fail();
            while (peek() >= '0' && peek() <= '9') ++at_;
        };
        if (peek() == '-') ++at_;
        if (peek() == '0') ++at_; else digits();
        if (peek() == '.') { ++at_; digits(); }
        if (peek() == 'e' || peek() == 'E') {
            ++at_;
            if (peek() == '+' || peek() == '-') ++at_;
            digits();
        }
        try {
            return std::stod(std::string(text_.substr(start, at_ - start)));
        } catch (const std::out_of_range&) {
            fail();
        }
    }

    uint32_t hex4() {
        uint32_t c = 0;
        if (at_ + 4 > text_.size()) fail();
        const char* begin = text_.data() + at_;
        const auto [end, error] = std::from_chars(begin, begin + 4, c, 16);
        if (error != std::errc() || end != begin + 4) fail();
        at_ += 4;
        return c;
    }

    std::string string() {
        std::string out;
        expect('"');
        while (true) {
            if (at_ >= text_.size()) fail();
            const char c = text_[at_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) fail();
            if (c != '\\') { out += c; continue; }
            if (at_ >= text_.size()) fail();
            switch (text_[at_++]) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t code = hex4();
                    if (code >= 0xD800 && code < 0xDC00) {  // first half of a pair
                        if (!literal("\\u")) fail();
                        const uint32_t low = hex4();
                        if (low < 0xDC00 || low > 0xDFFF) fail();
                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    } else if (code >= 0xDC00 && code < 0xE000) {
                        fail();
                    }
                    append_utf8(out, code);
                    break;
                }
                default: fail();
            }
        }
    }

    std::string_view text_;
    size_t at_ = 0;
};

[[noreturn]] void wrong_type(const std::string& what, const char* wanted) {
    throw std::invalid_argument(what + " must be " + wanted);
}

}  // namespace

Json Json::parse(std::string_view text) { return Parser(text).document(); }

const Json* Json::find(const std::string& key) const {
    const auto* object = std::get_if<Object>(&value_);
    if (!object) return nullptr;
    const auto found = object->find(key);
    return found == object->end() ? nullptr : &found->second;
}

const std::string& Json::string(const std::string& what) const {
    if (const auto* s = std::get_if<std::string>(&value_)) return *s;
    wrong_type(what, "a string");
}

double Json::number(const std::string& what) const {
    if (const auto* n = std::get_if<double>(&value_)) return *n;
    wrong_type(what, "a number");
}

bool Json::boolean(const std::string& what) const {
    if (const auto* b = std::get_if<bool>(&value_)) return *b;
    wrong_type(what, "true or false");
}

const Json::Array& Json::array(const std::string& what) const {
    if (const auto* a = std::get_if<Array>(&value_)) return *a;
    wrong_type(what, "a list");
}

const Json::Object& Json::object(const std::string& what) const {
    if (const auto* o = std::get_if<Object>(&value_)) return *o;
    wrong_type(what, "an object");
}

std::string json_quote(std::string_view text) {
    std::string out = "\"";
    for (const char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char escaped[8];
                    std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
                    out += escaped;
                } else {
                    out += c;
                }
        }
    }
    return out + '"';
}

std::string Utf8Buffer::take(bool everything) {
    std::string out;
    size_t at = 0;
    while (at < pending_.size()) {
        const auto first = static_cast<unsigned char>(pending_[at]);
        const size_t length = first < 0x80                    ? 1
                              : first >= 0xC2 && first < 0xE0 ? 2
                              : first >= 0xE0 && first < 0xF0 ? 3
                              : first >= 0xF0 && first < 0xF5 ? 4
                                                              : 0;
        size_t good = length > 0 ? 1 : 0;
        while (good > 0 && good < length && at + good < pending_.size()) {
            const auto next = static_cast<unsigned char>(pending_[at + good]);
            const bool allowed = (next & 0xC0) == 0x80 &&
                                 !(good == 1 && ((first == 0xE0 && next < 0xA0) ||
                                                 (first == 0xED && next > 0x9F) ||
                                                 (first == 0xF0 && next < 0x90) ||
                                                 (first == 0xF4 && next > 0x8F)));
            if (!allowed) break;
            ++good;
        }
        if (length > 0 && good == length) {
            out.append(pending_, at, length);
            at += length;
        } else if (length > 0 && at + good == pending_.size() && !everything) {
            break;  // the rest may still arrive
        } else {
            out += "\xEF\xBF\xBD";
            at += good > 0 ? good : 1;
        }
    }
    pending_.erase(0, at);
    return out;
}
