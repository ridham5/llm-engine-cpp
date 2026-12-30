#include "bpe_tokenizer.h"

#include <algorithm>
#include <fstream>
#include <functional>
#include <iterator>
#include <queue>
#include <sstream>
#include <stdexcept>

#include "json.h"
#include "unicode_tables.h"

namespace {

enum class Kind { Letter, Number, Space, Other };

struct Character {
    uint32_t code;
    size_t start;  // where it begins in the text
    Kind kind;
};

template <size_t N>
bool in_table(const CodeRange (&table)[N], uint32_t code) {
    const CodeRange* after = std::upper_bound(std::begin(table), std::end(table), code,
                                              [](uint32_t c, const CodeRange& r) { return c < r.first; });
    return after != std::begin(table) && code <= (after - 1)->last;
}

// Reads one UTF-8 character. Broken bytes count as one character each.
uint32_t next_code(std::string_view text, size_t& at) {
    const auto byte = [&](size_t i) { return static_cast<unsigned char>(text[i]); };
    const unsigned char first = byte(at);
    const size_t length = first < 0x80 ? 1 : first < 0xC0 ? 0 : first < 0xE0 ? 2 : first < 0xF0 ? 3 : first < 0xF8 ? 4 : 0;
    if (length == 0 || at + length > text.size()) {
        ++at;
        return 0xFFFD;
    }
    uint32_t code = length == 1 ? first : first & (0xFF >> (length + 1));
    for (size_t i = 1; i < length; ++i) {
        if ((byte(at + i) & 0xC0) != 0x80) {
            ++at;
            return 0xFFFD;
        }
        code = code << 6 | (byte(at + i) & 0x3F);
    }
    at += length;
    return code;
}

Kind kind_of(uint32_t code) {
    if (in_table(kLetters, code)) return Kind::Letter;
    if (in_table(kNumbers, code)) return Kind::Number;
    if (in_table(kSpaces, code)) return Kind::Space;
    return Kind::Other;
}

// tokenizer.json writes each byte as a printable character. This gives, for each
// of those characters, the byte it stands for.
std::unordered_map<uint32_t, char> printable_to_byte() {
    std::unordered_map<uint32_t, char> map;
    uint32_t next = 256;
    for (int b = 0; b < 256; ++b) {
        const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
        map[printable ? static_cast<uint32_t>(b) : next++] = static_cast<char>(b);
    }
    return map;
}

const Json& need(const Json& object, const char* name) {
    const Json* found = object.find(name);
    if (!found) throw std::runtime_error(std::string("tokenizer.json has no ") + name);
    return *found;
}

}  // namespace

// Follows this pattern on each stretch of text between digits:
//   's|'t|'re|'ve|'m|'ll|'d| ?letters| ?others|spaces not before a word|spaces
std::vector<std::string_view> split_words(std::string_view text) {
    std::vector<Character> chars;
    for (size_t at = 0; at < text.size();) {
        const size_t start = at;
        const uint32_t code = next_code(text, at);
        chars.push_back({code, start, kind_of(code)});
    }
    const size_t n = chars.size();
    auto offset = [&](size_t i) { return i < n ? chars[i].start : text.size(); };
    auto run = [&](size_t i, Kind kind) {
        while (i < n && chars[i].kind == kind) ++i;
        return i;
    };

    std::vector<std::string_view> words;
    for (size_t i = 0; i < n;) {
        size_t end = i + 1;
        const Kind kind = chars[i].kind;
        const Kind next = i + 1 < n ? chars[i + 1].kind : Kind::Number;
        if (kind == Kind::Number) {
            // on its own
        } else if (chars[i].code == ' ' && (next == Kind::Letter || next == Kind::Other)) {
            end = run(i + 1, next);
        } else if (kind == Kind::Space) {
            end = run(i, Kind::Space);
            // Leave the last space for the word after it.
            const bool word_follows = end < n && chars[end].kind != Kind::Number;
            if (word_follows && end - i > 1) --end;
        } else {
            const std::string_view rest = text.substr(offset(i));
            size_t contraction = 0;
            for (std::string_view c : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
                if (rest.starts_with(c)) contraction = c.size();
            }
            end = contraction > 0 ? i + contraction : run(i, kind);
        }
        words.push_back(text.substr(offset(i), offset(end) - offset(i)));
        i = end;
    }
    return words;
}

BpeTokenizer::BpeTokenizer(const std::string& path, int vocab_size) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Could not open " + path);
    std::stringstream text;
    text << file.rdbuf();
    const Json json = Json::parse(text.str());
    const Json& model = need(json, "model");
    if (need(model, "type").string("type") != "BPE") {
        throw std::runtime_error("Only BPE tokenizers are supported");
    }

    const auto to_byte = printable_to_byte();
    auto raw = [&](std::string_view printable) {
        std::string bytes;
        for (size_t at = 0; at < printable.size();) {
            const auto found = to_byte.find(next_code(printable, at));
            if (found == to_byte.end()) throw std::runtime_error("Not a byte-level tokenizer");
            bytes += found->second;
        }
        return bytes;
    };

    pieces_.resize(vocab_size);
    byte_ids_.fill(-1);
    const Json::Object& vocab = need(model, "vocab").object("vocab");
    auto id_of = [&](const std::string& piece) {
        const auto found = vocab.find(piece);
        const int id = found == vocab.end() ? -1 : static_cast<int>(found->second.number("id"));
        if (id < 0 || id >= vocab_size) throw std::runtime_error("Bad token in tokenizer.json");
        return id;
    };
    for (const auto& entry : vocab) {
        const int id = id_of(entry.first);
        pieces_[id] = raw(entry.first);
        if (pieces_[id].size() == 1) byte_ids_[static_cast<unsigned char>(pieces_[id][0])] = id;
    }
    int rank = 0;
    for (const Json& merge : need(model, "merges").array("merges")) {
        const std::string& both = merge.string("merge");
        const size_t space = both.find(' ');
        if (space == std::string::npos) throw std::runtime_error("Bad merge in tokenizer.json");
        const std::string a = both.substr(0, space), b = both.substr(space + 1);
        merges_.emplace(pair_key(id_of(a), id_of(b)), Merge{rank++, id_of(a + b)});
    }

    for (const Json& token : need(json, "added_tokens").array("added_tokens")) {
        const int id = static_cast<int>(need(token, "id").number("id"));
        if (id < 0 || id >= vocab_size) throw std::runtime_error("Bad special token");
        const std::string& name = need(token, "content").string("content");
        pieces_[id].clear();
        if (name == "<|im_start|>") message_start_ = id;
        if (name == "<|im_end|>") message_end_ = id;
        if (name == "<|endoftext|>") end_of_text_ = id;
    }
}

std::vector<int> BpeTokenizer::encode(std::string_view text) const {
    std::vector<int> tokens;
    for (std::string_view word : split_words(text)) encode_word(word, tokens);
    return tokens;
}

// Starts with single bytes and keeps joining the pair with the lowest rank. A
// queue of possible joins keeps this fast even for one very long word.
void BpeTokenizer::encode_word(std::string_view word, std::vector<int>& out) const {
    struct Node {
        int id, previous, next;
    };
    std::vector<Node> nodes;
    for (const char c : word) {
        const int id = byte_ids_[static_cast<unsigned char>(c)];
        if (id < 0) continue;  // a byte that never appears in UTF-8 text
        const int i = static_cast<int>(nodes.size());
        nodes.push_back({id, i - 1, i + 1});
    }
    if (nodes.empty()) return;
    nodes.back().next = -1;

    struct Candidate {
        int rank, at, left, right, id;
        bool operator>(const Candidate& o) const {
            return rank != o.rank ? rank > o.rank : at > o.at;
        }
    };
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> queue;
    auto consider = [&](int at) {
        if (at < 0 || nodes[at].next < 0) return;
        const int left = nodes[at].id, right = nodes[nodes[at].next].id;
        const auto found = merges_.find(pair_key(left, right));
        if (found != merges_.end()) {
            queue.push({found->second.rank, at, left, right, found->second.id});
        }
    };
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) consider(i);
    while (!queue.empty()) {
        const Candidate c = queue.top();
        queue.pop();
        const int next = nodes[c.at].next;
        // Skip joins that no longer exist because one side was joined already.
        if (nodes[c.at].id != c.left || next < 0 || nodes[next].id != c.right) continue;
        nodes[c.at].id = c.id;
        nodes[c.at].next = nodes[next].next;
        nodes[next].id = -1;
        if (nodes[c.at].next >= 0) nodes[nodes[c.at].next].previous = c.at;
        consider(nodes[c.at].previous);
        consider(c.at);
    }
    for (int i = 0; i >= 0; i = nodes[i].next) out.push_back(nodes[i].id);
}

std::string BpeTokenizer::decode(int, int token) const { return pieces_.at(token); }

std::vector<int> BpeTokenizer::stop_tokens() const {
    std::vector<int> tokens;
    for (const int id : {message_end_, end_of_text_}) {
        if (id >= 0) tokens.push_back(id);
    }
    return tokens;
}

// The ChatML layout that SmolLM2 was trained on.
std::vector<int> BpeTokenizer::encode_chat(const std::vector<Message>& messages) const {
    if (!can_chat()) return Tokenizer::encode_chat(messages);
    std::vector<int> tokens;
    auto append = [&](const std::string& text) {
        const std::vector<int> ids = encode(text);
        tokens.insert(tokens.end(), ids.begin(), ids.end());
    };
    auto add = [&](const std::string& role, const std::string& content) {
        tokens.push_back(message_start_);
        append(role + "\n" + content);
        tokens.push_back(message_end_);
        append("\n");
    };
    if (messages.empty() || messages[0].role != "system") {
        add("system", "You are a helpful AI assistant named SmolLM, trained by Hugging Face");
    }
    for (const Message& m : messages) add(m.role, m.content);
    tokens.push_back(message_start_);
    append("assistant\n");
    return tokens;
}
