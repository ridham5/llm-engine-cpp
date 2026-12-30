#include "tokenizer.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace {

// Tokens 0-2 are special, and the next 256 stand for single raw bytes.
constexpr int kFirstByteToken = 3;

template <typename T>
T read_value(std::ifstream& file) {
    T value{};
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!file) throw std::runtime_error("Tokenizer file is too short");
    return value;
}

// Bytes in the UTF-8 character that starts with this byte.
size_t character_length(unsigned char first) {
    if (first >= 0xF0) return 4;
    if (first >= 0xE0) return 3;
    if (first >= 0xC0) return 2;
    return 1;
}

}  // namespace

Tokenizer Tokenizer::load(const std::string& path, int vocab_size) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Could not open " + path);

    Tokenizer t;
    t.pieces_.reserve(vocab_size);
    t.scores_.reserve(vocab_size);
    const auto longest = read_value<int32_t>(file);
    for (int id = 0; id < vocab_size; ++id) {
        t.scores_.push_back(read_value<float>(file));
        const auto length = read_value<int32_t>(file);
        if (length < 0 || length > longest) throw std::runtime_error("Tokenizer file is corrupt");
        std::string piece(length, '\0');
        file.read(piece.data(), length);
        if (!file) throw std::runtime_error("Tokenizer file is too short");
        t.ids_.emplace(piece, id);
        t.pieces_.push_back(std::move(piece));
    }
    return t;
}

std::vector<int> Tokenizer::encode(std::string_view text) const {
    std::vector<int> tokens{kStart};
    if (text.empty()) return tokens;

    // The model was trained with a space in front of the first word.
    if (auto space = ids_.find(" "); space != ids_.end()) tokens.push_back(space->second);

    // Start with one token per character, or raw bytes if it isn't in the vocabulary.
    for (size_t i = 0; i < text.size();) {
        const std::string_view character =
            text.substr(i, character_length(static_cast<unsigned char>(text[i])));
        if (auto found = ids_.find(std::string(character)); found != ids_.end()) {
            tokens.push_back(found->second);
        } else {
            for (unsigned char byte : character) tokens.push_back(byte + kFirstByteToken);
        }
        i += character.size();
    }

    // Keep joining the neighbouring pair with the best score until none can join.
    while (true) {
        float best_score = -1e10f;
        int best_id = -1;
        size_t best_at = 0;
        for (size_t i = 1; i + 1 < tokens.size(); ++i) {
            auto found = ids_.find(pieces_[tokens[i]] + pieces_[tokens[i + 1]]);
            if (found != ids_.end() && scores_[found->second] > best_score) {
                best_score = scores_[found->second];
                best_id = found->second;
                best_at = i;
            }
        }
        if (best_id < 0) return tokens;
        tokens[best_at] = best_id;
        tokens.erase(tokens.begin() + static_cast<std::ptrdiff_t>(best_at) + 1);
    }
}

std::string Tokenizer::decode(int previous, int token) const {
    std::string piece = pieces_.at(token);
    if (previous == kStart && !piece.empty() && piece[0] == ' ') piece.erase(0, 1);
    unsigned byte = 0;
    if (piece.size() == 6 && std::sscanf(piece.c_str(), "<0x%02X>", &byte) == 1) {
        return std::string(1, static_cast<char>(byte));
    }
    return piece;
}
