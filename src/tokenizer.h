#pragma once

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// Turns text into token IDs and back (byte-pair encoding, llama2.c file format).
class Tokenizer {
public:
    static constexpr int kStart = 1;  // marks the start of a text
    static constexpr int kEnd = 2;

    static Tokenizer load(const std::string& path, int vocab_size);

    // Adds the start token, then the text.
    std::vector<int> encode(std::string_view text) const;

    // `previous` matters because the space after the start token is dropped.
    std::string decode(int previous, int token) const;

private:
    std::vector<std::string> pieces_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int> ids_;
};
