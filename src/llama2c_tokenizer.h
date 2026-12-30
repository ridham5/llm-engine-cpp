#pragma once

#include <unordered_map>

#include "tokenizer.h"

// The tokenizer of the story models (llama2.c's tokenizer.bin).
class Llama2cTokenizer : public Tokenizer {
public:
    static constexpr int kStart = 1;  // marks the start of a text
    static constexpr int kEnd = 2;

    Llama2cTokenizer(const std::string& path, int vocab_size);

    // Adds the start token, then the text.
    std::vector<int> encode(std::string_view text) const override;
    // Drops the space after the start token.
    std::string decode(int previous, int token) const override;
    std::vector<int> stop_tokens() const override { return {kStart, kEnd}; }

private:
    std::vector<std::string> pieces_;
    std::vector<float> scores_;
    std::unordered_map<std::string, int> ids_;
};
