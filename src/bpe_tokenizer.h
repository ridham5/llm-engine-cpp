#pragma once

#include <array>
#include <cstdint>
#include <unordered_map>

#include "tokenizer.h"

// Byte-level BPE as used by GPT-2 and SmolLM2 (Hugging Face's tokenizer.json).
class BpeTokenizer : public Tokenizer {
public:
    BpeTokenizer(const std::string& path, int vocab_size);

    // Special tokens such as <|im_end|> are treated as ordinary text here, so
    // what a user types can't end their message early.
    std::vector<int> encode(std::string_view text) const override;
    std::string decode(int previous, int token) const override;
    std::vector<int> stop_tokens() const override;
    bool can_chat() const override { return message_start_ >= 0 && message_end_ >= 0; }
    std::vector<int> encode_chat(const std::vector<Message>& messages) const override;

private:
    struct Merge {
        int rank;  // lower merges first
        int id;    // the joined token
    };
    static uint64_t pair_key(int a, int b) {
        return static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32 | static_cast<uint32_t>(b);
    }
    void encode_word(std::string_view word, std::vector<int>& out) const;

    std::vector<std::string> pieces_;  // raw bytes, empty for special tokens
    std::array<int, 256> byte_ids_{};
    std::unordered_map<uint64_t, Merge> merges_;
    int message_start_ = -1, message_end_ = -1, end_of_text_ = -1;
};

// Splits text the way GPT-2's pattern does, with every digit on its own.
std::vector<std::string_view> split_words(std::string_view text);
