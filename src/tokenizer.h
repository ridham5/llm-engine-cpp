#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

struct Message {
    std::string role;  // "system", "user" or "assistant"
    std::string content;
};

// Turns text into token IDs and back.
class Tokenizer {
public:
    virtual ~Tokenizer() = default;

    // Picks the right kind: tokenizer.json from Hugging Face, or llama2.c's format.
    static std::unique_ptr<Tokenizer> load(const std::string& path, int vocab_size);

    virtual std::vector<int> encode(std::string_view text) const = 0;

    // `previous` is the token before, or -1. The result can be part of a UTF-8 character.
    virtual std::string decode(int previous, int token) const = 0;

    // Tokens that mean the text is finished.
    virtual std::vector<int> stop_tokens() const = 0;

    // Whether the model was trained to hold a conversation, and how to write one
    // down so that it answers next.
    virtual bool can_chat() const { return false; }
    virtual std::vector<int> encode_chat(const std::vector<Message>& messages) const;
};

// Where a model's tokenizer normally is: in its folder, or beside its file.
std::string tokenizer_for(const std::string& model_path);
