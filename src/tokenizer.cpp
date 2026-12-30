#include "tokenizer.h"

#include <filesystem>
#include <stdexcept>

#include "bpe_tokenizer.h"
#include "llama2c_tokenizer.h"

std::unique_ptr<Tokenizer> Tokenizer::load(const std::string& path, int vocab_size) {
    if (path.ends_with(".json")) return std::make_unique<BpeTokenizer>(path, vocab_size);
    return std::make_unique<Llama2cTokenizer>(path, vocab_size);
}

std::vector<int> Tokenizer::encode_chat(const std::vector<Message>&) const {
    throw std::invalid_argument("this model can't chat, it only continues text");
}

std::string tokenizer_for(const std::string& model_path) {
    const std::filesystem::path path(model_path);
    if (std::filesystem::is_directory(path)) return (path / "tokenizer.json").string();
    return (path.parent_path() / "tokenizer.bin").string();
}
