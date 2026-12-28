#include <cstdint>
#include <iostream>
#include <fstream>

struct Config {
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t vocab_size;
    int32_t seq_len;
};

int main(int argc, char** argv) {
    if (argc < 2){
        std::cerr <<"Usage: ./engine <model file>\n";
        return 1;
    }
    std::ifstream file(argv[1], std::ios::binary);
    if (!file){
        std::cerr <<"Could not open " << argv[1] << "\n";
        return 1;
    }

    Config config{};
    file.read(reinterpret_cast<char*>(&config), sizeof(config));
    if (!file) {
        std::cerr << "Could not read the config\n";
        return 1;
    }

    std::cout << "dim: " << config.dim << "\n";
    std::cout << "hidden_dim: " << config.hidden_dim << "\n";
    std::cout << "n_layers: " << config.n_layers << "\n";
    std::cout << "n_heads: " << config.n_heads << "\n";
    std::cout << "n_kv_heads: " << config.n_kv_heads << "\n";
    std::cout << "vocab_size: " << config.vocab_size << "\n";
    std::cout << "seq_len: " << config.seq_len << "\n";
}