#include <exception>
#include <iostream>

#include "model.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ./engine <model file>\n";
        return 1;
    }

    try {
        Model model = load_model(argv[1]);
        std::cout << "dim: " << model.config.dim << "\n";
        std::cout << "n_layers: " << model.config.n_layers << "\n";
        std::cout << "n_heads: " << model.config.n_heads << "\n";
        std::cout << "vocab_size: " << model.config.vocab_size << "\n";
        std::cout << "weights: " << model.weights.size() << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}