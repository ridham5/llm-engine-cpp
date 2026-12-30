#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "ops.h"

// Picks the next token from the model's scores.
class Sampler {
public:
    // temperature 0 always picks the top score. Higher values take more risks.
    // top_p limits the choice to the likeliest tokens that add up to this share.
    Sampler(float temperature, float top_p, uint64_t seed)
        : temperature_(temperature), top_p_(top_p), random_(seed) {}

    static int best(const std::vector<float>& scores) {
        return static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
    }

    // Overwrites `scores` with probabilities unless temperature is 0.
    int pick(std::vector<float>& scores) {
        if (temperature_ <= 0.0f) return best(scores);
        for (float& s : scores) s /= temperature_;
        softmax(scores.data(), static_cast<int>(scores.size()));

        // Tokens below this can never make the cut, so skip sorting them.
        const float cutoff = (1.0f - top_p_) / static_cast<float>(scores.size());
        order_.clear();
        for (int i = 0; i < static_cast<int>(scores.size()); ++i) {
            if (scores[i] >= cutoff) order_.push_back(i);
        }
        std::sort(order_.begin(), order_.end(), [&](int a, int b) { return scores[a] > scores[b]; });

        float total = 0.0f;
        size_t kept = 0;
        while (kept < order_.size() && total < top_p_) total += scores[order_[kept++]];
        if (kept == 0) return best(scores);

        float target = std::uniform_real_distribution<float>(0.0f, total)(random_);
        for (size_t i = 0; i < kept; ++i) {
            target -= scores[order_[i]];
            if (target < 0.0f) return order_[i];
        }
        return order_[kept - 1];
    }

private:
    float temperature_;
    float top_p_;
    std::mt19937_64 random_;
    std::vector<int> order_;
};
