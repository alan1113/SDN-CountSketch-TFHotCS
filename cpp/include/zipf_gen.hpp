#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace sketch {

/**
 * @brief Vose Alias Method Zipfian generator in O(m) setup and O(1) per sample.
 */
class ZipfGenerator {
public:
    ZipfGenerator(size_t m, double z, uint64_t seed)
        : m_(m), rng_(seed), dist_idx_(0, m - 1), dist_u_(0.0, 1.0) {
        std::vector<double> probs(m_);
        double sum = 0.0;
        for (size_t i = 0; i < m_; ++i) {
            double p = 1.0 / std::pow(static_cast<double>(i + 1), z);
            probs[i] = p;
            sum += p;
        }
        for (size_t i = 0; i < m_; ++i) {
            probs[i] = probs[i] * static_cast<double>(m_) / sum;
        }

        prob_.resize(m_);
        alias_.resize(m_);
        std::vector<size_t> small;
        std::vector<size_t> large;
        small.reserve(m_);
        large.reserve(m_);

        for (size_t i = 0; i < m_; ++i) {
            if (probs[i] < 1.0) {
                small.push_back(i);
            } else {
                large.push_back(i);
            }
        }

        while (!small.empty() && !large.empty()) {
            size_t l = small.back();
            small.pop_back();
            size_t g = large.back();
            large.pop_back();

            prob_[l] = probs[l];
            alias_[l] = g;
            probs[g] = (probs[g] + probs[l]) - 1.0;
            if (probs[g] < 1.0) {
                small.push_back(g);
            } else {
                large.push_back(g);
            }
        }

        while (!large.empty()) {
            prob_[large.back()] = 1.0;
            large.pop_back();
        }
        while (!small.empty()) {
            prob_[small.back()] = 1.0;
            small.pop_back();
        }
    }

    inline uint64_t next() {
        size_t i = dist_idx_(rng_);
        uint64_t rank = (dist_u_(rng_) < prob_[i]) ? i : alias_[i];
        return rank + 1ULL; // 1-indexed item IDs
    }

private:
    size_t m_;
    std::vector<double> prob_;
    std::vector<size_t> alias_;
    std::mt19937_64 rng_;
    std::uniform_int_distribution<size_t> dist_idx_;
    std::uniform_real_distribution<double> dist_u_;
};

} // namespace sketch
