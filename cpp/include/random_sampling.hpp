#pragma once

#include "min_heap.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <unordered_map>
#include <vector>

namespace sketch {

/**
 * @brief Concise Sampling (Gibbons & Matias [GM98], ICALP 2002 Section 2 baseline)
 *        with fixed memory budget cap.
 */
class ConciseSampling {
public:
    static constexpr size_t BYTES_PER_ENTRY = 16;

    ConciseSampling(size_t total_mem_bytes, uint64_t seed)
        : max_entries_(std::max<size_t>(1, total_mem_bytes / BYTES_PER_ENTRY)),
          rng_(seed),
          uni_(0.0, 1.0) {
        counts_.reserve(max_entries_ * 2);
    }

    inline void update(uint64_t key) {
        if (tau_ < 1.0 && uni_(rng_) >= tau_) {
            return;
        }
        auto it = counts_.find(key);
        if (it != counts_.end()) {
            it->second += 1;
            return;
        }
        while (counts_.size() >= max_entries_) {
            halve_sample_rate();
        }
        counts_[key] = 1;
    }

    int64_t estimate(uint64_t key) const {
        auto it = counts_.find(key);
        if (it == counts_.end()) return 0;
        return static_cast<int64_t>(std::llround(static_cast<double>(it->second) / tau_));
    }

    std::vector<IndexedMinHeap::Entry> top_k(size_t k) const {
        std::vector<IndexedMinHeap::Entry> out;
        out.reserve(counts_.size());
        for (const auto& kv : counts_) {
            int64_t est = static_cast<int64_t>(std::llround(static_cast<double>(kv.second) / tau_));
            out.push_back({kv.first, est});
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            if (a.count != b.count) return a.count > b.count;
            return a.key < b.key;
        });
        if (out.size() > k) {
            out.resize(k);
        }
        return out;
    }

    size_t memory_bytes() const { return max_entries_ * BYTES_PER_ENTRY; }
    size_t max_entries() const { return max_entries_; }
    size_t distinct_kept() const { return counts_.size(); }
    double final_tau() const { return tau_; }

private:
    size_t max_entries_;
    double tau_ = 1.0;
    std::unordered_map<uint64_t, int64_t> counts_;
    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> uni_;

    void halve_sample_rate() {
        tau_ *= 0.5;
        for (auto it = counts_.begin(); it != counts_.end();) {
            std::binomial_distribution<int64_t> binom(it->second, 0.5);
            int64_t kept = binom(rng_);
            if (kept <= 0) {
                it = counts_.erase(it);
            } else {
                it->second = kept;
                ++it;
            }
        }
    }
};

} // namespace sketch
