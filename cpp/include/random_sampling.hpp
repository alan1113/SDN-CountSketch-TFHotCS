#pragma once

#include "flat_index.hpp"
#include "min_heap.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace sketch {

/**
 * @brief Flat-array Concise Sampling (Gibbons & Matias [GM98], ICALP 2002 Section 2 baseline)
 *        with fixed memory budget cap and zero std::unordered_map overhead.
 *        Exact footprint: max_entries * 24 bytes (16B Entry + 8B FlatIndex).
 */
class ConciseSampling {
public:
    struct Entry {
        uint64_t key;
        int64_t count;
    };
    static_assert(sizeof(Entry) == 16, "ConciseSampling::Entry must be 16 bytes");

    static constexpr size_t BYTES_PER_ENTRY = sizeof(Entry) + FlatIndex::BYTES_PER_ENTRY; // 24 bytes

    ConciseSampling(size_t total_mem_bytes, uint64_t seed)
        : max_entries_(std::max<size_t>(1, total_mem_bytes / BYTES_PER_ENTRY)),
          index_(max_entries_),
          rng_(seed),
          uni_(0.0, 1.0) {
        entries_.reserve(max_entries_);
    }

    inline void update(uint64_t key) {
        if (tau_ < 1.0 && uni_(rng_) >= tau_) {
            return;
        }
        int32_t idx = index_.find_value(key, entries_.data());
        if (idx >= 0) {
            entries_[idx].count += 1;
            return;
        }
        while (entries_.size() >= max_entries_) {
            halve_sample_rate();
        }
        int32_t new_idx = static_cast<int32_t>(entries_.size());
        entries_.push_back({key, 1});
        index_.insert(key, new_idx);
    }

    int64_t estimate(uint64_t key) const {
        int32_t idx = index_.find_value(key, entries_.data());
        if (idx < 0) return 0;
        return static_cast<int64_t>(std::llround(static_cast<double>(entries_[idx].count) / tau_));
    }

    std::vector<IndexedMinHeap::Entry> top_k(size_t k) const {
        std::vector<IndexedMinHeap::Entry> out;
        out.reserve(entries_.size());
        for (const auto& e : entries_) {
            int64_t est = static_cast<int64_t>(std::llround(static_cast<double>(e.count) / tau_));
            out.push_back({e.key, est});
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
    size_t distinct_kept() const { return entries_.size(); }
    double final_tau() const { return tau_; }

private:
    size_t max_entries_;
    double tau_ = 1.0;
    std::vector<Entry> entries_;
    FlatIndex index_;
    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> uni_;

    void halve_sample_rate() {
        tau_ *= 0.5;
        size_t w = 0;
        for (size_t r = 0; r < entries_.size(); ++r) {
            std::binomial_distribution<int64_t> binom(entries_[r].count, 0.5);
            int64_t kept = binom(rng_);
            if (kept > 0) {
                entries_[w] = {entries_[r].key, kept};
                ++w;
            }
        }
        entries_.resize(w);
        index_.clear();
        for (size_t i = 0; i < entries_.size(); ++i) {
            index_.insert(entries_[i].key, static_cast<int32_t>(i));
        }
    }
};

} // namespace sketch
