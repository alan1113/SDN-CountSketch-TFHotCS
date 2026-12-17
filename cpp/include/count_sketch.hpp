#pragma once

#include "hash.hpp"
#include "min_heap.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sketch {

/**
 * @brief Count-Sketch (Charikar, Chen, Farach-Colton, ICALP 2002).
 */
class CountSketch {
public:
    CountSketch(uint32_t t, uint32_t b, uint32_t heap_k, uint64_t seed)
        : t_(t), b_(b), table_(static_cast<size_t>(t) * b, 0), heap_(heap_k) {
        if (t_ == 0 || b_ == 0) {
            throw std::invalid_argument("CountSketch dimensions t and b must be positive");
        }
        hashes_.reserve(t_);
        for (uint32_t i = 0; i < t_; ++i) {
            // Derive distinct per-row seeds via SplitMix64 mixing
            uint64_t z = seed + 0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(i) + 1ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            hashes_.emplace_back(z);
        }
    }

    inline void add_only(uint64_t key, int32_t delta = 1) {
        for (uint32_t i = 0; i < t_; ++i) {
            uint32_t idx = hashes_[i].bucket(key, b_);
            int32_t s = hashes_[i].sign(key);
            table_[static_cast<size_t>(i) * b_ + idx] += s * delta;
        }
    }

    inline void update(uint64_t key) {
        add_only(key, 1);
        if (heap_.contains(key)) {
            heap_.increment(key, 1);
        } else if (heap_.capacity() > 0) {
            int64_t est = estimate(key);
            heap_.add_paper_rule(key, est);
        }
    }

    inline void update_turnstile(uint64_t key, int32_t delta) {
        add_only(key, delta);
        if (heap_.capacity() > 0) {
            int64_t abs_est = std::llabs(estimate(key));
            if (heap_.contains(key) || heap_.size() < heap_.capacity() ||
                abs_est > heap_.entries()[0].count) {
                heap_.update_or_insert(key, abs_est);
            }
        }
    }

    void update_heap_with_estimate(uint64_t key) {
        if (heap_.capacity() == 0) return;
        int64_t est = estimate(key);
        heap_.update_or_insert(key, est);
    }

    int64_t estimate(uint64_t key) const {
        if (t_ <= 64) {
            int64_t buf[64]{};
            for (uint32_t i = 0; i < t_; ++i) {
                uint32_t idx = hashes_[i].bucket(key, b_);
                int32_t s = hashes_[i].sign(key);
                buf[i] = static_cast<int64_t>(table_[static_cast<size_t>(i) * b_ + idx]) * s;
            }
            return median_from_buf(buf, t_);
        }
        std::vector<int64_t> buf(t_);
        for (uint32_t i = 0; i < t_; ++i) {
            uint32_t idx = hashes_[i].bucket(key, b_);
            int32_t s = hashes_[i].sign(key);
            buf[i] = static_cast<int64_t>(table_[static_cast<size_t>(i) * b_ + idx]) * s;
        }
        return median_from_buf(buf.data(), t_);
    }

    void subtract(const CountSketch& other) {
        if (t_ != other.t_ || b_ != other.b_) {
            throw std::invalid_argument("Cannot subtract CountSketches of different shapes");
        }
        for (size_t i = 0; i < table_.size(); ++i) {
            table_[i] -= other.table_[i];
        }
    }

    void add_sketch(const CountSketch& other) {
        if (t_ != other.t_ || b_ != other.b_) {
            throw std::invalid_argument("Cannot add CountSketches of different shapes");
        }
        for (size_t i = 0; i < table_.size(); ++i) {
            table_[i] += other.table_[i];
        }
    }

    static uint32_t compute_b_from_budget(uint32_t t, size_t total_mem_bytes, uint32_t heap_k) {
        size_t heap_bytes = static_cast<size_t>(heap_k) * IndexedMinHeap::BYTES_PER_ENTRY;
        size_t rem = (total_mem_bytes > heap_bytes) ? (total_mem_bytes - heap_bytes) : 0;
        size_t b = rem / (static_cast<size_t>(t) * sizeof(int32_t));
        return static_cast<uint32_t>(std::max<size_t>(1, b));
    }

    size_t table_memory_bytes() const {
        return table_.size() * sizeof(int32_t);
    }

    size_t memory_bytes() const {
        return table_memory_bytes() + heap_.memory_bytes();
    }

    std::vector<IndexedMinHeap::Entry> top_k(size_t k) const {
        auto sorted = heap_.sorted_desc();
        if (sorted.size() > k) {
            sorted.resize(k);
        }
        return sorted;
    }

    const IndexedMinHeap& heap() const { return heap_; }
    uint32_t t() const { return t_; }
    uint32_t b() const { return b_; }

private:
    uint32_t t_;
    uint32_t b_;
    std::vector<int32_t> table_;
    std::vector<PairwiseHash> hashes_;
    IndexedMinHeap heap_;

    static inline int64_t median_from_buf(int64_t* buf, uint32_t len) {
        uint32_t mid = len / 2;
        std::nth_element(buf, buf + mid, buf + len);
        if (len % 2 == 1) {
            return buf[mid];
        }
        int64_t upper = buf[mid];
        int64_t lower = *std::max_element(buf, buf + mid);
        return (lower + upper) / 2;
    }
};

} // namespace sketch
