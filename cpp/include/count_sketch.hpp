#pragma once

#include "hash.hpp"
#include "min_heap.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace sketch {

/**
 * @brief Count-Sketch (Charikar, Chen, Farach-Colton, ICALP 2002).
 */
template <typename CounterT = int32_t>
class CountSketchBase {
    static_assert(std::is_same_v<CounterT, int32_t> || std::is_same_v<CounterT, int64_t>,
                  "CounterT must be int32_t or int64_t");

public:
    CountSketchBase(uint32_t t, uint32_t b, uint32_t heap_k, uint64_t seed)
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

    inline void add_only(uint64_t key, int64_t delta = 1) {
        for (uint32_t i = 0; i < t_; ++i) {
            uint32_t idx = hashes_[i].bucket(key, b_);
            int32_t s = hashes_[i].sign(key);
            table_[static_cast<size_t>(i) * b_ + idx] += static_cast<CounterT>(s * delta);
        }
    }

    inline int64_t add_and_est(uint64_t key, int64_t delta = 1) {
        if (t_ <= 64) {
            int64_t buf[64]{};
            for (uint32_t i = 0; i < t_; ++i) {
                uint32_t idx = hashes_[i].bucket(key, b_);
                int32_t s = hashes_[i].sign(key);
                size_t off = static_cast<size_t>(i) * b_ + idx;
                CounterT new_val = table_[off] + static_cast<CounterT>(s * delta);
                table_[off] = new_val;
                buf[i] = static_cast<int64_t>(new_val) * s;
            }
            return median_from_buf(buf, t_);
        }
        std::vector<int64_t> buf(t_);
        for (uint32_t i = 0; i < t_; ++i) {
            uint32_t idx = hashes_[i].bucket(key, b_);
            int32_t s = hashes_[i].sign(key);
            size_t off = static_cast<size_t>(i) * b_ + idx;
            CounterT new_val = table_[off] + static_cast<CounterT>(s * delta);
            table_[off] = new_val;
            buf[i] = static_cast<int64_t>(new_val) * s;
        }
        return median_from_buf(buf.data(), t_);
    }

    inline void update(uint64_t key, int64_t delta = 1) {
        if (heap_.capacity() == 0) {
            add_only(key, delta);
            return;
        }
        if (heap_.try_increment(key, delta)) {
            add_only(key, delta);
            return;
        }
        int64_t est = add_and_est(key, delta);
        heap_.insert_missing(key, est);
    }

    inline void update_turnstile(uint64_t key, int64_t delta) {
        if (heap_.capacity() == 0) {
            add_only(key, delta);
            return;
        }
        int64_t abs_est = std::llabs(add_and_est(key, delta));
        heap_.update_or_insert(key, abs_est);
    }

    inline void update_heap_with_known_est(uint64_t key, int64_t est) {
        if (heap_.capacity() == 0) return;
        heap_.update_or_insert(key, est);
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

    void subtract(const CountSketchBase& other) {
        if (t_ != other.t_ || b_ != other.b_) {
            throw std::invalid_argument("Cannot subtract CountSketches of different shapes");
        }
        if (hashes_ != other.hashes_) {
            throw std::invalid_argument("Cannot subtract CountSketches with different hash seeds");
        }
        for (size_t i = 0; i < table_.size(); ++i) {
            table_[i] -= other.table_[i];
        }
    }

    void add_sketch(const CountSketchBase& other) {
        if (t_ != other.t_ || b_ != other.b_) {
            throw std::invalid_argument("Cannot add CountSketches of different shapes");
        }
        if (hashes_ != other.hashes_) {
            throw std::invalid_argument("Cannot add CountSketches with different hash seeds");
        }
        for (size_t i = 0; i < table_.size(); ++i) {
            table_[i] += other.table_[i];
        }
    }

    static uint32_t compute_b_from_budget(uint32_t t, size_t total_mem_bytes, uint32_t heap_k) {
        size_t heap_bytes = static_cast<size_t>(heap_k) * IndexedMinHeap::BYTES_PER_ENTRY;
        size_t rem = (total_mem_bytes > heap_bytes) ? (total_mem_bytes - heap_bytes) : 0;
        size_t b = rem / (static_cast<size_t>(t) * sizeof(CounterT));
        return static_cast<uint32_t>(std::max<size_t>(1, b));
    }

    size_t table_memory_bytes() const {
        return table_.size() * sizeof(CounterT);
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
    std::vector<CounterT> table_;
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

using CountSketch = CountSketchBase<int32_t>;
using CountSketch64 = CountSketchBase<int64_t>;

} // namespace sketch
