#pragma once

#include "count_sketch.hpp"
#include "flat_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace sketch {

/**
 * @brief Flat Intrusive LRU Hot-Cache + Write-Back + Count-Sketch under strict memory equality.
 *        Total memory includes cache slots (24B), open-addressing index (8B), backend table, and heap.
 */
class HotCacheCountSketch {
public:
    struct Slot {
        uint64_t key;
        int32_t count;
        int32_t prev;
        int32_t next;
    };
    static_assert(sizeof(Slot) == 24, "Slot must be 24 bytes for exact memory accounting");

    static constexpr size_t BYTES_PER_ENTRY = sizeof(Slot) + FlatIndex::BYTES_PER_ENTRY; // 32 bytes

    struct Layout {
        size_t cache_cap;
        uint32_t sketch_b;
    };

    static Layout compute_layout(uint32_t t, size_t total_mem_bytes, double cache_ratio, uint32_t heap_k) {
        size_t min_table = static_cast<size_t>(t) * sizeof(int32_t);
        size_t heap_bytes = static_cast<size_t>(heap_k) * IndexedMinHeap::BYTES_PER_ENTRY;
        size_t max_cache = (total_mem_bytes > heap_bytes + min_table)
                               ? (total_mem_bytes - heap_bytes - min_table)
                               : 0;
        size_t desired = (cache_ratio > 0.0)
                             ? static_cast<size_t>(std::floor(static_cast<double>(total_mem_bytes) * cache_ratio))
                             : 0;
        size_t cap = std::min(desired, max_cache) / BYTES_PER_ENTRY;
        size_t rem = (total_mem_bytes > cap * BYTES_PER_ENTRY + heap_bytes)
                         ? (total_mem_bytes - cap * BYTES_PER_ENTRY - heap_bytes)
                         : 0;
        uint32_t b = static_cast<uint32_t>(std::max<size_t>(1, rem / (static_cast<size_t>(t) * sizeof(int32_t))));
        return {cap, b};
    }

    HotCacheCountSketch(uint32_t t,
                        size_t total_mem_bytes,
                        double cache_ratio,
                        uint32_t heap_k,
                        uint64_t seed,
                        bool unbiased_sum_query = true)
        : HotCacheCountSketch(t,
                              compute_layout(t, total_mem_bytes, cache_ratio, heap_k),
                              heap_k,
                              seed,
                              unbiased_sum_query) {}

    inline void update(uint64_t key, int32_t delta = 1) {
        if (cache_cap_ == 0) {
            sketch_.update(key);
            return;
        }

        int32_t slot_idx = index_.find_value(key, slots_.data());
        if (slot_idx >= 0) {
            slots_[slot_idx].count += delta;
            move_to_front(slot_idx);
            return;
        }

        if (size_ < cache_cap_) {
            int32_t new_idx = static_cast<int32_t>(size_);
            ++size_;
            slots_[new_idx] = {key, delta, -1, -1};
            index_.insert(key, new_idx);
            push_front(new_idx);
            return;
        }

        // Evict LRU tail and write back to backend Count-Sketch
        int32_t victim_idx = tail_;
        uint64_t victim_key = slots_[victim_idx].key;
        int32_t victim_count = slots_[victim_idx].count;

        index_.erase(victim_key, slots_.data());
        if (sketch_.heap().capacity() > 0) {
            int64_t vest = sketch_.add_and_est(victim_key, victim_count);
            sketch_.update_heap_with_known_est(victim_key, vest);
        } else {
            sketch_.add_only(victim_key, victim_count);
        }

        // Reuse victim slot at MRU front for incoming key
        slots_[victim_idx].key = key;
        slots_[victim_idx].count = delta;
        index_.insert(key, victim_idx);
        move_to_front(victim_idx);
    }

    int64_t estimate(uint64_t key) const {
        if (cache_cap_ == 0) {
            return sketch_.estimate(key);
        }
        int32_t slot_idx = index_.find_value(key, slots_.data());
        if (slot_idx >= 0) {
            if (unbiased_sum_query_) {
                return static_cast<int64_t>(slots_[slot_idx].count) + sketch_.estimate(key);
            }
            return static_cast<int64_t>(slots_[slot_idx].count);
        }
        return sketch_.estimate(key);
    }

    std::vector<IndexedMinHeap::Entry> top_k(size_t k) const {
        if (cache_cap_ == 0) {
            return sketch_.top_k(k);
        }
        std::unordered_set<uint64_t> candidates;
        candidates.reserve(size_ + sketch_.heap().size());
        for (size_t i = 0; i < size_; ++i) {
            candidates.insert(slots_[i].key);
        }
        for (const auto& e : sketch_.heap().entries()) {
            candidates.insert(e.key);
        }

        std::vector<IndexedMinHeap::Entry> ranked;
        ranked.reserve(candidates.size());
        for (uint64_t key : candidates) {
            ranked.push_back({key, estimate(key)});
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            if (a.count != b.count) return a.count > b.count;
            return a.key < b.key;
        });
        if (ranked.size() > k) {
            ranked.resize(k);
        }
        return ranked;
    }

    size_t memory_bytes() const {
        return used_cache_bytes_ + sketch_.memory_bytes();
    }

    size_t cache_cap() const { return cache_cap_; }
    size_t cache_bytes() const { return used_cache_bytes_; }
    uint32_t sketch_b() const { return sketch_.b(); }
    uint32_t sketch_t() const { return sketch_.t(); }
    bool is_in_cache(uint64_t key) const {
        return cache_cap_ > 0 && index_.find_value(key, slots_.data()) >= 0;
    }

private:
    bool unbiased_sum_query_;
    size_t cache_cap_;
    size_t used_cache_bytes_;
    CountSketch sketch_;

    std::vector<Slot> slots_;
    FlatIndex index_;
    size_t size_ = 0;
    int32_t head_ = -1;
    int32_t tail_ = -1;

    HotCacheCountSketch(uint32_t t,
                        Layout layout,
                        uint32_t heap_k,
                        uint64_t seed,
                        bool unbiased_sum_query)
        : unbiased_sum_query_(unbiased_sum_query),
          cache_cap_(layout.cache_cap),
          used_cache_bytes_(layout.cache_cap * BYTES_PER_ENTRY),
          sketch_(t, layout.sketch_b, heap_k, seed),
          index_(layout.cache_cap) {
        if (cache_cap_ > 0) {
            slots_.resize(cache_cap_);
        }
    }

    inline void push_front(int32_t idx) {
        slots_[idx].prev = -1;
        slots_[idx].next = head_;
        if (head_ >= 0) {
            slots_[head_].prev = idx;
        }
        head_ = idx;
        if (tail_ < 0) {
            tail_ = idx;
        }
    }

    inline void move_to_front(int32_t idx) {
        if (idx == head_) return;
        int32_t p = slots_[idx].prev;
        int32_t n = slots_[idx].next;
        if (p >= 0) slots_[p].next = n;
        if (n >= 0) slots_[n].prev = p;
        if (idx == tail_) tail_ = p;
        push_front(idx);
    }
};

} // namespace sketch
