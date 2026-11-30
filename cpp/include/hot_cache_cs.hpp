#pragma once

#include "count_sketch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>

namespace sketch {

/**
 * @brief Flat Intrusive LRU Hot-Cache + Write-Back + Count-Sketch under strict memory equality.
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

    static constexpr size_t BYTES_PER_ENTRY = sizeof(Slot) + 2 * sizeof(int32_t); // 32 bytes

    HotCacheCountSketch(uint32_t t,
                        size_t total_mem_bytes,
                        double cache_ratio,
                        uint32_t heap_k,
                        uint64_t seed,
                        bool unbiased_sum_query = true)
        : unbiased_sum_query_(unbiased_sum_query),
          cache_cap_(compute_cache_cap(total_mem_bytes, cache_ratio)),
          used_cache_bytes_(cache_cap_ * BYTES_PER_ENTRY),
          sketch_(t,
                  compute_sketch_b(t, total_mem_bytes, used_cache_bytes_),
                  heap_k,
                  seed) {
        if (cache_cap_ > 0) {
            slots_.resize(cache_cap_);
            index_size_ = 2 * cache_cap_;
            index_.assign(index_size_, -1);
        }
    }

    inline void update(uint64_t key, int32_t delta = 1) {
        if (cache_cap_ == 0) {
            sketch_.update(key);
            return;
        }

        int32_t slot_idx = find_slot(key);
        if (slot_idx >= 0) {
            slots_[slot_idx].count += delta;
            move_to_front(slot_idx);
            return;
        }

        if (size_ < cache_cap_) {
            int32_t new_idx = static_cast<int32_t>(size_);
            ++size_;
            slots_[new_idx] = {key, delta, -1, -1};
            insert_index(key, new_idx);
            push_front(new_idx);
            return;
        }

        // Evict LRU tail and write back to backend Count-Sketch
        int32_t victim_idx = tail_;
        uint64_t victim_key = slots_[victim_idx].key;
        int32_t victim_count = slots_[victim_idx].count;

        erase_index(victim_key);
        sketch_.add_only(victim_key, victim_count);
        sketch_.update_heap_with_estimate(victim_key);

        // Reuse victim slot at MRU front for incoming key
        slots_[victim_idx].key = key;
        slots_[victim_idx].count = delta;
        insert_index(key, victim_idx);
        move_to_front(victim_idx);
    }

    int64_t estimate(uint64_t key) const {
        if (cache_cap_ == 0) {
            return sketch_.estimate(key);
        }
        int32_t slot_idx = find_slot(key);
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
        return used_cache_bytes_ + sketch_.table_memory_bytes();
    }

    size_t cache_cap() const { return cache_cap_; }
    size_t cache_bytes() const { return used_cache_bytes_; }
    uint32_t sketch_b() const { return sketch_.b(); }
    uint32_t sketch_t() const { return sketch_.t(); }
    bool is_in_cache(uint64_t key) const { return cache_cap_ > 0 && find_slot(key) >= 0; }

private:
    bool unbiased_sum_query_;
    size_t cache_cap_;
    size_t used_cache_bytes_;
    CountSketch sketch_;

    std::vector<Slot> slots_;
    std::vector<int32_t> index_;
    size_t index_size_ = 0;
    size_t size_ = 0;
    int32_t head_ = -1;
    int32_t tail_ = -1;

    static size_t compute_cache_cap(size_t total_mem_bytes, double cache_ratio) {
        if (cache_ratio <= 0.0) return 0;
        double budget = static_cast<double>(total_mem_bytes) * cache_ratio;
        return static_cast<size_t>(std::floor(budget)) / BYTES_PER_ENTRY;
    }

    static uint32_t compute_sketch_b(uint32_t t, size_t total_mem_bytes, size_t used_cache_bytes) {
        size_t rem = (total_mem_bytes > used_cache_bytes) ? (total_mem_bytes - used_cache_bytes) : 0;
        size_t b = rem / (static_cast<size_t>(t) * sizeof(int32_t));
        return static_cast<uint32_t>(std::max<size_t>(1, b));
    }

    static inline size_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }

    inline int32_t find_slot(uint64_t key) const {
        size_t pos = mix64(key) % index_size_;
        while (true) {
            int32_t idx = index_[pos];
            if (idx < 0) return -1;
            if (slots_[idx].key == key) return idx;
            pos = (pos + 1 == index_size_) ? 0 : pos + 1;
        }
    }

    inline void insert_index(uint64_t key, int32_t slot_idx) {
        size_t pos = mix64(key) % index_size_;
        while (index_[pos] >= 0) {
            pos = (pos + 1 == index_size_) ? 0 : pos + 1;
        }
        index_[pos] = slot_idx;
    }

    // Open-addressing backward-shift deletion to avoid tombstones
    inline void erase_index(uint64_t key) {
        size_t pos = mix64(key) % index_size_;
        while (index_[pos] >= 0 && slots_[index_[pos]].key != key) {
            pos = (pos + 1 == index_size_) ? 0 : pos + 1;
        }
        if (index_[pos] < 0) return;

        size_t hole = pos;
        size_t curr = (hole + 1 == index_size_) ? 0 : hole + 1;
        while (index_[curr] >= 0) {
            size_t home = mix64(slots_[index_[curr]].key) % index_size_;
            // Check if curr should shift back into hole (cyclic distance)
            bool between = (hole <= curr)
                ? (home <= hole || home > curr)
                : (home <= hole && home > curr);
            if (between) {
                index_[hole] = index_[curr];
                hole = curr;
            }
            curr = (curr + 1 == index_size_) ? 0 : curr + 1;
        }
        index_[hole] = -1;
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
