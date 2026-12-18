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
 * @brief Flat-array Frequency-aware Admission-Filtered Hot-Cache + Write-Back + Count-Sketch
 *        under strictly equal total memory budget.
 *
 * Exact footprint: cache_cap * 24B (16B Entry + 8B FlatIndex) + backend table + backup heap (if cap < k).
 */
class FilteredHotCacheCountSketch {
public:
    struct Entry {
        uint64_t key;
        int32_t cache_cnt;
        int32_t total_est;
    };
    static_assert(sizeof(Entry) == 16, "FilteredHotCacheCountSketch::Entry must be 16 bytes");

    static constexpr size_t BYTES_PER_ENTRY = sizeof(Entry) + FlatIndex::BYTES_PER_ENTRY; // 24 bytes

    struct Layout {
        size_t cache_cap;
        uint32_t backup_k;
        uint32_t sketch_b;
    };

    static Layout compute_layout(uint32_t t, size_t total_mem_bytes, double cache_ratio, uint32_t heap_k) {
        size_t min_table = static_cast<size_t>(t) * sizeof(int32_t);
        size_t desired_bytes = (cache_ratio > 0.0)
                                   ? static_cast<size_t>(std::floor(static_cast<double>(total_mem_bytes) * cache_ratio))
                                   : 0;
        size_t max_no_heap = (total_mem_bytes > min_table) ? (total_mem_bytes - min_table) : 0;
        size_t cap_no_heap = std::min(desired_bytes, max_no_heap) / BYTES_PER_ENTRY;

        if (cap_no_heap >= heap_k && heap_k > 0) {
            size_t rem = (total_mem_bytes > cap_no_heap * BYTES_PER_ENTRY)
                             ? (total_mem_bytes - cap_no_heap * BYTES_PER_ENTRY)
                             : 0;
            uint32_t b = static_cast<uint32_t>(std::max<size_t>(1, rem / (static_cast<size_t>(t) * sizeof(int32_t))));
            return {cap_no_heap, 0, b};
        }

        size_t heap_bytes = static_cast<size_t>(heap_k) * IndexedMinHeap::BYTES_PER_ENTRY;
        size_t max_with_heap = (total_mem_bytes > heap_bytes + min_table)
                                   ? (total_mem_bytes - heap_bytes - min_table)
                                   : 0;
        size_t cap = std::min(desired_bytes, max_with_heap) / BYTES_PER_ENTRY;
        size_t rem = (total_mem_bytes > cap * BYTES_PER_ENTRY + heap_bytes)
                         ? (total_mem_bytes - cap * BYTES_PER_ENTRY - heap_bytes)
                         : 0;
        uint32_t b = static_cast<uint32_t>(std::max<size_t>(1, rem / (static_cast<size_t>(t) * sizeof(int32_t))));
        return {cap, heap_k, b};
    }

    FilteredHotCacheCountSketch(uint32_t t,
                                size_t total_mem_bytes,
                                double cache_ratio,
                                uint32_t heap_k,
                                uint64_t seed,
                                bool unbiased_sum_query = true)
        : FilteredHotCacheCountSketch(t,
                                      compute_layout(t, total_mem_bytes, cache_ratio, heap_k),
                                      seed,
                                      unbiased_sum_query) {}

    inline void update(uint64_t key, int32_t delta = 1) {
        if (cache_cap_ == 0) {
            sketch_.update(key);
            return;
        }

        int32_t raw_idx = pos_.find_value(key, heap_.data());
        if (raw_idx >= 0) {
            size_t idx = static_cast<size_t>(raw_idx);
            heap_[idx].cache_cnt += delta;
            heap_[idx].total_est += delta;
            if (delta >= 0) {
                sift_down(idx);
            } else {
                sift_up(idx);
            }
            return;
        }

        if (heap_.size() < cache_cap_) {
            size_t idx = heap_.size();
            heap_.push_back({key, delta, delta});
            pos_.insert(key, static_cast<int32_t>(idx));
            sift_up(idx);
            return;
        }

        // Cache is full: cold item updates backend Count-Sketch in single pass
        int64_t est = sketch_.add_and_est(key, delta);

        if (est > static_cast<int64_t>(heap_[0].total_est)) {
            ++evictions_;
            Entry victim = heap_[0];
            pos_.erase(victim.key, heap_.data());
            if (victim.cache_cnt > 0) {
                if (sketch_.heap().capacity() > 0) {
                    int64_t vest = sketch_.add_and_est(victim.key, victim.cache_cnt);
                    sketch_.update_heap_with_known_est(victim.key, vest);
                } else {
                    sketch_.add_only(victim.key, victim.cache_cnt);
                }
            }
            // cache_cnt = 0 prevents double-counting since key's prior counts are in sketch_
            heap_[0] = {key, 0, static_cast<int32_t>(est)};
            pos_.insert(key, 0);
            sift_down(0);
        } else if (sketch_.heap().capacity() > 0) {
            if (sketch_.heap().size() < sketch_.heap().capacity() ||
                est > sketch_.heap().entries()[0].count) {
                sketch_.update_heap_with_known_est(key, est);
            }
        }
    }

    int64_t estimate(uint64_t key) const {
        if (cache_cap_ == 0) {
            return sketch_.estimate(key);
        }
        int32_t raw_idx = pos_.find_value(key, heap_.data());
        if (raw_idx >= 0) {
            const Entry& e = heap_[raw_idx];
            if (unbiased_sum_query_) {
                return static_cast<int64_t>(e.cache_cnt) + sketch_.estimate(key);
            }
            return static_cast<int64_t>(e.total_est);
        }
        return sketch_.estimate(key);
    }

    std::vector<IndexedMinHeap::Entry> top_k(size_t k) const {
        if (cache_cap_ == 0) {
            return sketch_.top_k(k);
        }
        std::unordered_set<uint64_t> candidates;
        candidates.reserve(heap_.size() + sketch_.heap().size());
        for (const auto& e : heap_) {
            candidates.insert(e.key);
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
    uint64_t evictions() const { return evictions_; }

private:
    bool unbiased_sum_query_;
    size_t cache_cap_;
    size_t used_cache_bytes_;
    CountSketch sketch_;
    std::vector<Entry> heap_;
    FlatIndex pos_;
    uint64_t evictions_ = 0;

    FilteredHotCacheCountSketch(uint32_t t,
                                Layout layout,
                                uint64_t seed,
                                bool unbiased_sum_query)
        : unbiased_sum_query_(unbiased_sum_query),
          cache_cap_(layout.cache_cap),
          used_cache_bytes_(layout.cache_cap * BYTES_PER_ENTRY),
          sketch_(t, layout.sketch_b, layout.backup_k, seed),
          pos_(layout.cache_cap) {
        if (cache_cap_ > 0) {
            heap_.reserve(cache_cap_);
        }
    }

    inline void swap_nodes(size_t i, size_t j) {
        int32_t slot_i = pos_.find_slot(heap_[i].key, heap_.data());
        int32_t slot_j = pos_.find_slot(heap_[j].key, heap_.data());
        std::swap(heap_[i], heap_[j]);
        pos_.set_slot(slot_i, static_cast<int32_t>(j));
        pos_.set_slot(slot_j, static_cast<int32_t>(i));
    }

    inline void sift_up(size_t idx) {
        while (idx > 0) {
            size_t parent = (idx - 1) / 2;
            if (heap_[idx].total_est < heap_[parent].total_est) {
                swap_nodes(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    inline void sift_down(size_t idx) {
        size_t n = heap_.size();
        while (true) {
            size_t left = 2 * idx + 1;
            size_t right = 2 * idx + 2;
            size_t smallest = idx;
            if (left < n && heap_[left].total_est < heap_[smallest].total_est) {
                smallest = left;
            }
            if (right < n && heap_[right].total_est < heap_[smallest].total_est) {
                smallest = right;
            }
            if (smallest != idx) {
                swap_nodes(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }
};

} // namespace sketch
