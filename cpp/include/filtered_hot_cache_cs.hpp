#pragma once

#include "count_sketch.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sketch {

/**
 * @brief Frequency-aware Admission-Filtered Hot-Cache + Write-Back + Count-Sketch
 *        under strictly equal total memory budget.
 *
 * Cold items update the backend Count-Sketch directly without evicting hot items.
 * An item enters the Hot-Cache only if its Count-Sketch estimate exceeds the
 * minimum total_est currently in the Hot-Cache.
 */
class FilteredHotCacheCountSketch {
public:
    struct Entry {
        uint64_t key;
        int32_t cache_cnt;
        int32_t total_est;
    };

    static constexpr size_t BYTES_PER_ENTRY = 32; // 16B Entry + 16B heap/index metadata

    FilteredHotCacheCountSketch(uint32_t t,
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
            heap_.reserve(cache_cap_);
            pos_.reserve(cache_cap_ * 2);
        }
    }

    inline void update(uint64_t key, int32_t delta = 1) {
        if (cache_cap_ == 0) {
            sketch_.update(key);
            return;
        }

        auto it = pos_.find(key);
        if (it != pos_.end()) {
            size_t idx = it->second;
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
            pos_[key] = idx;
            sift_up(idx);
            return;
        }

        // Cache is full: cold item updates backend Count-Sketch first
        sketch_.add_only(key, delta);
        int64_t est = sketch_.estimate(key);

        if (est > static_cast<int64_t>(heap_[0].total_est)) {
            ++evictions_;
            Entry victim = heap_[0];
            pos_.erase(victim.key);
            if (victim.cache_cnt > 0) {
                sketch_.add_only(victim.key, victim.cache_cnt);
                sketch_.update_heap_with_estimate(victim.key);
            }
            // cache_cnt = 0 prevents double-counting since key's prior counts are in sketch_
            heap_[0] = {key, 0, static_cast<int32_t>(est)};
            pos_[key] = 0;
            sift_down(0);
        } else if (sketch_.heap().capacity() > 0) {
            if (sketch_.heap().size() < sketch_.heap().capacity() ||
                est > sketch_.heap().entries()[0].count) {
                sketch_.update_heap_with_estimate(key);
            }
        }
    }

    int64_t estimate(uint64_t key) const {
        if (cache_cap_ == 0) {
            return sketch_.estimate(key);
        }
        auto it = pos_.find(key);
        if (it != pos_.end()) {
            const Entry& e = heap_[it->second];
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
        return used_cache_bytes_ + sketch_.table_memory_bytes();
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
    std::unordered_map<uint64_t, size_t> pos_;
    uint64_t evictions_ = 0;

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

    inline void swap_nodes(size_t i, size_t j) {
        std::swap(heap_[i], heap_[j]);
        pos_[heap_[i].key] = i;
        pos_[heap_[j].key] = j;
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
