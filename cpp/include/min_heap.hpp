#pragma once

#include "flat_index.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sketch {

/**
 * @brief Flat-array Indexed Min-Heap maintaining up to k heavy-hitter candidates in O(log k).
 *        Exact footprint: capacity * 24 bytes (16B Entry + 8B FlatIndex).
 */
class IndexedMinHeap {
public:
    struct Entry {
        uint64_t key;
        int64_t count;
    };
    static_assert(sizeof(Entry) == 16, "IndexedMinHeap::Entry must be 16 bytes");

    static constexpr size_t BYTES_PER_ENTRY = sizeof(Entry) + FlatIndex::BYTES_PER_ENTRY; // 24 bytes

    explicit IndexedMinHeap(size_t capacity = 0)
        : capacity_(capacity), pos_(capacity) {
        if (capacity_ > 0) {
            heap_.reserve(capacity_);
        }
    }

    bool contains(uint64_t key) const {
        return pos_.find_value(key, heap_.data()) >= 0;
    }

    void increment(uint64_t key, int64_t delta = 1) {
        int32_t raw_idx = pos_.find_value(key, heap_.data());
        if (raw_idx < 0) return;
        size_t idx = static_cast<size_t>(raw_idx);
        heap_[idx].count += delta;
        if (delta >= 0) {
            sift_down(idx);
        } else {
            sift_up(idx);
        }
    }

    /**
     * @brief Update existing entry or insert if under capacity / larger than min.
     */
    void update_or_insert(uint64_t key, int64_t est_count) {
        if (capacity_ == 0) return;
        int32_t raw_idx = pos_.find_value(key, heap_.data());
        if (raw_idx >= 0) {
            size_t idx = static_cast<size_t>(raw_idx);
            int64_t old = heap_[idx].count;
            heap_[idx].count = est_count;
            if (est_count >= old) {
                sift_down(idx);
            } else {
                sift_up(idx);
            }
            return;
        }
        if (heap_.size() < capacity_) {
            size_t idx = heap_.size();
            heap_.push_back({key, est_count});
            pos_.insert(key, static_cast<int32_t>(idx));
            sift_up(idx);
        } else if (est_count > heap_[0].count) {
            pos_.erase(heap_[0].key, heap_.data());
            heap_[0] = {key, est_count};
            pos_.insert(key, 0);
            sift_down(0);
        }
    }

    bool try_increment(uint64_t key, int64_t delta = 1) {
        if (capacity_ == 0) return false;
        int32_t raw_idx = pos_.find_value(key, heap_.data());
        if (raw_idx < 0) return false;
        size_t idx = static_cast<size_t>(raw_idx);
        heap_[idx].count += delta;
        if (delta >= 0) {
            sift_down(idx);
        } else {
            sift_up(idx);
        }
        return true;
    }

    /**
     * @brief Insert a key known not to be in the heap (avoids redundant FlatIndex lookup).
     */
    void insert_missing(uint64_t key, int64_t est_count) {
        if (capacity_ == 0) return;
        if (heap_.size() < capacity_) {
            size_t idx = heap_.size();
            heap_.push_back({key, est_count});
            pos_.insert(key, static_cast<int32_t>(idx));
            sift_up(idx);
        } else if (est_count > heap_[0].count) {
            pos_.erase(heap_[0].key, heap_.data());
            heap_[0] = {key, est_count};
            pos_.insert(key, 0);
            sift_down(0);
        }
    }

    /**
     * @brief ICALP 2002 Section 3.2 (p. 697) rule for insertion on non-membership.
     */
    void add_paper_rule(uint64_t key, int64_t est_count) {
        if (capacity_ == 0) return;
        if (try_increment(key, 1)) {
            return;
        }
        insert_missing(key, est_count);
    }

    std::vector<Entry> sorted_desc() const {
        std::vector<Entry> out = heap_;
        std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) {
            if (a.count != b.count) return a.count > b.count;
            return a.key < b.key;
        });
        return out;
    }

    size_t memory_bytes() const {
        return capacity_ * BYTES_PER_ENTRY;
    }

    const std::vector<Entry>& entries() const { return heap_; }
    size_t capacity() const { return capacity_; }
    size_t size() const { return heap_.size(); }

private:
    size_t capacity_;
    std::vector<Entry> heap_;
    FlatIndex pos_;

    void swap_nodes(size_t i, size_t j) {
        int32_t slot_i = pos_.find_slot(heap_[i].key, heap_.data());
        int32_t slot_j = pos_.find_slot(heap_[j].key, heap_.data());
        std::swap(heap_[i], heap_[j]);
        pos_.set_slot(slot_i, static_cast<int32_t>(j));
        pos_.set_slot(slot_j, static_cast<int32_t>(i));
    }

    void sift_up(size_t idx) {
        while (idx > 0) {
            size_t parent = (idx - 1) / 2;
            if (heap_[idx].count < heap_[parent].count) {
                swap_nodes(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    void sift_down(size_t idx) {
        size_t n = heap_.size();
        while (true) {
            size_t left = 2 * idx + 1;
            size_t right = 2 * idx + 2;
            size_t smallest = idx;
            if (left < n && heap_[left].count < heap_[smallest].count) {
                smallest = left;
            }
            if (right < n && heap_[right].count < heap_[smallest].count) {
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
