#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sketch {

/**
 * @brief Indexed Min-Heap maintaining up to k heavy-hitter candidates in O(log k).
 */
class IndexedMinHeap {
public:
    struct Entry {
        uint64_t key;
        int64_t count;
    };

    explicit IndexedMinHeap(size_t capacity = 0) : capacity_(capacity) {
        if (capacity_ > 0) {
            heap_.reserve(capacity_);
            pos_.reserve(capacity_ * 2);
        }
    }

    bool contains(uint64_t key) const {
        return pos_.find(key) != pos_.end();
    }

    void increment(uint64_t key, int64_t delta = 1) {
        auto it = pos_.find(key);
        if (it == pos_.end()) return;
        size_t idx = it->second;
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
        auto it = pos_.find(key);
        if (it != pos_.end()) {
            size_t idx = it->second;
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
            pos_[key] = idx;
            sift_up(idx);
        } else if (est_count > heap_[0].count) {
            pos_.erase(heap_[0].key);
            heap_[0] = {key, est_count};
            pos_[key] = 0;
            sift_down(0);
        }
    }

    /**
     * @brief ICALP 2002 Section 3.2 (p. 697) rule for insertion on non-membership.
     */
    void add_paper_rule(uint64_t key, int64_t est_count) {
        if (capacity_ == 0) return;
        if (contains(key)) {
            increment(key, 1);
            return;
        }
        if (heap_.size() < capacity_) {
            size_t idx = heap_.size();
            heap_.push_back({key, est_count});
            pos_[key] = idx;
            sift_up(idx);
        } else if (est_count > heap_[0].count) {
            pos_.erase(heap_[0].key);
            heap_[0] = {key, est_count};
            pos_[key] = 0;
            sift_down(0);
        }
    }

    std::vector<Entry> sorted_desc() const {
        std::vector<Entry> out = heap_;
        std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) {
            if (a.count != b.count) return a.count > b.count;
            return a.key < b.key;
        });
        return out;
    }

    const std::vector<Entry>& entries() const { return heap_; }
    size_t capacity() const { return capacity_; }
    size_t size() const { return heap_.size(); }

private:
    size_t capacity_;
    std::vector<Entry> heap_;
    std::unordered_map<uint64_t, size_t> pos_;

    void swap_nodes(size_t i, size_t j) {
        std::swap(heap_[i], heap_[j]);
        pos_[heap_[i].key] = i;
        pos_[heap_[j].key] = j;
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
