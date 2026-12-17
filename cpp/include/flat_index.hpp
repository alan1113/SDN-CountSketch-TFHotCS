#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace sketch {

/**
 * @brief Flat open-addressing index table (2 * capacity int32_t slots = 8 bytes/entry)
 *        using backward-shift deletion to avoid tombstones and heap node overhead.
 *        Works with any contiguous array of structs having a `.key` (uint64_t) field.
 */
class FlatIndex {
public:
    static constexpr size_t BYTES_PER_ENTRY = 2 * sizeof(int32_t); // 8 bytes

    explicit FlatIndex(size_t capacity = 0) {
        resize_for(capacity);
    }

    void resize_for(size_t capacity) {
        size_ = capacity * 2;
        if (size_ > 0) {
            slots_.assign(size_, -1);
        } else {
            slots_.clear();
        }
    }

    void clear() {
        if (!slots_.empty()) {
            std::fill(slots_.begin(), slots_.end(), -1);
        }
    }

    template <typename EntryT>
    inline int32_t find_slot(uint64_t key, const EntryT* entries) const {
        if (size_ == 0) return -1;
        size_t p = mix64(key) % size_;
        while (true) {
            int32_t idx = slots_[p];
            if (idx < 0) return -1;
            if (entries[idx].key == key) return static_cast<int32_t>(p);
            p = (p + 1 == size_) ? 0 : p + 1;
        }
    }

    template <typename EntryT>
    inline int32_t find_value(uint64_t key, const EntryT* entries) const {
        int32_t slot = find_slot(key, entries);
        return (slot >= 0) ? slots_[slot] : -1;
    }

    inline void insert(uint64_t key, int32_t val) {
        size_t p = mix64(key) % size_;
        while (slots_[p] >= 0) {
            p = (p + 1 == size_) ? 0 : p + 1;
        }
        slots_[p] = val;
    }

    inline void set_slot(int32_t slot, int32_t val) {
        slots_[slot] = val;
    }

    template <typename EntryT>
    inline void erase(uint64_t key, const EntryT* entries) {
        if (size_ == 0) return;
        size_t p = mix64(key) % size_;
        while (slots_[p] >= 0 && entries[slots_[p]].key != key) {
            p = (p + 1 == size_) ? 0 : p + 1;
        }
        if (slots_[p] < 0) return;

        size_t hole = p;
        size_t curr = (hole + 1 == size_) ? 0 : hole + 1;
        while (slots_[curr] >= 0) {
            size_t home = mix64(entries[slots_[curr]].key) % size_;
            bool between = (hole <= curr)
                               ? (home <= hole || home > curr)
                               : (home <= hole && home > curr);
            if (between) {
                slots_[hole] = slots_[curr];
                hole = curr;
            }
            curr = (curr + 1 == size_) ? 0 : curr + 1;
        }
        slots_[hole] = -1;
    }

    size_t memory_bytes() const {
        return slots_.size() * sizeof(int32_t);
    }

private:
    std::vector<int32_t> slots_;
    size_t size_ = 0;

    static inline size_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }
};

} // namespace sketch
