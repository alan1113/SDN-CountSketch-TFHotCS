#pragma once

#include "hash.hpp"
#include "min_heap.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sketch {

/**
 * @brief Noise-Aware Turnstile Filtered Hot-Cache + Count-Sketch (TFHot-CS).
 *
 * Key innovations over insert-only Hot-Cache designs:
 * 1. Turnstile-safe signed write-back & abs(|total_est|)-ordered Indexed Min-Heap.
 * 2. Zero-overhead AMS F2 online noise std-dev (sigma_hat) via per-row sq sums.
 * 3. Bounded hysteresis admission: |est_q| > alpha * |v| + c * min(|v|, sigma_hat).
 * 4. Exact Sparse-Dense linear decomposition for Flush-free Max-Change (S2 - S1).
 */
class TFHotCS {
public:
    struct Entry {
        uint64_t key;
        int32_t cache_cnt;
        int32_t total_est;
    };
    static_assert(sizeof(Entry) == 16, "Entry must be 16 bytes for exact accounting");

    // 16B Entry + 2 * 4B open-addressing heap index slot = 24 bytes/entry
    static constexpr size_t BYTES_PER_ENTRY = sizeof(Entry) + 2 * sizeof(int32_t);

    struct SparseDenseDiff {
        uint32_t t = 0;
        uint32_t b = 0;
        std::vector<PairwiseHash> hashes;
        std::vector<int32_t> diff_table;
        std::unordered_map<uint64_t, int64_t> cache_delta;

        int64_t estimate(uint64_t key) const {
            int64_t sketch_est = sketch_estimate(key);
            auto it = cache_delta.find(key);
            if (it != cache_delta.end()) {
                return it->second + sketch_est;
            }
            return sketch_est;
        }

        int64_t sketch_estimate(uint64_t key) const {
            if (t <= 64) {
                int64_t buf[64]{};
                for (uint32_t i = 0; i < t; ++i) {
                    uint32_t idx = hashes[i].bucket(key, b);
                    int32_t s = hashes[i].sign(key);
                    buf[i] = static_cast<int64_t>(diff_table[static_cast<size_t>(i) * b + idx]) * s;
                }
                return median_buf(buf, t);
            }
            std::vector<int64_t> buf(t);
            for (uint32_t i = 0; i < t; ++i) {
                uint32_t idx = hashes[i].bucket(key, b);
                int32_t s = hashes[i].sign(key);
                buf[i] = static_cast<int64_t>(diff_table[static_cast<size_t>(i) * b + idx]) * s;
            }
            return median_buf(buf.data(), t);
        }
    };

    TFHotCS(uint32_t t,
            size_t total_mem_bytes,
            double cache_ratio,
            uint32_t heap_k,
            uint64_t seed,
            double alpha_mult = 1.0,
            double c_noise = 1.0,
            bool unbiased_sum_query = true)
        : t_(t),
          alpha_mult_(alpha_mult),
          c_noise_(c_noise),
          unbiased_sum_query_(unbiased_sum_query),
          cache_cap_(compute_cache_cap(total_mem_bytes, cache_ratio, t)),
          used_cache_bytes_(cache_cap_ * BYTES_PER_ENTRY),
          sq_sum_bytes_(static_cast<size_t>(t) * sizeof(int64_t)),
          b_(compute_sketch_b(t, total_mem_bytes, used_cache_bytes_ + sq_sum_bytes_)),
          table_(static_cast<size_t>(t) * b_, 0),
          row_sq_sum_(t, 0),
          backup_heap_(cache_cap_ < heap_k ? heap_k : 0) {
        if (t_ == 0 || b_ == 0) {
            throw std::invalid_argument("TFHotCS t and b must be positive");
        }
        hashes_.reserve(t_);
        for (uint32_t i = 0; i < t_; ++i) {
            uint64_t z = seed + 0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(i) + 1ULL);
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            hashes_.emplace_back(z);
        }
        if (cache_cap_ > 0) {
            heap_.reserve(cache_cap_);
            pos_size_ = 2 * cache_cap_;
            pos_.assign(pos_size_, -1);
        }
    }

    inline void update(uint64_t key, int32_t delta = 1) {
        if (cache_cap_ == 0) {
            int64_t est = sketch_add_and_est(key, delta);
            if (backup_heap_.capacity() > 0) {
                backup_heap_.update_or_insert(key, std::llabs(est));
            }
            return;
        }

        int32_t heap_idx = find_heap_idx(key);
        if (heap_idx >= 0) {
            size_t idx = static_cast<size_t>(heap_idx);
            int64_t old_abs = std::llabs(static_cast<int64_t>(heap_[idx].total_est));
            heap_[idx].cache_cnt += delta;
            heap_[idx].total_est += delta;
            int64_t new_abs = std::llabs(static_cast<int64_t>(heap_[idx].total_est));
            if (new_abs > old_abs) {
                sift_down(idx);
            } else if (new_abs < old_abs) {
                sift_up(idx);
            }
            return;
        }

        if (heap_.size() < cache_cap_) {
            size_t idx = heap_.size();
            heap_.push_back({key, delta, delta});
            insert_pos(key, static_cast<int32_t>(idx));
            sift_up(idx);
            return;
        }

        // Cache miss & full: update backend in single pass and retrieve estimate
        int64_t est_q = sketch_add_and_est(key, delta);
        double abs_est = static_cast<double>(std::llabs(est_q));
        double v_abs = static_cast<double>(std::llabs(static_cast<int64_t>(heap_[0].total_est)));
        double sigma_hat = estimate_noise_std();
        double threshold = alpha_mult_ * v_abs + c_noise_ * std::min(v_abs, sigma_hat);

        if (abs_est > threshold) {
            ++evictions_;
            uint64_t victim_key = heap_[0].key;
            int32_t victim_cnt = heap_[0].cache_cnt;

            erase_pos(victim_key);
            if (victim_cnt != 0) {
                sketch_add_only(victim_key, victim_cnt);
            }
            if (backup_heap_.capacity() > 0) {
                int64_t vest = std::llabs(sketch_estimate(victim_key));
                backup_heap_.update_or_insert(victim_key, vest);
            }

            heap_[0] = {key, 0, clamp_i32(est_q)};
            insert_pos(key, 0);
            sift_down(0);
        } else if (backup_heap_.capacity() > 0) {
            int64_t abs_i = std::llabs(est_q);
            if (backup_heap_.size() < backup_heap_.capacity() ||
                abs_i > backup_heap_.entries()[0].count) {
                backup_heap_.update_or_insert(key, abs_i);
            }
        }
    }

    int64_t estimate(uint64_t key) const {
        if (cache_cap_ > 0) {
            int32_t heap_idx = find_heap_idx(key);
            if (heap_idx >= 0) {
                const Entry& e = heap_[heap_idx];
                if (unbiased_sum_query_) {
                    return static_cast<int64_t>(e.cache_cnt) + sketch_estimate(key);
                }
                return static_cast<int64_t>(e.total_est);
            }
        }
        return sketch_estimate(key);
    }

    int64_t sketch_estimate(uint64_t key) const {
        if (t_ <= 64) {
            int64_t buf[64]{};
            for (uint32_t i = 0; i < t_; ++i) {
                uint32_t idx = hashes_[i].bucket(key, b_);
                int32_t s = hashes_[i].sign(key);
                buf[i] = static_cast<int64_t>(table_[static_cast<size_t>(i) * b_ + idx]) * s;
            }
            return median_buf(buf, t_);
        }
        std::vector<int64_t> buf(t_);
        for (uint32_t i = 0; i < t_; ++i) {
            uint32_t idx = hashes_[i].bucket(key, b_);
            int32_t s = hashes_[i].sign(key);
            buf[i] = static_cast<int64_t>(table_[static_cast<size_t>(i) * b_ + idx]) * s;
        }
        return median_buf(buf.data(), t_);
    }

    std::vector<IndexedMinHeap::Entry> top_k(size_t k) const {
        return top_k_impl(k, false);
    }

    std::vector<IndexedMinHeap::Entry> top_k_abs(size_t k) const {
        return top_k_impl(k, true);
    }

    void flush() {
        for (const auto& e : heap_) {
            if (e.cache_cnt != 0) {
                sketch_add_only(e.key, e.cache_cnt);
            }
        }
        heap_.clear();
        if (!pos_.empty()) {
            std::fill(pos_.begin(), pos_.end(), -1);
        }
    }

    void subtract_flushed(const TFHotCS& other) {
        if (t_ != other.t_ || b_ != other.b_) {
            throw std::invalid_argument("Cannot subtract TFHotCS of different shapes");
        }
        for (size_t i = 0; i < table_.size(); ++i) {
            table_[i] -= other.table_[i];
        }
        recompute_row_sq_sums();
    }

    static SparseDenseDiff diff_sparse_dense(const TFHotCS& s2, const TFHotCS& s1) {
        if (s2.t_ != s1.t_ || s2.b_ != s1.b_) {
            throw std::invalid_argument("Cannot diff TFHotCS of different shapes");
        }
        SparseDenseDiff d;
        d.t = s2.t_;
        d.b = s2.b_;
        d.hashes = s2.hashes_;
        d.diff_table.resize(s2.table_.size());
        for (size_t i = 0; i < s2.table_.size(); ++i) {
            d.diff_table[i] = s2.table_[i] - s1.table_[i];
        }
        d.cache_delta.reserve(s2.heap_.size() + s1.heap_.size());
        for (const auto& e : s2.heap_) {
            if (e.cache_cnt != 0) {
                d.cache_delta[e.key] += static_cast<int64_t>(e.cache_cnt);
            }
        }
        for (const auto& e : s1.heap_) {
            if (e.cache_cnt != 0) {
                d.cache_delta[e.key] -= static_cast<int64_t>(e.cache_cnt);
            }
        }
        return d;
    }

    double estimate_noise_std() const {
        double f2_res = estimate_residual_f2();
        return std::sqrt(f2_res / static_cast<double>(b_));
    }

    double estimate_residual_f2() const {
        int64_t med = median_i64(row_sq_sum_);
        return std::max(0.0, static_cast<double>(med));
    }

    double estimate_cache_f2() const {
        double f2 = 0.0;
        for (const auto& e : heap_) {
            double v = static_cast<double>(e.total_est);
            f2 += v * v;
        }
        return f2;
    }

    double estimate_rho() const {
        double f2_c = estimate_cache_f2();
        double f2_r = estimate_residual_f2();
        double tot = f2_c + f2_r;
        return (tot > 0.0) ? (f2_c / tot) : 0.0;
    }

    size_t memory_bytes() const {
        return used_cache_bytes_ + sq_sum_bytes_ + table_.size() * sizeof(int32_t);
    }

    size_t cache_cap() const { return cache_cap_; }
    size_t cache_size() const { return heap_.size(); }
    uint32_t sketch_b() const { return b_; }
    uint32_t sketch_t() const { return t_; }
    uint64_t evictions() const { return evictions_; }
    const std::vector<int64_t>& row_sq_sums() const { return row_sq_sum_; }
    const std::vector<int32_t>& table() const { return table_; }

private:
    uint32_t t_;
    double alpha_mult_;
    double c_noise_;
    bool unbiased_sum_query_;
    size_t cache_cap_;
    size_t used_cache_bytes_;
    size_t sq_sum_bytes_;
    uint32_t b_;

    std::vector<int32_t> table_;
    std::vector<PairwiseHash> hashes_;
    std::vector<int64_t> row_sq_sum_;
    std::vector<Entry> heap_;
    std::vector<int32_t> pos_;
    size_t pos_size_ = 0;
    IndexedMinHeap backup_heap_;
    uint64_t evictions_ = 0;

    static size_t compute_cache_cap(size_t total_mem_bytes, double cache_ratio, uint32_t t) {
        if (cache_ratio <= 0.0) return 0;
        size_t sq_bytes = static_cast<size_t>(t) * sizeof(int64_t);
        size_t usable = (total_mem_bytes > sq_bytes + static_cast<size_t>(t) * sizeof(int32_t))
                            ? (total_mem_bytes - sq_bytes)
                            : total_mem_bytes;
        double budget = static_cast<double>(usable) * cache_ratio;
        return static_cast<size_t>(std::floor(budget)) / BYTES_PER_ENTRY;
    }

    static uint32_t compute_sketch_b(uint32_t t, size_t total_mem_bytes, size_t reserved_bytes) {
        size_t rem = (total_mem_bytes > reserved_bytes) ? (total_mem_bytes - reserved_bytes) : 0;
        size_t b = rem / (static_cast<size_t>(t) * sizeof(int32_t));
        return static_cast<uint32_t>(std::max<size_t>(1, b));
    }

    static inline int32_t clamp_i32(int64_t v) {
        if (v > std::numeric_limits<int32_t>::max()) return std::numeric_limits<int32_t>::max();
        if (v < std::numeric_limits<int32_t>::min()) return std::numeric_limits<int32_t>::min();
        return static_cast<int32_t>(v);
    }

    static inline size_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ULL;
        x ^= x >> 33;
        return static_cast<size_t>(x);
    }

    inline void sketch_add_only(uint64_t key, int32_t delta) {
        for (uint32_t i = 0; i < t_; ++i) {
            uint32_t idx = hashes_[i].bucket(key, b_);
            int32_t s = hashes_[i].sign(key);
            int64_t w = static_cast<int64_t>(s) * delta;
            size_t off = static_cast<size_t>(i) * b_ + idx;
            int64_t old_val = table_[off];
            table_[off] = static_cast<int32_t>(old_val + w);
            row_sq_sum_[i] += 2LL * old_val * w + w * w;
        }
    }

    inline int64_t sketch_add_and_est(uint64_t key, int32_t delta) {
        if (t_ <= 64) {
            int64_t buf[64]{};
            for (uint32_t i = 0; i < t_; ++i) {
                uint32_t idx = hashes_[i].bucket(key, b_);
                int32_t s = hashes_[i].sign(key);
                int64_t w = static_cast<int64_t>(s) * delta;
                size_t off = static_cast<size_t>(i) * b_ + idx;
                int64_t old_val = table_[off];
                int64_t new_val = old_val + w;
                table_[off] = static_cast<int32_t>(new_val);
                row_sq_sum_[i] += 2LL * old_val * w + w * w;
                buf[i] = new_val * s;
            }
            return median_buf(buf, t_);
        }
        std::vector<int64_t> buf(t_);
        for (uint32_t i = 0; i < t_; ++i) {
            uint32_t idx = hashes_[i].bucket(key, b_);
            int32_t s = hashes_[i].sign(key);
            int64_t w = static_cast<int64_t>(s) * delta;
            size_t off = static_cast<size_t>(i) * b_ + idx;
            int64_t old_val = table_[off];
            int64_t new_val = old_val + w;
            table_[off] = static_cast<int32_t>(new_val);
            row_sq_sum_[i] += 2LL * old_val * w + w * w;
            buf[i] = new_val * s;
        }
        return median_buf(buf.data(), t_);
    }

    void recompute_row_sq_sums() {
        for (uint32_t i = 0; i < t_; ++i) {
            int64_t sum = 0;
            size_t base = static_cast<size_t>(i) * b_;
            for (uint32_t j = 0; j < b_; ++j) {
                int64_t v = table_[base + j];
                sum += v * v;
            }
            row_sq_sum_[i] = sum;
        }
    }

    inline int32_t find_pos_slot(uint64_t key) const {
        size_t p = mix64(key) % pos_size_;
        while (true) {
            int32_t h_idx = pos_[p];
            if (h_idx < 0) return -1;
            if (heap_[h_idx].key == key) return static_cast<int32_t>(p);
            p = (p + 1 == pos_size_) ? 0 : p + 1;
        }
    }

    inline int32_t find_heap_idx(uint64_t key) const {
        int32_t slot = find_pos_slot(key);
        return (slot >= 0) ? pos_[slot] : -1;
    }

    inline void insert_pos(uint64_t key, int32_t heap_idx) {
        size_t p = mix64(key) % pos_size_;
        while (pos_[p] >= 0) {
            p = (p + 1 == pos_size_) ? 0 : p + 1;
        }
        pos_[p] = heap_idx;
    }

    inline void erase_pos(uint64_t key) {
        size_t p = mix64(key) % pos_size_;
        while (pos_[p] >= 0 && heap_[pos_[p]].key != key) {
            p = (p + 1 == pos_size_) ? 0 : p + 1;
        }
        if (pos_[p] < 0) return;

        size_t hole = p;
        size_t curr = (hole + 1 == pos_size_) ? 0 : hole + 1;
        while (pos_[curr] >= 0) {
            size_t home = mix64(heap_[pos_[curr]].key) % pos_size_;
            bool between = (hole <= curr)
                               ? (home <= hole || home > curr)
                               : (home <= hole && home > curr);
            if (between) {
                pos_[hole] = pos_[curr];
                hole = curr;
            }
            curr = (curr + 1 == pos_size_) ? 0 : curr + 1;
        }
        pos_[hole] = -1;
    }

    inline void swap_nodes(size_t i, size_t j) {
        int32_t p_i = find_pos_slot(heap_[i].key);
        int32_t p_j = find_pos_slot(heap_[j].key);
        std::swap(heap_[i], heap_[j]);
        pos_[p_i] = static_cast<int32_t>(j);
        pos_[p_j] = static_cast<int32_t>(i);
    }

    inline void sift_up(size_t idx) {
        while (idx > 0) {
            size_t parent = (idx - 1) / 2;
            if (std::llabs(static_cast<int64_t>(heap_[idx].total_est)) <
                std::llabs(static_cast<int64_t>(heap_[parent].total_est))) {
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
            int64_t small_abs = std::llabs(static_cast<int64_t>(heap_[smallest].total_est));
            if (left < n) {
                int64_t l_abs = std::llabs(static_cast<int64_t>(heap_[left].total_est));
                if (l_abs < small_abs) {
                    smallest = left;
                    small_abs = l_abs;
                }
            }
            if (right < n) {
                int64_t r_abs = std::llabs(static_cast<int64_t>(heap_[right].total_est));
                if (r_abs < small_abs) {
                    smallest = right;
                }
            }
            if (smallest != idx) {
                swap_nodes(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }

    std::vector<IndexedMinHeap::Entry> top_k_impl(size_t k, bool by_abs) const {
        std::unordered_set<uint64_t> candidates;
        candidates.reserve(heap_.size() + backup_heap_.size());
        for (const auto& e : heap_) {
            candidates.insert(e.key);
        }
        for (const auto& e : backup_heap_.entries()) {
            candidates.insert(e.key);
        }
        std::vector<IndexedMinHeap::Entry> ranked;
        ranked.reserve(candidates.size());
        for (uint64_t key : candidates) {
            ranked.push_back({key, estimate(key)});
        }
        std::sort(ranked.begin(), ranked.end(), [by_abs](const auto& a, const auto& b) {
            int64_t va = by_abs ? std::llabs(a.count) : a.count;
            int64_t vb = by_abs ? std::llabs(b.count) : b.count;
            if (va != vb) return va > vb;
            return a.key < b.key;
        });
        if (ranked.size() > k) {
            ranked.resize(k);
        }
        return ranked;
    }

    static inline int64_t median_buf(int64_t* buf, uint32_t len) {
        uint32_t mid = len / 2;
        std::nth_element(buf, buf + mid, buf + len);
        if (len % 2 == 1) {
            return buf[mid];
        }
        int64_t upper = buf[mid];
        int64_t lower = *std::max_element(buf, buf + mid);
        return (lower + upper) / 2;
    }

    static inline int64_t median_i64(const std::vector<int64_t>& v) {
        if (v.size() <= 64) {
            int64_t buf[64]{};
            for (size_t i = 0; i < v.size(); ++i) buf[i] = v[i];
            return median_buf(buf, static_cast<uint32_t>(v.size()));
        }
        std::vector<int64_t> copy = v;
        return median_buf(copy.data(), static_cast<uint32_t>(copy.size()));
    }
};

} // namespace sketch
