#pragma once

#include "flat_index.hpp"
#include "hash.hpp"
#include "min_heap.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>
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
 * 4. Exact Sparse-Dense linear decomposition for Flush-free 1-Pass Max-Change & Multi-Switch Merge.
 *
 * Exact footprint (CounterT=int32_t): cache_cap * 24B + t * 8B + backup_heap + table (t * b * 4B).
 * Exact footprint (CounterT=int64_t): cache_cap * 32B + t * 8B + backup_heap + table (t * b * 8B).
 */
template <typename CounterT = int32_t>
class TFHotCSBase {
    static_assert(std::is_same_v<CounterT, int32_t> || std::is_same_v<CounterT, int64_t>,
                  "CounterT must be int32_t or int64_t");
    using SqSumT = std::conditional_t<std::is_same_v<CounterT, int32_t>, int64_t, double>;

public:
    struct Entry {
        uint64_t key;
        CounterT cache_cnt;
        CounterT total_est;
    };
    static_assert(sizeof(Entry) == 8 + 2 * sizeof(CounterT),
                  "Entry size must match 8 + 2*sizeof(CounterT) for exact accounting");

    static constexpr size_t BYTES_PER_ENTRY = sizeof(Entry) + FlatIndex::BYTES_PER_ENTRY;

    struct Layout {
        size_t cache_cap;
        uint32_t backup_k;
        uint32_t sketch_b;
    };

    static Layout compute_layout(uint32_t t, size_t total_mem_bytes, double cache_ratio, uint32_t heap_k) {
        size_t sq_bytes = static_cast<size_t>(t) * sizeof(SqSumT);
        size_t min_table = static_cast<size_t>(t) * sizeof(CounterT);
        size_t usable_no_heap = (total_mem_bytes > sq_bytes + min_table) ? (total_mem_bytes - sq_bytes) : 0;
        size_t desired = (cache_ratio > 0.0 && usable_no_heap > 0)
                             ? static_cast<size_t>(std::floor(static_cast<double>(usable_no_heap) * cache_ratio))
                             : 0;
        size_t max_no_heap = (total_mem_bytes > sq_bytes + min_table)
                                 ? (total_mem_bytes - sq_bytes - min_table)
                                 : 0;
        size_t cap_no_heap = std::min(desired, max_no_heap) / BYTES_PER_ENTRY;

        if (cap_no_heap >= heap_k && heap_k > 0) {
            size_t reserved = cap_no_heap * BYTES_PER_ENTRY + sq_bytes;
            size_t rem = (total_mem_bytes > reserved) ? (total_mem_bytes - reserved) : 0;
            uint32_t b = static_cast<uint32_t>(std::max<size_t>(1, rem / (static_cast<size_t>(t) * sizeof(CounterT))));
            return {cap_no_heap, 0, b};
        }

        size_t heap_bytes = static_cast<size_t>(heap_k) * IndexedMinHeap::BYTES_PER_ENTRY;
        size_t max_with_heap = (total_mem_bytes > sq_bytes + heap_bytes + min_table)
                                   ? (total_mem_bytes - sq_bytes - heap_bytes - min_table)
                                   : 0;
        size_t cap = std::min(desired, max_with_heap) / BYTES_PER_ENTRY;
        size_t reserved = cap * BYTES_PER_ENTRY + sq_bytes + heap_bytes;
        size_t rem = (total_mem_bytes > reserved) ? (total_mem_bytes - reserved) : 0;
        uint32_t b = static_cast<uint32_t>(std::max<size_t>(1, rem / (static_cast<size_t>(t) * sizeof(CounterT))));
        return {cap, heap_k, b};
    }

    struct SparseDenseAggregate {
        uint32_t t = 0;
        uint32_t b = 0;
        std::vector<PairwiseHash> hashes;
        std::vector<int64_t> diff_table;
        std::unordered_map<uint64_t, int64_t> cache_delta;
        std::vector<uint64_t> candidates;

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
                    buf[i] = diff_table[static_cast<size_t>(i) * b + idx] * s;
                }
                return median_buf(buf, t);
            }
            std::vector<int64_t> buf(t);
            for (uint32_t i = 0; i < t; ++i) {
                uint32_t idx = hashes[i].bucket(key, b);
                int32_t s = hashes[i].sign(key);
                buf[i] = diff_table[static_cast<size_t>(i) * b + idx] * s;
            }
            return median_buf(buf.data(), t);
        }

        /**
         * @brief True 1-Pass SDN-deployable Top-k Heavy Hitters/Changers using ONLY in-memory candidates.
         */
        std::vector<IndexedMinHeap::Entry> top_k_abs(size_t k) const {
            return top_k_impl(k, true);
        }

        std::vector<IndexedMinHeap::Entry> top_k(size_t k) const {
            return top_k_impl(k, false);
        }

    private:
        std::vector<IndexedMinHeap::Entry> top_k_impl(size_t k, bool by_abs) const {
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
    };
    using SparseDenseDiff = SparseDenseAggregate;

    TFHotCSBase(uint32_t t,
                size_t total_mem_bytes,
                double cache_ratio,
                uint32_t heap_k,
                uint64_t seed,
                double alpha_mult = 1.0,
                double c_noise = 1.0,
                bool unbiased_sum_query = true)
        : TFHotCSBase(t,
                      compute_layout(t, total_mem_bytes, cache_ratio, heap_k),
                      seed,
                      alpha_mult,
                      c_noise,
                      unbiased_sum_query) {}

    inline void update(uint64_t key, int64_t delta = 1) {
        if (cache_cap_ == 0) {
            int64_t est = sketch_add_and_est(key, delta);
            if (backup_heap_.capacity() > 0) {
                backup_heap_.update_or_insert(key, std::llabs(est));
            }
            return;
        }

        int32_t heap_idx = pos_.find_value(key, heap_.data());
        if (heap_idx >= 0) {
            size_t idx = static_cast<size_t>(heap_idx);
            int64_t old_abs = std::llabs(static_cast<int64_t>(heap_[idx].total_est));
            heap_[idx].cache_cnt = clamp_counter(static_cast<int64_t>(heap_[idx].cache_cnt) + delta);
            heap_[idx].total_est = clamp_counter(static_cast<int64_t>(heap_[idx].total_est) + delta);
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
            CounterT d_cast = clamp_counter(delta);
            heap_.push_back({key, d_cast, d_cast});
            pos_.insert(key, static_cast<int32_t>(idx));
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
            CounterT victim_cnt = heap_[0].cache_cnt;

            pos_.erase(victim_key, heap_.data());
            if (backup_heap_.capacity() > 0) {
                int64_t vest = (victim_cnt != 0)
                    ? sketch_add_and_est(victim_key, static_cast<int64_t>(victim_cnt))
                    : sketch_estimate(victim_key);
                backup_heap_.update_or_insert(victim_key, std::llabs(vest));
            } else if (victim_cnt != 0) {
                sketch_add_only(victim_key, static_cast<int64_t>(victim_cnt));
            }

            heap_[0] = {key, 0, clamp_counter(est_q)};
            pos_.insert(key, 0);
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
            int32_t heap_idx = pos_.find_value(key, heap_.data());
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

    std::vector<uint64_t> candidate_keys() const {
        std::unordered_set<uint64_t> uniq;
        uniq.reserve(heap_.size() + backup_heap_.size());
        for (const auto& e : heap_) {
            uniq.insert(e.key);
        }
        for (const auto& e : backup_heap_.entries()) {
            uniq.insert(e.key);
        }
        return std::vector<uint64_t>(uniq.begin(), uniq.end());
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
                sketch_add_only(e.key, static_cast<int64_t>(e.cache_cnt));
            }
        }
        heap_.clear();
        pos_.clear();
    }

    void subtract_flushed(const TFHotCSBase& other) {
        if (t_ != other.t_ || b_ != other.b_) {
            throw std::invalid_argument("Cannot subtract TFHotCS of different shapes");
        }
        if (hashes_ != other.hashes_) {
            throw std::invalid_argument("Cannot subtract TFHotCS with different hash seeds");
        }
        for (size_t i = 0; i < table_.size(); ++i) {
            table_[i] -= other.table_[i];
        }
        recompute_row_sq_sums();
    }

    /**
     * @brief Exact Sparse-Dense subtraction (s2 - s1) for 1-Pass Max-Change.
     */
    static SparseDenseAggregate diff_sparse_dense(const TFHotCSBase& s2, const TFHotCSBase& s1) {
        return combine_sparse_dense({&s2, &s1}, {1, -1});
    }

    /**
     * @brief Exact Sparse-Dense multi-switch merge (sum of switches) for SDN network-wide telemetry.
     */
    static SparseDenseAggregate merge_sparse_dense(const std::vector<const TFHotCSBase*>& switches) {
        std::vector<int64_t> signs(switches.size(), 1);
        return combine_sparse_dense(switches, signs);
    }

    static SparseDenseAggregate merge_sparse_dense(const TFHotCSBase& a, const TFHotCSBase& b) {
        return combine_sparse_dense({&a, &b}, {1, 1});
    }

    double estimate_noise_std() const {
        double f2_res = estimate_residual_f2();
        return std::sqrt(f2_res / static_cast<double>(b_));
    }

    double estimate_residual_f2() const {
        double med = median_sq(row_sq_sum_);
        return std::max(0.0, med);
    }

    double estimate_cache_f2() const {
        double f2 = 0.0;
        for (const auto& e : heap_) {
            double c = static_cast<double>(e.cache_cnt);
            f2 += c * c;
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
        return used_cache_bytes_ + sq_sum_bytes_ + backup_heap_.memory_bytes() +
               table_.size() * sizeof(CounterT);
    }

    size_t cache_cap() const { return cache_cap_; }
    size_t cache_size() const { return heap_.size(); }
    uint32_t sketch_b() const { return b_; }
    uint32_t sketch_t() const { return t_; }
    uint64_t evictions() const { return evictions_; }
    const std::vector<Entry>& cache_entries() const { return heap_; }
    const std::vector<SqSumT>& row_sq_sums() const { return row_sq_sum_; }
    const std::vector<CounterT>& table() const { return table_; }

private:
    uint32_t t_;
    double alpha_mult_;
    double c_noise_;
    bool unbiased_sum_query_;
    size_t cache_cap_;
    size_t used_cache_bytes_;
    size_t sq_sum_bytes_;
    uint32_t b_;

    std::vector<CounterT> table_;
    std::vector<PairwiseHash> hashes_;
    std::vector<SqSumT> row_sq_sum_;
    std::vector<Entry> heap_;
    FlatIndex pos_;
    IndexedMinHeap backup_heap_;
    uint64_t evictions_ = 0;

    TFHotCSBase(uint32_t t,
                Layout layout,
                uint64_t seed,
                double alpha_mult,
                double c_noise,
                bool unbiased_sum_query)
        : t_(t),
          alpha_mult_(alpha_mult),
          c_noise_(c_noise),
          unbiased_sum_query_(unbiased_sum_query),
          cache_cap_(layout.cache_cap),
          used_cache_bytes_(layout.cache_cap * BYTES_PER_ENTRY),
          sq_sum_bytes_(static_cast<size_t>(t) * sizeof(SqSumT)),
          b_(layout.sketch_b),
          table_(static_cast<size_t>(t) * b_, 0),
          row_sq_sum_(t, 0),
          pos_(layout.cache_cap),
          backup_heap_(layout.backup_k) {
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
        }
    }

    static SparseDenseAggregate combine_sparse_dense(const std::vector<const TFHotCSBase*>& parts,
                                                     const std::vector<int64_t>& signs) {
        if (parts.empty() || parts.size() != signs.size()) {
            throw std::invalid_argument("combine_sparse_dense requires non-empty matching parts and signs");
        }
        const TFHotCSBase* ref = parts[0];
        if (!ref) {
            throw std::invalid_argument("Null TFHotCS pointer in combine_sparse_dense");
        }
        SparseDenseAggregate agg;
        agg.t = ref->t_;
        agg.b = ref->b_;
        agg.hashes = ref->hashes_;
        agg.diff_table.assign(ref->table_.size(), 0);

        std::unordered_set<uint64_t> cand_set;
        size_t est_cands = 0;
        for (const TFHotCSBase* p : parts) {
            if (!p || p->t_ != ref->t_ || p->b_ != ref->b_) {
                throw std::invalid_argument("Cannot combine TFHotCS of different shapes");
            }
            if (p->hashes_ != ref->hashes_) {
                throw std::invalid_argument("Cannot combine TFHotCS with different hash seeds");
            }
            est_cands += p->heap_.size() + p->backup_heap_.size();
        }
        cand_set.reserve(est_cands);
        agg.cache_delta.reserve(est_cands);

        for (size_t idx = 0; idx < parts.size(); ++idx) {
            const TFHotCSBase* p = parts[idx];
            int64_t w = signs[idx];
            for (size_t i = 0; i < p->table_.size(); ++i) {
                agg.diff_table[i] += w * static_cast<int64_t>(p->table_[i]);
            }
            for (const auto& e : p->heap_) {
                cand_set.insert(e.key);
                if (e.cache_cnt != 0) {
                    agg.cache_delta[e.key] += w * static_cast<int64_t>(e.cache_cnt);
                }
            }
            for (const auto& e : p->backup_heap_.entries()) {
                cand_set.insert(e.key);
            }
        }
        agg.candidates.assign(cand_set.begin(), cand_set.end());
        return agg;
    }

    static inline CounterT clamp_counter(int64_t v) {
        if constexpr (std::is_same_v<CounterT, int32_t>) {
            if (v > std::numeric_limits<int32_t>::max()) return std::numeric_limits<int32_t>::max();
            if (v < std::numeric_limits<int32_t>::min()) return std::numeric_limits<int32_t>::min();
            return static_cast<int32_t>(v);
        } else {
            return v;
        }
    }

    inline void update_row_sq(uint32_t row, int64_t old_val, int64_t w) {
        if constexpr (std::is_same_v<SqSumT, int64_t>) {
            row_sq_sum_[row] += 2LL * old_val * w + w * w;
        } else {
            double ov = static_cast<double>(old_val);
            double dw = static_cast<double>(w);
            row_sq_sum_[row] += 2.0 * ov * dw + dw * dw;
        }
    }

    inline void sketch_add_only(uint64_t key, int64_t delta) {
        for (uint32_t i = 0; i < t_; ++i) {
            uint32_t idx = hashes_[i].bucket(key, b_);
            int32_t s = hashes_[i].sign(key);
            int64_t w = static_cast<int64_t>(s) * delta;
            size_t off = static_cast<size_t>(i) * b_ + idx;
            int64_t old_val = static_cast<int64_t>(table_[off]);
            table_[off] = clamp_counter(old_val + w);
            update_row_sq(i, old_val, w);
        }
    }

    inline int64_t sketch_add_and_est(uint64_t key, int64_t delta) {
        if (t_ <= 64) {
            int64_t buf[64]{};
            for (uint32_t i = 0; i < t_; ++i) {
                uint32_t idx = hashes_[i].bucket(key, b_);
                int32_t s = hashes_[i].sign(key);
                int64_t w = static_cast<int64_t>(s) * delta;
                size_t off = static_cast<size_t>(i) * b_ + idx;
                int64_t old_val = static_cast<int64_t>(table_[off]);
                int64_t new_val = old_val + w;
                table_[off] = clamp_counter(new_val);
                update_row_sq(i, old_val, w);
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
            int64_t old_val = static_cast<int64_t>(table_[off]);
            int64_t new_val = old_val + w;
            table_[off] = clamp_counter(new_val);
            update_row_sq(i, old_val, w);
            buf[i] = new_val * s;
        }
        return median_buf(buf.data(), t_);
    }

    void recompute_row_sq_sums() {
        for (uint32_t i = 0; i < t_; ++i) {
            SqSumT sum = 0;
            size_t base = static_cast<size_t>(i) * b_;
            for (uint32_t j = 0; j < b_; ++j) {
                if constexpr (std::is_same_v<SqSumT, int64_t>) {
                    int64_t v = table_[base + j];
                    sum += v * v;
                } else {
                    double v = static_cast<double>(table_[base + j]);
                    sum += v * v;
                }
            }
            row_sq_sum_[i] = sum;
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

    static inline double median_sq(const std::vector<SqSumT>& v) {
        if constexpr (std::is_same_v<SqSumT, int64_t>) {
            if (v.size() <= 64) {
                int64_t buf[64]{};
                for (size_t i = 0; i < v.size(); ++i) buf[i] = v[i];
                return static_cast<double>(median_buf(buf, static_cast<uint32_t>(v.size())));
            }
            std::vector<int64_t> copy = v;
            return static_cast<double>(median_buf(copy.data(), static_cast<uint32_t>(copy.size())));
        } else {
            std::vector<double> copy = v;
            uint32_t len = static_cast<uint32_t>(copy.size());
            uint32_t mid = len / 2;
            std::nth_element(copy.begin(), copy.begin() + mid, copy.end());
            if (len % 2 == 1) {
                return copy[mid];
            }
            double upper = copy[mid];
            double lower = *std::max_element(copy.begin(), copy.begin() + mid);
            return 0.5 * (lower + upper);
        }
    }
};

using TFHotCS = TFHotCSBase<int32_t>;
using TFHotCS64 = TFHotCSBase<int64_t>;

} // namespace sketch
