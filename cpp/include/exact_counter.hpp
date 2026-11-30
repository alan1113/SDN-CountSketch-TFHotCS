#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace sketch {

/**
 * @brief Exact frequency counter serving as ground truth and F2 oracle.
 */
class ExactCounter {
public:
    struct Entry {
        uint64_t key;
        int64_t count;
    };

    void add(uint64_t key, int64_t delta = 1) {
        counts_[key] += delta;
        total_ += delta;
    }

    int64_t count(uint64_t key) const {
        auto it = counts_.find(key);
        return (it != counts_.end()) ? it->second : 0;
    }

    int64_t total_items() const { return total_; }
    size_t distinct_items() const { return counts_.size(); }

    const std::unordered_map<uint64_t, int64_t>& raw_map() const { return counts_; }

    std::vector<Entry> sorted_desc() const {
        std::vector<Entry> out;
        out.reserve(counts_.size());
        for (const auto& kv : counts_) {
            out.push_back({kv.first, kv.second});
        }
        std::sort(out.begin(), out.end(), [](const Entry& a, const Entry& b) {
            if (a.count != b.count) return a.count > b.count;
            return a.key < b.key;
        });
        return out;
    }

    /**
     * @brief Compute residual second frequency moment sum_{i=k}^{m-1} n_i^2.
     */
    double residual_f2(size_t k) const {
        auto sorted = sorted_desc();
        double f2 = 0.0;
        for (size_t i = k; i < sorted.size(); ++i) {
            double c = static_cast<double>(sorted[i].count);
            f2 += c * c;
        }
        return f2;
    }

private:
    std::unordered_map<uint64_t, int64_t> counts_;
    int64_t total_ = 0;
};

} // namespace sketch
