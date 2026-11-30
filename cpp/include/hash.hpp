#pragma once

#include <cstdint>
#include <random>

namespace sketch {

inline constexpr uint64_t MERSENNE_P = (1ULL << 61) - 1;

/**
 * @brief Fast reduction modulo Mersenne prime P = 2^61 - 1.
 */
inline uint64_t mod_mersenne61(__uint128_t x) {
    uint64_t res = static_cast<uint64_t>(x & MERSENNE_P) + static_cast<uint64_t>(x >> 61);
    res = (res & MERSENNE_P) + (res >> 61);
    if (res >= MERSENNE_P) {
        res -= MERSENNE_P;
    }
    return res;
}

/**
 * @brief Pairwise-independent (2-universal) bucket and sign hash functions.
 */
struct PairwiseHash {
    uint64_t a;
    uint64_t c;
    uint64_t sa;
    uint64_t sc;

    explicit PairwiseHash(uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<uint64_t> dist_a(1, MERSENNE_P - 1);
        std::uniform_int_distribution<uint64_t> dist_c(0, MERSENNE_P - 1);
        a = dist_a(rng);
        c = dist_c(rng);
        sa = dist_a(rng);
        sc = dist_c(rng);
    }

    inline uint64_t fold_key(uint64_t key) const {
        uint64_t k = (key & MERSENNE_P) + (key >> 61);
        if (k >= MERSENNE_P) {
            k -= MERSENNE_P;
        }
        return k;
    }

    inline uint32_t bucket(uint64_t key, uint32_t b) const {
        uint64_t k = fold_key(key);
        uint64_t h = mod_mersenne61(static_cast<__uint128_t>(a) * k + c);
        return static_cast<uint32_t>(h % b);
    }

    inline int32_t sign(uint64_t key) const {
        uint64_t k = fold_key(key);
        uint64_t s = mod_mersenne61(static_cast<__uint128_t>(sa) * k + sc);
        return (s & 1ULL) ? 1 : -1;
    }
};

} // namespace sketch
