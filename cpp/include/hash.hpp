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
 * @brief 4-universal (degree-3 polynomial mod 2^61 - 1) bucket and sign hash functions.
 *        Satisfies the 4-wise independence requirement for Count-Sketch and AMS F2 variance bounds,
 *        and eliminates arithmetic-progression correlations on consecutive integer keys.
 */
struct FourUniversalHash {
    uint64_t a3, a2, a1, a0;
    uint64_t s3, s2, s1, s0;

    bool operator==(const FourUniversalHash& other) const = default;

    explicit FourUniversalHash(uint64_t seed) {
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<uint64_t> dist_nz(1, MERSENNE_P - 1);
        std::uniform_int_distribution<uint64_t> dist_any(0, MERSENNE_P - 1);
        a3 = dist_nz(rng);
        a2 = dist_any(rng);
        a1 = dist_any(rng);
        a0 = dist_any(rng);
        s3 = dist_nz(rng);
        s2 = dist_any(rng);
        s1 = dist_any(rng);
        s0 = dist_any(rng);
    }

    static inline uint64_t fold_key(uint64_t key) {
        uint64_t k = (key & MERSENNE_P) + (key >> 61);
        if (k >= MERSENNE_P) {
            k -= MERSENNE_P;
        }
        return k;
    }

    static inline uint64_t eval_poly4(uint64_t c3, uint64_t c2, uint64_t c1, uint64_t c0, uint64_t k) {
        uint64_t acc = mod_mersenne61(static_cast<__uint128_t>(c3) * k + c2);
        acc = mod_mersenne61(static_cast<__uint128_t>(acc) * k + c1);
        return mod_mersenne61(static_cast<__uint128_t>(acc) * k + c0);
    }

    inline uint32_t bucket(uint64_t key, uint32_t b) const {
        uint64_t k = fold_key(key);
        uint64_t h = eval_poly4(a3, a2, a1, a0, k);
        return static_cast<uint32_t>(h % b);
    }

    inline int32_t sign(uint64_t key) const {
        uint64_t k = fold_key(key);
        uint64_t s = eval_poly4(s3, s2, s1, s0, k);
        return (s & 1ULL) ? 1 : -1;
    }
};

using PairwiseHash = FourUniversalHash;

} // namespace sketch
