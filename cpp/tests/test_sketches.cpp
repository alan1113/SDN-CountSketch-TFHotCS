#include "count_sketch.hpp"
#include "exact_counter.hpp"
#include "filtered_hot_cache_cs.hpp"
#include "flow_key.hpp"
#include "hash.hpp"
#include "hot_cache_cs.hpp"
#include "random_sampling.hpp"
#include "tfhot_cs.hpp"
#include "zipf_gen.hpp"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <unordered_map>
#include <vector>

using namespace sketch;

void test_hash_unbiased_and_uniform() {
    PairwiseHash h(1234567ULL);
    const uint32_t b = 16;
    std::vector<int> counts(b, 0);
    int sign_sum = 0;
    const int N = 20000;
    for (uint64_t k = 1; k <= N; ++k) {
        uint64_t key = k * 0x9e3779b97f4a7c15ULL; // exercises values >= 2^61 - 1
        uint32_t bucket = h.bucket(key, b);
        assert(bucket < b);
        counts[bucket]++;
        sign_sum += h.sign(key);
    }
    double expected = static_cast<double>(N) / b;
    for (uint32_t i = 0; i < b; ++i) {
        assert(std::abs(counts[i] - expected) < 4.0 * std::sqrt(expected));
    }
    assert(std::abs(sign_sum) < 4.0 * std::sqrt(static_cast<double>(N)));
    std::cout << "[PASS] test_hash_unbiased_and_uniform\n";
}

void test_count_sketch_exact_no_collision() {
    // Large b so collisions are negligible/zero on small distinct set
    CountSketch cs(5, 10007, 10, 42);
    std::vector<std::pair<uint64_t, int>> items = {
        {101, 500}, {202, 300}, {303, 150}, {404, 75}, {505, 10}
    };
    for (const auto& [k, cnt] : items) {
        for (int i = 0; i < cnt; ++i) {
            cs.update(k);
        }
    }
    for (const auto& [k, cnt] : items) {
        assert(cs.estimate(k) == cnt);
    }
    auto top3 = cs.top_k(3);
    assert(top3.size() == 3);
    assert(top3[0].key == 101 && top3[1].key == 202 && top3[2].key == 303);
    std::cout << "[PASS] test_count_sketch_exact_no_collision\n";
}

void test_hot_cache_writeback_conservation() {
    // 2 cache entries (64 bytes) + heap_k=10 (240 bytes) + huge backend sketch
    const size_t total_mem = 64 + 10 * IndexedMinHeap::BYTES_PER_ENTRY + 5 * 10007 * 4;
    const double ratio = 65.0 / static_cast<double>(total_mem);
    HotCacheCountSketch hcs(5, total_mem, ratio, 10, 99, true);
    assert(hcs.cache_cap() == 2);

    // Sequence forces evictions AND re-insertions of key 1
    std::vector<uint64_t> stream;
    for (int i = 0; i < 50; ++i) stream.push_back(1);
    for (int i = 0; i < 30; ++i) stream.push_back(2);
    for (int i = 0; i < 20; ++i) stream.push_back(3); // evicts 1 -> write-back 50
    for (int i = 0; i < 25; ++i) stream.push_back(1); // evicts 2 -> write-back 30, 1 re-enters with 25
    for (int i = 0; i < 15; ++i) stream.push_back(4); // evicts 3 -> write-back 20

    ExactCounter exact;
    for (uint64_t k : stream) {
        exact.add(k, 1);
        hcs.update(k);
    }

    assert(hcs.estimate(1) == 75);
    assert(hcs.estimate(2) == 30);
    assert(hcs.estimate(3) == 20);
    assert(hcs.estimate(4) == 15);
    auto top2 = hcs.top_k(2);
    assert(top2.size() == 2);
    assert(top2[0].key == 1 && top2[1].key == 2);
    std::cout << "[PASS] test_hot_cache_writeback_conservation\n";
}

void test_strict_memory_equality() {
    const uint32_t t = 5;
    const uint32_t heap_k = 128;
    for (size_t mem : {8192ULL, 16384ULL, 32768ULL, 65536ULL, 131072ULL}) {
        uint32_t b_cs = CountSketch::compute_b_from_budget(t, mem, heap_k);
        CountSketch cs(t, b_cs, heap_k, 1);
        ConciseSampling rs(mem, 1);
        assert(cs.memory_bytes() <= mem);
        assert(rs.memory_bytes() <= mem);
        assert(std::abs(static_cast<long>(cs.memory_bytes()) -
                        static_cast<long>(rs.memory_bytes())) <= 32);

        for (double alpha : {0.05, 0.10, 0.15, 0.20, 0.30}) {
            HotCacheCountSketch hcs(t, mem, alpha, heap_k, 1, true);
            FilteredHotCacheCountSketch fhcs(t, mem, alpha, heap_k, 1, true);
            TFHotCS tf(t, mem, alpha, heap_k, 1, 1.0, 1.0, true);
            for (size_t used : {hcs.memory_bytes(), fhcs.memory_bytes(), tf.memory_bytes()}) {
                assert(used <= mem);
                long diff = std::abs(static_cast<long>(cs.memory_bytes()) -
                                     static_cast<long>(used));
                assert(diff <= 32);
            }
        }
    }
    std::cout << "[PASS] test_strict_memory_equality\n";
}

void test_turnstile_subtraction() {
    const uint32_t t = 5;
    const uint32_t b = 10007;
    CountSketch s1(t, b, 10, 777);
    CountSketch s2(t, b, 10, 777);

    for (int i = 0; i < 100; ++i) s1.add_only(10, 1);
    for (int i = 0; i < 250; ++i) s2.add_only(10, 1);

    for (int i = 0; i < 300; ++i) s1.add_only(20, 1);
    for (int i = 0; i < 120; ++i) s2.add_only(20, 1);

    s2.subtract(s1);
    assert(s2.estimate(10) == 150);
    assert(s2.estimate(20) == -180);
    std::cout << "[PASS] test_turnstile_subtraction\n";
}

void test_filtered_hot_cache_conservation() {
    const size_t total_mem = 48 + 10 * IndexedMinHeap::BYTES_PER_ENTRY + 5 * 10007 * 4;
    const double ratio = 50.0 / static_cast<double>(total_mem);
    FilteredHotCacheCountSketch fhcs(5, total_mem, ratio, 10, 99, true);
    assert(fhcs.cache_cap() == 2);

    // Keys 1(5), 2(4) enter cache initially; then key 3 arrives 10 times -> must overtake min(4)
    // and write-back victim; then key 2 returns 20 times -> overtakes key 1 and re-enters without double counting!
    std::vector<uint64_t> stream;
    for (int i = 0; i < 5; ++i) stream.push_back(1);
    for (int i = 0; i < 4; ++i) stream.push_back(2);
    for (int i = 0; i < 10; ++i) stream.push_back(3);
    for (int i = 0; i < 20; ++i) stream.push_back(2);
    for (int i = 0; i < 3; ++i) stream.push_back(4); // cold item must NOT evict keys 2 or 3

    for (uint64_t k : stream) {
        fhcs.update(k);
    }

    assert(fhcs.estimate(1) == 5);
    assert(fhcs.estimate(2) == 24);
    assert(fhcs.estimate(3) == 10);
    assert(fhcs.estimate(4) == 3);
    auto top2 = fhcs.top_k(2);
    assert(top2.size() == 2);
    assert(top2[0].key == 2 && top2[1].key == 3);

    // Strict memory equality check
    CountSketch cs(5, CountSketch::compute_b_from_budget(5, total_mem, 10), 10, 99);
    long diff = std::abs(static_cast<long>(cs.memory_bytes()) -
                         static_cast<long>(fhcs.memory_bytes()));
    assert(diff <= 32);
    std::cout << "[PASS] test_filtered_hot_cache_conservation\n";
}

void test_tfhot_turnstile_conservation() {
    const uint32_t t = 5;
    const size_t total_mem = 24 * 3 + 40 + 10 * IndexedMinHeap::BYTES_PER_ENTRY + 5 * 10007 * 4;
    const double ratio = 75.0 / static_cast<double>(total_mem);
    TFHotCS tf(t, total_mem, ratio, 10, 123, 1.0, 0.5, true);
    assert(tf.cache_cap() == 3);

    ExactCounter exact;
    auto push = [&](uint64_t k, int32_t d, int reps) {
        for (int i = 0; i < reps; ++i) {
            exact.add(k, d);
            tf.update(k, d);
        }
    };

    // Positive heavy hitter (1: +600), Negative heavy hitter (2: -500),
    // Ephemeral heavy hitter (3: +400 then -400 -> 0), plus evictions & re-entries
    push(1, 1, 300);
    push(2, -1, 500);
    push(3, 1, 400);
    push(4, 1, 200);
    push(3, -1, 400); // cancels to 0 and should drop to heap root for replacement
    push(5, -1, 250);
    push(1, 1, 300);  // key 1 re-enters / stays top

    assert(tf.estimate(1) == 600);
    assert(tf.estimate(2) == -500);
    assert(tf.estimate(3) == 0);
    assert(tf.estimate(4) == 200);
    assert(tf.estimate(5) == -250);

    auto top3 = tf.top_k_abs(3);
    assert(top3.size() == 3);
    assert(top3[0].key == 1 && top3[1].key == 2 && top3[2].key == 5);
    std::cout << "[PASS] test_tfhot_turnstile_conservation\n";
}

void test_tfhot_max_change_sparse_dense_and_flush() {
    const uint32_t t = 5;
    const size_t total_mem = 24 * 4 + 40 + 5 * 10007 * 4;
    const double ratio = 100.0 / static_cast<double>(total_mem);

    TFHotCS s1_a(t, total_mem, ratio, 10, 777, 1.0, 1.0, true);
    TFHotCS s2_a(t, total_mem, ratio, 10, 777, 1.0, 1.0, true);
    TFHotCS s1_b(t, total_mem, ratio, 10, 777, 1.0, 1.0, true);
    TFHotCS s2_b(t, total_mem, ratio, 10, 777, 1.0, 1.0, true);

    std::vector<std::pair<uint64_t, int>> stream1 = {{10, 100}, {20, 300}, {30, 50}, {40, 10}, {50, 200}, {60, 80}};
    std::vector<std::pair<uint64_t, int>> stream2 = {{10, 250}, {20, 120}, {30, 50}, {40, 400}, {50, 10}, {70, 90}};

    for (auto [k, cnt] : stream1) {
        for (int i = 0; i < cnt; ++i) {
            s1_a.update(k, 1);
            s1_b.update(k, 1);
        }
    }
    for (auto [k, cnt] : stream2) {
        for (int i = 0; i < cnt; ++i) {
            s2_a.update(k, 1);
            s2_b.update(k, 1);
        }
    }

    // Sparse-Dense No-Flush Diff (including true 1-Pass candidate Top-k)
    auto sd = TFHotCS::diff_sparse_dense(s2_b, s1_b);
    assert(sd.estimate(10) == 150);
    assert(sd.estimate(20) == -180);
    assert(sd.estimate(30) == 0);
    assert(sd.estimate(40) == 390);
    assert(sd.estimate(50) == -190);
    assert(sd.estimate(60) == -80);
    assert(sd.estimate(70) == 90);
    auto sd_top3 = sd.top_k_abs(3);
    assert(sd_top3.size() == 3);
    assert(sd_top3[0].key == 40 && sd_top3[0].count == 390);
    assert(sd_top3[1].key == 50 && sd_top3[1].count == -190);
    assert(sd_top3[2].key == 20 && sd_top3[2].count == -180);

    // Flushed Diff
    s1_a.flush();
    s2_a.flush();
    s2_a.subtract_flushed(s1_a);
    assert(s2_a.sketch_estimate(10) == 150);
    assert(s2_a.sketch_estimate(20) == -180);
    assert(s2_a.sketch_estimate(40) == 390);
    assert(s2_a.sketch_estimate(50) == -190);
    std::cout << "[PASS] test_tfhot_max_change_sparse_dense_and_flush\n";
}

void test_tfhot_memory_and_row_sq_sum() {
    // Verify exact row_sq_sum_ maintenance across mixed +/- updates & write-backs
    TFHotCS tf(5, 8192, 0.20, 64, 55, 1.0, 0.5, true);
    for (uint64_t i = 1; i <= 5000; ++i) {
        uint64_t k = (i % 150) + 1;
        int32_t d = (i % 7 == 0) ? -1 : 1;
        tf.update(k, d);
    }
    const auto& tbl = tf.table();
    const auto& sqs = tf.row_sq_sums();
    uint32_t b = tf.sketch_b();
    for (uint32_t r = 0; r < 5; ++r) {
        int64_t exact_sq = 0;
        for (uint32_t j = 0; j < b; ++j) {
            int64_t v = tbl[static_cast<size_t>(r) * b + j];
            exact_sq += v * v;
        }
    assert(sqs[r] == exact_sq);
    }
    std::cout << "[PASS] test_tfhot_memory_and_row_sq_sum\n";
}

void test_four_universal_ams_f2_stability() {
    // Consecutive integer keys 1..50000 with skewed weights across different b values
    const uint32_t t = 5;
    const size_t n_keys = 50000;
    ExactCounter exact;
    std::vector<uint64_t> stream;
    stream.reserve(250000);
    for (uint64_t k = 1; k <= n_keys; ++k) {
        int reps = (k <= 100) ? 40 : ((k <= 1000) ? 10 : 4);
        exact.add(k, reps);
        for (int r = 0; r < reps; ++r) stream.push_back(k);
    }
    double exact_f2 = 0.0;
    for (const auto& kv : exact.raw_map()) {
        double c = static_cast<double>(kv.second);
        exact_f2 += c * c;
    }
    for (uint32_t b : {1484U, 1485U, 1486U, 1487U}) {
        size_t mem = static_cast<size_t>(t) * b * 4 + static_cast<size_t>(t) * 8 +
                     64 * IndexedMinHeap::BYTES_PER_ENTRY;
        TFHotCS tf(t, mem, 0.0, 64, 42, 1.0, 1.0, true);
        assert(tf.cache_cap() == 0);
        for (uint64_t k : stream) tf.update(k, 1);
        double ratio = tf.estimate_residual_f2() / exact_f2;
        assert(ratio > 0.80 && ratio < 1.25);
    }
    std::cout << "[PASS] test_four_universal_ams_f2_stability\n";
}

void test_add_and_est_equivalence() {
    CountSketch cs1(5, 257, 16, 42);
    CountSketch cs2(5, 257, 16, 42);
    for (uint64_t i = 1; i <= 3000; ++i) {
        uint64_t k = (i * 131ULL) % 200ULL + 1ULL;
        int32_t d = (i % 5 == 0) ? -2 : 1;
        cs1.add_only(k, d);
        int64_t e1 = cs1.estimate(k);
        int64_t e2 = cs2.add_and_est(k, d);
        assert(e1 == e2);
    }
    for (uint64_t k = 1; k <= 200; ++k) {
        assert(cs1.estimate(k) == cs2.estimate(k));
    }
    std::cout << "[PASS] test_add_and_est_equivalence\n";
}

void test_estimate_rho_no_winners_curse() {
    ZipfGenerator gen(20000, 0.2, 42);
    ExactCounter exact;
    TFHotCS tf(5, 16384, 0.15, 64, 143, 1.0, 1.0, true);
    for (size_t i = 0; i < 300000; ++i) {
        uint64_t k = gen.next();
        exact.add(k, 1);
        tf.update(k, 1);
    }
    std::unordered_map<uint64_t, int64_t> cached_cnt;
    for (const auto& e : tf.cache_entries()) {
        cached_cnt[e.key] = static_cast<int64_t>(e.cache_cnt);
    }
    double f2_total = 0.0, f2_res = 0.0;
    for (const auto& kv : exact.raw_map()) {
        double nq = static_cast<double>(kv.second);
        auto it = cached_cnt.find(kv.first);
        double nq_res = (it != cached_cnt.end()) ? static_cast<double>(kv.second - it->second) : nq;
        f2_total += nq * nq;
        f2_res += nq_res * nq_res;
    }
    double true_rho = 1.0 - f2_res / f2_total;
    double est_rho = tf.estimate_rho();
    assert(est_rho < 0.15);
    assert(std::abs(est_rho - true_rho) < 0.05);
    std::cout << "[PASS] test_estimate_rho_no_winners_curse\n";
}

void test_tfhot64_byte_count_no_overflow() {
    TFHotCS64 tf(5, 65536, 0.15, 32, 777, 1.0, 1.0, true);
    // Simulate elephant flow > 3.5 GB (exceeds int32_t max ~2.14 GB)
    const uint64_t elephant_key = 9001;
    const int64_t pkt_bytes = 1500;
    const int64_t num_pkts = 2500000; // 3,750,000,000 bytes
    for (int64_t i = 0; i < num_pkts; ++i) {
        tf.update(elephant_key, pkt_bytes);
    }
    tf.update(9002, 64); // small ACK flow
    assert(tf.estimate(elephant_key) == pkt_bytes * num_pkts);
    assert(tf.estimate(9002) == 64);
    std::cout << "[PASS] test_tfhot64_byte_count_no_overflow\n";
}

void test_tfhot_multi_switch_merge_sparse_dense() {
    const size_t mem = 16384;
    TFHotCS sw1(5, mem, 0.15, 32, 101, 1.0, 1.0, true);
    TFHotCS sw2(5, mem, 0.15, 32, 101, 1.0, 1.0, true);
    TFHotCS sw3(5, mem, 0.15, 32, 101, 1.0, 1.0, true);

    for (int i = 0; i < 400; ++i) sw1.update(11, 1);
    for (int i = 0; i < 300; ++i) sw2.update(11, 1);
    for (int i = 0; i < 200; ++i) sw3.update(22, 1);
    for (int i = 0; i < 150; ++i) sw1.update(22, 1);
    for (uint64_t k = 1000; k < 1500; ++k) {
        sw1.update(k, 1);
        sw2.update(k + 500, 1);
        sw3.update(k + 1000, 1);
    }

    auto merged = TFHotCS::merge_sparse_dense({&sw1, &sw2, &sw3});
    assert(std::llabs(merged.estimate(11) - 700) <= 50);
    assert(std::llabs(merged.estimate(22) - 350) <= 50);
    auto top2 = merged.top_k_abs(2);
    assert(top2.size() == 2);
    assert(top2[0].key == 11);
    assert(top2[1].key == 22);
    std::cout << "[PASS] test_tfhot_multi_switch_merge_sparse_dense\n";
}

void test_sdn_controller_flow_table() {
    ControllerFlowTable ft;
    FlowTuple t;
    t.ip_version = 4;
    t.proto = 6;
    t.sport = 443;
    t.dport = 54321;
    t.src_ip = {192, 0, 2, 10};
    t.dst_ip = {198, 51, 100, 20};
    ft.observe(0xCAFEBABEULL, t);
    const FlowTuple* looked = ft.lookup(0xCAFEBABEULL);
    assert(looked != nullptr);
    assert(looked->openflow_match() == "ip,nw_proto=6,nw_src=192.0.2.10,nw_dst=198.51.100.20,tp_src=443,tp_dst=54321");

    FlowTuple t6;
    t6.ip_version = 6;
    t6.proto = 58; // ICMPv6 (no tp_src/tp_dst)
    t6.src_ip[0] = 0x20; t6.src_ip[1] = 0x01; t6.src_ip[15] = 0x01;
    t6.dst_ip[0] = 0x20; t6.dst_ip[1] = 0x01; t6.dst_ip[15] = 0x02;
    ft.observe(0xBEEFULL, t6);
    const FlowTuple* looked6 = ft.lookup(0xBEEFULL);
    assert(looked6 != nullptr);
    assert(looked6->openflow_match() ==
           "ipv6,nw_proto=58,ipv6_src=2001:0000:0000:0000:0000:0000:0000:0001,"
           "ipv6_dst=2001:0000:0000:0000:0000:0000:0000:0002");

    assert(ft.lookup(0xDEADULL) == nullptr);
    std::cout << "[PASS] test_sdn_controller_flow_table\n";
}

void test_tfhot64_multi_switch_merge_and_seed_guard() {
    const size_t mem = 32768;
    TFHotCS64 sw1(5, mem, 0.15, 32, 101, 1.0, 1.0, true);
    TFHotCS64 sw2(5, mem, 0.15, 32, 101, 1.0, 1.0, true);
    assert(sw1.memory_bytes() <= mem);
    assert(sw2.memory_bytes() <= mem);

    // Split a >3.5 GB elephant flow across two switches
    const int64_t half_pkts = 1200000;
    for (int64_t i = 0; i < half_pkts; ++i) {
        sw1.update(777, 1500);
        sw2.update(777, 1500);
    }
    sw1.update(888, 64000);
    sw2.update(888, 36000);
    for (uint64_t k = 2000; k < 2500; ++k) {
        sw1.update(k, 100);
        sw2.update(k + 500, 100);
    }

    auto merged = TFHotCS64::merge_sparse_dense({&sw1, &sw2});
    assert(std::llabs(merged.estimate(777) - 3600000000LL) <= 50000);
    assert(std::llabs(merged.estimate(888) - 100000LL) <= 50000);
    auto top2 = merged.top_k_abs(2);
    assert(top2.size() == 2 && top2[0].key == 777 && top2[1].key == 888);

    // Different seed must throw std::invalid_argument
    TFHotCS64 sw_bad_seed(5, mem, 0.15, 32, 999, 1.0, 1.0, true);
    bool threw = false;
    try {
        (void)TFHotCS64::merge_sparse_dense({&sw1, &sw_bad_seed});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
    std::cout << "[PASS] test_tfhot64_multi_switch_merge_and_seed_guard\n";
}

int main() {
    test_hash_unbiased_and_uniform();
    test_count_sketch_exact_no_collision();
    test_hot_cache_writeback_conservation();
    test_filtered_hot_cache_conservation();
    test_strict_memory_equality();
    test_turnstile_subtraction();
    test_tfhot_turnstile_conservation();
    test_tfhot_max_change_sparse_dense_and_flush();
    test_tfhot_memory_and_row_sq_sum();
    test_four_universal_ams_f2_stability();
    test_add_and_est_equivalence();
    test_estimate_rho_no_winners_curse();
    test_tfhot64_byte_count_no_overflow();
    test_tfhot_multi_switch_merge_sparse_dense();
    test_sdn_controller_flow_table();
    test_tfhot64_multi_switch_merge_and_seed_guard();
    std::cout << "All 16 unit tests passed!\n";
    return 0;
}
