#include "count_sketch.hpp"
#include "exact_counter.hpp"
#include "filtered_hot_cache_cs.hpp"
#include "flow_key.hpp"
#include "hot_cache_cs.hpp"
#include "random_sampling.hpp"
#include "tfhot_cs.hpp"
#include "zipf_gen.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace sketch;

namespace {

struct Config {
    std::string mode = "zipf";
    size_t n = 1000000;
    bool n_explicit = false;
    size_t m = 100000;
    double z = 1.0;
    std::string input_path;
    std::string alg = "all";
    size_t mem_bytes = 32768;
    uint32_t t = 5;
    double cache_ratio = 0.15;
    double alpha_mult = 1.0;
    double c_noise = 1.0;
    std::vector<size_t> ks = {32, 64, 128};
    uint64_t seed = 42;
    bool unbiased = true;
    std::string metric = "packets"; // "packets" or "bytes"
    double epoch_sec = 0.0;         // >0: time-window epoch in sdn_pipeline
    uint32_t num_switches = 1;      // >1: multi-switch merge_sparse_dense in sdn_pipeline
    std::string switch_mode = "ecmp"; // "ecmp" (key % num_sw) or "spray" (pkt_idx % num_sw)
};

std::vector<size_t> parse_ks(const std::string& s) {
    std::vector<size_t> ks;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            ks.push_back(std::stoull(item));
        }
    }
    if (ks.empty()) ks.push_back(64);
    return ks;
}

Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--mode") cfg.mode = next_val(arg);
        else if (arg == "--n") { cfg.n = std::stoull(next_val(arg)); cfg.n_explicit = true; }
        else if (arg == "--m") cfg.m = std::stoull(next_val(arg));
        else if (arg == "--z") cfg.z = std::stod(next_val(arg));
        else if (arg == "--input") cfg.input_path = next_val(arg);
        else if (arg == "--alg") cfg.alg = next_val(arg);
        else if (arg == "--mem_bytes") cfg.mem_bytes = std::stoull(next_val(arg));
        else if (arg == "--t") cfg.t = static_cast<uint32_t>(std::stoul(next_val(arg)));
        else if (arg == "--cache_ratio") cfg.cache_ratio = std::stod(next_val(arg));
        else if (arg == "--alpha_mult") cfg.alpha_mult = std::stod(next_val(arg));
        else if (arg == "--c_noise") cfg.c_noise = std::stod(next_val(arg));
        else if (arg == "--k") cfg.ks = parse_ks(next_val(arg));
        else if (arg == "--seed") cfg.seed = std::stoull(next_val(arg));
        else if (arg == "--unbiased") cfg.unbiased = (std::stoi(next_val(arg)) != 0);
        else if (arg == "--metric") cfg.metric = next_val(arg);
        else if (arg == "--epoch_sec") cfg.epoch_sec = std::stod(next_val(arg));
        else if (arg == "--num_switches") cfg.num_switches = static_cast<uint32_t>(std::stoul(next_val(arg)));
        else if (arg == "--switch_mode") cfg.switch_mode = next_val(arg);
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            std::exit(1);
        }
    }
    return cfg;
}

std::vector<uint64_t> load_binary_stream(const std::string& path, size_t max_n) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::cerr << "Failed to open input file: " << path << "\n";
        std::exit(1);
    }
    size_t file_bytes = static_cast<size_t>(ifs.tellg());
    size_t total_items = file_bytes / sizeof(uint64_t);
    if (max_n > 0 && max_n < total_items) {
        total_items = max_n;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint64_t> stream(total_items);
    ifs.read(reinterpret_cast<char*>(stream.data()),
             static_cast<std::streamsize>(total_items * sizeof(uint64_t)));
    return stream;
}

struct KMetrics {
    double precision = 0.0;
    double recall = 0.0;
    double pass2_precision = 0.0;
    double pass2_recall = 0.0;
    double topk_mae = 0.0;
    double topk_rmse = 0.0;
    double topk_are = 0.0;
};

struct AlgResult {
    size_t memory_bytes = 0;
    uint32_t b = 0;
    size_t cache_cap = 0;
    uint64_t evictions = 0;
    double rho = 0.0;
    double true_rho = 0.0;
    double mops = 0.0;
    double all_mae = 0.0;
    double all_rmse = 0.0;
    double all_are = 0.0;
    std::vector<std::pair<size_t, KMetrics>> k_metrics;
};

template <typename Estimator>
void evaluate_errors_and_ks(const Estimator& alg,
                            const std::vector<ExactCounter::Entry>& exact_sorted,
                            const std::vector<size_t>& ks,
                            bool compute_pass2,
                            AlgResult& res) {
    double sum_ae = 0.0;
    double sum_se = 0.0;
    double sum_re = 0.0;
    size_t distinct = exact_sorted.size();

    std::vector<std::pair<int64_t, uint64_t>> pass2_ranked;
    if (compute_pass2) {
        pass2_ranked.reserve(distinct);
    }

    for (const auto& entry : exact_sorted) {
        int64_t est = alg.estimate(entry.key);
        double err = std::abs(static_cast<double>(est - entry.count));
        double denom = static_cast<double>(std::max<int64_t>(1, std::llabs(entry.count)));
        sum_ae += err;
        sum_se += err * err;
        sum_re += err / denom;
        if (compute_pass2) {
            pass2_ranked.push_back({std::llabs(est), entry.key});
        }
    }
    if (distinct > 0) {
        res.all_mae = sum_ae / static_cast<double>(distinct);
        res.all_rmse = std::sqrt(sum_se / static_cast<double>(distinct));
        res.all_are = sum_re / static_cast<double>(distinct);
    }

    if (compute_pass2) {
        std::sort(pass2_ranked.begin(), pass2_ranked.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
    }

    for (size_t k : ks) {
        size_t eff_k = std::min(k, distinct);
        std::unordered_set<uint64_t> true_topk_set;
        true_topk_set.reserve(eff_k * 2);

        double tk_ae = 0.0;
        double tk_se = 0.0;
        double tk_re = 0.0;
        for (size_t i = 0; i < eff_k; ++i) {
            true_topk_set.insert(exact_sorted[i].key);
            int64_t est = alg.estimate(exact_sorted[i].key);
            double err = std::abs(static_cast<double>(est - exact_sorted[i].count));
            double denom = static_cast<double>(std::max<int64_t>(1, std::llabs(exact_sorted[i].count)));
            tk_ae += err;
            tk_se += err * err;
            tk_re += err / denom;
        }

        auto pred_topk = alg.top_k(k);
        size_t tp = 0;
        size_t pred_sz = pred_topk.size();
        for (const auto& e : pred_topk) {
            if (true_topk_set.count(e.key)) {
                ++tp;
            }
        }

        KMetrics km;
        km.precision = (pred_sz == 0) ? 0.0 : static_cast<double>(tp) / static_cast<double>(pred_sz);
        km.recall = (eff_k == 0) ? 0.0 : static_cast<double>(tp) / static_cast<double>(eff_k);
        if (compute_pass2) {
            size_t p2_sz = std::min(k, pass2_ranked.size());
            size_t p2_tp = 0;
            for (size_t i = 0; i < p2_sz; ++i) {
                if (true_topk_set.count(pass2_ranked[i].second)) {
                    ++p2_tp;
                }
            }
            km.pass2_precision = (p2_sz == 0) ? 0.0 : static_cast<double>(p2_tp) / static_cast<double>(p2_sz);
            km.pass2_recall = (eff_k == 0) ? 0.0 : static_cast<double>(p2_tp) / static_cast<double>(eff_k);
        }
        if (eff_k > 0) {
            km.topk_mae = tk_ae / static_cast<double>(eff_k);
            km.topk_rmse = std::sqrt(tk_se / static_cast<double>(eff_k));
            km.topk_are = tk_re / static_cast<double>(eff_k);
        }
        res.k_metrics.push_back({k, km});
    }
}

double compute_true_rho(const std::vector<TFHotCS::Entry>& entries,
                        const std::vector<ExactCounter::Entry>& exact_sorted) {
    std::unordered_map<uint64_t, int64_t> cached_cnt;
    cached_cnt.reserve(entries.size() * 2 + 1);
    for (const auto& e : entries) {
        cached_cnt[e.key] = static_cast<int64_t>(e.cache_cnt);
    }
    double f2_total = 0.0;
    double f2_res_true = 0.0;
    for (const auto& entry : exact_sorted) {
        double nq = static_cast<double>(entry.count);
        auto it = cached_cnt.find(entry.key);
        double nq_res = (it != cached_cnt.end()) ? static_cast<double>(entry.count - it->second) : nq;
        f2_total += nq * nq;
        f2_res_true += nq_res * nq_res;
    }
    return (f2_total > 0.0) ? (1.0 - f2_res_true / f2_total) : 0.0;
}

template <typename SketchType>
AlgResult run_and_evaluate(SketchType& alg,
                           const std::vector<uint64_t>& stream,
                           const std::vector<ExactCounter::Entry>& exact_sorted,
                           const std::vector<size_t>& ks,
                           size_t memory_bytes,
                           uint32_t b,
                           size_t cache_cap,
                           uint64_t evictions = 0,
                           double rho = 0.0) {
    auto t0 = std::chrono::steady_clock::now();
    for (uint64_t key : stream) {
        alg.update(key);
    }
    auto t1 = std::chrono::steady_clock::now();
    double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    AlgResult res;
    res.memory_bytes = memory_bytes;
    res.b = b;
    res.cache_cap = cache_cap;
    res.evictions = evictions;
    res.rho = rho;
    res.mops = (elapsed_s > 0.0) ? (static_cast<double>(stream.size()) / elapsed_s / 1e6) : 0.0;

    evaluate_errors_and_ks(alg, exact_sorted, ks, false, res);
    return res;
}

void print_alg_json(const std::string& name, const AlgResult& r, bool trailing_comma) {
    std::cout << "\"" << name << "\": {"
              << "\"memory_bytes\": " << r.memory_bytes << ", "
              << "\"b\": " << r.b << ", "
              << "\"cache_cap\": " << r.cache_cap << ", "
              << "\"evictions\": " << r.evictions << ", "
              << "\"rho\": " << std::fixed << std::setprecision(6) << r.rho << ", "
              << "\"true_rho\": " << r.true_rho << ", "
              << "\"mops\": " << std::setprecision(4) << r.mops << ", "
              << "\"all_mae\": " << std::setprecision(6) << r.all_mae << ", "
              << "\"all_rmse\": " << r.all_rmse << ", "
              << "\"all_are\": " << r.all_are << ", "
              << "\"k_metrics\": {";
    for (size_t i = 0; i < r.k_metrics.size(); ++i) {
        size_t k = r.k_metrics[i].first;
        const auto& km = r.k_metrics[i].second;
        std::cout << "\"" << k << "\": {"
                  << "\"precision\": " << km.precision << ", "
                  << "\"recall\": " << km.recall << ", "
                  << "\"pass2_precision\": " << km.pass2_precision << ", "
                  << "\"pass2_recall\": " << km.pass2_recall << ", "
                  << "\"topk_mae\": " << km.topk_mae << ", "
                  << "\"topk_rmse\": " << km.topk_rmse << ", "
                  << "\"topk_are\": " << km.topk_are << "}";
        if (i + 1 < r.k_metrics.size()) std::cout << ", ";
    }
    std::cout << "}}";
    if (trailing_comma) std::cout << ", ";
}

void print_json_response(size_t n_items,
                         size_t distinct,
                         const Config& cfg,
                         double res_f2_k64,
                         double gamma_k64,
                         const std::vector<std::pair<std::string, AlgResult>>& results) {
    std::cout << "{"
              << "\"n\": " << n_items << ", "
              << "\"distinct\": " << distinct << ", "
              << "\"mem_bytes_budget\": " << cfg.mem_bytes << ", "
              << "\"t\": " << cfg.t << ", "
              << "\"cache_ratio\": " << cfg.cache_ratio << ", "
              << "\"alpha_mult\": " << cfg.alpha_mult << ", "
              << "\"c_noise\": " << cfg.c_noise << ", "
              << "\"residual_f2_k64\": " << std::fixed << std::setprecision(4) << res_f2_k64 << ", "
              << "\"gamma_k64\": " << std::setprecision(6) << gamma_k64 << ", "
              << "\"results\": {";
    for (size_t i = 0; i < results.size(); ++i) {
        print_alg_json(results[i].first, results[i].second, i + 1 < results.size());
    }
    std::cout << "}}\n";
}

int run_turnstile_mode(const Config& cfg) {
    struct Event {
        uint64_t key;
        int32_t delta;
    };

    // Build synthetic Turnstile stream: positive Zipf + negative heavy hitters + ephemeral cancel items
    std::vector<Event> events;
    events.reserve(cfg.n + 200000);

    size_t pos_n = cfg.n / 2;
    ZipfGenerator pos_gen(cfg.m, cfg.z, cfg.seed);
    for (size_t i = 0; i < pos_n; ++i) {
        events.push_back({1000ULL + pos_gen.next(), 1});
    }

    size_t neg_n = cfg.n / 4;
    ZipfGenerator neg_gen(15000, cfg.z, cfg.seed + 7);
    for (size_t i = 0; i < neg_n; ++i) {
        events.push_back({1000000ULL + neg_gen.next(), -1});
    }

    // 20 ephemeral heavy hitters: +3000 in first half, -3000 in second half (net = 0)
    std::vector<Event> first_half;
    std::vector<Event> second_half;
    first_half.reserve(events.size() / 2 + 60000);
    second_half.reserve(events.size() / 2 + 60000);

    for (size_t i = 0; i < events.size(); ++i) {
        if (i % 2 == 0) first_half.push_back(events[i]);
        else second_half.push_back(events[i]);
    }
    for (uint64_t k = 1; k <= 20; ++k) {
        for (int r = 0; r < 3000; ++r) {
            first_half.push_back({k, 1});
            second_half.push_back({k, -1});
        }
    }
    std::mt19937_64 shuf_rng(cfg.seed + 99);
    std::shuffle(first_half.begin(), first_half.end(), shuf_rng);
    std::shuffle(second_half.begin(), second_half.end(), shuf_rng);

    std::vector<Event> stream;
    stream.reserve(first_half.size() + second_half.size());
    stream.insert(stream.end(), first_half.begin(), first_half.end());
    stream.insert(stream.end(), second_half.begin(), second_half.end());

    ExactCounter exact;
    for (const auto& ev : stream) {
        exact.add(ev.key, ev.delta);
    }
    std::vector<ExactCounter::Entry> exact_sorted;
    exact_sorted.reserve(exact.raw_map().size());
    for (const auto& kv : exact.raw_map()) {
        exact_sorted.push_back({kv.first, kv.second});
    }
    std::sort(exact_sorted.begin(), exact_sorted.end(), [](const auto& a, const auto& b) {
        int64_t va = std::llabs(a.count);
        int64_t vb = std::llabs(b.count);
        if (va != vb) return va > vb;
        return a.key < b.key;
    });

    size_t max_k = *std::max_element(cfg.ks.begin(), cfg.ks.end());
    uint32_t heap_k = static_cast<uint32_t>(max_k);
    uint32_t b_cs = CountSketch::compute_b_from_budget(cfg.t, cfg.mem_bytes, heap_k);

    double res_f2_k64 = 0.0;
    for (size_t i = 64; i < exact_sorted.size(); ++i) {
        double c = static_cast<double>(exact_sorted[i].count);
        res_f2_k64 += c * c;
    }
    double gamma_k64 = std::sqrt(res_f2_k64 / static_cast<double>(b_cs));

    std::vector<std::pair<std::string, AlgResult>> results;
    if (cfg.alg == "cs" || cfg.alg == "all") {
        CountSketch cs(cfg.t, b_cs, heap_k, cfg.seed + 101);
        auto t0 = std::chrono::steady_clock::now();
        for (const auto& ev : stream) {
            cs.update_turnstile(ev.key, ev.delta);
        }
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();
        AlgResult r;
        r.memory_bytes = cs.memory_bytes();
        r.b = b_cs;
        r.mops = (elapsed > 0.0) ? (static_cast<double>(stream.size()) / elapsed / 1e6) : 0.0;

        // Wrap top_k to return top_k_abs from heap_
        struct CSWrapper {
            const CountSketch& ref;
            int64_t estimate(uint64_t k) const { return ref.estimate(k); }
            std::vector<IndexedMinHeap::Entry> top_k(size_t k) const { return ref.top_k(k); }
        } wrap{cs};
        evaluate_errors_and_ks(wrap, exact_sorted, cfg.ks, false, r);
        results.push_back({"cs", r});
    }

    if (cfg.alg == "tfhot_cs" || cfg.alg == "all") {
        TFHotCS tf(cfg.t, cfg.mem_bytes, cfg.cache_ratio, heap_k, cfg.seed + 101,
                   cfg.alpha_mult, cfg.c_noise, cfg.unbiased);
        auto t0 = std::chrono::steady_clock::now();
        for (const auto& ev : stream) {
            tf.update(ev.key, ev.delta);
        }
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();
        AlgResult r;
        r.memory_bytes = tf.memory_bytes();
        r.b = tf.sketch_b();
        r.cache_cap = tf.cache_cap();
        r.evictions = tf.evictions();
        r.rho = tf.estimate_rho();
        r.true_rho = compute_true_rho(tf.cache_entries(), exact_sorted);
        r.mops = (elapsed > 0.0) ? (static_cast<double>(stream.size()) / elapsed / 1e6) : 0.0;

        struct TFWrapper {
            const TFHotCS& ref;
            int64_t estimate(uint64_t k) const { return ref.estimate(k); }
            std::vector<IndexedMinHeap::Entry> top_k(size_t k) const { return ref.top_k_abs(k); }
        } wrap{tf};
        evaluate_errors_and_ks(wrap, exact_sorted, cfg.ks, false, r);
        results.push_back({"tfhot_cs", r});
    }

    print_json_response(stream.size(), exact_sorted.size(), cfg, res_f2_k64, gamma_k64, results);
    return 0;
}

int run_max_change_mode(const Config& cfg) {
    if (cfg.input_path.empty()) {
        std::cerr << "--input is required for --mode max_change\n";
        return 1;
    }
    auto full = load_binary_stream(cfg.input_path, 0);
    if (full.size() < 2) {
        std::cerr << "Stream too short for max_change split\n";
        return 1;
    }
    size_t mid = full.size() / 2;
    std::vector<uint64_t> s1(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(mid));
    std::vector<uint64_t> s2(full.begin() + static_cast<std::ptrdiff_t>(mid), full.end());

    ExactCounter ex1, ex2;
    for (uint64_t k : s1) ex1.add(k, 1);
    for (uint64_t k : s2) ex2.add(k, 1);

    std::unordered_set<uint64_t> all_keys;
    all_keys.reserve(ex1.distinct_items() + ex2.distinct_items());
    for (const auto& kv : ex1.raw_map()) all_keys.insert(kv.first);
    for (const auto& kv : ex2.raw_map()) all_keys.insert(kv.first);

    std::vector<ExactCounter::Entry> exact_diff_sorted;
    exact_diff_sorted.reserve(all_keys.size());
    for (uint64_t k : all_keys) {
        exact_diff_sorted.push_back({k, ex2.count(k) - ex1.count(k)});
    }
    std::sort(exact_diff_sorted.begin(), exact_diff_sorted.end(), [](const auto& a, const auto& b) {
        int64_t va = std::llabs(a.count);
        int64_t vb = std::llabs(b.count);
        if (va != vb) return va > vb;
        return a.key < b.key;
    });

    size_t max_k = *std::max_element(cfg.ks.begin(), cfg.ks.end());
    uint32_t heap_k = static_cast<uint32_t>(max_k);
    uint32_t b_cs = CountSketch::compute_b_from_budget(cfg.t, cfg.mem_bytes, heap_k);

    double res_f2_k64 = 0.0;
    for (size_t i = 64; i < exact_diff_sorted.size(); ++i) {
        double c = static_cast<double>(exact_diff_sorted[i].count);
        res_f2_k64 += c * c;
    }
    double gamma_k64 = std::sqrt(res_f2_k64 / static_cast<double>(b_cs));

    std::vector<std::pair<std::string, AlgResult>> results;

    if (cfg.alg == "cs" || cfg.alg == "all") {
        CountSketch cs1(cfg.t, b_cs, heap_k, cfg.seed + 101);
        CountSketch cs2(cfg.t, b_cs, heap_k, cfg.seed + 101);
        auto t0 = std::chrono::steady_clock::now();
        for (uint64_t k : s1) cs1.update(k);
        for (uint64_t k : s2) cs2.update(k);
        cs2.subtract(cs1);
        std::unordered_set<uint64_t> cand_set;
        cand_set.reserve(cs1.heap().size() + cs2.heap().size());
        for (const auto& e : cs1.heap().entries()) cand_set.insert(e.key);
        for (const auto& e : cs2.heap().entries()) cand_set.insert(e.key);
        std::vector<uint64_t> cand(cand_set.begin(), cand_set.end());
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();

        AlgResult r;
        r.memory_bytes = cs2.memory_bytes();
        r.b = b_cs;
        r.mops = (elapsed > 0.0) ? (static_cast<double>(full.size()) / elapsed / 1e6) : 0.0;
        struct CSWrap {
            const CountSketch& ref;
            const std::vector<uint64_t>& cands;
            int64_t estimate(uint64_t k) const { return ref.estimate(k); }
            std::vector<IndexedMinHeap::Entry> top_k(size_t k) const {
                std::vector<IndexedMinHeap::Entry> ranked;
                ranked.reserve(cands.size());
                for (uint64_t key : cands) ranked.push_back({key, ref.estimate(key)});
                std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                    int64_t va = std::llabs(a.count);
                    int64_t vb = std::llabs(b.count);
                    if (va != vb) return va > vb;
                    return a.key < b.key;
                });
                if (ranked.size() > k) ranked.resize(k);
                return ranked;
            }
        } wrap{cs2, cand};
        evaluate_errors_and_ks(wrap, exact_diff_sorted, cfg.ks, true, r);
        results.push_back({"cs", r});
    }

    if (cfg.alg == "tfhot_flushed" || cfg.alg == "tfhot_cs" || cfg.alg == "all") {
        TFHotCS tf1(cfg.t, cfg.mem_bytes, cfg.cache_ratio, heap_k, cfg.seed + 101,
                    cfg.alpha_mult, cfg.c_noise, cfg.unbiased);
        TFHotCS tf2(cfg.t, cfg.mem_bytes, cfg.cache_ratio, heap_k, cfg.seed + 101,
                    cfg.alpha_mult, cfg.c_noise, cfg.unbiased);
        auto t0 = std::chrono::steady_clock::now();
        for (uint64_t k : s1) tf1.update(k, 1);
        for (uint64_t k : s2) tf2.update(k, 1);
        std::unordered_set<uint64_t> cand_set;
        for (uint64_t k : tf1.candidate_keys()) cand_set.insert(k);
        for (uint64_t k : tf2.candidate_keys()) cand_set.insert(k);
        std::vector<uint64_t> cand(cand_set.begin(), cand_set.end());
        size_t pre_flush_mem = tf2.memory_bytes();
        tf1.flush();
        tf2.flush();
        tf2.subtract_flushed(tf1);
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();

        AlgResult r;
        r.memory_bytes = pre_flush_mem;
        r.b = tf2.sketch_b();
        r.cache_cap = tf2.cache_cap();
        r.evictions = tf1.evictions() + tf2.evictions();
        r.mops = (elapsed > 0.0) ? (static_cast<double>(full.size()) / elapsed / 1e6) : 0.0;
        struct FlushedWrap {
            const TFHotCS& ref;
            const std::vector<uint64_t>& cands;
            int64_t estimate(uint64_t k) const { return ref.sketch_estimate(k); }
            std::vector<IndexedMinHeap::Entry> top_k(size_t k) const {
                std::vector<IndexedMinHeap::Entry> ranked;
                ranked.reserve(cands.size());
                for (uint64_t key : cands) ranked.push_back({key, ref.sketch_estimate(key)});
                std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                    int64_t va = std::llabs(a.count);
                    int64_t vb = std::llabs(b.count);
                    if (va != vb) return va > vb;
                    return a.key < b.key;
                });
                if (ranked.size() > k) ranked.resize(k);
                return ranked;
            }
        } wrap{tf2, cand};
        evaluate_errors_and_ks(wrap, exact_diff_sorted, cfg.ks, true, r);
        results.push_back({"tfhot_flushed", r});
    }

    if (cfg.alg == "tfhot_sparse_dense" || cfg.alg == "tfhot_cs" || cfg.alg == "all") {
        TFHotCS tf1(cfg.t, cfg.mem_bytes, cfg.cache_ratio, heap_k, cfg.seed + 101,
                    cfg.alpha_mult, cfg.c_noise, cfg.unbiased);
        TFHotCS tf2(cfg.t, cfg.mem_bytes, cfg.cache_ratio, heap_k, cfg.seed + 101,
                    cfg.alpha_mult, cfg.c_noise, cfg.unbiased);
        auto t0 = std::chrono::steady_clock::now();
        for (uint64_t k : s1) tf1.update(k, 1);
        for (uint64_t k : s2) tf2.update(k, 1);
        auto diff = TFHotCS::diff_sparse_dense(tf2, tf1);
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();

        AlgResult r;
        r.memory_bytes = tf2.memory_bytes();
        r.b = tf2.sketch_b();
        r.cache_cap = tf2.cache_cap();
        r.evictions = tf1.evictions() + tf2.evictions();
        r.rho = 0.5 * (tf1.estimate_rho() + tf2.estimate_rho());
        r.mops = (elapsed > 0.0) ? (static_cast<double>(full.size()) / elapsed / 1e6) : 0.0;
        struct SDWrap {
            const TFHotCS::SparseDenseDiff& ref;
            int64_t estimate(uint64_t k) const { return ref.estimate(k); }
            std::vector<IndexedMinHeap::Entry> top_k(size_t k) const { return ref.top_k_abs(k); }
        } wrap{diff};
        evaluate_errors_and_ks(wrap, exact_diff_sorted, cfg.ks, true, r);
        results.push_back({"tfhot_sparse_dense", r});
    }

    print_json_response(full.size(), exact_diff_sorted.size(), cfg, res_f2_k64, gamma_k64, results);
    return 0;
}

int run_sdn_pipeline_mode(const Config& cfg) {
    if (cfg.input_path.empty()) {
        std::cerr << "--input is required for --mode sdn_pipeline (64B SDNPacketRecord stream)\n";
        return 1;
    }
    const size_t max_n = cfg.n_explicit ? cfg.n : 0;
    auto records = load_sdn_record_stream(cfg.input_path, max_n);
    if (records.empty()) {
        std::cerr << "Empty SDN record stream\n";
        return 1;
    }

    const bool use_bytes = (cfg.metric == "bytes");
    if (cfg.switch_mode != "ecmp" && cfg.switch_mode != "spray") {
        std::cerr << "Invalid --switch_mode: " << cfg.switch_mode << " (expected 'ecmp' or 'spray')\n";
        return 1;
    }
    const bool use_spray = (cfg.switch_mode == "spray");
    const uint64_t epoch_us = static_cast<uint64_t>(
        std::max(0.001, (cfg.epoch_sec > 0.0 ? cfg.epoch_sec : 5.0)) * 1e6);
    const uint32_t num_sw = std::max<uint32_t>(1, cfg.num_switches);
    const size_t max_k = *std::max_element(cfg.ks.begin(), cfg.ks.end());
    const uint32_t heap_k = static_cast<uint32_t>(max_k);

    ControllerFlowTable flow_table;
    for (const auto& rec : records) {
        flow_table.observe_record(rec);
    }

    // Group records into non-empty time-window epochs based on real ts_us
    std::map<size_t, std::vector<size_t>> epoch_map;
    uint64_t base_ts = records[0].ts_us;
    for (size_t i = 0; i < records.size(); ++i) {
        uint64_t dt = (records[i].ts_us >= base_ts) ? (records[i].ts_us - base_ts) : 0;
        size_t ep = static_cast<size_t>(dt / epoch_us);
        epoch_map[ep].push_back(i);
    }

    std::vector<std::vector<size_t>> epochs;
    epochs.reserve(epoch_map.size());
    for (auto& kv : epoch_map) {
        epochs.push_back(std::move(kv.second));
    }

    // Pre-allocate epoch sketches and exact ground truth outside the timed sketch update loop
    std::vector<TFHotCS64> epoch_sketches;
    std::vector<ExactCounter> epoch_exact;
    epoch_sketches.reserve(epochs.size());
    epoch_exact.resize(epochs.size());
    for (size_t ep = 0; ep < epochs.size(); ++ep) {
        epoch_sketches.emplace_back(cfg.t, cfg.mem_bytes, cfg.cache_ratio, heap_k, cfg.seed + 101,
                                    cfg.alpha_mult, cfg.c_noise, cfg.unbiased);
        for (size_t idx : epochs[ep]) {
            const auto& rec = records[idx];
            int64_t delta = use_bytes ? static_cast<int64_t>(rec.byte_len) : 1;
            epoch_exact[ep].add(rec.key, delta);
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    for (size_t ep = 0; ep < epochs.size(); ++ep) {
        for (size_t idx : epochs[ep]) {
            const auto& rec = records[idx];
            int64_t delta = use_bytes ? static_cast<int64_t>(rec.byte_len) : 1;
            epoch_sketches[ep].update(rec.key, delta);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    double mops = (elapsed > 0.0) ? (static_cast<double>(records.size()) / elapsed / 1e6) : 0.0;

    // Multi-switch merge demonstration on full stream
    std::vector<TFHotCS64> switches;
    switches.reserve(num_sw);
    for (uint32_t s = 0; s < num_sw; ++s) {
        switches.emplace_back(cfg.t, cfg.mem_bytes, cfg.cache_ratio, heap_k, cfg.seed + 101,
                              cfg.alpha_mult, cfg.c_noise, cfg.unbiased);
    }
    ExactCounter total_exact;
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& rec = records[i];
        int64_t delta = use_bytes ? static_cast<int64_t>(rec.byte_len) : 1;
        uint32_t sw_id = use_spray
                             ? static_cast<uint32_t>(i % num_sw)
                             : static_cast<uint32_t>(rec.key % num_sw);
        switches[sw_id].update(rec.key, delta);
        total_exact.add(rec.key, delta);
    }
    std::vector<const TFHotCS64*> sw_ptrs;
    sw_ptrs.reserve(num_sw);
    for (const auto& sw : switches) sw_ptrs.push_back(&sw);
    auto merged = TFHotCS64::merge_sparse_dense(sw_ptrs);

    auto top_hh = merged.top_k_abs(std::min<size_t>(10, max_k));
    auto exact_sorted = total_exact.sorted_desc();

    // Evaluate Recall@k for merged multi-switch Heavy Hitters
    std::vector<std::pair<size_t, double>> hh_recalls;
    for (size_t k : cfg.ks) {
        size_t eff_k = std::min(k, exact_sorted.size());
        std::unordered_set<uint64_t> truth;
        for (size_t i = 0; i < eff_k; ++i) truth.insert(exact_sorted[i].key);
        auto est_top = merged.top_k_abs(eff_k);
        size_t hits = 0;
        for (const auto& e : est_top) {
            if (truth.count(e.key)) ++hits;
        }
        hh_recalls.push_back({k, eff_k > 0 ? static_cast<double>(hits) / static_cast<double>(eff_k) : 1.0});
    }

    // Consecutive epoch Max-Change if >= 2 non-empty epochs
    double epoch_diff_recall64 = -1.0;
    if (epoch_sketches.size() >= 2) {
        auto diff = TFHotCS64::diff_sparse_dense(epoch_sketches[1], epoch_sketches[0]);
        std::unordered_set<uint64_t> all_k;
        for (const auto& kv : epoch_exact[0].raw_map()) all_k.insert(kv.first);
        for (const auto& kv : epoch_exact[1].raw_map()) all_k.insert(kv.first);
        std::vector<ExactCounter::Entry> diff_sorted;
        diff_sorted.reserve(all_k.size());
        for (uint64_t k : all_k) {
            diff_sorted.push_back({k, epoch_exact[1].count(k) - epoch_exact[0].count(k)});
        }
        std::sort(diff_sorted.begin(), diff_sorted.end(), [](const auto& a, const auto& b) {
            int64_t va = std::llabs(a.count);
            int64_t vb = std::llabs(b.count);
            return (va != vb) ? (va > vb) : (a.key < b.key);
        });
        size_t eff_k = std::min<size_t>(64, diff_sorted.size());
        std::unordered_set<uint64_t> truth;
        for (size_t i = 0; i < eff_k; ++i) truth.insert(diff_sorted[i].key);
        auto est_diff = diff.top_k_abs(eff_k);
        size_t hits = 0;
        for (const auto& e : est_diff) {
            if (truth.count(e.key)) ++hits;
        }
        epoch_diff_recall64 = eff_k > 0 ? static_cast<double>(hits) / static_cast<double>(eff_k) : 1.0;
    }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{\n";
    std::cout << "  \"mode\": \"sdn_pipeline\",\n";
    std::cout << "  \"metric\": \"" << (use_bytes ? "bytes" : "packets") << "\",\n";
    std::cout << "  \"records\": " << records.size() << ",\n";
    std::cout << "  \"distinct_flows\": " << flow_table.size() << ",\n";
    std::cout << "  \"epochs\": " << epochs.size() << ",\n";
    std::cout << "  \"num_switches\": " << num_sw << ",\n";
    std::cout << "  \"switch_mode\": \"" << (use_spray ? "spray" : "ecmp") << "\",\n";
    std::cout << "  \"mops\": " << mops << ",\n";
    std::cout << "  \"epoch_0_to_1_recall64\": " << epoch_diff_recall64 << ",\n";
    std::cout << "  \"merged_hh_recall\": {\n";
    for (size_t i = 0; i < hh_recalls.size(); ++i) {
        std::cout << "    \"" << hh_recalls[i].first << "\": " << hh_recalls[i].second
                  << (i + 1 < hh_recalls.size() ? "," : "") << "\n";
    }
    std::cout << "  },\n";
    std::cout << "  \"top_openflow_rules\": [\n";
    for (size_t i = 0; i < top_hh.size(); ++i) {
        const FlowTuple* ft = flow_table.lookup(top_hh[i].key);
        std::string match = ft ? ft->openflow_match() : "unknown";
        std::cout << "    {\"rank\": " << (i + 1)
                  << ", \"key\": " << top_hh[i].key
                  << ", \"estimate\": " << top_hh[i].count
                  << ", \"openflow_match\": \"" << match << "\"}"
                  << (i + 1 < top_hh.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Config cfg = parse_args(argc, argv);

    if (cfg.mode == "turnstile") {
        return run_turnstile_mode(cfg);
    }
    if (cfg.mode == "max_change") {
        return run_max_change_mode(cfg);
    }
    if (cfg.mode == "sdn_pipeline") {
        return run_sdn_pipeline_mode(cfg);
    }

    std::vector<uint64_t> stream;
    if (cfg.mode == "zipf") {
        ZipfGenerator gen(cfg.m, cfg.z, cfg.seed);
        stream.resize(cfg.n);
        for (size_t i = 0; i < cfg.n; ++i) {
            stream[i] = gen.next();
        }
    } else if (cfg.mode == "cold_burst") {
        ZipfGenerator gen(cfg.m, cfg.z, cfg.seed);
        const size_t burst_len = 200000;
        stream.reserve(cfg.n + burst_len);
        size_t mid = cfg.n / 2;
        for (size_t i = 0; i < mid; ++i) {
            stream.push_back(gen.next());
        }
        for (size_t i = 0; i < burst_len; ++i) {
            stream.push_back(10000000ULL + static_cast<uint64_t>(i));
        }
        for (size_t i = mid; i < cfg.n; ++i) {
            stream.push_back(gen.next());
        }
    } else if (cfg.mode == "file") {
        if (cfg.input_path.empty()) {
            std::cerr << "--input is required when --mode file\n";
            return 1;
        }
        size_t max_n = 0;
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--n") max_n = cfg.n;
        }
        stream = load_binary_stream(cfg.input_path, max_n);
    } else {
        std::cerr << "Invalid --mode: " << cfg.mode << "\n";
        return 1;
    }

    ExactCounter exact;
    for (uint64_t key : stream) {
        exact.add(key, 1);
    }
    auto exact_sorted = exact.sorted_desc();
    size_t distinct = exact_sorted.size();

    size_t max_k = *std::max_element(cfg.ks.begin(), cfg.ks.end());
    uint32_t heap_k = static_cast<uint32_t>(max_k);

    uint32_t b_cs = CountSketch::compute_b_from_budget(cfg.t, cfg.mem_bytes, heap_k);

    double res_f2_k64 = 0.0;
    for (size_t i = 64; i < exact_sorted.size(); ++i) {
        double c = static_cast<double>(exact_sorted[i].count);
        res_f2_k64 += c * c;
    }
    double gamma_k64 = std::sqrt(res_f2_k64 / static_cast<double>(b_cs));

    bool run_cs = (cfg.alg == "cs" || cfg.alg == "all");
    bool run_hot = (cfg.alg == "hot_cs" || cfg.alg == "all");
    bool run_fhot = (cfg.alg == "fhot_cs" || cfg.alg == "all");
    bool run_tfhot = (cfg.alg == "tfhot_cs" || cfg.alg == "all");
    bool run_samp = (cfg.alg == "sampling" || cfg.alg == "all");

    std::vector<std::pair<std::string, AlgResult>> results;
    if (run_cs) {
        CountSketch cs(cfg.t, b_cs, heap_k, cfg.seed + 101);
        results.push_back({"cs", run_and_evaluate(cs, stream, exact_sorted, cfg.ks,
                                                  cs.memory_bytes(), b_cs, 0)});
    }
    if (run_hot) {
        HotCacheCountSketch hcs(cfg.t, cfg.mem_bytes, cfg.cache_ratio, heap_k,
                                cfg.seed + 101, cfg.unbiased);
        results.push_back({"hot_cs", run_and_evaluate(hcs, stream, exact_sorted, cfg.ks,
                                                      hcs.memory_bytes(), hcs.sketch_b(), hcs.cache_cap())});
    }
    if (run_fhot) {
        FilteredHotCacheCountSketch fhcs(cfg.t, cfg.mem_bytes, cfg.cache_ratio, heap_k,
                                         cfg.seed + 101, cfg.unbiased);
        auto t0 = std::chrono::steady_clock::now();
        for (uint64_t key : stream) {
            fhcs.update(key);
        }
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();
        AlgResult r;
        r.memory_bytes = fhcs.memory_bytes();
        r.b = fhcs.sketch_b();
        r.cache_cap = fhcs.cache_cap();
        r.evictions = fhcs.evictions();
        r.mops = (elapsed > 0.0) ? (static_cast<double>(stream.size()) / elapsed / 1e6) : 0.0;
        evaluate_errors_and_ks(fhcs, exact_sorted, cfg.ks, false, r);
        results.push_back({"fhot_cs", r});
    }
    if (run_tfhot) {
        TFHotCS tf(cfg.t, cfg.mem_bytes, cfg.cache_ratio, heap_k, cfg.seed + 101,
                   cfg.alpha_mult, cfg.c_noise, cfg.unbiased);
        auto t0 = std::chrono::steady_clock::now();
        for (uint64_t key : stream) {
            tf.update(key, 1);
        }
        auto t1 = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(t1 - t0).count();
        AlgResult r;
        r.memory_bytes = tf.memory_bytes();
        r.b = tf.sketch_b();
        r.cache_cap = tf.cache_cap();
        r.evictions = tf.evictions();
        r.rho = tf.estimate_rho();
        r.true_rho = compute_true_rho(tf.cache_entries(), exact_sorted);
        r.mops = (elapsed > 0.0) ? (static_cast<double>(stream.size()) / elapsed / 1e6) : 0.0;
        evaluate_errors_and_ks(tf, exact_sorted, cfg.ks, false, r);
        results.push_back({"tfhot_cs", r});
    }
    if (run_samp) {
        ConciseSampling rs(cfg.mem_bytes, cfg.seed + 202);
        results.push_back({"sampling", run_and_evaluate(rs, stream, exact_sorted, cfg.ks,
                                                        rs.memory_bytes(), 0, rs.max_entries())});
    }

    print_json_response(stream.size(), distinct, cfg, res_f2_k64, gamma_k64, results);
    return 0;
}
