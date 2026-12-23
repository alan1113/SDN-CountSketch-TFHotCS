# Count-Sketch (ICALP 2002) Reproduction & `TFHot-CS`

> **Team**: 温竣翔、陳宥家  
> **Reference Paper**: Moses Charikar, Kevin Chen, Martin Farach-Colton, *"Finding Frequent Items in Data Streams"*, ICALP 2002 (LNCS 2380, pp. 693–703)  
> **Full Experiment Report**: [實驗報告.md](實驗報告.md)

## Overview

This repository provides a C++20 + Python experimental framework that:
1. Reproduces **Count-Sketch** and **Concise Sampling** from Charikar et al. (ICALP 2002), validating Theorem 1 / Lemma 4 $L_2$ bounds and Table 1 space regimes.
2. Evaluates **Pure LRU Hot-Cache (`hot_cs`)**, **Admission-Filtered Hot-Cache (`fhot_cs`)**, and our original **Noise-Aware Turnstile Filtered Hot-Cache (`TFHot-CS`)** under strictly equal total memory budgets.
3. Benchmarks all architectures on synthetic Zipfian, adversarial cold-burst, Turnstile insert/delete, and **MAWI Traffic Archive** (`202501011400.pcap.gz`, 5M packets) single-pass and dual-window Max-Change workloads.

## Repository Structure

```text
├── cpp/
│   ├── include/
│   │   ├── hash.hpp                 # 4-universal cubic polynomial (2^61-1) hash family
│   │   ├── flow_key.hpp             # 5-Tuple, SDNPacketRecord (64B) & ControllerFlowTable
│   │   ├── flat_index.hpp           # Flat open-addressing index (8B/entry, backward-shift delete)
│   │   ├── min_heap.hpp             # Flat-array O(log k) Indexed Min-Heap (24B/entry)
│   │   ├── exact_counter.hpp        # Exact ground truth & F2 oracle
│   │   ├── count_sketch.hpp         # Pure Count-Sketch (ICALP 2002, heap budgeted)
│   │   ├── random_sampling.hpp      # Flat-array Concise Sampling [GM98] (24B/entry)
│   │   ├── hot_cache_cs.hpp         # Flat 32B/entry Pure LRU Hot-Cache + Write-Back
│   │   ├── filtered_hot_cache_cs.hpp# Flat 24B/entry Admission-Filtered Hot-Cache (heap reuse)
│   │   ├── tfhot_cs.hpp             # TFHot-CS / TFHotCS64 + Sparse-Dense diff & merge
│   │   └── zipf_gen.hpp             # O(1) Vose Alias Method Zipfian generator
│   ├── src/main.cpp                 # Unified benchmark & sdn_pipeline CLI (build/bench)
│   └── tests/test_sketches.cpp      # 16 C++ unit tests (build/test_sketches)
├── python/
│   ├── parse_mawi.py                # Streaming MAWI .pcap.gz downloader & parser
│   ├── test_parse_mawi.py           # Unit tests for IPv4/IPv6 fragment & header parsing
│   ├── run_experiments.py           # Exp 1–4 benchmark runner
│   ├── run_tfhot_experiments.py     # TFHot-CS ablation, cold-burst, Turnstile & Max-Change
│   ├── run_supplementary_experiments.py # Cache-ratio, t-sensitivity & clean MAWI benchmarks
│   └── plot_all_report_figures.py   # Unified 7-figure 300-DPI generator
├── data/                            # mawi_stats.json (run parse_mawi.py to generate .bin files)
├── results/                         # Benchmark CSV outputs
├── figures/                         # 7 publication-grade PNG figures
├── Makefile
└── 實驗報告.md                       # Complete Traditional Chinese experiment report
```

## Quick Start

```bash
# 1. Build C++20 engine and run all 16 C++ unit tests + MAWI parser unit tests
make all && make test

# 2. Set up Python environment
python3 -m venv .venv
.venv/bin/pip install numpy pandas matplotlib

# 3. Stream-parse 5M IP packets from MAWI Traffic Archive (including 64B SDN records)
.venv/bin/python python/parse_mawi.py \
  --url http://mawi.nezu.wide.ad.jp/mawi/samplepoint-F/2025/202501011400.pcap.gz \
  --max-packets 5000000 \
  --output-5tuple data/mawi_5tuple.bin \
  --output-srcip data/mawi_srcip.bin \
  --output-sdn-records data/mawi_sdn_records.bin \
  --stats-json data/mawi_stats.json

# 3b. (Optional) Run SDN pipeline mode (byte-count + 5s epoch + 4-switch merge + OpenFlow rules)
./build/bench --mode sdn_pipeline --input data/mawi_sdn_records.bin \
  --metric bytes --epoch_sec 5.0 --num_switches 4 --switch_mode spray --mem_bytes 32768

# 4. Run benchmarks and generate figures
.venv/bin/python python/run_experiments.py --workers 4 --only 1,2,3
.venv/bin/python python/run_tfhot_experiments.py --workers 4
.venv/bin/python python/run_supplementary_experiments.py --workers 4
.venv/bin/python python/plot_all_report_figures.py
```
