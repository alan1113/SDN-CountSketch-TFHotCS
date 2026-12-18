#!/usr/bin/env python3
"""
Automated experiments for TFHot-CS:
- Ablation 1: MAWI + Zipfian (rho > alpha validation & accuracy/throughput vs fhot_cs)
- Ablation 2: Adversarial Cold-Burst stream (false evictions & resilience vs c_noise)
- Exp 5a: Synthetic Turnstile (+/- & ephemeral heavy hitters)
- Exp 5b: MAWI Dual-Window Max-Change (cs vs tfhot_flushed vs tfhot_sparse_dense)
"""

import argparse
import concurrent.futures
import csv
import json
import os
import subprocess
import sys
from typing import Any, Dict, List

BENCH_BIN = "./build/bench"
KS = [32, 64, 128]
SEEDS = [42, 101, 202, 303, 404]

CSV_FIELDS = [
    "exp",
    "dataset",
    "mode",
    "n",
    "m",
    "z",
    "mem_bytes_budget",
    "t",
    "cache_ratio",
    "alpha_mult",
    "c_noise",
    "seed",
    "alg",
    "memory_bytes",
    "b",
    "cache_cap",
    "evictions",
    "rho",
    "true_rho",
    "mops",
    "all_mae",
    "all_rmse",
    "all_are",
    "residual_f2_k64",
    "gamma_k64",
    "precision_k32",
    "recall_k32",
    "topk_mae_k32",
    "topk_are_k32",
    "precision_k64",
    "recall_k64",
    "pass2_recall_k64",
    "topk_mae_k64",
    "topk_rmse_k64",
    "topk_are_k64",
    "precision_k128",
    "recall_k128",
    "pass2_recall_k128",
    "topk_mae_k128",
    "topk_are_k128",
]


def run_bench(cmd: List[str]) -> Dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())


def flatten_rows(task: Dict[str, Any], data: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for alg_name, res in data["results"].items():
        km = res["k_metrics"]
        rows.append({
            "exp": task["exp"],
            "dataset": task["dataset"],
            "mode": task["mode"],
            "n": data["n"],
            "m": task["m"],
            "z": task["z"],
            "mem_bytes_budget": data["mem_bytes_budget"],
            "t": data["t"],
            "cache_ratio": data["cache_ratio"] if alg_name != "cs" else 0.0,
            "alpha_mult": data["alpha_mult"],
            "c_noise": data["c_noise"] if alg_name.startswith("tfhot") else 0.0,
            "seed": task["seed"],
            "alg": alg_name,
            "memory_bytes": res["memory_bytes"],
            "b": res["b"],
            "cache_cap": res["cache_cap"],
            "evictions": res["evictions"],
            "rho": res["rho"],
            "true_rho": res.get("true_rho", 0.0),
            "mops": res["mops"],
            "all_mae": res["all_mae"],
            "all_rmse": res["all_rmse"],
            "all_are": res["all_are"],
            "residual_f2_k64": data["residual_f2_k64"],
            "gamma_k64": data["gamma_k64"],
            "precision_k32": km["32"]["precision"],
            "recall_k32": km["32"]["recall"],
            "topk_mae_k32": km["32"]["topk_mae"],
            "topk_are_k32": km["32"]["topk_are"],
            "precision_k64": km["64"]["precision"],
            "recall_k64": km["64"]["recall"],
            "pass2_recall_k64": km["64"].get("pass2_recall", 0.0),
            "topk_mae_k64": km["64"]["topk_mae"],
            "topk_rmse_k64": km["64"]["topk_rmse"],
            "topk_are_k64": km["64"]["topk_are"],
            "precision_k128": km["128"]["precision"],
            "recall_k128": km["128"]["recall"],
            "pass2_recall_k128": km["128"].get("pass2_recall", 0.0),
            "topk_mae_k128": km["128"]["topk_mae"],
            "topk_are_k128": km["128"]["topk_are"],
        })
    return rows


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run_job(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    cmd = [
        BENCH_BIN,
        "--mode", task["mode"],
        "--alg", task["alg"],
        "--mem_bytes", str(task["mem_bytes"]),
        "--t", str(task["t"]),
        "--cache_ratio", str(task["cache_ratio"]),
        "--alpha_mult", str(task["alpha_mult"]),
        "--c_noise", str(task["c_noise"]),
        "--k", ",".join(str(k) for k in KS),
        "--seed", str(task["seed"]),
    ]
    if task["mode"] in ("zipf", "cold_burst", "turnstile"):
        cmd += ["--n", str(task["n"]), "--m", str(task["m"]), "--z", str(task["z"])]
    if task["mode"] in ("file", "max_change"):
        cmd += ["--input", task["input"]]
    data = run_bench(cmd)
    return flatten_rows(task, data)


def execute_tasks(tasks: List[Dict[str, Any]], workers: int, label: str) -> List[Dict[str, Any]]:
    all_rows: List[Dict[str, Any]] = []
    if workers <= 1:
        for idx, t in enumerate(tasks, 1):
            all_rows.extend(run_job(t))
            if idx % 10 == 0 or idx == len(tasks):
                print(f"  [{label}] {idx}/{len(tasks)} completed", file=sys.stderr)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(run_job, t) for t in tasks]
            for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                all_rows.extend(fut.result())
                if idx % 15 == 0 or idx == len(tasks):
                    print(f"  [{label}] {idx}/{len(tasks)} completed", file=sys.stderr)
    return all_rows


def run_ablation1(workers: int) -> None:
    print("Running TFHot-CS Ablation 1 (MAWI & Zipfian rho > alpha)...", file=sys.stderr)
    mawi_tasks = []
    for ds, path, z_fit in [
        ("mawi_5tuple", "data/mawi_5tuple.bin", 1.3435),
        ("mawi_srcip", "data/mawi_srcip.bin", 1.1745),
    ]:
        for mem in [16384, 32768, 65536]:
            for seed in SEEDS:
                for alg in ("cs", "fhot_cs"):
                    mawi_tasks.append({
                        "exp": "ablation1_mawi", "dataset": ds, "mode": "file",
                        "input": path, "n": 0, "m": 0, "z": z_fit,
                        "mem_bytes": mem, "t": 5, "cache_ratio": 0.20,
                        "alpha_mult": 1.0, "c_noise": 0.0, "alg": alg, "seed": seed,
                    })
                for c_val in [0.0, 1.0, 1.5]:
                    mawi_tasks.append({
                        "exp": "ablation1_mawi", "dataset": ds, "mode": "file",
                        "input": path, "n": 0, "m": 0, "z": z_fit,
                        "mem_bytes": mem, "t": 5, "cache_ratio": 0.20,
                        "alpha_mult": 1.0, "c_noise": c_val, "alg": "tfhot_cs", "seed": seed,
                    })

    # Run MAWI sequentially for clean Mops/s
    rows = execute_tasks(mawi_tasks, workers=1, label="ablation1_mawi")

    zipf_tasks = []
    for z_val in [round(0.2 + 0.1 * i, 1) for i in range(14)]:
        for seed in SEEDS:
            for alg, c_val in [("cs", 0.0), ("fhot_cs", 0.0), ("tfhot_cs", 1.0)]:
                zipf_tasks.append({
                    "exp": "ablation1_zipf", "dataset": "zipf", "mode": "zipf",
                    "n": 2_000_000, "m": 100_000, "z": z_val,
                    "mem_bytes": 32768, "t": 5, "cache_ratio": 0.15,
                    "alpha_mult": 1.0, "c_noise": c_val, "alg": alg, "seed": seed,
                })
    rows.extend(execute_tasks(zipf_tasks, workers=workers, label="ablation1_zipf"))
    write_csv("results/exp_tfhot_ablation1.csv", rows)


def run_cold_burst(workers: int) -> None:
    print("Running TFHot-CS Ablation 2 (Cold-Burst Resilience)...", file=sys.stderr)
    tasks = []
    for seed in SEEDS:
        for alg in ("cs", "fhot_cs"):
            tasks.append({
                "exp": "cold_burst", "dataset": "zipf_cold_burst", "mode": "cold_burst",
                "n": 1_000_000, "m": 100_000, "z": 1.2,
                "mem_bytes": 32768, "t": 5, "cache_ratio": 0.20,
                "alpha_mult": 1.0, "c_noise": 0.0, "alg": alg, "seed": seed,
            })
        for c_val in [0.0, 0.5, 1.0, 1.5, 2.0]:
            tasks.append({
                "exp": "cold_burst", "dataset": "zipf_cold_burst", "mode": "cold_burst",
                "n": 1_000_000, "m": 100_000, "z": 1.2,
                "mem_bytes": 32768, "t": 5, "cache_ratio": 0.20,
                "alpha_mult": 1.0, "c_noise": c_val, "alg": "tfhot_cs", "seed": seed,
            })
    rows = execute_tasks(tasks, workers=workers, label="cold_burst")
    write_csv("results/exp_tfhot_cold_burst.csv", rows)


def run_turnstile(workers: int) -> None:
    print("Running Exp 5a: Turnstile Mixed Insert/Delete...", file=sys.stderr)
    tasks = []
    for mem in [16384, 32768, 65536]:
        for seed in SEEDS:
            for alg, c_val in [("cs", 0.0), ("tfhot_cs", 1.0)]:
                tasks.append({
                    "exp": "turnstile", "dataset": "synth_turnstile", "mode": "turnstile",
                    "n": 1_000_000, "m": 50_000, "z": 1.1,
                    "mem_bytes": mem, "t": 5, "cache_ratio": 0.20,
                    "alpha_mult": 1.0, "c_noise": c_val, "alg": alg, "seed": seed,
                })
    rows = execute_tasks(tasks, workers=workers, label="turnstile")
    write_csv("results/exp_tfhot_turnstile.csv", rows)


def run_max_change() -> None:
    print("Running Exp 5b: MAWI Dual-Window Max-Change (sequential)...", file=sys.stderr)
    tasks = []
    for mem in [16384, 32768, 65536, 131072]:
        for seed in SEEDS:
            tasks.append({
                "exp": "max_change", "dataset": "mawi_5tuple_split", "mode": "max_change",
                "input": "data/mawi_5tuple.bin", "n": 5_000_000, "m": 0, "z": 1.3435,
                "mem_bytes": mem, "t": 5, "cache_ratio": 0.20,
                "alpha_mult": 1.0, "c_noise": 1.0, "alg": "all", "seed": seed,
            })
    rows = execute_tasks(tasks, workers=1, label="max_change")
    write_csv("results/exp_tfhot_maxchange.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    run_ablation1(args.workers)
    run_cold_burst(args.workers)
    run_turnstile(args.workers)
    run_max_change()


if __name__ == "__main__":
    main()
