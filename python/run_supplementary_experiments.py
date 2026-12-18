#!/usr/bin/env python3
"""
Supplementary experiments to unify all 5 algorithms across:
1. supp_exp2_cache_ratio_tfhot.csv : Cache ratio sweep (0%..40%) including TFHot-CS
2. supp_t_sensitivity.csv         : Hash row sensitivity (t=3,5,7) on MAWI 5-Tuple
3. supp_mawi_clean.csv            : Sequential zero-contention MAWI 5-Tuple & Src-IP across all 5 algs
4. supp_maxchange_srcip.csv       : MAWI Src-IP 2.5M vs 2.5M Max-Change (cs vs flush vs sparse-dense)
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
            "cache_ratio": data["cache_ratio"] if alg_name not in ("cs", "sampling") else 0.0,
            "alpha_mult": data["alpha_mult"],
            "c_noise": data["c_noise"] if alg_name.startswith("tfhot") else 0.0,
            "seed": task["seed"],
            "alg": alg_name,
            "memory_bytes": res["memory_bytes"],
            "b": res["b"],
            "cache_cap": res["cache_cap"],
            "evictions": res["evictions"],
            "rho": res["rho"],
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
    if task["mode"] == "zipf":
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
            if idx % 6 == 0 or idx == len(tasks):
                print(f"  [{label}] {idx}/{len(tasks)} completed", file=sys.stderr)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(run_job, t) for t in tasks]
            for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                all_rows.extend(fut.result())
                if idx % 10 == 0 or idx == len(tasks):
                    print(f"  [{label}] {idx}/{len(tasks)} completed", file=sys.stderr)
    return all_rows


def run_supp_cache_ratio(workers: int) -> None:
    print("Running Supp 1: Cache Ratio Sweep including TFHot-CS...", file=sys.stderr)
    tasks = []
    for alpha in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]:
        for seed in SEEDS:
            if alpha == 0.0:
                tasks.append({
                    "exp": "supp_cache_ratio", "dataset": "zipf", "mode": "zipf",
                    "n": 2_000_000, "m": 100_000, "z": 1.2,
                    "mem_bytes": 32768, "t": 5, "cache_ratio": 0.0,
                    "alpha_mult": 1.0, "c_noise": 0.0, "alg": "cs", "seed": seed,
                })
            else:
                for alg, c_val in [("hot_cs", 0.0), ("fhot_cs", 0.0), ("tfhot_cs", 1.0)]:
                    tasks.append({
                        "exp": "supp_cache_ratio", "dataset": "zipf", "mode": "zipf",
                        "n": 2_000_000, "m": 100_000, "z": 1.2,
                        "mem_bytes": 32768, "t": 5, "cache_ratio": alpha,
                        "alpha_mult": 1.0, "c_noise": c_val, "alg": alg, "seed": seed,
                    })
    rows = execute_tasks(tasks, workers=workers, label="supp_cache_ratio")
    write_csv("results/supp_exp2_cache_ratio_tfhot.csv", rows)


def run_supp_t_sensitivity() -> None:
    print("Running Supp 2: Hash Row Count t Sensitivity (sequential)...", file=sys.stderr)
    tasks = []
    for t_val in [3, 5, 7]:
        for seed in SEEDS:
            for alg, c_val in [("cs", 0.0), ("tfhot_cs", 1.0)]:
                tasks.append({
                    "exp": "supp_t_sensitivity", "dataset": "mawi_5tuple", "mode": "file",
                    "input": "data/mawi_5tuple.bin", "n": 5_000_000, "m": 0, "z": 1.3435,
                    "mem_bytes": 32768, "t": t_val, "cache_ratio": 0.20,
                    "alpha_mult": 1.0, "c_noise": c_val, "alg": alg, "seed": seed,
                })
    rows = execute_tasks(tasks, workers=1, label="supp_t_sensitivity")
    write_csv("results/supp_t_sensitivity.csv", rows)


def run_supp_mawi_clean() -> None:
    print("Running Supp 3: Clean Sequential MAWI Benchmark (all 5 algs)...", file=sys.stderr)
    tasks = []
    for ds, path, z_fit in [
        ("mawi_5tuple", "data/mawi_5tuple.bin", 1.3435),
        ("mawi_srcip", "data/mawi_srcip.bin", 1.1745),
    ]:
        for mem in [16384, 32768, 65536, 131072]:
            for seed in SEEDS:
                tasks.append({
                    "exp": "supp_mawi_clean", "dataset": ds, "mode": "file",
                    "input": path, "n": 5_000_000, "m": 0, "z": z_fit,
                    "mem_bytes": mem, "t": 5, "cache_ratio": 0.20,
                    "alpha_mult": 1.0, "c_noise": 1.0, "alg": "all", "seed": seed,
                })
    rows = execute_tasks(tasks, workers=1, label="supp_mawi_clean")
    write_csv("results/supp_mawi_clean.csv", rows)


def run_supp_maxchange_srcip() -> None:
    print("Running Supp 4: MAWI Src-IP Max-Change (sequential)...", file=sys.stderr)
    tasks = []
    for mem in [16384, 32768, 65536, 131072]:
        for seed in SEEDS:
            tasks.append({
                "exp": "supp_maxchange_srcip", "dataset": "mawi_srcip_split", "mode": "max_change",
                "input": "data/mawi_srcip.bin", "n": 5_000_000, "m": 0, "z": 1.1745,
                "mem_bytes": mem, "t": 5, "cache_ratio": 0.20,
                "alpha_mult": 1.0, "c_noise": 1.0, "alg": "all", "seed": seed,
            })
    rows = execute_tasks(tasks, workers=1, label="supp_maxchange_srcip")
    write_csv("results/supp_maxchange_srcip.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    run_supp_cache_ratio(args.workers)
    run_supp_t_sensitivity()
    run_supp_mawi_clean()
    run_supp_maxchange_srcip()


if __name__ == "__main__":
    main()
