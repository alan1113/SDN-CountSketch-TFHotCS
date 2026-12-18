#!/usr/bin/env python3
"""
Automated experiment runner for ICALP 2002 Count-Sketch reproduction
and Hot-Cache + Count-Sketch evaluations (Exp 1 - Exp 4).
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
    "n",
    "m",
    "z",
    "mem_bytes_budget",
    "t",
    "cache_ratio",
    "seed",
    "alg",
    "memory_bytes",
    "b",
    "cache_cap",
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
    "topk_mae_k64",
    "topk_rmse_k64",
    "topk_are_k64",
    "precision_k128",
    "recall_k128",
    "topk_mae_k128",
    "topk_are_k128",
]


def run_bench(cmd: List[str]) -> Dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())


def flatten_rows(exp_name: str, dataset: str, m_val: int, z_val: float, data: Dict[str, Any], seed: int) -> List[Dict[str, Any]]:
    rows = []
    for alg_name, res in data["results"].items():
        km = res["k_metrics"]
        row = {
            "exp": exp_name,
            "dataset": dataset,
            "n": data["n"],
            "m": m_val,
            "z": z_val,
            "mem_bytes_budget": data["mem_bytes_budget"],
            "t": data["t"],
            "cache_ratio": data["cache_ratio"] if alg_name in ("hot_cs", "fhot_cs") else 0.0,
            "seed": seed,
            "alg": alg_name,
            "memory_bytes": res["memory_bytes"],
            "b": res["b"],
            "cache_cap": res["cache_cap"],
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
            "topk_mae_k64": km["64"]["topk_mae"],
            "topk_rmse_k64": km["64"]["topk_rmse"],
            "topk_are_k64": km["64"]["topk_are"],
            "precision_k128": km["128"]["precision"],
            "recall_k128": km["128"]["recall"],
            "topk_mae_k128": km["128"]["topk_mae"],
            "topk_are_k128": km["128"]["topk_are"],
        }
        rows.append(row)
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
        "--k", ",".join(str(k) for k in KS),
        "--seed", str(task["seed"]),
    ]
    if task["mode"] == "zipf":
        cmd += ["--n", str(task["n"]), "--m", str(task["m"]), "--z", str(task["z"])]
    else:
        cmd += ["--input", task["input"]]
    data = run_bench(cmd)
    return flatten_rows(task["exp"], task["dataset"], task["m"], task["z"], data, task["seed"])


def execute_tasks(tasks: List[Dict[str, Any]], workers: int) -> List[Dict[str, Any]]:
    all_rows: List[Dict[str, Any]] = []
    if workers <= 1:
        for idx, t in enumerate(tasks, 1):
            all_rows.extend(run_job(t))
            if idx % 20 == 0 or idx == len(tasks):
                print(f"  [{t['exp']}] {idx}/{len(tasks)} completed", file=sys.stderr)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(run_job, t) for t in tasks]
            for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                all_rows.extend(fut.result())
                if idx % 25 == 0 or idx == len(tasks):
                    print(f"  [{tasks[0]['exp']}] {idx}/{len(tasks)} completed", file=sys.stderr)
    return all_rows


def run_exp1(workers: int) -> None:
    print("Running Exp 1: Table 1 & Theorem 1 Reproduction...", file=sys.stderr)
    tasks = []
    for z in [0.3, 0.5, 0.8, 1.0, 1.5, 2.0]:
        for mem in [4096, 8192, 16384, 32768, 65536, 131072, 262144]:
            for seed in SEEDS:
                for alg in ("cs", "sampling"):
                    tasks.append({
                        "exp": "exp1", "dataset": "zipf", "mode": "zipf",
                        "n": 2_000_000, "m": 100_000, "z": z,
                        "mem_bytes": mem, "t": 5, "cache_ratio": 0.0,
                        "alg": alg, "seed": seed,
                    })
    rows = execute_tasks(tasks, workers)
    write_csv("results/exp1_table1.csv", rows)


def run_exp2(workers: int) -> None:
    print("Running Exp 2: Hot-Cache Ratio Trade-off...", file=sys.stderr)
    tasks = []
    for z in [1.0, 1.2]:
        for mem in [16384, 32768, 65536]:
            for alpha in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40]:
                for seed in SEEDS:
                    if alpha == 0.0:
                        tasks.append({
                            "exp": "exp2", "dataset": "zipf", "mode": "zipf",
                            "n": 2_000_000, "m": 100_000, "z": z,
                            "mem_bytes": mem, "t": 5, "cache_ratio": 0.0,
                            "alg": "cs", "seed": seed,
                        })
                    else:
                        for alg in ("hot_cs", "fhot_cs"):
                            tasks.append({
                                "exp": "exp2", "dataset": "zipf", "mode": "zipf",
                                "n": 2_000_000, "m": 100_000, "z": z,
                                "mem_bytes": mem, "t": 5, "cache_ratio": alpha,
                                "alg": alg, "seed": seed,
                            })
    rows = execute_tasks(tasks, workers)
    write_csv("results/exp2_cache_ratio.csv", rows)


def run_exp3(workers: int) -> None:
    print("Running Exp 3: Golden Intersection Sweep...", file=sys.stderr)
    tasks = []
    z_values = [round(0.2 + 0.1 * i, 1) for i in range(14)]
    for mem in [32768, 65536]:
        for z in z_values:
            for seed in SEEDS:
                tasks.append({
                    "exp": "exp3", "dataset": "zipf", "mode": "zipf",
                    "n": 2_000_000, "m": 100_000, "z": z,
                    "mem_bytes": mem, "t": 5, "cache_ratio": 0.0,
                    "alg": "cs", "seed": seed,
                })
                for alpha in [0.10, 0.15, 0.20]:
                    for alg in ("hot_cs", "fhot_cs"):
                        tasks.append({
                            "exp": "exp3", "dataset": "zipf", "mode": "zipf",
                            "n": 2_000_000, "m": 100_000, "z": z,
                            "mem_bytes": mem, "t": 5, "cache_ratio": alpha,
                            "alg": alg, "seed": seed,
                        })
    rows = execute_tasks(tasks, workers)
    write_csv("results/exp3_golden_intersection.csv", rows)


def run_exp4() -> None:
    print("Running Exp 4: MAWI Real-Trace & Throughput (sequential)...", file=sys.stderr)
    mawi_stats = {}
    if os.path.exists("data/mawi_stats.json"):
        with open("data/mawi_stats.json") as f:
            mawi_stats = json.load(f)

    datasets = [
        ("mawi_5tuple", "data/mawi_5tuple.bin", mawi_stats.get("5tuple", {}).get("zipf_z_ols_top5000", 0.0)),
        ("mawi_srcip", "data/mawi_srcip.bin", mawi_stats.get("src_ip", {}).get("zipf_z_ols_top5000", 0.0)),
    ]
    tasks = []
    for ds_name, bin_path, z_fit in datasets:
        if not os.path.exists(bin_path):
            print(f"  Skipping missing {bin_path}", file=sys.stderr)
            continue
        for mem in [8192, 16384, 32768, 65536, 131072]:
            for seed in SEEDS:
                for alg in ("cs", "sampling"):
                    tasks.append({
                        "exp": "exp4", "dataset": ds_name, "mode": "file",
                        "input": bin_path, "n": 0, "m": 0, "z": round(z_fit, 4),
                        "mem_bytes": mem, "t": 5, "cache_ratio": 0.0,
                        "alg": alg, "seed": seed,
                    })
                for alpha in [0.10, 0.15, 0.20]:
                    for alg in ("hot_cs", "fhot_cs"):
                        tasks.append({
                            "exp": "exp4", "dataset": ds_name, "mode": "file",
                            "input": bin_path, "n": 0, "m": 0, "z": round(z_fit, 4),
                            "mem_bytes": mem, "t": 5, "cache_ratio": alpha,
                            "alg": alg, "seed": seed,
                        })
    # Sequential execution guarantees clean Mops/s throughput measurements
    rows = execute_tasks(tasks, workers=1)
    write_csv("results/exp4_mawi.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", type=str, default="1,2,3,4")
    args = parser.parse_args()

    selected = set(args.only.split(","))
    if "1" in selected:
        run_exp1(args.workers)
    if "2" in selected:
        run_exp2(args.workers)
    if "3" in selected:
        run_exp3(args.workers)
    if "4" in selected:
        run_exp4()


if __name__ == "__main__":
    main()
