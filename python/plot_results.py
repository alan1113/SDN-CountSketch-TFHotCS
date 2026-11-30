#!/usr/bin/env python3
"""
Generate 300-DPI publication figures from results/*.csv into figures/.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLORS = {
    "cs": "#1f77b4",
    "sampling": "#7f7f7f",
    "hot_cs": "#ff7f0e",
    "fhot_cs": "#2ca02c",
}
LABELS = {
    "cs": "Pure Count-Sketch",
    "sampling": "Concise Sampling",
    "hot_cs": "Pure LRU Hot-Cache + CS",
    "fhot_cs": "Filtered Hot-Cache + CS",
}


def plot_fig1_table1() -> None:
    df = pd.read_csv("results/exp1_table1.csv")
    agg = df.groupby(["z", "mem_bytes_budget", "alg"], as_index=False).mean(numeric_only=True)
    agg["mem_kb"] = agg["mem_bytes_budget"] / 1024.0

    regimes = [
        (0.3, r"Regime 1: $z = 0.3 < 0.5$"),
        (0.5, r"Regime 2: $z = 0.5$"),
        (1.0, r"Regime 3: $z = 1.0 > 0.5$"),
        (1.5, r"High Skew: $z = 1.5 > 0.5$"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for ax, (z_val, title) in zip(axes, regimes):
        sub = agg[agg["z"] == z_val]
        for alg, marker in [("cs", "o"), ("sampling", "s")]:
            s = sub[sub["alg"] == alg].sort_values("mem_kb")
            ax.plot(s["mem_kb"], s["recall_k64"], marker=marker, lw=2,
                    color=COLORS[alg], label=LABELS[alg])
        ax.set_xscale("log", base=2)
        ax.set_title(title)
        ax.set_xlabel("Memory Budget (KB)")
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("Top-64 Recall")
    axes[-1].legend(loc="lower right")
    fig.suptitle("ICALP 2002 Table 1 Reproduction: Count-Sketch vs. Concise Sampling ($N=2\\times 10^6, m=10^5$)", y=1.02)
    fig.tight_layout()
    fig.savefig("figures/fig1_table1_reproduction.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_l2_bound() -> None:
    df = pd.read_csv("results/exp1_table1.csv")
    cs = df[df["alg"] == "cs"].groupby(["z", "mem_bytes_budget"], as_index=False).mean(numeric_only=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    sc = ax1.scatter(cs["gamma_k64"], cs["all_mae"], c=cs["z"], cmap="viridis", s=55, alpha=0.85, edgecolors="k", linewidths=0.4)
    g_line = np.linspace(cs["gamma_k64"].min(), cs["gamma_k64"].max(), 100)
    ax1.plot(g_line, g_line, "r--", lw=1.6, label=r"$\mathrm{MAE} = \gamma$")
    ax1.plot(g_line, 8.0 * g_line, "k:", lw=1.6, label=r"Lemma 4 bound $8\gamma$")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Theoretical $L_2$ Scale $\gamma = \sqrt{F_2^{\mathrm{res}(64)} / b}$")
    ax1.set_ylabel("Empirical All-Item MAE")
    ax1.set_title(r"Empirical MAE vs. Theoretical $L_2$ Scale $\gamma$")
    ax1.legend(loc="upper left")
    fig.colorbar(sc, ax=ax1, label="Zipfian $z$")

    for mem in [16384, 32768, 65536]:
        s = cs[cs["mem_bytes_budget"] == mem].sort_values("z")
        ax2.plot(s["z"], s["topk_mae_k64"] / s["gamma_k64"], marker="o", lw=2,
                 label=f"M = {mem // 1024} KB")
    ax2.axhline(8.0, color="r", ls="--", lw=1.5, label=r"Lemma 4 worst-case $8\gamma$")
    ax2.set_xlabel("Zipfian Skewness $z$")
    ax2.set_ylabel(r"Normalized Top-64 MAE / $\gamma$")
    ax2.set_title("Normalized Top-64 Error Strictly Within Lemma 4 Bound")
    ax2.legend()
    fig.tight_layout()
    fig.savefig("figures/fig2_l2_bound_validation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_cache_ratio() -> None:
    df = pd.read_csv("results/exp2_cache_ratio.csv")
    agg = df.groupby(["z", "mem_bytes_budget", "cache_ratio", "alg"], as_index=False).mean(numeric_only=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    mem = 32768
    z_val = 1.2
    sub = agg[(agg["mem_bytes_budget"] == mem) & (agg["z"] == z_val)]
    cs_base = sub[sub["alg"] == "cs"].iloc[0]

    for ax, metric, ylabel, title in [
        (axes[0], "all_mae", "All-Item MAE (Lower is Better)", f"Estimation Error vs. Cache Ratio ($M=32$ KB, $z={z_val}$)"),
        (axes[1], "recall_k64", "Top-64 Recall (Higher is Better)", f"Top-64 Recall vs. Cache Ratio ($M=32$ KB, $z={z_val}$)"),
    ]:
        ax.axhline(cs_base[metric], color=COLORS["cs"], ls="--", lw=2, label="Pure Count-Sketch (0% Cache)")
        for alg, marker in [("hot_cs", "s"), ("fhot_cs", "o")]:
            s = sub[sub["alg"] == alg].sort_values("cache_ratio")
            xs = np.concatenate([[0.0], s["cache_ratio"].values * 100.0])
            ys = np.concatenate([[cs_base[metric]], s[metric].values])
            ax.plot(xs, ys, marker=marker, lw=2.2, color=COLORS[alg], label=LABELS[alg])
        ax.set_xlabel("Hot-Cache Memory Allocation (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()

    fig.tight_layout()
    fig.savefig("figures/fig3_cache_ratio_tradeoff.png", bbox_inches="tight")
    plt.close(fig)


def find_crossing_z(zs: np.ndarray, y_cs: np.ndarray, y_fhot: np.ndarray):
    diff = y_fhot - y_cs
    for i in range(len(zs) - 1):
        if diff[i] >= 0 and diff[i + 1] < 0:
            frac = diff[i] / (diff[i] - diff[i + 1])
            z_star = zs[i] + frac * (zs[i + 1] - zs[i])
            y_star = y_cs[i] + frac * (y_cs[i + 1] - y_cs[i])
            return float(z_star), float(y_star)
    return None


def plot_fig4_golden_intersection() -> None:
    df = pd.read_csv("results/exp3_golden_intersection.csv")
    agg = df.groupby(["mem_bytes_budget", "z", "cache_ratio", "alg"], as_index=False).mean(numeric_only=True)

    mem = 32768
    alpha = 0.15
    sub_cs = agg[(agg["mem_bytes_budget"] == mem) & (agg["alg"] == "cs")].sort_values("z")
    sub_hot = agg[(agg["mem_bytes_budget"] == mem) & (agg["alg"] == "hot_cs") & (agg["cache_ratio"] == alpha)].sort_values("z")
    sub_fhot = agg[(agg["mem_bytes_budget"] == mem) & (agg["alg"] == "fhot_cs") & (agg["cache_ratio"] == alpha)].sort_values("z")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    for ax, metric, ylabel, title in [
        (ax1, "all_mae", "All-Item MAE (Lower is Better)", r"MAE vs. Skewness $z$ ($M=32$ KB, $\alpha=15\%$)"),
        (ax2, "all_rmse", "All-Item RMSE (Lower is Better)", r"RMSE vs. Skewness $z$ ($M=32$ KB, $\alpha=15\%$)"),
    ]:
        ax.plot(sub_cs["z"], sub_cs[metric], marker="o", lw=2.2, color=COLORS["cs"], label=LABELS["cs"])
        ax.plot(sub_hot["z"], sub_hot[metric], marker="s", lw=2.0, ls="-.", color=COLORS["hot_cs"], label=LABELS["hot_cs"])
        ax.plot(sub_fhot["z"], sub_fhot[metric], marker="^", lw=2.4, color=COLORS["fhot_cs"], label=LABELS["fhot_cs"])

        cross = find_crossing_z(sub_cs["z"].values, sub_cs[metric].values, sub_fhot[metric].values)
        if cross is not None:
            z_star, y_star = cross
            ax.axvline(z_star, color="#d62728", ls="--", lw=1.5)
            ax.scatter([z_star], [y_star], color="#d62728", s=80, zorder=5)
            text_x = 0.24
            text_y = y_star * 0.85 if metric == "all_mae" else y_star * 1.15
            ax.annotate(
                f"Golden Intersection\n$z^* \\approx {z_star:.2f}$",
                xy=(z_star, y_star),
                xytext=(text_x, text_y),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5),
                fontsize=10,
                fontweight="bold",
                color="#d62728",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d62728", alpha=0.95),
            )
        ax.set_xlabel("Zipfian Skewness Parameter $z$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig("figures/fig4_golden_intersection.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_mawi_and_throughput() -> None:
    df = pd.read_csv("results/exp4_mawi.csv")
    mawi_stats = {}
    if os.path.exists("data/mawi_stats.json"):
        with open("data/mawi_stats.json") as f:
            mawi_stats = json.load(f)

    agg = df.groupby(["dataset", "mem_bytes_budget", "alg", "cache_ratio"], as_index=False).mean(numeric_only=True)
    agg["mem_kb"] = agg["mem_bytes_budget"] / 1024.0

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 4.8))
    ds = "mawi_5tuple"
    z_mawi = mawi_stats.get("5tuple", {}).get("zipf_z_ols_top5000", 0.0)
    sub = agg[agg["dataset"] == ds]

    for alg, cr, marker in [("cs", 0.0, "o"), ("hot_cs", 0.15, "s"), ("fhot_cs", 0.20, "^"), ("sampling", 0.0, "d")]:
        s = sub[(sub["alg"] == alg) & (sub["cache_ratio"] == cr)].sort_values("mem_kb")
        if s.empty:
            continue
        lbl = f"{LABELS[alg]}" + (f" ({int(cr*100)}%)" if cr > 0 else "")
        ax1.plot(s["mem_kb"], s["recall_k64"], marker=marker, lw=2.2, color=COLORS[alg], label=lbl)
        if alg != "sampling":
            ax2.plot(s["mem_kb"], s["all_rmse"], marker=marker, lw=2.2, color=COLORS[alg], label=lbl)

    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Memory Budget (KB)")
    ax1.set_ylabel("Top-64 Recall (Higher is Better)")
    ax1.set_ylim(0.15, 1.05)
    ax1.set_title(f"MAWI 5-Tuple Top-64 Recall ($z_{{\\mathrm{{MAWI}}}} \\approx {z_mawi:.2f}$)")
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("Memory Budget (KB)")
    ax2.set_ylabel("All-Flow RMSE (Log Scale, Lower is Better)")
    ax2.set_title("MAWI 5-Tuple Tail & Flow RMSE Reduction")
    ax2.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Throughput comparison at 32 KB on MAWI 5-tuple & src_ip
    bars_data = []
    for ds_key, ds_lbl in [("mawi_5tuple", "MAWI 5-Tuple"), ("mawi_srcip", "MAWI Src-IP")]:
        s32 = agg[(agg["dataset"] == ds_key) & (agg["mem_bytes_budget"] == 32768)]
        for alg, cr in [("cs", 0.0), ("hot_cs", 0.15), ("fhot_cs", 0.20)]:
            row = s32[(s32["alg"] == alg) & (s32["cache_ratio"] == cr)]
            if not row.empty:
                bars_data.append((ds_lbl, alg, float(row.iloc[0]["mops"])))

    bdf = pd.DataFrame(bars_data, columns=["dataset", "alg", "mops"])
    ds_names = bdf["dataset"].unique()
    x = np.arange(len(ds_names))
    width = 0.25
    for idx, alg in enumerate(["cs", "hot_cs", "fhot_cs"]):
        vals = [bdf[(bdf["dataset"] == d) & (bdf["alg"] == alg)]["mops"].values[0] for d in ds_names]
        ax3.bar(x + (idx - 1) * width, vals, width, color=COLORS[alg], label=LABELS[alg])
    ax3.set_xticks(x)
    ax3.set_xticklabels(ds_names)
    ax3.set_ylabel("Throughput (Mops/s)")
    ax3.set_title("Update Throughput on MAWI Traces ($M = 32$ KB)")
    ax3.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig("figures/fig5_throughput_and_mawi.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs("figures", exist_ok=True)
    plot_fig1_table1()
    plot_fig2_l2_bound()
    plot_fig3_cache_ratio()
    plot_fig4_golden_intersection()
    plot_fig5_mawi_and_throughput()
    print("Generated all 5 figures in figures/")


if __name__ == "__main__":
    main()
