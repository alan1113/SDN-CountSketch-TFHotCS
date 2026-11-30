#!/usr/bin/env python3
"""
Generate 300-DPI figures for TFHot-CS evaluations (fig6 - fig8).
"""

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
    "legend.fontsize": 9.2,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLORS = {
    "cs": "#1f77b4",
    "fhot_cs": "#2ca02c",
    "tfhot_cs": "#d62728",
    "tfhot_flushed": "#ff7f0e",
    "tfhot_sparse_dense": "#d62728",
}


def plot_fig6_ablation1_and_rho() -> None:
    df = pd.read_csv("results/exp_tfhot_ablation1.csv")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 4.9))

    # Panel 1: MAWI 5-Tuple RMSE comparison (cs vs fhot_cs vs tfhot_cs c=1.0)
    m5 = df[df["dataset"] == "mawi_5tuple"].groupby(["mem_bytes_budget", "alg", "c_noise"], as_index=False).mean(numeric_only=True)
    m5["mem_kb"] = m5["mem_bytes_budget"] / 1024.0
    for alg, cn, lbl, col, mk in [
        ("cs", 0.0, "Pure Count-Sketch", COLORS["cs"], "o"),
        ("fhot_cs", 0.0, "fhot_cs (32B/entry)", COLORS["fhot_cs"], "^"),
        ("tfhot_cs", 1.0, "TFHot-CS (24B/entry, c=1.0)", COLORS["tfhot_cs"], "D"),
    ]:
        s = m5[(m5["alg"] == alg) & (m5["c_noise"] == cn)].sort_values("mem_kb")
        ax1.plot(s["mem_kb"], s["all_rmse"], marker=mk, lw=2.2, color=col, label=lbl)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("Memory Budget (KB)")
    ax1.set_ylabel("All-Flow RMSE (Log Scale)")
    ax1.set_title("MAWI 5-Tuple RMSE (Strict Equal Memory)")
    ax1.legend()

    # Panel 2: MAWI Throughput at 32 KB
    m32 = df[(df["exp"] == "ablation1_mawi") & (df["mem_bytes_budget"] == 32768)].groupby(["dataset", "alg", "c_noise"], as_index=False).mean(numeric_only=True)
    ds_list = ["mawi_5tuple", "mawi_srcip"]
    ds_lbls = ["MAWI 5-Tuple", "MAWI Src-IP"]
    x = np.arange(len(ds_list))
    w = 0.25
    configs = [
        ("cs", 0.0, "Pure CS", COLORS["cs"]),
        ("fhot_cs", 0.0, "fhot_cs", COLORS["fhot_cs"]),
        ("tfhot_cs", 1.0, "TFHot-CS (c=1.0)", COLORS["tfhot_cs"]),
    ]
    for i, (alg, cn, lbl, col) in enumerate(configs):
        vals = [m32[(m32["dataset"] == d) & (m32["alg"] == alg) & (m32["c_noise"] == cn)]["mops"].values[0] for d in ds_list]
        ax2.bar(x + (i - 1) * w, vals, w, color=col, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds_lbls)
    ax2.set_ylabel("Throughput (Mops/s)")
    ax2.set_title("Single-Pass Update Throughput ($M = 32$ KB)")
    ax2.legend()

    # Panel 3: Theoretical Criterion rho > alpha vs Empirical RMSE Improvement
    zdf = df[df["exp"] == "ablation1_zipf"].groupby(["z", "alg"], as_index=False).mean(numeric_only=True)
    z_cs = zdf[zdf["alg"] == "cs"].sort_values("z")
    z_tf = zdf[zdf["alg"] == "tfhot_cs"].sort_values("z")
    ax3_twin = ax3.twinx()

    l1 = ax3.plot(z_tf["z"], z_tf["rho"] * 100.0, marker="D", lw=2.2, color="#9467bd", label=r"Online Cache $F_2$ Share $\rho$ (%)")
    l2 = ax3.axhline(15.0, color="#9467bd", ls="--", lw=1.4, label=r"Memory Allocation $\alpha = 15\%$")
    rel_gain = (z_cs["all_rmse"].values - z_tf["all_rmse"].values) / z_cs["all_rmse"].values * 100.0
    l3 = ax3_twin.plot(z_tf["z"], rel_gain, marker="o", lw=2.2, color=COLORS["tfhot_cs"], label="RMSE Reduction vs Pure CS (%)")
    ax3_twin.axhline(0.0, color="black", ls=":", lw=1.2)

    ax3.set_xlabel("Zipfian Skewness $z$")
    ax3.set_ylabel(r"Cache $F_2$ Share $\rho$ (%)", color="#9467bd")
    ax3_twin.set_ylabel("RMSE Reduction vs. Pure CS (%)", color=COLORS["tfhot_cs"])
    ax3.set_title(r"Theory Validation: Crossing $\rho > \alpha$ Predicts Gain")

    lines = l1 + [l2] + l3
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc="lower right", bbox_to_anchor=(0.99, 0.08), fontsize=8.3, framealpha=0.95)

    fig.tight_layout()
    fig.savefig("figures/fig6_tfhot_ablation_and_rho.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_cold_burst() -> None:
    df = pd.read_csv("results/exp_tfhot_cold_burst.csv")
    agg = df.groupby(["alg", "c_noise"], as_index=False).mean(numeric_only=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))
    tf = agg[agg["alg"] == "tfhot_cs"].sort_values("c_noise")
    fh = agg[agg["alg"] == "fhot_cs"].iloc[0]
    cs = agg[agg["alg"] == "cs"].iloc[0]

    # Panel 1: Evictions vs c_noise
    ax1.plot(tf["c_noise"], tf["evictions"], marker="D", lw=2.3, color=COLORS["tfhot_cs"], label="TFHot-CS ($c \\cdot \\min(|v|, \\hat{\\sigma})$)")
    ax1.axhline(fh["evictions"], color=COLORS["fhot_cs"], ls="--", lw=1.8, label=f"fhot_cs (No Noise Gate: {int(fh['evictions']):,})")
    ax1.set_xlabel(r"Noise Hysteresis Coefficient $c$")
    ax1.set_ylabel("Cache Evictions (Churn)")
    ax1.set_title(r"Cold-Burst Churn Suppression ($2\times 10^5$ Cold Keys Injected)")
    ax1.legend()

    # Panel 2: All-Item RMSE & Top-64 Recall
    ax2.plot(tf["c_noise"], tf["all_rmse"], marker="D", lw=2.3, color=COLORS["tfhot_cs"], label="TFHot-CS All-Item RMSE")
    ax2.axhline(fh["all_rmse"], color=COLORS["fhot_cs"], ls="--", lw=1.8, label=f"fhot_cs RMSE ({fh['all_rmse']:.1f})")
    ax2.axhline(cs["all_rmse"], color=COLORS["cs"], ls=":", lw=1.8, label=f"Pure CS RMSE ({cs['all_rmse']:.1f})")
    ax2.set_xlabel(r"Noise Hysteresis Coefficient $c$")
    ax2.set_ylabel("All-Item RMSE (Lower is Better)")
    ax2.set_title("Estimation Accuracy Under Adversarial Cold-Burst")
    ax2.legend()

    fig.tight_layout()
    fig.savefig("figures/fig7_tfhot_cold_burst.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig8_turnstile_maxchange() -> None:
    tdf = pd.read_csv("results/exp_tfhot_turnstile.csv").groupby(["mem_bytes_budget", "alg"], as_index=False).mean(numeric_only=True)
    mdf = pd.read_csv("results/exp_tfhot_maxchange.csv").groupby(["mem_bytes_budget", "alg"], as_index=False).mean(numeric_only=True)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 4.9))

    # Panel 1: Synthetic Turnstile Top-64 |n_q| Recall
    tdf["mem_kb"] = tdf["mem_bytes_budget"] / 1024.0
    for alg, lbl, col, mk in [
        ("cs", "Pure Count-Sketch", COLORS["cs"], "o"),
        ("tfhot_cs", "TFHot-CS (Signed Write-Back)", COLORS["tfhot_cs"], "D"),
    ]:
        s = tdf[tdf["alg"] == alg].sort_values("mem_kb")
        ax1.plot(s["mem_kb"], s["recall_k64"], marker=mk, lw=2.2, color=col, label=lbl)
    ax1.set_xscale("log", base=2)
    ax1.set_ylim(0.5, 1.03)
    ax1.set_xlabel("Memory Budget (KB)")
    ax1.set_ylabel("Top-64 $|n_q|$ Recall")
    ax1.set_title("Turnstile Stream (+/- & Ephemeral HH)")
    ax1.legend(loc="lower right")

    # Panel 2: MAWI Dual-Window Max-Change Top-64 Recall
    mdf["mem_kb"] = mdf["mem_bytes_budget"] / 1024.0
    for alg, lbl, col, mk, ls in [
        ("cs", "Pure Count-Sketch (C2 - C1)", COLORS["cs"], "o", "-"),
        ("tfhot_flushed", "TFHot-CS (Naive Flush Diff)", COLORS["tfhot_flushed"], "s", "--"),
        ("tfhot_sparse_dense", "TFHot-CS (Sparse-Dense No-Flush)", COLORS["tfhot_sparse_dense"], "D", "-"),
    ]:
        s = mdf[mdf["alg"] == alg].sort_values("mem_kb")
        ax2.plot(s["mem_kb"], s["recall_k64"], marker=mk, ls=ls, lw=2.2, color=col, label=lbl)
    ax2.set_xscale("log", base=2)
    ax2.set_ylim(0.25, 1.03)
    ax2.set_xlabel("Memory Budget Per Window (KB)")
    ax2.set_ylabel("Top-64 Heavy Changers Recall")
    ax2.set_title("MAWI Max-Change (2.5M vs 2.5M) Recall")
    ax2.legend(loc="lower right", fontsize=8.3)

    # Panel 3: MAWI Max-Change All-Flow Diff RMSE
    for alg, lbl, col, mk, ls in [
        ("cs", "Pure Count-Sketch", COLORS["cs"], "o", "-"),
        ("tfhot_flushed", "TFHot-CS (Naive Flush)", COLORS["tfhot_flushed"], "s", "--"),
        ("tfhot_sparse_dense", "TFHot-CS (Sparse-Dense)", COLORS["tfhot_sparse_dense"], "D", "-"),
    ]:
        s = mdf[mdf["alg"] == alg].sort_values("mem_kb")
        ax3.plot(s["mem_kb"], s["all_rmse"], marker=mk, ls=ls, lw=2.2, color=col, label=lbl)
    ax3.set_xscale("log", base=2)
    ax3.set_yscale("log")
    ax3.set_xlabel("Memory Budget Per Window (KB)")
    ax3.set_ylabel("All-Flow Diff RMSE (Log Scale)")
    ax3.set_title("MAWI Max-Change Diff RMSE: Flush vs Sparse-Dense")
    ax3.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    fig.savefig("figures/fig8_turnstile_maxchange.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs("figures", exist_ok=True)
    plot_fig6_ablation1_and_rho()
    plot_fig7_cold_burst()
    plot_fig8_turnstile_maxchange()
    print("Generated fig6, fig7, fig8 in figures/")


if __name__ == "__main__":
    main()
