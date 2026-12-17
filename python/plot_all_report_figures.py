#!/usr/bin/env python3
"""
Generate a unified, consistent 7-figure suite (300 DPI) for 實驗報告.md.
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
    "legend.fontsize": 9.0,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLORS = {
    "cs": "#1f77b4",
    "sampling": "#7f7f7f",
    "hot_cs": "#ff7f0e",
    "fhot_cs": "#2ca02c",
    "tfhot_cs": "#d62728",
    "tfhot_flushed": "#ff7f0e",
    "tfhot_sparse_dense": "#d62728",
}

LABELS = {
    "cs": "Pure Count-Sketch",
    "sampling": "Concise Sampling",
    "hot_cs": "Pure LRU Hot-Cache (32B)",
    "fhot_cs": "Filtered Hot-Cache (24B)",
    "tfhot_cs": "TFHot-CS (24B, c=1.0)",
    "tfhot_flushed": "TFHot-CS (Naive Flush)",
    "tfhot_sparse_dense": "TFHot-CS (Sparse-Dense)",
}


def find_crossing_z(zs: np.ndarray, y_cs: np.ndarray, y_other: np.ndarray):
    diff = y_other - y_cs
    for i in range(len(zs) - 1):
        if diff[i] >= 0 and diff[i + 1] < 0:
            frac = diff[i] / (diff[i] - diff[i + 1])
            z_star = zs[i] + frac * (zs[i + 1] - zs[i])
            y_star = y_cs[i] + frac * (y_cs[i + 1] - y_cs[i])
            return float(z_star), float(y_star)
    return None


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
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.2), sharey=True)
    for ax, (z_val, title) in zip(axes, regimes):
        sub = agg[agg["z"] == z_val]
        for alg, marker in [("cs", "o"), ("sampling", "s")]:
            s = sub[sub["alg"] == alg].sort_values("mem_kb")
            ax.plot(s["mem_kb"], s["recall_k64"], marker=marker, lw=2.2,
                    color=COLORS[alg], label=LABELS[alg])
        ax.set_xscale("log", base=2)
        ax.set_title(title)
        ax.set_xlabel("Memory Budget (KB)")
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("Top-64 Recall")
    axes[-1].legend(loc="lower right")
    fig.suptitle(r"ICALP 2002 Table 1 Reproduction: Count-Sketch vs. Concise Sampling ($N=2\times 10^6, m=10^5$)", y=1.02)
    fig.tight_layout()
    fig.savefig("figures/fig1_table1_reproduction.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_l2_bound() -> None:
    df = pd.read_csv("results/exp1_table1.csv")
    cs = df[df["alg"] == "cs"].groupby(["z", "mem_bytes_budget"], as_index=False).mean(numeric_only=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sc = ax1.scatter(cs["gamma_k64"], cs["all_mae"], c=cs["z"], cmap="viridis",
                     s=55, alpha=0.88, edgecolors="k", linewidths=0.4)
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
        ax2.plot(s["z"], s["topk_mae_k64"] / s["gamma_k64"], marker="o", lw=2.0,
                 label=f"M = {mem // 1024} KB")
    ax2.axhline(8.0, color="r", ls="--", lw=1.5, label=r"Lemma 4 worst-case $8\gamma$")
    ax2.set_xlabel("Zipfian Skewness $z$")
    ax2.set_ylabel(r"Normalized Top-64 MAE / $\gamma$")
    ax2.set_title("Normalized Top-64 Error Strictly Within Lemma 4 Bound")
    ax2.legend()
    fig.tight_layout()
    fig.savefig("figures/fig2_l2_bound_validation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_cache_ratio_and_t() -> None:
    df = pd.read_csv("results/supp_exp2_cache_ratio_tfhot.csv")
    agg = df.groupby(["cache_ratio", "alg"], as_index=False).mean(numeric_only=True)
    cs_base = agg[agg["alg"] == "cs"].iloc[0]

    tdf = pd.read_csv("results/supp_t_sensitivity.csv")
    tagg = tdf.groupby(["t", "alg"], as_index=False).mean(numeric_only=True)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 4.9))

    for ax, metric, ylabel, title in [
        (ax1, "all_mae", "All-Item MAE (Lower is Better)", r"MAE vs. Cache Ratio ($M=32$ KB, $z=1.2$)"),
        (ax2, "recall_k64", "Top-64 Recall (Higher is Better)", r"Top-64 Recall vs. Cache Ratio ($M=32$ KB, $z=1.2$)"),
    ]:
        ax.axhline(cs_base[metric], color=COLORS["cs"], ls="--", lw=2.0, label="Pure Count-Sketch (0%)")
        for alg, mk in [("hot_cs", "s"), ("fhot_cs", "^"), ("tfhot_cs", "D")]:
            s = agg[agg["alg"] == alg].sort_values("cache_ratio")
            xs = np.concatenate([[0.0], s["cache_ratio"].values * 100.0])
            ys = np.concatenate([[cs_base[metric]], s[metric].values])
            ax.plot(xs, ys, marker=mk, lw=2.2, color=COLORS[alg], label=LABELS[alg])
        ax.set_xlabel("Hot-Cache Memory Allocation (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8.4)

    # Panel 3: t-sensitivity on MAWI 5-Tuple (RMSE & Recall)
    ts = sorted(tagg["t"].unique())
    x = np.arange(len(ts))
    w = 0.34
    cs_rmse = [tagg[(tagg["t"] == tv) & (tagg["alg"] == "cs")]["all_rmse"].values[0] for tv in ts]
    tf_rmse = [tagg[(tagg["t"] == tv) & (tagg["alg"] == "tfhot_cs")]["all_rmse"].values[0] for tv in ts]
    b1 = ax3.bar(x - w / 2, cs_rmse, w, color=COLORS["cs"], label="Pure CS RMSE")
    b2 = ax3.bar(x + w / 2, tf_rmse, w, color=COLORS["tfhot_cs"], label="TFHot-CS RMSE")
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"t = {tv}" for tv in ts])
    ax3.set_ylabel("MAWI 5-Tuple All-Flow RMSE")
    ax3.set_title(r"Hash Row Count $t$ Sensitivity ($M=32$ KB, $\alpha=20\%$)")
    ax3.set_ylim(0, max(cs_rmse) * 1.22)
    for bar, tv, alg in [(b1, ts, "cs"), (b2, ts, "tfhot_cs")]:
        for rect, t_val in zip(bar, tv):
            rec = tagg[(tagg["t"] == t_val) & (tagg["alg"] == alg)]["recall_k64"].values[0]
            ax3.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 5.0,
                     f"R={rec:.2f}", ha="center", va="bottom", fontsize=8.2)
    ax3.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig("figures/fig3_cache_ratio_and_t_ablation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_golden_intersection_and_rho() -> None:
    df3 = pd.read_csv("results/exp3_golden_intersection.csv")
    agg3 = df3[(df3["mem_bytes_budget"] == 32768) & ((df3["alg"] == "cs") | (df3["cache_ratio"] == 0.15))]
    agg3 = agg3.groupby(["z", "alg"], as_index=False).mean(numeric_only=True)

    df_tf = pd.read_csv("results/exp_tfhot_ablation1.csv")
    agg_tf = df_tf[df_tf["exp"] == "ablation1_zipf"].groupby(["z", "alg"], as_index=False).mean(numeric_only=True)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.8, 4.9))

    for ax, metric, ylabel, title in [
        (ax1, "all_mae", "All-Item MAE (Lower is Better)", r"MAE vs. Skewness $z$ ($M=32$ KB, $\alpha=15\%$)"),
        (ax2, "all_rmse", "All-Item RMSE (Lower is Better)", r"RMSE vs. Skewness $z$ ($M=32$ KB, $\alpha=15\%$)"),
    ]:
        s_cs = agg3[agg3["alg"] == "cs"].sort_values("z")
        s_hot = agg3[agg3["alg"] == "hot_cs"].sort_values("z")
        s_fh = agg3[agg3["alg"] == "fhot_cs"].sort_values("z")
        s_tf = agg_tf[agg_tf["alg"] == "tfhot_cs"].sort_values("z")

        ax.plot(s_cs["z"], s_cs[metric], marker="o", lw=2.1, color=COLORS["cs"], label=LABELS["cs"])
        ax.plot(s_hot["z"], s_hot[metric], marker="s", lw=1.9, ls="-.", color=COLORS["hot_cs"], label=LABELS["hot_cs"])
        ax.plot(s_fh["z"], s_fh[metric], marker="^", lw=2.1, color=COLORS["fhot_cs"], label=LABELS["fhot_cs"])
        ax.plot(s_tf["z"], s_tf[metric], marker="D", lw=2.3, color=COLORS["tfhot_cs"], label=LABELS["tfhot_cs"])

        c_tf = find_crossing_z(s_cs["z"].values, s_cs[metric].values, s_tf[metric].values)
        if c_tf is not None:
            z_star, y_star = c_tf
            ax.axvline(z_star, color=COLORS["tfhot_cs"], ls="--", lw=1.3, alpha=0.8)
            ax.scatter([z_star], [y_star], color=COLORS["tfhot_cs"], s=70, zorder=5)
            ax.annotate(
                f"TFHot-CS $z^* \\approx {z_star:.2f}$",
                xy=(z_star, y_star),
                xytext=(0.22, y_star * 1.32),
                arrowprops=dict(arrowstyle="->", color=COLORS["tfhot_cs"], lw=1.3),
                fontsize=8.8, fontweight="bold", color=COLORS["tfhot_cs"],
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=COLORS["tfhot_cs"], alpha=0.95),
            )
        ax.set_xlabel("Zipfian Skewness Parameter $z$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8.0)

    # Panel 3: Theoretical rho > alpha vs Empirical RMSE gain
    z_cs = agg_tf[agg_tf["alg"] == "cs"].sort_values("z")
    z_tf = agg_tf[agg_tf["alg"] == "tfhot_cs"].sort_values("z")
    ax3_twin = ax3.twinx()
    l1 = ax3.plot(z_tf["z"], z_tf["rho"] * 100.0, marker="D", lw=2.1, color="#9467bd",
                  label=r"Online Cache $F_2$ Share $\rho$ (%)")
    l2 = ax3.axhline(15.0, color="#9467bd", ls="--", lw=1.4, label=r"Memory Allocation $\alpha = 15\%$")
    rel_gain = (z_cs["all_rmse"].values - z_tf["all_rmse"].values) / z_cs["all_rmse"].values * 100.0
    l3 = ax3_twin.plot(z_tf["z"], rel_gain, marker="o", lw=2.2, color=COLORS["tfhot_cs"],
                       label="TFHot-CS RMSE Gain vs. CS (%)")
    ax3_twin.axhline(0.0, color="black", ls=":", lw=1.1)
    ax3.set_xlabel("Zipfian Skewness Parameter $z$")
    ax3.set_ylabel(r"Cache $F_2$ Share $\rho$ (%)", color="#9467bd")
    ax3_twin.set_ylabel("RMSE Reduction vs. Pure CS (%)", color=COLORS["tfhot_cs"])
    ax3.set_title(r"Theory Validation: $\rho > \alpha$ Predicts Gain")
    lines = l1 + [l2] + l3
    ax3.legend(lines, [l.get_label() for l in lines], loc="lower right",
               bbox_to_anchor=(0.99, 0.08), fontsize=8.0, framealpha=0.95)

    fig.tight_layout()
    fig.savefig("figures/fig4_golden_intersection_and_rho.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_mawi_comprehensive() -> None:
    df = pd.read_csv("results/supp_mawi_clean.csv")
    mawi_stats = {}
    if os.path.exists("data/mawi_stats.json"):
        with open("data/mawi_stats.json") as f:
            mawi_stats = json.load(f)
    z_mawi = mawi_stats.get("5tuple", {}).get("zipf_z_ols_top5000", 1.34)

    agg = df.groupby(["dataset", "mem_bytes_budget", "alg"], as_index=False).mean(numeric_only=True)
    agg["mem_kb"] = agg["mem_bytes_budget"] / 1024.0

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.8, 4.9))
    sub = agg[agg["dataset"] == "mawi_5tuple"]

    for alg, mk in [("cs", "o"), ("hot_cs", "s"), ("fhot_cs", "^"), ("tfhot_cs", "D"), ("sampling", "v")]:
        s = sub[sub["alg"] == alg].sort_values("mem_kb")
        if s.empty:
            continue
        ax1.plot(s["mem_kb"], s["recall_k64"], marker=mk, lw=2.2, color=COLORS[alg], label=LABELS[alg])
        if alg != "sampling":
            ax2.plot(s["mem_kb"], s["all_rmse"], marker=mk, lw=2.2, color=COLORS[alg], label=LABELS[alg])

    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Memory Budget (KB)")
    ax1.set_ylabel("Top-64 Recall (Higher is Better)")
    ax1.set_ylim(0.30, 1.04)
    ax1.set_title(f"MAWI 5-Tuple Top-64 Recall ($z_{{\\mathrm{{MAWI}}}} \\approx {z_mawi:.2f}$)")
    ax1.legend(loc="lower right", fontsize=8.2)

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("Memory Budget (KB)")
    ax2.set_ylabel("All-Flow RMSE (Log Scale)")
    ax2.set_title(r"MAWI 5-Tuple Flow RMSE ($M \in [16, 128]$ KB)")
    ax2.legend(loc="upper right", fontsize=8.2)

    # Panel 3: Clean sequential throughput at M=32 KB across 4 sketch architectures
    s32 = agg[agg["mem_bytes_budget"] == 32768]
    ds_list = ["mawi_5tuple", "mawi_srcip"]
    ds_lbls = ["MAWI 5-Tuple", "MAWI Src-IP"]
    algs = ["cs", "hot_cs", "fhot_cs", "tfhot_cs"]
    x = np.arange(len(ds_list))
    w = 0.19
    for idx, alg in enumerate(algs):
        vals = [s32[(s32["dataset"] == d) & (s32["alg"] == alg)]["mops"].values[0] for d in ds_list]
        ax3.bar(x + (idx - 1.5) * w, vals, w, color=COLORS[alg], label=LABELS[alg])
    ax3.set_xticks(x)
    ax3.set_xticklabels(ds_lbls)
    ax3.set_ylabel("Throughput (Mops/s)")
    ax3.set_title(r"Sequential Update Throughput ($M = 32$ KB, $\alpha=20\%$)")
    ax3.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    fig.savefig("figures/fig5_mawi_comprehensive.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_cold_burst() -> None:
    df = pd.read_csv("results/exp_tfhot_cold_burst.csv")
    agg = df.groupby(["alg", "c_noise"], as_index=False).mean(numeric_only=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))
    tf = agg[agg["alg"] == "tfhot_cs"].sort_values("c_noise")
    fh = agg[agg["alg"] == "fhot_cs"].iloc[0]
    cs = agg[agg["alg"] == "cs"].iloc[0]

    ax1.plot(tf["c_noise"], tf["evictions"], marker="D", lw=2.3, color=COLORS["tfhot_cs"],
             label=r"TFHot-CS ($c \cdot \min(|v|, \hat{\sigma})$)")
    ax1.axhline(fh["evictions"], color=COLORS["fhot_cs"], ls="--", lw=1.8,
                label=f"fhot_cs (No Noise Gate: {int(round(fh['evictions'])):,})")
    ax1.set_xlabel(r"Noise Hysteresis Coefficient $c$")
    ax1.set_ylabel("Cache Evictions (Churn)")
    ax1.set_title(r"Cold-Burst Churn Suppression ($2\times 10^5$ Cold Keys Injected)")
    ax1.legend()

    ax2.plot(tf["c_noise"], tf["all_rmse"], marker="D", lw=2.3, color=COLORS["tfhot_cs"],
             label="TFHot-CS All-Item RMSE")
    ax2.axhline(fh["all_rmse"], color=COLORS["fhot_cs"], ls="--", lw=1.8,
                label=f"fhot_cs RMSE ({fh['all_rmse']:.2f})")
    ax2.axhline(cs["all_rmse"], color=COLORS["cs"], ls=":", lw=1.8,
                label=f"Pure CS RMSE ({cs['all_rmse']:.2f})")
    ax2.set_xlabel(r"Noise Hysteresis Coefficient $c$")
    ax2.set_ylabel("All-Item RMSE (Lower is Better)")
    ax2.set_title("Estimation Accuracy Under Adversarial Cold-Burst")
    ax2.legend()

    fig.tight_layout()
    fig.savefig("figures/fig6_cold_burst_resilience.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_turnstile_and_maxchange() -> None:
    tdf = pd.read_csv("results/exp_tfhot_turnstile.csv").groupby(["mem_bytes_budget", "alg"], as_index=False).mean(numeric_only=True)
    m5 = pd.read_csv("results/exp_tfhot_maxchange.csv").groupby(["mem_bytes_budget", "alg"], as_index=False).mean(numeric_only=True)
    ms = pd.read_csv("results/supp_maxchange_srcip.csv").groupby(["mem_bytes_budget", "alg"], as_index=False).mean(numeric_only=True)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.8, 4.9))

    tdf["mem_kb"] = tdf["mem_bytes_budget"] / 1024.0
    for alg, lbl, col, mk in [
        ("cs", "Pure Count-Sketch", COLORS["cs"], "o"),
        ("tfhot_cs", "TFHot-CS (Signed Write-Back)", COLORS["tfhot_cs"], "D"),
    ]:
        s = tdf[tdf["alg"] == alg].sort_values("mem_kb")
        ax1.plot(s["mem_kb"], s["recall_k64"], marker=mk, lw=2.2, color=col, label=lbl)
    ax1.set_xscale("log", base=2)
    ax1.set_ylim(0.60, 1.03)
    ax1.set_xlabel("Memory Budget (KB)")
    ax1.set_ylabel(r"Top-64 $|n_q|$ Recall")
    ax1.set_title("Turnstile Stream (+/- & Ephemeral HH)")
    ax1.legend(loc="lower right")

    for ax, mdf, title in [
        (ax2, m5, "MAWI 5-Tuple Max-Change (1-Pass vs 2-Pass)"),
        (ax3, ms, "MAWI Src-IP Max-Change (1-Pass vs 2-Pass)"),
    ]:
        mdf["mem_kb"] = mdf["mem_bytes_budget"] / 1024.0
        s_sd = mdf[mdf["alg"] == "tfhot_sparse_dense"].sort_values("mem_kb")
        s_cs = mdf[mdf["alg"] == "cs"].sort_values("mem_kb")
        s_fl = mdf[mdf["alg"] == "tfhot_flushed"].sort_values("mem_kb")

        ax.plot(s_sd["mem_kb"], s_sd["recall_k64"], marker="D", ls="-", lw=2.3,
                color=COLORS["tfhot_sparse_dense"], label="TFHot-CS Sparse-Dense (1-Pass SDN)")
        ax.plot(s_cs["mem_kb"], s_cs["recall_k64"], marker="o", ls="-", lw=2.1,
                color=COLORS["cs"], label="Pure CS (1-Pass Heap Union)")
        ax.plot(s_cs["mem_kb"], s_cs["pass2_recall_k64"], marker="o", ls=":", lw=1.8,
                color="#5da5da", label="Pure CS (2-Pass Replay)")
        ax.plot(s_fl["mem_kb"], s_fl["pass2_recall_k64"], marker="s", ls="--", lw=1.8,
                color=COLORS["tfhot_flushed"], label="TFHot-CS Naive Flush (2-Pass)")

        ax.set_xscale("log", base=2)
        ax.set_ylim(0.15, 1.04)
        ax.set_xlabel("Memory Budget Per Window (KB)")
        ax.set_ylabel("Top-64 Heavy Changers Recall")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=7.9)

    fig.tight_layout()
    fig.savefig("figures/fig7_turnstile_and_maxchange.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs("figures", exist_ok=True)
    # Remove stale legacy figures from earlier iteration
    for old_name in [
        "fig3_cache_ratio_tradeoff.png",
        "fig4_golden_intersection.png",
        "fig5_throughput_and_mawi.png",
        "fig6_tfhot_ablation_and_rho.png",
        "fig7_tfhot_cold_burst.png",
        "fig8_turnstile_maxchange.png",
    ]:
        p = os.path.join("figures", old_name)
        if os.path.exists(p):
            os.remove(p)

    plot_fig1_table1()
    plot_fig2_l2_bound()
    plot_fig3_cache_ratio_and_t()
    plot_fig4_golden_intersection_and_rho()
    plot_fig5_mawi_comprehensive()
    plot_fig6_cold_burst()
    plot_fig7_turnstile_and_maxchange()
    print("Generated unified 7-figure suite in figures/")


if __name__ == "__main__":
    main()
