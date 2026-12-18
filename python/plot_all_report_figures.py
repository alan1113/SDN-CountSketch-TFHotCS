#!/usr/bin/env python3
"""
Generate a unified, consistent 7-figure suite (300 DPI) with ±1σ error bands/bars
across 5 random seeds for 實驗報告.md.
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


def agg_mean_std(df: pd.DataFrame, group_cols):
    g = df.groupby(group_cols, as_index=False)
    m = g.mean(numeric_only=True)
    s = g.std(ddof=1, numeric_only=True).fillna(0.0)
    std_cols = {f"{col}_std": s[col].values for col in s.columns if col not in group_cols}
    return pd.concat([m, pd.DataFrame(std_cols, index=m.index)], axis=1)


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
    agg = agg_mean_std(df, ["z", "mem_bytes_budget", "alg"])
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
            y = s["recall_k64"].values
            e = s["recall_k64_std"].values
            ax.plot(s["mem_kb"], y, marker=marker, lw=2.2,
                    color=COLORS[alg], label=LABELS[alg])
            ax.fill_between(s["mem_kb"], np.clip(y - e, 0.0, 1.0), np.clip(y + e, 0.0, 1.0),
                            color=COLORS[alg], alpha=0.15)
        ax.set_xscale("log", base=2)
        ax.set_title(title)
        ax.set_xlabel("Memory Budget (KB)")
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel(r"Top-64 Recall (mean $\pm 1\sigma$, $n=5$)")
    axes[-1].legend(loc="lower right")
    fig.suptitle(r"ICALP 2002 Table 1 Reproduction: Count-Sketch vs. Concise Sampling ($N=2\times 10^6, m=10^5$, 5 seeds)", y=1.02)
    fig.tight_layout()
    fig.savefig("figures/fig1_table1_reproduction.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_l2_bound() -> None:
    df = pd.read_csv("results/exp1_table1.csv")
    cs = agg_mean_std(df[df["alg"] == "cs"], ["z", "mem_bytes_budget"])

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
        ratio = (s["topk_mae_k64"] / s["gamma_k64"]).values
        ratio_std = (s["topk_mae_k64_std"] / s["gamma_k64"]).values
        line, = ax2.plot(s["z"], ratio, marker="o", lw=2.0, label=f"M = {mem // 1024} KB")
        ax2.fill_between(s["z"], np.maximum(0.0, ratio - ratio_std), ratio + ratio_std,
                         color=line.get_color(), alpha=0.14)
    ax2.axhline(8.0, color="r", ls="--", lw=1.5, label=r"Lemma 4 worst-case $8\gamma$")
    ax2.set_xlabel("Zipfian Skewness $z$")
    ax2.set_ylabel(r"Normalized Top-64 MAE / $\gamma$ ($\pm 1\sigma$)")
    ax2.set_title("Normalized Top-64 Error Strictly Within Lemma 4 Bound")
    ax2.legend()
    fig.tight_layout()
    fig.savefig("figures/fig2_l2_bound_validation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_cache_ratio_and_t() -> None:
    df = pd.read_csv("results/supp_exp2_cache_ratio_tfhot.csv")
    agg = agg_mean_std(df, ["cache_ratio", "alg"])
    cs_base = agg[agg["alg"] == "cs"].iloc[0]

    tdf = pd.read_csv("results/supp_t_sensitivity.csv")
    tagg = agg_mean_std(tdf, ["t", "alg"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 4.9))

    for ax, metric, ylabel, title in [
        (ax1, "all_mae", r"All-Item MAE ($\pm 1\sigma$, Lower is Better)", r"MAE vs. Cache Ratio ($M=32$ KB, $z=1.2$)"),
        (ax2, "recall_k64", r"Top-64 Recall ($\pm 1\sigma$, Higher is Better)", r"Top-64 Recall vs. Cache Ratio ($M=32$ KB, $z=1.2$)"),
    ]:
        bm, bs = cs_base[metric], cs_base[f"{metric}_std"]
        ax.axhline(bm, color=COLORS["cs"], ls="--", lw=2.0, label="Pure Count-Sketch (0%)")
        ax.axhspan(bm - bs, bm + bs, color=COLORS["cs"], alpha=0.08)
        for alg, mk in [("hot_cs", "s"), ("fhot_cs", "^"), ("tfhot_cs", "D")]:
            s = agg[agg["alg"] == alg].sort_values("cache_ratio")
            xs = np.concatenate([[0.0], s["cache_ratio"].values * 100.0])
            ys = np.concatenate([[bm], s[metric].values])
            es = np.concatenate([[bs], s[f"{metric}_std"].values])
            ax.plot(xs, ys, marker=mk, lw=2.2, color=COLORS[alg], label=LABELS[alg])
            lo, hi = ys - es, ys + es
            if metric == "recall_k64":
                lo, hi = np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)
            ax.fill_between(xs, lo, hi, color=COLORS[alg], alpha=0.14)
        ax.set_xlabel("Hot-Cache Memory Allocation (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="best", fontsize=8.4)

    # Panel 3: t-sensitivity on MAWI 5-Tuple (RMSE ± 1σ & Recall)
    ts = sorted(tagg["t"].unique())
    x = np.arange(len(ts))
    w = 0.34
    cs_rmse = [tagg[(tagg["t"] == tv) & (tagg["alg"] == "cs")]["all_rmse"].values[0] for tv in ts]
    cs_err = [tagg[(tagg["t"] == tv) & (tagg["alg"] == "cs")]["all_rmse_std"].values[0] for tv in ts]
    tf_rmse = [tagg[(tagg["t"] == tv) & (tagg["alg"] == "tfhot_cs")]["all_rmse"].values[0] for tv in ts]
    tf_err = [tagg[(tagg["t"] == tv) & (tagg["alg"] == "tfhot_cs")]["all_rmse_std"].values[0] for tv in ts]
    b1 = ax3.bar(x - w / 2, cs_rmse, w, yerr=cs_err, capsize=3, color=COLORS["cs"], label="Pure CS RMSE")
    b2 = ax3.bar(x + w / 2, tf_rmse, w, yerr=tf_err, capsize=3, color=COLORS["tfhot_cs"], label="TFHot-CS RMSE")
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"t = {tv}" for tv in ts])
    ax3.set_ylabel(r"MAWI 5-Tuple All-Flow RMSE ($\pm 1\sigma$)")
    ax3.set_title(r"Hash Row Count $t$ Sensitivity ($M=32$ KB, $\alpha=20\%$)")
    ax3.set_ylim(0, max(m + e for m, e in zip(cs_rmse, cs_err)) * 1.22)
    for bar, errs, tv, alg in [(b1, cs_err, ts, "cs"), (b2, tf_err, ts, "tfhot_cs")]:
        for rect, err_v, t_val in zip(bar, errs, tv):
            rec = tagg[(tagg["t"] == t_val) & (tagg["alg"] == alg)]["recall_k64"].values[0]
            ax3.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + err_v + 6.0,
                     f"R={rec:.2f}", ha="center", va="bottom", fontsize=8.2)
    ax3.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig("figures/fig3_cache_ratio_and_t_ablation.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_golden_intersection_and_rho() -> None:
    df3 = pd.read_csv("results/exp3_golden_intersection.csv")
    sub3 = df3[(df3["mem_bytes_budget"] == 32768) & ((df3["alg"] == "cs") | (df3["cache_ratio"] == 0.15))]
    agg3 = agg_mean_std(sub3, ["z", "alg"])

    df_tf = pd.read_csv("results/exp_tfhot_ablation1.csv")
    abz = df_tf[df_tf["exp"] == "ablation1_zipf"]
    agg_tf = agg_mean_std(abz, ["z", "alg"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.8, 4.9))

    for ax, metric, ylabel, title in [
        (ax1, "all_mae", r"All-Item MAE ($\pm 1\sigma$, Lower is Better)", r"MAE vs. Skewness $z$ ($M=32$ KB, $\alpha=15\%$)"),
        (ax2, "all_rmse", r"All-Item RMSE ($\pm 1\sigma$, Lower is Better)", r"RMSE vs. Skewness $z$ ($M=32$ KB, $\alpha=15\%$)"),
    ]:
        s_cs = agg3[agg3["alg"] == "cs"].sort_values("z")
        s_hot = agg3[agg3["alg"] == "hot_cs"].sort_values("z")
        s_fh = agg3[agg3["alg"] == "fhot_cs"].sort_values("z")
        s_tf = agg_tf[agg_tf["alg"] == "tfhot_cs"].sort_values("z")

        for s_df, alg, mk, ls, lw in [
            (s_cs, "cs", "o", "-", 2.1),
            (s_hot, "hot_cs", "s", "-.", 1.9),
            (s_fh, "fhot_cs", "^", "-", 2.1),
            (s_tf, "tfhot_cs", "D", "-", 2.3),
        ]:
            y = s_df[metric].values
            e = s_df[f"{metric}_std"].values
            ax.plot(s_df["z"], y, marker=mk, ls=ls, lw=lw, color=COLORS[alg], label=LABELS[alg])
            ax.fill_between(s_df["z"], y - e, y + e, color=COLORS[alg], alpha=0.13)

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

    # Panel 3: Theoretical rho_true > alpha_eff vs Empirical RMSE gain (±1σ)
    z_cs_raw = abz[abz["alg"] == "cs"][["z", "seed", "all_rmse"]].rename(columns={"all_rmse": "cs_rmse"})
    z_tf_raw = abz[abz["alg"] == "tfhot_cs"][["z", "seed", "all_rmse"]].rename(columns={"all_rmse": "tf_rmse"})
    merged = pd.merge(z_cs_raw, z_tf_raw, on=["z", "seed"])
    merged["gain_pct"] = (merged["cs_rmse"] - merged["tf_rmse"]) / merged["cs_rmse"] * 100.0
    gain_stats = agg_mean_std(merged, ["z"]).sort_values("z")

    z_tf = agg_tf[agg_tf["alg"] == "tfhot_cs"].sort_values("z")
    ax3_twin = ax3.twinx()
    y_tr = z_tf["true_rho"].values * 100.0
    e_tr = z_tf["true_rho_std"].values * 100.0
    l1 = ax3.plot(z_tf["z"], y_tr, marker="D", lw=2.2, color="#9467bd",
                  label=r"True Cache $F_2$ Share $\rho_{\mathrm{true}}$ (%)")
    ax3.fill_between(z_tf["z"], np.clip(y_tr - e_tr, 0, 100), np.clip(y_tr + e_tr, 0, 100),
                     color="#9467bd", alpha=0.14)
    l1b = ax3.plot(z_tf["z"], z_tf["rho"] * 100.0, ls=":", lw=2.0, color="#5b2c6f",
                   label=r"Online Est. $\hat{\rho}$ (%)")
    l2 = ax3.axhline(5.69, color="#9467bd", ls="--", lw=1.4,
                     label=r"Net Cost $\alpha_{\mathrm{eff}} = 5.69\%$")
    l2b = ax3.axhline(15.0, color="#9467bd", ls="-.", lw=1.0, alpha=0.55,
                      label=r"Nominal $\alpha = 15\%$")

    gm = gain_stats["gain_pct"].values
    ge = gain_stats["gain_pct_std"].values
    l3 = ax3_twin.plot(gain_stats["z"], gm, marker="o", lw=2.2, color=COLORS["tfhot_cs"],
                       label=r"TFHot-CS RMSE Gain vs. CS (% $\pm 1\sigma$)")
    ax3_twin.fill_between(gain_stats["z"], gm - ge, gm + ge, color=COLORS["tfhot_cs"], alpha=0.14)
    ax3_twin.axhline(0.0, color="black", ls=":", lw=1.1)
    ax3.set_xlabel("Zipfian Skewness Parameter $z$")
    ax3.set_ylabel(r"Cache $F_2$ Share $\rho$ (%)", color="#9467bd")
    ax3_twin.set_ylabel("RMSE Reduction vs. Pure CS (%)", color=COLORS["tfhot_cs"])
    ax3.set_title(r"Theory Validation: $\rho_{\mathrm{true}} > \alpha_{\mathrm{eff}}$ Predicts Gain")
    lines = l1 + l1b + [l2, l2b] + l3
    ax3.legend(lines, [l.get_label() for l in lines], loc="lower right",
               bbox_to_anchor=(0.99, 0.06), fontsize=7.3, framealpha=0.95)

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

    agg = agg_mean_std(df, ["dataset", "mem_bytes_budget", "alg"])
    agg["mem_kb"] = agg["mem_bytes_budget"] / 1024.0

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.8, 4.9))
    sub = agg[agg["dataset"] == "mawi_5tuple"]

    for alg, mk in [("cs", "o"), ("hot_cs", "s"), ("fhot_cs", "^"), ("tfhot_cs", "D"), ("sampling", "v")]:
        s = sub[sub["alg"] == alg].sort_values("mem_kb")
        if s.empty:
            continue
        yr, er = s["recall_k64"].values, s["recall_k64_std"].values
        ax1.plot(s["mem_kb"], yr, marker=mk, lw=2.2, color=COLORS[alg], label=LABELS[alg])
        ax1.fill_between(s["mem_kb"], np.clip(yr - er, 0, 1), np.clip(yr + er, 0, 1),
                         color=COLORS[alg], alpha=0.14)
        if alg != "sampling":
            ym, em = s["all_rmse"].values, s["all_rmse_std"].values
            ax2.plot(s["mem_kb"], ym, marker=mk, lw=2.2, color=COLORS[alg], label=LABELS[alg])
            ax2.fill_between(s["mem_kb"], np.maximum(1.0, ym - em), ym + em,
                             color=COLORS[alg], alpha=0.14)

    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Memory Budget (KB)")
    ax1.set_ylabel(r"Top-64 Recall ($\pm 1\sigma$, Higher is Better)")
    ax1.set_ylim(0.30, 1.04)
    ax1.set_title(f"MAWI 5-Tuple Top-64 Recall ($z_{{\\mathrm{{MAWI}}}} \\approx {z_mawi:.2f}$)")
    ax1.legend(loc="lower right", fontsize=8.2)

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xlabel("Memory Budget (KB)")
    ax2.set_ylabel(r"All-Flow RMSE ($\pm 1\sigma$, Log Scale)")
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
        errs = [s32[(s32["dataset"] == d) & (s32["alg"] == alg)]["mops_std"].values[0] for d in ds_list]
        ax3.bar(x + (idx - 1.5) * w, vals, w, yerr=errs, capsize=3, color=COLORS[alg], label=LABELS[alg])
    ax3.set_xticks(x)
    ax3.set_xticklabels(ds_lbls)
    ax3.set_ylabel(r"Throughput (Mops/s $\pm 1\sigma$)")
    ax3.set_title(r"Sequential Update Throughput ($M = 32$ KB, $\alpha=20\%$)")
    ax3.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    fig.savefig("figures/fig5_mawi_comprehensive.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_cold_burst() -> None:
    df = pd.read_csv("results/exp_tfhot_cold_burst.csv")
    agg = agg_mean_std(df, ["alg", "c_noise"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))
    tf = agg[agg["alg"] == "tfhot_cs"].sort_values("c_noise")
    fh = agg[agg["alg"] == "fhot_cs"].iloc[0]
    cs = agg[agg["alg"] == "cs"].iloc[0]

    ye, ee = tf["evictions"].values, tf["evictions_std"].values
    ax1.plot(tf["c_noise"], ye, marker="D", lw=2.3, color=COLORS["tfhot_cs"],
             label=r"TFHot-CS ($c \cdot \min(|v|, \hat{\sigma})$)")
    ax1.fill_between(tf["c_noise"], np.maximum(0.0, ye - ee), ye + ee, color=COLORS["tfhot_cs"], alpha=0.15)
    ax1.axhline(fh["evictions"], color=COLORS["fhot_cs"], ls="--", lw=1.8,
                label=f"fhot_cs (No Noise Gate: {fh['evictions']:.1f} ± {fh['evictions_std']:.1f})")
    ax1.axhspan(fh["evictions"] - fh["evictions_std"], fh["evictions"] + fh["evictions_std"],
                color=COLORS["fhot_cs"], alpha=0.08)
    ax1.set_xlabel(r"Noise Hysteresis Coefficient $c$")
    ax1.set_ylabel(r"Cache Evictions (Churn $\pm 1\sigma$)")
    ax1.set_title(r"Cold-Burst Churn Suppression ($2\times 10^5$ Cold Keys Injected)")
    ax1.legend()

    yr, er = tf["all_rmse"].values, tf["all_rmse_std"].values
    ax2.plot(tf["c_noise"], yr, marker="D", lw=2.3, color=COLORS["tfhot_cs"],
             label="TFHot-CS All-Item RMSE")
    ax2.fill_between(tf["c_noise"], yr - er, yr + er, color=COLORS["tfhot_cs"], alpha=0.15)
    ax2.axhline(fh["all_rmse"], color=COLORS["fhot_cs"], ls="--", lw=1.8,
                label=f"fhot_cs RMSE ({fh['all_rmse']:.2f} ± {fh['all_rmse_std']:.2f})")
    ax2.axhspan(fh["all_rmse"] - fh["all_rmse_std"], fh["all_rmse"] + fh["all_rmse_std"],
                color=COLORS["fhot_cs"], alpha=0.08)
    ax2.axhline(cs["all_rmse"], color=COLORS["cs"], ls=":", lw=1.8,
                label=f"Pure CS RMSE ({cs['all_rmse']:.2f} ± {cs['all_rmse_std']:.2f})")
    ax2.axhspan(cs["all_rmse"] - cs["all_rmse_std"], cs["all_rmse"] + cs["all_rmse_std"],
                color=COLORS["cs"], alpha=0.08)
    ax2.set_xlabel(r"Noise Hysteresis Coefficient $c$")
    ax2.set_ylabel(r"All-Item RMSE ($\pm 1\sigma$, Lower is Better)")
    ax2.set_title("Estimation Accuracy Under Adversarial Cold-Burst")
    ax2.legend()

    fig.tight_layout()
    fig.savefig("figures/fig6_cold_burst_resilience.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_turnstile_and_maxchange() -> None:
    tdf = agg_mean_std(pd.read_csv("results/exp_tfhot_turnstile.csv"), ["mem_bytes_budget", "alg"])
    m5 = agg_mean_std(pd.read_csv("results/exp_tfhot_maxchange.csv"), ["mem_bytes_budget", "alg"])
    ms = agg_mean_std(pd.read_csv("results/supp_maxchange_srcip.csv"), ["mem_bytes_budget", "alg"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.8, 4.9))

    tdf["mem_kb"] = tdf["mem_bytes_budget"] / 1024.0
    for alg, lbl, col, mk in [
        ("cs", "Pure Count-Sketch", COLORS["cs"], "o"),
        ("tfhot_cs", "TFHot-CS (Signed Write-Back)", COLORS["tfhot_cs"], "D"),
    ]:
        s = tdf[tdf["alg"] == alg].sort_values("mem_kb")
        y, e = s["recall_k64"].values, s["recall_k64_std"].values
        ax1.plot(s["mem_kb"], y, marker=mk, lw=2.2, color=col, label=lbl)
        ax1.fill_between(s["mem_kb"], np.clip(y - e, 0, 1), np.clip(y + e, 0, 1), color=col, alpha=0.14)
    ax1.set_xscale("log", base=2)
    ax1.set_ylim(0.60, 1.03)
    ax1.set_xlabel("Memory Budget (KB)")
    ax1.set_ylabel(r"Top-64 $|n_q|$ Recall ($\pm 1\sigma$)")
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

        for s_df, col_name, col, ls, mk, lw, lbl in [
            (s_sd, "recall_k64", COLORS["tfhot_sparse_dense"], "-", "D", 2.3, "TFHot-CS Sparse-Dense (1-Pass SDN)"),
            (s_cs, "recall_k64", COLORS["cs"], "-", "o", 2.1, "Pure CS (1-Pass Heap Union)"),
            (s_cs, "pass2_recall_k64", "#5da5da", ":", "o", 1.8, "Pure CS (2-Pass Replay)"),
            (s_fl, "pass2_recall_k64", COLORS["tfhot_flushed"], "--", "s", 1.8, "TFHot-CS Naive Flush (2-Pass)"),
        ]:
            y = s_df[col_name].values
            e = s_df[f"{col_name}_std"].values
            ax.plot(s_df["mem_kb"], y, marker=mk, ls=ls, lw=lw, color=col, label=lbl)
            ax.fill_between(s_df["mem_kb"], np.clip(y - e, 0, 1), np.clip(y + e, 0, 1), color=col, alpha=0.12)

        ax.set_xscale("log", base=2)
        ax.set_ylim(0.15, 1.04)
        ax.set_xlabel("Memory Budget Per Window (KB)")
        ax.set_ylabel(r"Top-64 Heavy Changers Recall ($\pm 1\sigma$)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=7.9)

    fig.tight_layout()
    fig.savefig("figures/fig7_turnstile_and_maxchange.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs("figures", exist_ok=True)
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
    print("Generated unified 7-figure suite with ±1σ error bands/bars in figures/")


if __name__ == "__main__":
    main()
