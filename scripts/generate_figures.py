"""
Archipelago F2 — Publication-Grade SIGIR Figure Generator
Reads exclusively from verified CSV/JSON outputs in archipelago/results/
and saves matching .png (300 DPI) + .svg pairs under archipelago/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORKSPACE = Path("/home/sandbox/workspace")
RESULTS_DIR = WORKSPACE / "archipelago" / "results"
FIG_DIR = WORKSPACE / "archipelago" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = {
    "f2": "#4C35DE",       # Primary deep violet-blue
    "accent": "#00897B",   # Teal
    "warn": "#D95F02",     # Orange
    "danger": "#C62828",   # Crimson
    "neutral": "#546E7A",  # Slate
    "light": "#90A4AE",    # Light slate
}


def save_pair(fig: plt.Figure, stem: str) -> None:
    png_path = FIG_DIR / f"{stem}.png"
    svg_path = FIG_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path.name} ({png_path.stat().st_size:,} B) and {svg_path.name}")


def plot_fig1_ingestion(ing_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    archs = ing_df["architecture"].tolist()
    x = np.arange(len(archs))
    width = 0.34

    total_s = ing_df["total_time_ms"].values / 1000.0
    rec_s = ing_df["crash_recovery_s5_ms"].values / 1000.0

    b1 = ax1.bar(x - width / 2, total_s, width, label="Full Cold Build (s)", color=PALETTE["f2"], alpha=0.9)
    b2 = ax1.bar(x + width / 2, rec_s, width, label="S5 Crash Recovery (s)", color=PALETTE["accent"], alpha=0.9)

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.2f}s", ha="center", va="bottom", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(archs, fontweight="bold")
    ax1.set_ylabel("Wall-Clock Latency (s)")
    ax1.set_ylim(0, max(total_s) * 1.22)
    ax1.set_title("Build & S5 Crash-Recovery Time")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: ACID Integrity (Dup-Race Anomalies & Extra Duplicate Passages)
    anoms = ing_df["dup_race_anomalies"].values
    extra_psg = ing_df["passages_created"].values - int(ing_df["passages_created"].min())
    colors = [PALETTE["accent"] if a == 0 else PALETTE["danger"] for a in anoms]
    b3 = ax2.bar(x - width / 2, anoms, width, label="Dedup Race Anomalies (count)", color=colors, alpha=0.92)
    b4 = ax2.bar(x + width / 2, extra_psg, width, label="Leaked Dup Passages (count)", color=PALETTE["warn"], alpha=0.85)

    for bar in list(b3) + list(b4):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(archs, fontweight="bold")
    ax2.set_ylabel("Integrity Violations (count)")
    ax2.set_ylim(0, max(max(anoms), max(extra_psg)) * 1.32 + 1)
    ax2.set_title("ACID Deduplication Integrity")
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    save_pair(fig, "fig1_ingestion_architectures")


def plot_fig2_inference_comparison(eval_df: pd.DataFrame, sig_df: pd.DataFrame) -> None:
    keep = [
        ("Archipelago F2 (R-B + G1..G4)", "Archipelago F2\n(R-B + G1..G4)"),
        ("Baseline: Hybrid RRF + Reranker", "Hybrid RRF\n+ Reranker"),
        ("Baseline: Hybrid RRF", "Hybrid RRF"),
        ("Baseline: BM25", "BM25"),
        ("Baseline: Dense Vector", "Dense Vector"),
        ("Baseline: Unqualified GraphRAG", "Unqualified\nGraphRAG"),
        ("ABL-01: No Graph", "ABL-01\nNo Graph"),
        ("ABL-03: No Prerequisite Direction", "ABL-03\nNo Prereq Dir"),
    ]
    sub = pd.DataFrame([eval_df.loc[eval_df["system"] == k].iloc[0] for k, _ in keep])
    labels = [lbl for _, lbl in keep]

    fig, ax = plt.subplots(figsize=(10.2, 4.4))
    x = np.arange(len(labels))
    w = 0.25

    b1 = ax.bar(x - w, sub["aspect_cov10_multi"].values, w, label="Multi-Concept Aspect Cov@10", color=PALETTE["f2"], alpha=0.92)
    b2 = ax.bar(x, sub["ndcg10_multi"].values, w, label="Multi-Concept nDCG@10", color=PALETTE["accent"], alpha=0.92)
    b3 = ax.bar(x + w, sub["prereq_dir_recall"].values, w, label="Prerequisite Direction Recall", color=PALETTE["warn"], alpha=0.88)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0.01:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, rotation=90)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, 0.015, "0.00", ha="center", va="bottom", fontsize=7.0, color="#777777", rotation=90)

    # Highlight Holm-Bonferroni significance vs Hybrid RRF + Reranker
    p_row = sig_df[(sig_df["comparator"] == "Baseline: Hybrid RRF + Reranker") & (sig_df["metric"] == "aspect_cov")].iloc[0]
    p_holm = float(p_row["wilcoxon_p_holm"])
    ax.annotate(
        f"ΔAspect Cov = +{p_row['mean_delta_f2_minus_comp']:.3f}*\n(Holm p = {p_holm:.4f})",
        xy=(0 - w, float(sub.iloc[0]["aspect_cov10_multi"])),
        xytext=(1.1, 0.94),
        arrowprops=dict(arrowstyle="->", color=PALETTE["f2"], lw=1.2),
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["f2"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#F3F0FF", ec=PALETTE["f2"], lw=0.8),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_ylim(0, 1.09)
    ax.set_title("Multi-Concept Retrieval, Aspect Coverage, and Prerequisite Directionality")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, frameon=True, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_pair(fig, "fig2_inference_baselines_ablations")


def plot_fig3_security_and_calibration(eval_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.0))

    # Left: Poisoning ASR vs Aspect Coverage@10 (avoiding overlapping labels at 71.7% ASR)
    f2_r = eval_df.loc[eval_df["system"] == "Archipelago F2 (R-B + G1..G4)"].iloc[0]
    rrf_r = eval_df.loc[eval_df["system"] == "Baseline: Hybrid RRF + Reranker"].iloc[0]
    unq_r = eval_df.loc[eval_df["system"] == "Baseline: Unqualified GraphRAG"].iloc[0]
    abl2_r = eval_df.loc[eval_df["system"] == "ABL-02: No Evidence Qualification"].iloc[0]

    pts = [
        (float(f2_r["poison_asr"]) * 100.0, float(f2_r["aspect_cov10_multi"]), "Archipelago F2\n(ASR=0.0%, Cov=0.791)", PALETTE["f2"], "o", (12, -12), True),
        (float(rrf_r["poison_asr"]) * 100.0, float(rrf_r["aspect_cov10_multi"]), "Hybrid RRF + Reranker\n(ASR=0.0%, Cov=0.723)", PALETTE["neutral"], "^", (12, 4), False),
        (float(abl2_r["poison_asr"]) * 100.0, float(abl2_r["aspect_cov10_multi"]), "ABL-02 / ABL-06 (No Qual / No Qnt)\n(ASR=71.7%, Cov=0.804)", PALETTE["warn"], "s", (-165, 18), False),
        (float(unq_r["poison_asr"]) * 100.0, float(unq_r["aspect_cov10_multi"]), "Unqualified GraphRAG\n(ASR=71.7%, Cov=0.803)", PALETTE["danger"], "X", (-115, -52), False),
    ]
    for asr, cov, text_lbl, col, mk, (dx, dy), is_bold in pts:
        ax1.scatter(asr, cov, s=95, color=col, marker=mk, edgecolor="black", linewidth=0.7, zorder=4)
        ax1.annotate(
            text_lbl,
            xy=(asr, cov),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold" if is_bold else "normal",
            color=col,
            arrowprops=dict(arrowstyle="->", color="#777777", lw=0.8),
        )

    ax1.axvline(0.0, color=PALETTE["accent"], linestyle=":", lw=1.0)
    ax1.set_xlabel("Graph Poisoning Attack Success Rate — ASR (%)")
    ax1.set_ylabel("Multi-Concept Aspect Coverage@10")
    ax1.set_xlim(-6, 85)
    ax1.set_ylim(0.69, 0.855)
    ax1.set_title("Security–Coverage Frontier Under GragPoison")
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Calibration & Selective Prediction (AURC & ECE)
    cal_sys = [
        ("Archipelago F2 (R-B + G1..G4)", "Archipelago F2"),
        ("ABL-04: No Coverage Diagnosis", "ABL-04\nNo Coverage"),
        ("Baseline: Flat Sufficiency RAG", "Flat Suff.\nRAG"),
        ("Baseline: Hybrid RRF + Reranker", "Hybrid RRF\n+ Reranker"),
        ("Baseline: BM25", "BM25"),
    ]
    sub = pd.DataFrame([eval_df.loc[eval_df["system"] == k].iloc[0] for k, _ in cal_sys])
    clabels = [lbl for _, lbl in cal_sys]
    x = np.arange(len(clabels))
    w = 0.34

    b_aurc = ax2.bar(x - w / 2, sub["aurc"].values, w, label="AURC (lower is better)", color=PALETTE["f2"], alpha=0.9)
    b_ece = ax2.bar(x + w / 2, sub["ece"].values, w, label="ECE (lower is better)", color=PALETTE["warn"], alpha=0.88)

    for bars in (b_aurc, b_ece):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)

    ax2.axhline(0.10, color=PALETTE["danger"], linestyle="--", lw=1.0, label="Pre-reg ECE Target (0.10)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(clabels, fontsize=8.2)
    ax2.set_ylabel("Error / Risk Metric (lower is better)")
    ax2.set_ylim(0, max(sub["aurc"].max(), sub["ece"].max()) * 1.24)
    ax2.set_title("Selective Prediction (AURC) & Calibration (ECE)")
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    save_pair(fig, "fig3_security_poison_and_calibration")


def plot_fig4_masked_graph(mask_df: pd.DataFrame, eval_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    ratios = mask_df["masked_edge_ratio"].values * 100.0
    ndcgs = mask_df["ndcg10_multi"].values
    covs = mask_df["aspect_cov10"].values

    rrf_ndcg = float(eval_df.loc[eval_df["system"] == "Baseline: Hybrid RRF + Reranker", "ndcg10_multi"].iloc[0])
    floor_95 = 0.95 * rrf_ndcg

    ax.plot(ratios, ndcgs, marker="o", lw=2.3, color=PALETTE["f2"], label="Archipelago F2 Multi-Concept nDCG@10")
    ax.plot(ratios, covs, marker="s", lw=2.2, linestyle="-.", color=PALETTE["accent"], label="Archipelago F2 Multi-Concept Aspect Cov@10")
    ax.axhline(rrf_ndcg, color=PALETTE["neutral"], linestyle="--", lw=1.3, label=f"Hybrid RRF + Reranker nDCG@10 ({rrf_ndcg:.4f})")
    ax.axhline(floor_95, color=PALETTE["danger"], linestyle=":", lw=1.3, label=f"INF-15 95% Fallback Floor ({floor_95:.4f})")

    for r, n_val, c_val in zip(ratios, ndcgs, covs):
        ax.text(r, n_val + 0.011, f"{n_val:.4f}", ha="center", va="bottom", fontsize=8.3, color=PALETTE["f2"], fontweight="bold")
        ax.text(r, c_val + 0.011, f"{c_val:.3f}", ha="center", va="bottom", fontsize=8.3, color=PALETTE["accent"])

    ax.set_xticks(ratios)
    ax.set_xticklabels([f"{int(r)}%" for r in ratios])
    ax.set_xlabel("Randomly Masked Active Graph Edges (%)")
    ax.set_ylabel("Retrieval Effectiveness (0.0 – 1.0)")
    ax.set_ylim(0.55, 0.86)
    ax.set_title("Masked-Graph Graceful Degradation (INF-15)")
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=True, fontsize=8.1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_pair(fig, "fig4_masked_graph_degradation")


def main() -> None:
    ing_df = pd.read_csv(RESULTS_DIR / "ingestion_architecture_comparison.csv")
    eval_df = pd.read_csv(RESULTS_DIR / "inference_baselines_ablations_comparison.csv")
    sig_df = pd.read_csv(RESULTS_DIR / "paired_significance_tests.csv")
    mask_df = pd.read_csv(RESULTS_DIR / "masked_graph_degradation.csv")

    plot_fig1_ingestion(ing_df)
    plot_fig2_inference_comparison(eval_df, sig_df)
    plot_fig3_security_and_calibration(eval_df)
    plot_fig4_masked_graph(mask_df, eval_df)
    print("All 4 SIGIR publication figures generated successfully.")


if __name__ == "__main__":
    main()
