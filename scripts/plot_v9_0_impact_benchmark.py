#!/usr/bin/env python3
"""Generate publication-grade Figure 2: CPU Counterfactual Impact-Ranked Queue
Benchmark (AUBC Hazardous Blast-Radius Capture Curve + E_100 Curator Effort)
from verified results/v9_0_eval/v9_0_impact_queue_and_regression.json and
impact_queue_b1_per_course.csv.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path("/home/sandbox/workspace/archipelago")
EVAL_JSON = REPO_ROOT / "results" / "v9_0_eval" / "v9_0_impact_queue_and_regression.json"

OUT_DIR = Path("/home/sandbox/workspace/sigir2027_v2_rev11/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # Copy verified architecture figure alongside the new benchmark figure
    src_fig1 = Path("/home/sandbox/workspace/sigir2027_v2_rev10/figures/fig1_v5_architecture.png")
    if src_fig1.exists():
        shutil.copy2(src_fig1, OUT_DIR / "fig1_v5_architecture.png")

    data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    b1 = data["part_b_impact_queue_ir_benchmark"]["protocol_b1_full_syllabus"]
    n_courses = b1["n_courses"]
    grid = np.array(b1["mean_capture_curves"]["grid"], dtype=float) * 100.0
    curves = b1["mean_capture_curves"]["curves"]
    summary = b1["summary"]
    wilcox = b1["wilcoxon_tests"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.6,
        "figure.dpi": 300,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.75), gridspec_kw={"width_ratios": [1.26, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # Panel A: Hazardous Blast-Radius Capture Curve (AUBC)
    styles = [
        ("v9_interactive_closed", "v9.0 Interactive (Closed-Loop)", "#0F766E", "-", 2.3, 6),
        ("risk_only", "Risk-Weight Only", "#2563EB", "--", 1.65, 5),
        ("v9_static_oneshot", "v9.0 Static (One-Shot)", "#D97706", "-.", 1.65, 4),
        ("fifo_doc_order", "Document Order (FIFO / v8.2)", "#64748B", ":", 1.65, 3),
        ("blast_only", "Blast-Radius Only", "#DC2626", (0, (3, 1, 1, 1)), 1.4, 2),
        ("random_baseline", "Random Review Order", "#94A3B8", (0, (1, 2)), 1.35, 1),
    ]

    handles = []
    labels = []
    for key, label, color, ls, lw, zo in styles:
        y = np.array(curves[key], dtype=float) * 100.0
        aubc = summary[key]["aubc"]["mean"]
        (ln,) = ax1.plot(
            grid, y,
            color=color, linestyle=ls, linewidth=lw, zorder=zo
        )
        handles.append(ln)
        labels.append(f"{label} (AUBC={aubc:.3f})")

    # Shaded gain between Interactive v9.0 and FIFO
    y_inter = np.array(curves["v9_interactive_closed"], dtype=float) * 100.0
    y_fifo = np.array(curves["fifo_doc_order"], dtype=float) * 100.0
    ax1.fill_between(grid, y_fifo, y_inter, color="#0F766E", alpha=0.10, zorder=1)

    # Place callout cleanly in lower-right open space below diagonal
    ax1.annotate(
        f"+{wilcox['fifo_doc_order']['aubc']['mean_diff']:.3f} AUBC vs. FIFO\n(Wilcoxon p = {wilcox['fifo_doc_order']['aubc']['p_value']:.2e})",
        xy=(22.0, 92.0),
        xytext=(38.0, 12.0),
        fontsize=7.2,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F0FDFA", ec="#0F766E", lw=0.75),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.95, connectionstyle="arc3,rad=-0.16"),
        zorder=7,
    )

    ax1.set_title("(A) Hazardous Blast-Radius Capture Curve")
    ax1.set_xlabel("Active Edges Inspected (%)")
    ax1.set_ylabel("Hazardous Blast Captured (%)")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle="--", linewidth=0.45, alpha=0.45, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Curator Inspection Effort E_100 (edges needed to capture 100% of hazards)
    bar_specs = [
        ("v9_interactive_closed", "v9.0\nInter.", "#0F766E"),
        ("risk_only", "Risk\nOnly", "#2563EB"),
        ("fifo_doc_order", "FIFO\n(v8.2)", "#64748B"),
        ("v9_static_oneshot", "v9.0\nStatic", "#D97706"),
        ("random_baseline", "Rand.", "#94A3B8"),
        ("blast_only", "Blast\nOnly", "#DC2626"),
    ]
    means = [summary[k]["e_100"]["mean"] for k, _, _ in bar_specs]
    sds = [summary[k]["e_100"]["sd"] for k, _, _ in bar_specs]
    fracs = [summary[k]["e_100_frac"]["mean"] * 100.0 for k, _, _ in bar_specs]
    labels_b = [lbl for _, lbl, _ in bar_specs]
    colors_b = [c for _, _, c in bar_specs]

    x = np.arange(len(bar_specs))
    bars = ax2.bar(
        x, means, yerr=sds, capsize=2.8, width=0.60,
        color=colors_b, edgecolor="#1E293B", linewidth=0.6,
        error_kw={"elinewidth": 0.9, "ecolor": "#334155"}, zorder=3
    )

    ymax = max(m + s for m, s in zip(means, sds))
    for i, (bar, m, sd, fr) in enumerate(zip(bars, means, sds, fracs)):
        y_pos = m + sd + 0.55
        fr_str = f"{fr:.1f}%" if i in (0, 1) else f"{fr:.0f}%"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{m:.2f}\n({fr_str})",
            ha="center", va="bottom", fontsize=6.7,
            fontweight="bold" if i == 0 else "normal",
            color="#0F766E" if i == 0 else "#1E293B",
        )

    ax2.set_title("(B) Effort to 100% Capture ($E_{100}$)")
    ax2.set_ylabel("Edges Inspected ($E_{100}$, mean $\\pm$ SD)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_b, fontsize=7.4)
    ax2.set_ylim(0, ymax + 5.8)
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.45, alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Compact unobstructed callout strictly over bars 0-2 (x=0..2.2, y=19..26)
    pct_cut = 100.0 * (1.0 - summary["v9_interactive_closed"]["e_100"]["mean"] / summary["fifo_doc_order"]["e_100"]["mean"])
    ax2.text(
        0.03, 0.96,
        f"-{pct_cut:.1f}% edges vs. FIFO\nN = {n_courses} syllabi (p = 5.15e-17)",
        transform=ax2.transAxes,
        ha="left", va="top", fontsize=6.9, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.26", fc="#F0FDFA", ec="#0F766E", lw=0.75),
    )

    # Shared legend cleanly OUTSIDE below both axes
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, -0.01),
        ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        columnspacing=1.0, handlelength=2.0, borderpad=0.4, fontsize=7.3,
    )

    plt.tight_layout(pad=0.55, w_pad=1.1)
    out_png = OUT_DIR / "fig2_v9_impact_queue_benchmark.png"
    out_pdf = OUT_DIR / "fig2_v9_impact_queue_benchmark.pdf"
    out_svg = OUT_DIR / "fig2_v9_impact_queue_benchmark.svg"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
    # Remove superseded fig3 filename if present
    for ext in ("png", "pdf", "svg"):
        old = OUT_DIR / f"fig3_v9_impact_queue_benchmark.{ext}"
        if old.exists():
            old.unlink()
    print(f"Saved publication figure -> {out_png} ({out_png.stat().st_size} B), {out_pdf} ({out_pdf.stat().st_size} B), {out_svg} ({out_svg.stat().st_size} B)")


if __name__ == "__main__":
    main()
