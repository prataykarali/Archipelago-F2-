#!/usr/bin/env python3
"""Generate SIGIR 2027 Rev12 publication figures:
  1. fig1_v7_pipeline_and_ui.{pdf,png,svg}: Compact 4-stage CPU pipeline strip +
     annotated genuine live /v2 browser screenshots with 3 numbered walkthrough callouts.
  2. fig2_v9_impact_queue_benchmark.{pdf,png,svg}: N=93 counterfactual impact queue
     benchmark with honest Risk-Weight Only callouts.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

REPO_ROOT = Path("/home/sandbox/workspace/archipelago")
SHOTS = REPO_ROOT / "sigir2027_v2" / "screenshots"
EVAL_JSON = REPO_ROOT / "results" / "v9_0_eval" / "v9_0_impact_queue_and_regression.json"
OUT_DIR = Path("/home/sandbox/workspace/sigir2027_v2_rev12/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_badge(ax, x, y, text, fc="#F59E0B", tc="#111827", fontsize=7.8, transform=None):
    kw = dict(transform=transform) if transform is not None else {}
    ax.text(
        x, y, text,
        ha="center", va="center",
        fontsize=fontsize, fontweight="bold", color=tc,
        bbox=dict(boxstyle="circle,pad=0.22", fc=fc, ec="white", lw=1.15),
        zorder=30,
        **kw,
    )


def build_fig1() -> None:
    im_a = Image.open(SHOTS / "fig2a_db_attack_domain_aware.png")
    im_p = Image.open(SHOTS / "fig2_roadmap_poisoned.png")
    im_s = Image.open(SHOTS / "fig2_roadmap_snapped_back.png")

    # Tight, clean crops (zero stale v5 header, zero sliver of 4th card)
    crop_a = im_a.crop((32, 965, 2484, 1442))       # 2452 x 477
    crop_p_dag = im_p.crop((36, 518, 1668, 725))    # 1632 x 207
    crop_s_dag = im_s.crop((36, 518, 1668, 725))    # 1632 x 207
    crop_s_hon = im_s.crop((36, 1300, 2012, 1450))  # 1976 x 150

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.dpi": 300,
    })

    fig = plt.figure(figsize=(7.2, 4.05), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # =========================================================================
    # TOP BAND (y: 0.760 -> 0.992): Compact 4-Stage Upstream CPU Pipeline
    # =========================================================================
    ax.text(
        0.012, 0.986,
        "(A) Upstream Zero-Token CPU Pipeline (SQLite Snapshot Read-Only)",
        fontsize=7.6, fontweight="bold", color="#0F172A", va="top", ha="left",
    )

    stages = [
        ("1. Dual Extraction", "Prereq prose + schedules\n0 labs · verbatim quotes", "#DBEAFE", "#1D4ED8"),
        ("2. Triage & Impact Queue", "3 modes · SCC/hub/taint\nEq. (1) leave-one-out", "#CCFBF1", "#0F766E"),
        ("3. Honest States", "SCREENED · CHECK\nCONTESTED · QUAR.", "#FEF3C7", "#B45309"),
        ("4. Live Diff & CPU Gate", "1-click Quarantine/Reinstate\nDAG diff + GraphRAG export", "#F3E8FF", "#6D28D9"),
    ]
    xs = [0.012, 0.258, 0.504, 0.750]
    bw = 0.232
    by = 0.775
    bh = 0.128

    for (title, body, bg, ec), x0 in zip(stages, xs):
        box = FancyBboxPatch(
            (x0, by), bw, bh,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=bg, edgecolor=ec, linewidth=1.05, zorder=3,
        )
        ax.add_patch(box)
        ax.text(x0 + bw / 2, by + bh - 0.022, title, ha="center", va="top",
                fontsize=7.0, fontweight="bold", color=ec, zorder=4)
        ax.text(x0 + bw / 2, by + 0.013, body, ha="center", va="bottom",
                fontsize=6.0, color="#1E293B", linespacing=1.22, zorder=4)

    # Forward arrows between stages
    for i in range(3):
        x_start = xs[i] + bw + 0.002
        x_end = xs[i + 1] - 0.002
        y_mid = by + bh / 2
        ax.annotate(
            "", xy=(x_end, y_mid), xytext=(x_start, y_mid),
            arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.15, mutation_scale=8.5),
            zorder=5,
        )

    # Closed-loop click feedback arrow from Stage 4 back to Stage 2
    x4_mid = xs[3] + bw * 0.50
    x2_mid = xs[1] + bw * 0.50
    y_top = by + bh + 0.004
    y_loop = 0.934
    ax.plot([x4_mid, x4_mid, x2_mid], [y_top, y_loop, y_loop], color="#0F766E", lw=1.2, zorder=5)
    ax.annotate(
        "", xy=(x2_mid, y_top), xytext=(x2_mid, y_loop),
        arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=1.2, mutation_scale=8.5),
        zorder=5,
    )
    ax.text(
        (x2_mid + x4_mid) / 2, y_loop,
        " Closed-Loop Live Recompute on Click (Eq. 1) ",
        ha="center", va="center", fontsize=6.3, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#0F766E", lw=0.75),
        zorder=6,
    )

    # Subtle divider line
    ax.plot([0.012, 0.988], [0.754, 0.754], color="#CBD5E1", lw=0.7, ls="--")

    # =========================================================================
    # MIDDLE BAND (y: 0.355 -> 0.744): Live /v2 Browser Capture — Step 1 Queue
    # =========================================================================
    ax.text(
        0.012, 0.742,
        "(B) Live /v2 Browser Capture (Database Internals): Step 1 Audit Queue, Verbatim Quotes & Controls",
        fontsize=7.6, fontweight="bold", color="#0F172A", va="top", ha="left",
    )

    ax_q = fig.add_axes([0.014, 0.402, 0.972, 0.314])
    ax_q.imshow(crop_a, aspect="auto", interpolation="lanczos")
    ax_q.set_xticks([])
    ax_q.set_yticks([])
    for sp in ax_q.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.0)

    # Callout [1] highlight box: Flagged Raft -> B-Tree row + verbatim source quote
    rect1 = patches.Rectangle(
        (10, 316), 2120, 128,
        linewidth=1.6, edgecolor="#F59E0B", facecolor="none", linestyle="-", zorder=10
    )
    ax_q.add_patch(rect1)
    # Callout [2] highlight box: Quarantine / Reinstate buttons on right
    rect2 = patches.Rectangle(
        (2252, 92), 190, 320,
        linewidth=1.6, edgecolor="#14B8A6", facecolor="none", linestyle="-", zorder=10
    )
    ax_q.add_patch(rect2)

    # Small numbered circle badges placed strictly in empty dark space (zero text occlusion!)
    draw_badge(ax_q, 0.855, 0.085, "1", fc="#F59E0B", tc="#111827", fontsize=7.2, transform=ax_q.transAxes)
    draw_badge(ax_q, 0.905, 0.765, "2", fc="#14B8A6", tc="#042F2E", fontsize=7.2, transform=ax_q.transAxes)

    # Dedicated clean callout legend strip right below Panel B screenshot (zero overlap!)
    y_leg = 0.374
    draw_badge(ax, 0.024, y_leg, "1", fc="#F59E0B", tc="#111827", fontsize=7.0)
    ax.text(
        0.042, y_leg,
        "Flagged edge, honest state & verbatim source quote (orange)",
        fontsize=6.3, fontweight="bold", color="#92400E", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.17", fc="#FFFBEB", ec="#F59E0B", lw=0.75),
    )
    draw_badge(ax, 0.565, y_leg, "2", fc="#14B8A6", tc="#042F2E", fontsize=7.0)
    ax.text(
        0.583, y_leg,
        "1-click reversible Quarantine / Reinstate (teal)",
        fontsize=6.3, fontweight="bold", color="#0F766E", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.17", fc="#F0FDFA", ec="#14B8A6", lw=0.75),
    )

    # =========================================================================
    # BOTTOM BAND (y: 0.012 -> 0.342): Live /v2 Step 1b Before/After Study Order Diff
    # =========================================================================
    draw_badge(ax, 0.025, 0.332, "3", fc="#38BDF8", tc="#082F49", fontsize=7.2)
    ax.text(
        0.044, 0.332,
        "(C) Live /v2 Browser Capture: Step 1b Proposed Study Order Diff (Before vs. After 1-Click Quarantine)",
        fontsize=7.6, fontweight="bold", color="#0F172A", va="center", ha="left",
    )

    # Left: Poisoned / Reinstated
    ax.text(
        0.014, 0.301,
        "Before Quarantine (Raft Reinstated: Query Opt. #3 → #4)",
        fontsize=6.5, fontweight="bold", color="#B45309", va="top", ha="left",
    )
    ax_p = fig.add_axes([0.014, 0.118, 0.474, 0.158])
    ax_p.imshow(crop_p_dag, aspect="auto", interpolation="lanczos")
    ax_p.set_xticks([])
    ax_p.set_yticks([])
    for sp in ax_p.spines.values():
        sp.set_edgecolor("#D97706")
        sp.set_linewidth(1.15)

    # Right: After 1-Click Quarantine (Snap-Back)
    ax.text(
        0.512, 0.301,
        "After 1-Click Quarantine (Snap-Back: Query Opt. #4 → #3)",
        fontsize=6.5, fontweight="bold", color="#0F766E", va="top", ha="left",
    )
    ax_s = fig.add_axes([0.512, 0.118, 0.474, 0.158])
    ax_s.imshow(crop_s_dag, aspect="auto", interpolation="lanczos")
    ax_s.set_xticks([])
    ax_s.set_yticks([])
    for sp in ax_s.spines.values():
        sp.set_edgecolor("#0F766E")
        sp.set_linewidth(1.15)

    # Crisp arrow between Left and Right DAG panels
    ax.annotate(
        "", xy=(0.510, 0.197), xytext=(0.490, 0.197),
        arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=1.7, mutation_scale=10.5),
        zorder=15,
    )

    # Bottom full-width Honesty Notice real capture strip
    ax_h = fig.add_axes([0.014, 0.014, 0.972, 0.090])
    ax_h.imshow(crop_s_hon, aspect="auto", interpolation="lanczos")
    ax_h.set_xticks([])
    ax_h.set_yticks([])
    for sp in ax_h.spines.values():
        sp.set_edgecolor("#B45309")
        sp.set_linewidth(0.85)

    for ext in ("pdf", "png", "svg"):
        p = OUT_DIR / f"fig1_v7_pipeline_and_ui.{ext}"
        fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig1_v7_pipeline_and_ui.{pdf,png,svg}")


def build_fig2() -> None:
    data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    b1 = data["part_b_impact_queue_ir_benchmark"]["protocol_b1_full_syllabus"]
    grid = np.array(b1["mean_capture_curves"]["grid"], dtype=float) * 100.0
    curves = b1["mean_capture_curves"]["curves"]
    summary = b1["summary"]
    wilcox = b1["wilcoxon_tests"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "figure.dpi": 300,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.72), gridspec_kw={"width_ratios": [1.26, 1.0]}
    )
    fig.patch.set_facecolor("white")

    styles = [
        ("v9_interactive_closed", "v9.0 Interactive (Closed-Loop)", "#0F766E", "-", 2.3, 6),
        ("risk_only", "Risk-Weight Only", "#2563EB", "--", 1.65, 5),
        ("v9_static_oneshot", "v9.0 Static (One-Shot)", "#D97706", "-.", 1.65, 4),
        ("fifo_doc_order", "Flat API Order (v8.2)", "#64748B", ":", 1.65, 3),
        ("blast_only", "Blast-Radius Only", "#DC2626", (0, (3, 1, 1, 1)), 1.4, 2),
        ("random_baseline", "Random Review Order", "#94A3B8", (0, (1, 2)), 1.35, 1),
    ]

    handles, labels = [], []
    for key, label, color, ls, lw, zo in styles:
        y = np.array(curves[key], dtype=float) * 100.0
        aubc = summary[key]["aubc"]["mean"]
        (ln,) = ax1.plot(grid, y, color=color, linestyle=ls, linewidth=lw, zorder=zo)
        handles.append(ln)
        labels.append(f"{label} (AUBC={aubc:.3f})")

    y_inter = np.array(curves["v9_interactive_closed"], dtype=float) * 100.0
    y_fifo = np.array(curves["fifo_doc_order"], dtype=float) * 100.0
    ax1.fill_between(grid, y_fifo, y_inter, color="#0F766E", alpha=0.10, zorder=1)

    ax1.annotate(
        f"0.927 vs. 0.920 Risk-Only (p={wilcox['risk_only']['aubc']['p_value']:.2e})\n+0.370 vs. Flat API (p={wilcox['fifo_doc_order']['aubc']['p_value']:.2e})",
        xy=(22.0, 92.0),
        xytext=(31.0, 10.0),
        fontsize=6.8,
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

    bar_specs = [
        ("v9_interactive_closed", "v9.0\nInter.", "#0F766E"),
        ("risk_only", "Risk\nOnly", "#2563EB"),
        ("fifo_doc_order", "Flat\n(v8.2)", "#64748B"),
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
    ax2.bar(
        x, means, yerr=sds, capsize=2.8, width=0.62,
        color=colors_b, edgecolor="#1E293B", linewidth=0.6,
        error_kw={"elinewidth": 0.9, "ecolor": "#334155"},
        zorder=3,
    )
    for xi, m, sd, fr in zip(x, means, sds, fracs):
        top = m + sd + 0.55
        ax2.text(xi, top, f"{m:.2f}\n({fr:.1f}%)", ha="center", va="bottom",
                 fontsize=6.4, fontweight="bold" if xi == 0 else "normal",
                 color="#0F172A")

    ax2.text(
        0.02, 0.97,
        "3.16 vs. 3.26 Risk-Only\n(-69.5% vs. Flat API, N=93)",
        transform=ax2.transAxes,
        ha="left", va="top", fontsize=6.3, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#0F766E", lw=0.7),
    )

    ax2.set_title("(B) Effort to 100% Capture ($E_{100}$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_b, fontsize=7.2)
    ax2.set_ylabel("Edges Inspected ($E_{100}$, mean ± SD)")
    ax2.set_ylim(0, 28.5)
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.45, alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.legend(
        handles, labels,
        loc="lower center", ncol=3, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 0.01),
        columnspacing=1.1, handlelength=1.9, fontsize=7.0,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.28, wspace=0.27)

    for ext in ("pdf", "png", "svg"):
        p = OUT_DIR / f"fig2_v9_impact_queue_benchmark.{ext}"
        fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    print("Saved fig2_v9_impact_queue_benchmark.{pdf,png,svg}")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
