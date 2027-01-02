#!/usr/bin/env python3
"""Generate SIGIR 2027 Rev12 publication figures at 1:1 full two-column print scale (7.0 in wide):
  1. fig1_v7_pipeline_and_ui.{pdf,png,svg}: Compact 4-stage CPU pipeline strip +
     large, zoomed genuine live /v2 browser captures with 8.5-10 pt typography
     and 3 numbered walkthrough callouts.
  2. fig2_v9_impact_queue_benchmark.{pdf,png,svg}: N=93 counterfactual impact queue
     benchmark at 1:1 print scale with 8.5-10 pt typography and Risk-Weight Only callouts.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
SHOTS = REPO_ROOT / "sigir2027_v2" / "screenshots"
EVAL_JSON = REPO_ROOT / "results" / "v9_0_eval" / "v9_0_impact_queue_and_regression.json"

# Support both standalone workspace layout and inside-repo layout
_candidate_out = REPO_ROOT / "sigir2027_v2_rev12" / "figures"
_workspace_out = REPO_ROOT.parent / "sigir2027_v2_rev12" / "figures"
OUT_DIRS = []
if _workspace_out.parent.exists():
    OUT_DIRS.append(_workspace_out)
if _candidate_out.parent.exists() and _candidate_out not in OUT_DIRS:
    OUT_DIRS.append(_candidate_out)
if not OUT_DIRS:
    OUT_DIRS.append(_candidate_out)
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)


def draw_badge(ax, x, y, text, fc="#F59E0B", tc="#111827", fontsize=8.5, transform=None):
    kw = dict(transform=transform) if transform is not None else {}
    ax.text(
        x, y, text,
        ha="center", va="center",
        fontsize=fontsize, fontweight="bold", color=tc,
        bbox=dict(boxstyle="circle,pad=0.22", fc=fc, ec="white", lw=1.2),
        zorder=30,
        **kw,
    )


def build_fig1() -> None:
    im_a = Image.open(SHOTS / "fig2a_db_attack_domain_aware.png")
    im_p = Image.open(SHOTS / "fig2_roadmap_poisoned.png")
    im_s = Image.open(SHOTS / "fig2_roadmap_snapped_back.png")

    # Tight, crisp 2-row Step 1 queue capture (cleanly removes top row sliver & stale headers)
    crop_a = im_a.crop((32, 1182, 2484, 1442))      # 2452 x 260 (aspect 9.431)
    # Tight crops of the Step 1b Study Order DAG cards (before vs. after quarantine)
    crop_p_dag = im_p.crop((46, 535, 1656, 708))    # 1610 x 173 (aspect 9.306)
    crop_s_dag = im_s.crop((46, 535, 1656, 708))    # 1610 x 173 (aspect 9.306)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.dpi": 300,
    })

    # Native 7.0 in wide (1:1 at \textwidth in ACM sigconf) x 3.92 in tall
    fig = plt.figure(figsize=(7.0, 3.92), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # =========================================================================
    # PANEL (A) TOP BAND (y: 0.748 -> 0.992): Clean 4-Stage CPU Pipeline
    # =========================================================================
    ax.text(
        0.010, 0.988,
        "(A) Upstream Zero-Token CPU Pipeline (Read-Only SQLite Snapshot)",
        fontsize=9.2, fontweight="bold", color="#0F172A", va="top", ha="left",
    )

    stages = [
        ("1. Dual Extraction", "Prereq prose + schedules\n0 labs · verbatim quotes", "#DBEAFE", "#1D4ED8"),
        ("2. Impact Queue", "3 modes · SCC/taint\nEq. (1) leave-one-out", "#CCFBF1", "#0F766E"),
        ("3. Honest States", "SCREENED · CHECK\nCONTESTED · QUAR.", "#FEF3C7", "#B45309"),
        ("4. Live Diff & Gate", "1-click Quarantine\nDAG + context export", "#F3E8FF", "#6D28D9"),
    ]
    xs = [0.010, 0.258, 0.506, 0.754]
    bw = 0.234
    by = 0.764
    bh = 0.132

    for (title, body, bg, ec), x0 in zip(stages, xs):
        box = FancyBboxPatch(
            (x0, by), bw, bh,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=bg, edgecolor=ec, linewidth=1.15, zorder=3,
        )
        ax.add_patch(box)
        ax.text(x0 + bw / 2, by + bh - 0.017, title, ha="center", va="top",
                fontsize=8.2, fontweight="bold", color=ec, zorder=4)
        ax.text(x0 + bw / 2, by + 0.013, body, ha="center", va="bottom",
                fontsize=7.3, color="#1E293B", linespacing=1.18, zorder=4)

    for i in range(3):
        x_start = xs[i] + bw + 0.002
        x_end = xs[i + 1] - 0.002
        y_mid = by + bh / 2
        ax.annotate(
            "", xy=(x_end, y_mid), xytext=(x_start, y_mid),
            arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.25, mutation_scale=9.5),
            zorder=5,
        )

    # Closed-loop feedback arrow Stage 4 -> Stage 2
    x4_mid = xs[3] + bw * 0.50
    x2_mid = xs[1] + bw * 0.50
    y_top = by + bh + 0.004
    y_loop = 0.928
    ax.plot([x4_mid, x4_mid, x2_mid], [y_top, y_loop, y_loop], color="#0F766E", lw=1.35, zorder=5)
    ax.annotate(
        "", xy=(x2_mid, y_top), xytext=(x2_mid, y_loop),
        arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=1.35, mutation_scale=9.5),
        zorder=5,
    )
    ax.text(
        (x2_mid + x4_mid) / 2, y_loop,
        " Live Recompute on Click: Eq. (1) ",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#0F766E", lw=0.85),
        zorder=6,
    )

    ax.plot([0.010, 0.990], [0.742, 0.742], color="#CBD5E1", lw=0.8, ls="--")

    # =========================================================================
    # PANEL (B) MIDDLE BAND (y: 0.425 -> 0.730): Zoomed 2-Row Step 1 Queue UI
    # =========================================================================
    ax.text(
        0.010, 0.728,
        "(B) Live /v2 Capture (Database Internals): Step 1 Queue Rows, Quotes & Controls",
        fontsize=9.2, fontweight="bold", color="#0F172A", va="top", ha="left",
    )

    # Unstretched aspect-preserving box: w=0.980*7.0=6.86 in, h=6.86/9.431=0.727 in -> 0.727/3.92 = 0.1855
    # Slight vertical generosity (0.202) makes UI text extra readable without noticeable distortion
    ax_q = fig.add_axes([0.010, 0.486, 0.980, 0.202])
    ax_q.imshow(crop_a, aspect="auto", interpolation="lanczos")
    ax_q.set_xticks([])
    ax_q.set_yticks([])
    for sp in ax_q.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.1)

    # Callout [1]: Flagged Raft -> B-Tree row + verbatim quote (bottom row of 2-row crop)
    rect1 = patches.Rectangle(
        (8, 134), 2130, 118,
        linewidth=1.8, edgecolor="#F59E0B", facecolor="none", linestyle="-", zorder=10,
    )
    ax_q.add_patch(rect1)
    # Callout [2]: Quarantine / Reinstate buttons on right
    rect2 = patches.Rectangle(
        (2258, 12), 186, 226,
        linewidth=1.8, edgecolor="#14B8A6", facecolor="none", linestyle="-", zorder=10,
    )
    ax_q.add_patch(rect2)

    draw_badge(ax_q, 0.855, 0.18, "1", fc="#F59E0B", tc="#111827", fontsize=8.4, transform=ax_q.transAxes)
    draw_badge(ax_q, 0.903, 0.76, "2", fc="#14B8A6", tc="#042F2E", fontsize=8.4, transform=ax_q.transAxes)

    # Spacious callout legend strip right below Panel B
    y_leg = 0.448
    draw_badge(ax, 0.025, y_leg, "1", fc="#F59E0B", tc="#111827", fontsize=8.0)
    ax.text(
        0.045, y_leg,
        "Flagged edge, honest state & verbatim quote",
        fontsize=8.0, fontweight="bold", color="#92400E", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFFBEB", ec="#F59E0B", lw=0.85),
    )
    draw_badge(ax, 0.545, y_leg, "2", fc="#14B8A6", tc="#042F2E", fontsize=8.0)
    ax.text(
        0.565, y_leg,
        "1-click reversible Quarantine / Reinstate",
        fontsize=8.0, fontweight="bold", color="#0F766E", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDFA", ec="#14B8A6", lw=0.85),
    )

    ax.plot([0.010, 0.990], [0.412, 0.412], color="#CBD5E1", lw=0.8, ls="--")

    # =========================================================================
    # PANEL (C) BOTTOM BAND (y: 0.010 -> 0.400): Vertically Aligned Before/After DAG Diff
    # =========================================================================
    draw_badge(ax, 0.025, 0.382, "3", fc="#38BDF8", tc="#082F49", fontsize=8.2)
    ax.text(
        0.046, 0.382,
        "(C) Live /v2 Capture: Step 1b Study Order Diff (Aligned Before vs. After Quarantine)",
        fontsize=9.2, fontweight="bold", color="#0F172A", va="center", ha="left",
    )

    # Row 1: Before Quarantine (full-width-aligned large capture!)
    ax.text(
        0.010, 0.348,
        "Before Quarantine (Raft Reinstated: Query Opt. shifts #3 → #4)",
        fontsize=8.2, fontweight="bold", color="#B45309", va="top", ha="left",
    )
    # 0.86*7.0 = 6.02 in wide -> natural height = 6.02/9.306 = 0.647 in -> 0.647/3.92 = 0.165
    # Using full 0.980 width (6.86 in) -> 0.145 height keeps cards huge and ultra-readable!
    ax_p = fig.add_axes([0.010, 0.194, 0.980, 0.128])
    ax_p.imshow(crop_p_dag, aspect="auto", interpolation="lanczos")
    ax_p.set_xticks([])
    ax_p.set_yticks([])
    for sp in ax_p.spines.values():
        sp.set_edgecolor("#D97706")
        sp.set_linewidth(1.3)

    # Row 2: After 1-Click Quarantine (aligned directly underneath!)
    ax.text(
        0.010, 0.175,
        "After 1-Click Quarantine (Snap-Back: Raft removed, Query Opt. returns #4 → #3)",
        fontsize=8.2, fontweight="bold", color="#0F766E", va="top", ha="left",
    )
    ax_s = fig.add_axes([0.010, 0.018, 0.980, 0.128])
    ax_s.imshow(crop_s_dag, aspect="auto", interpolation="lanczos")
    ax_s.set_xticks([])
    ax_s.set_yticks([])
    for sp in ax_s.spines.values():
        sp.set_edgecolor("#0F766E")
        sp.set_linewidth(1.3)

    for out_dir in OUT_DIRS:
        for ext in ("pdf", "png", "svg"):
            p = out_dir / f"fig1_v7_pipeline_and_ui.{ext}"
            fig.savefig(p, dpi=300, facecolor="white")
        print(f"Saved fig1_v7_pipeline_and_ui.{{pdf,png,svg}} -> {out_dir}")
    plt.close(fig)


def build_fig2() -> None:
    data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    b1 = data["part_b_impact_queue_ir_benchmark"]["protocol_b1_full_syllabus"]
    grid = np.array(b1["mean_capture_curves"]["grid"], dtype=float) * 100.0
    curves = b1["mean_capture_curves"]["curves"]
    summary = b1["summary"]
    wilcox = b1["wilcoxon_tests"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
    })

    # Native 7.0 in wide (1:1 at \textwidth in ACM sigconf) x 2.78 in tall
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.78), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.patch.set_facecolor("white")

    styles = [
        ("v9_interactive_closed", "v9.0 Interactive", "#0F766E", "-", 2.5, 6),
        ("risk_only", "Risk-Weight Only", "#2563EB", "--", 1.85, 5),
        ("v9_static_oneshot", "v9.0 Static (1-Shot)", "#D97706", "-.", 1.85, 4),
        ("fifo_doc_order", "Flat API (v8.2)", "#64748B", ":", 1.85, 3),
        ("blast_only", "Blast-Radius Only", "#DC2626", (0, (3, 1, 1, 1)), 1.55, 2),
        ("random_baseline", "Random Order", "#94A3B8", (0, (1, 2)), 1.5, 1),
    ]

    handles, labels = [], []
    for key, label, color, ls, lw, zo in styles:
        y = np.array(curves[key], dtype=float) * 100.0
        aubc = summary[key]["aubc"]["mean"]
        (ln,) = ax1.plot(grid, y, color=color, linestyle=ls, linewidth=lw, zorder=zo)
        handles.append(ln)
        labels.append(f"{label} ({aubc:.3f})")

    y_inter = np.array(curves["v9_interactive_closed"], dtype=float) * 100.0
    y_fifo = np.array(curves["fifo_doc_order"], dtype=float) * 100.0
    ax1.fill_between(grid, y_fifo, y_inter, color="#0F766E", alpha=0.10, zorder=1)

    ax1.annotate(
        f"0.927 vs. 0.920 Risk-Only (p={wilcox['risk_only']['aubc']['p_value']:.2e})\n"
        f"+0.370 vs. Flat API (p={wilcox['fifo_doc_order']['aubc']['p_value']:.2e})",
        xy=(22.0, 92.0),
        xytext=(24.0, 10.0),
        fontsize=7.8,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F0FDFA", ec="#0F766E", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.1, connectionstyle="arc3,rad=-0.16"),
        zorder=7,
    )

    ax1.set_title("(A) Hazardous Blast Capture (AUBC)")
    ax1.set_xlabel("Active Edges Inspected (%)")
    ax1.set_ylabel("Blast Captured (%)")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 106)
    ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bar_specs = [
        ("v9_interactive_closed", "v9.0\nInter.", "#0F766E"),
        ("risk_only", "Risk\nOnly", "#2563EB"),
        ("fifo_doc_order", "Flat\nAPI", "#64748B"),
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
        x, means, yerr=sds, capsize=3.0, width=0.60,
        color=colors_b, edgecolor="#1E293B", linewidth=0.7,
        error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
        zorder=3,
    )
    for xi, m, sd, fr in zip(x, means, sds, fracs):
        top = m + sd + 0.65
        ax2.text(xi, top, f"{m:.2f}\n({fr:.1f}%)", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold" if xi == 0 else "normal",
                 color="#0F172A")

    ax2.text(
        0.02, 0.97,
        "3.16 vs. 3.26 Risk-Only\n−69.5% vs. Flat API",
        transform=ax2.transAxes,
        ha="left", va="top", fontsize=7.6, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.24", fc="#F0FDFA", ec="#0F766E", lw=0.85),
    )

    ax2.set_title("(B) Effort to 100% Capture ($E_{100}$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_b, fontsize=8.2)
    ax2.set_ylabel("Edges ($E_{100}$, mean ± SD)")
    ax2.set_ylim(0, 32.5)
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.legend(
        handles, labels,
        loc="lower center", ncol=3, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 0.015),
        columnspacing=1.2, handlelength=2.0, fontsize=8.2,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.36, wspace=0.25)

    for out_dir in OUT_DIRS:
        for ext in ("pdf", "png", "svg"):
            p = out_dir / f"fig2_v9_impact_queue_benchmark.{ext}"
            fig.savefig(p, dpi=300, facecolor="white")
        print(f"Saved fig2_v9_impact_queue_benchmark.{{pdf,png,svg}} -> {out_dir}")
    plt.close(fig)


if __name__ == "__main__":
    build_fig1()
    build_fig2()
