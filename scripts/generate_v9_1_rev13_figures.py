#!/usr/bin/env python3
"""Generate SIGIR 2027 Rev13 publication figures at 1:1 full two-column print scale (7.0 in wide):
  1. fig1_v9_1_pipeline_and_ui.{pdf,png,svg}: Compact 4-stage CPU pipeline strip (v9.1) +
     large, zoomed genuine live /v2 browser captures with 8.2-10 pt typography
     and numbered walkthrough callouts (including v9.1 +Add Missing Edge).
  2. fig2_v9_1_impact_queue_benchmark.{pdf,png,svg}:
     (A) Mixed-risk N=93 hazardous blast capture curves (AUBC, 23W/69T/1L tie-breaking)
     (B) Committed strict equal-risk (w_risk=2.6) tie-breaking ablation (N=57, 57/0/0 wins).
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
EVAL_B1_JSON = REPO_ROOT / "results" / "v9_0_eval" / "v9_0_impact_queue_and_regression.json"
EVAL_EQ_JSON = REPO_ROOT / "results" / "v9_0_eval" / "v9_0_equal_risk_ablation.json"

OUT_DIRS = [
    REPO_ROOT.parent / "sigir2027_v2_rev13" / "figures",
    REPO_ROOT / "sigir2027_v2_rev13" / "figures",
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)


def draw_badge(ax, x, y, text, fc="#F59E0B", tc="#111827", fontsize=8.4, transform=None):
    kw = dict(transform=transform) if transform is not None else {}
    ax.text(
        x, y, text,
        ha="center", va="center",
        fontsize=fontsize, fontweight="bold", color=tc,
        bbox=dict(boxstyle="circle,pad=0.20", fc=fc, ec="white", lw=1.2),
        zorder=30,
        **kw,
    )


def build_fig1() -> None:
    im_a = Image.open(SHOTS / "fig2a_db_attack_domain_aware.png")
    im_p = Image.open(SHOTS / "fig2_roadmap_poisoned.png")
    im_s = Image.open(SHOTS / "fig2_roadmap_snapped_back.png")

    crop_a = im_a.crop((32, 1182, 2484, 1442))      # 2452 x 260
    crop_p_dag = im_p.crop((46, 535, 1656, 708))    # 1610 x 173
    crop_s_dag = im_s.crop((46, 535, 1656, 708))    # 1610 x 173

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.dpi": 300,
    })

    fig = plt.figure(figsize=(7.0, 4.02), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # =========================================================================
    # PANEL (A) TOP BAND: Clean 4-Stage CPU Pipeline (v9.1)
    # =========================================================================
    ax.text(
        0.010, 0.990,
        "(A) Zero-Token CPU Pre-Flight Pipeline (v9.1 UI/API on Frozen v9.0 Core)",
        fontsize=9.1, fontweight="bold", color="#0F172A", va="top", ha="left",
    )

    stages = [
        ("1. Dual Extraction", "Prereq prose + schedules\n0 labs · verbatim quotes", "#DBEAFE", "#1D4ED8"),
        ("2. Impact Queue", "3 modes · SCC/taint\nEq. (1) leave-one-out", "#CCFBF1", "#0F766E"),
        ("3. States + v9.1 Add", "SCREENED · CHECK · QUAR.\n+ Add Missing Edge", "#FEF3C7", "#B45309"),
        ("4. Live Diff & Gate", "1-click Quarantine\nDAG + context export", "#F3E8FF", "#6D28D9"),
    ]
    xs = [0.010, 0.258, 0.506, 0.754]
    bw = 0.234
    by = 0.768
    bh = 0.130

    for (title, body, bg, ec), x0 in zip(stages, xs):
        box = FancyBboxPatch(
            (x0, by), bw, bh,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=bg, edgecolor=ec, linewidth=1.15, zorder=3,
        )
        ax.add_patch(box)
        ax.text(x0 + bw / 2, by + bh - 0.016, title, ha="center", va="top",
                fontsize=8.1, fontweight="bold", color=ec, zorder=4)
        ax.text(x0 + bw / 2, by + 0.013, body, ha="center", va="bottom",
                fontsize=7.2, color="#1E293B", linespacing=1.16, zorder=4)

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
    y_loop = 0.930
    ax.plot([x4_mid, x4_mid, x2_mid], [y_top, y_loop, y_loop], color="#0F766E", lw=1.35, zorder=5)
    ax.annotate(
        "", xy=(x2_mid, y_top), xytext=(x2_mid, y_loop),
        arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=1.35, mutation_scale=9.5),
        zorder=5,
    )
    ax.text(
        (x2_mid + x4_mid) / 2, y_loop,
        " Live Recompute on Quarantine / Manual Add: Eq. (1) ",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#0F766E", lw=0.85),
        zorder=6,
    )

    ax.plot([0.010, 0.990], [0.746, 0.746], color="#CBD5E1", lw=0.8, ls="--")

    # =========================================================================
    # PANEL (B) MIDDLE BAND: Zoomed 2-Row Step 1 Queue UI + v9.1 Manual Add Pill
    # =========================================================================
    ax.text(
        0.010, 0.734,
        "(B) Live /v2 Capture (Database Internals, Domain-Aware Hybrid): Step 1 Queue & Controls",
        fontsize=9.0, fontweight="bold", color="#0F172A", va="top", ha="left",
    )

    ax_q = fig.add_axes([0.010, 0.494, 0.980, 0.200])
    ax_q.imshow(crop_a, aspect="auto", interpolation="lanczos")
    ax_q.set_xticks([])
    ax_q.set_yticks([])
    for sp in ax_q.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.1)

    rect1 = patches.Rectangle(
        (8, 134), 2130, 118,
        linewidth=1.8, edgecolor="#F59E0B", facecolor="none", linestyle="-", zorder=10,
    )
    ax_q.add_patch(rect1)
    rect2 = patches.Rectangle(
        (2258, 12), 186, 226,
        linewidth=1.8, edgecolor="#14B8A6", facecolor="none", linestyle="-", zorder=10,
    )
    ax_q.add_patch(rect2)

    draw_badge(ax_q, 0.855, 0.18, "1", fc="#F59E0B", tc="#111827", fontsize=8.3, transform=ax_q.transAxes)
    draw_badge(ax_q, 0.903, 0.76, "2", fc="#14B8A6", tc="#042F2E", fontsize=8.3, transform=ax_q.transAxes)

    # Callout strip directly below Panel B (matches [1] and [2] directly above)
    y_leg = 0.452
    draw_badge(ax, 0.024, y_leg, "1", fc="#F59E0B", tc="#111827", fontsize=7.9)
    ax.text(
        0.044, y_leg,
        "Flagged edge, honest state & verbatim quote",
        fontsize=7.8, fontweight="bold", color="#92400E", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.17", fc="#FFFBEB", ec="#F59E0B", lw=0.85),
    )
    draw_badge(ax, 0.535, y_leg, "2", fc="#14B8A6", tc="#042F2E", fontsize=7.9)
    ax.text(
        0.555, y_leg,
        "1-click Quarantine / Reinstate (+ v9.1 Add Edge)",
        fontsize=7.8, fontweight="bold", color="#0F766E", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.17", fc="#F0FDFA", ec="#14B8A6", lw=0.85),
    )

    ax.plot([0.010, 0.990], [0.414, 0.414], color="#CBD5E1", lw=0.8, ls="--")

    # =========================================================================
    # PANEL (C) BOTTOM BAND: Vertically Aligned Before/After DAG Diff
    # =========================================================================
    draw_badge(ax, 0.024, 0.386, "3", fc="#38BDF8", tc="#082F49", fontsize=8.0)
    ax.text(
        0.045, 0.386,
        "(C) Live /v2 Capture: Step 1b Study Order Diff (Aligned Before vs. After Quarantine)",
        fontsize=9.0, fontweight="bold", color="#0F172A", va="center", ha="left",
    )

    ax.text(
        0.010, 0.352,
        "Before Quarantine (Raft Reinstated: Query Opt. shifts #3 → #4)",
        fontsize=8.1, fontweight="bold", color="#B45309", va="top", ha="left",
    )
    ax_p = fig.add_axes([0.010, 0.196, 0.980, 0.128])
    ax_p.imshow(crop_p_dag, aspect="auto", interpolation="lanczos")
    ax_p.set_xticks([])
    ax_p.set_yticks([])
    for sp in ax_p.spines.values():
        sp.set_edgecolor("#D97706")
        sp.set_linewidth(1.3)

    ax.text(
        0.010, 0.176,
        "After 1-Click Quarantine (Snap-Back: Raft removed, Query Opt. returns #4 → #3)",
        fontsize=8.1, fontweight="bold", color="#0F766E", va="top", ha="left",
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
            p = out_dir / f"fig1_v9_1_pipeline_and_ui.{ext}"
            fig.savefig(p, dpi=300, facecolor="white")
        print(f"Saved fig1_v9_1_pipeline_and_ui.{{pdf,png,svg}} -> {out_dir}")
    plt.close(fig)


def build_fig2() -> None:
    b1_data = json.loads(EVAL_B1_JSON.read_text(encoding="utf-8"))
    b1 = b1_data["part_b_impact_queue_ir_benchmark"]["protocol_b1_full_syllabus"]
    grid = np.array(b1["mean_capture_curves"]["grid"], dtype=float) * 100.0
    curves = b1["mean_capture_curves"]["curves"]
    summary = b1["summary"]
    wilcox = b1["wilcoxon_tests"]

    eq_data = json.loads(EVAL_EQ_JSON.read_text(encoding="utf-8"))
    eq_w = eq_data["summary_weighted"]
    eq_wx = eq_data["wilcoxon_weighted"]
    n_eq = int(eq_data["n_courses"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.9,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.90), gridspec_kw={"width_ratios": [1.18, 1.04]}
    )
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL (A): Mixed-Risk N=93 Hazardous Blast Capture (AUBC)
    # =========================================================================
    styles = [
        ("v9_interactive_closed", "v9.0 Interactive", "#0F766E", "-", 2.4, 6),
        ("risk_only", "Risk-Weight Only", "#2563EB", "--", 1.8, 5),
        ("v9_static_oneshot", "v9.0 Static (1-Shot)", "#D97706", "-.", 1.8, 4),
        ("fifo_doc_order", "Flat API (v8.2)", "#64748B", ":", 1.8, 3),
        ("blast_only", "Blast-Radius Only", "#DC2626", (0, (3, 1, 1, 1)), 1.5, 2),
        ("random_baseline", "Random (200x)", "#94A3B8", (0, (1, 2)), 1.45, 1),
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

    ro_w = wilcox["risk_only"]["aubc"]
    ax1.annotate(
        f"Tie-break: 0.927 vs. 0.920\n"
        f"({ro_w['wins']}W/{ro_w['ties']}T/{ro_w['losses']}L, p={ro_w['p_value']:.2e})\n"
        f"vs. Flat API: +0.370 (−69.5% edg.)",
        xy=(22.0, 92.0),
        xytext=(31.0, 6.0),
        fontsize=7.3,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.26", fc="#F0FDFA", ec="#0F766E", lw=0.85),
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.05, connectionstyle="arc3,rad=-0.18"),
        zorder=7,
    )

    ax1.set_title("(A) Mixed-Risk Capture (N=93, AUBC)")
    ax1.set_xlabel("Active Edges Inspected (%)")
    ax1.set_ylabel("Hazardous Blast Captured (%)")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 106)
    ax1.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL (B): Strict Equal-Risk (w_risk=2.6) Tie-Breaking Ablation (N=57)
    # =========================================================================
    eq_specs = [
        ("inter", "v9.0\nInter.", "#0F766E"),
        ("static", "v9.0\nStatic", "#D97706"),
        ("rand", "Random\n(200x)", "#64748B"),
        ("risk_fifo", "Risk\nFIFO*", "#94A3B8"),
    ]
    eq_means = [eq_w[k]["aubc_mean"] for k, _, _ in eq_specs]
    eq_sds = [eq_w[k]["aubc_sd"] for k, _, _ in eq_specs]
    eq_e100 = [eq_w[k]["e_100_mean"] for k, _, _ in eq_specs]
    eq_lbls = [lbl for _, lbl, _ in eq_specs]
    eq_cols = [c for _, _, c in eq_specs]

    x = np.arange(len(eq_specs))
    ax2.bar(
        x, eq_means, yerr=eq_sds, capsize=3.5, width=0.56,
        color=eq_cols, edgecolor="#1E293B", linewidth=0.75,
        error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
        zorder=3,
    )
    for xi, m, sd, e1 in zip(x, eq_means, eq_sds, eq_e100):
        top = m + sd + 0.025
        ax2.text(
            xi, top,
            f"{m:.3f}\n($E_{{100}}$={e1:.2f})",
            ha="center", va="bottom",
            fontsize=7.1,
            fontweight="bold" if xi == 0 else "normal",
            color="#0F172A",
        )

    ir_wx = eq_wx["inter_vs_rand"]
    pct_save = (1.0 - eq_w["inter"]["e_100_mean"] / eq_w["rand"]["e_100_mean"]) * 100.0
    # Place cleanly in upper-right over Random & Risk FIFO bars, well clear of v9.0 Static
    ax2.text(
        3.58, 1.28,
        f"+{ir_wx['mean_diff']:.3f} vs. Rand.\n"
        f"{ir_wx['wins']}/0/0 (p={ir_wx['p_value']:.1e})\n"
        f"−{pct_save:.1f}% effort",
        ha="right", va="top",
        fontsize=6.7, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#0F766E", lw=0.85),
        zorder=8,
    )

    ax2.set_title(f"(B) Equal-Risk Ties ($w_{{\\mathrm{{risk}}}}$=2.6, N={n_eq})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(eq_lbls, fontsize=8.2)
    ax2.set_ylabel("Weighted AUBC (mean ± SD)")
    ax2.set_xlim(-0.55, 3.66)
    ax2.set_ylim(0, 1.32)
    ax2.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax2.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.legend(
        handles, labels,
        loc="lower center", ncol=3, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 0.015),
        columnspacing=1.1, handlelength=2.0, fontsize=8.0,
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.90, bottom=0.35, wspace=0.26)

    for out_dir in OUT_DIRS:
        for ext in ("pdf", "png", "svg"):
            p = out_dir / f"fig2_v9_1_impact_queue_benchmark.{ext}"
            fig.savefig(p, dpi=300, facecolor="white")
        print(f"Saved fig2_v9_1_impact_queue_benchmark.{{pdf,png,svg}} -> {out_dir}")
    plt.close(fig)


if __name__ == "__main__":
    build_fig1()
    build_fig2()
