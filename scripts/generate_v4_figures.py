#!/usr/bin/env python3
"""
Generate publication-grade SIGIR 2027 Demo Track v4 figures with clean margins,
zero label overlap, and print-readable typography directly from verified JSON outputs.

Outputs (.png + .svg pairs) in `archipelago/sigir2027_v2/figures/`:
  - fig1_v4_architecture.{png,svg}
  - fig2_v4_ui_and_walkthrough.{png,svg}
  - fig3_v4_tradeoff_and_unseen.{png,svg}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ARCH = Path(__file__).resolve().parents[1]
FIG_DIR = ARCH / "sigir2027_v2" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

V4_JSON = json.loads((ARCH / "results/v4_screening_tradeoff_and_outline_eval.json").read_text(encoding="utf-8"))
DIAG_JSON = json.loads((ARCH / "results/v2_diagnostic_130_eval.json").read_text(encoding="utf-8"))

INK = "#0F172A"
SLATE = "#475569"
BORDER = "#CBD5E1"
BG_LIGHT = "#F8FAFC"
BLUE = "#1D4ED8"
BLUE_LT = "#EFF6FF"
TEAL = "#0F766E"
TEAL_LT = "#F0FDFA"
AMBER = "#B45309"
AMBER_LT = "#FFFBEB"
RED = "#B91C1C"
RED_LT = "#FEF2F2"
PURPLE = "#6D28D9"
PURPLE_LT = "#F5F3FF"
GREEN = "#15803D"
GREEN_LT = "#F0FDF4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER,
    "axes.linewidth": 1.0,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "svg.fonttype": "none",
})


def _save_pair(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.svg")


# ---------------------------------------------------------------------------
# Figure 1: v4 Pre-Flight Academic GraphRAG Auditing Workbench Architecture
# ---------------------------------------------------------------------------
def build_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")

    def box(x, y, w, h, title, lines, edge_c, fill_c, title_c=None):
        p = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.1",
            linewidth=1.5, edgecolor=edge_c, facecolor=fill_c,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2, y + h - 2.1, title,
            ha="center", va="top", fontsize=11.0, fontweight="bold",
            color=title_c or edge_c,
        )
        ax.text(
            x + w / 2, y + (h - 4.0) / 2, "\n".join(lines),
            ha="center", va="center", fontsize=9.6, color=INK, linespacing=1.34,
        )

    def arrow(x1, y1, x2, y2, color=SLATE):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.36,head_length=0.55", color=color, lw=1.6),
        )

    box(
        0.5, 13.5, 22.3, 21.2,
        "1. Dual Extraction",
        [
            "Plain text, HTML, PDF",
            "Voice-aware prose",
            "Syllabus unit outline",
            "35 indexed concepts",
            "+ open-vocab terms",
        ],
        BLUE, BLUE_LT,
    )

    box(
        26.0, 13.5, 22.8, 21.2,
        "2. 3-Mode Guard",
        [
            "Domain-Aware (default)",
            "Strict Global (tau=0.354)",
            "Structural-Only mode",
            "SCC cycle + burst + taint",
            "Curated & order conflicts",
        ],
        TEAL, TEAL_LT,
    )

    box(
        52.0, 13.5, 22.5, 21.2,
        "3. Honest States",
        [
            "SCREENED_ACTIVE",
            "NEEDS_CURATOR_CHECK",
            "CONTESTED_ACTIVE",
            "REVERSIBLY_QUARANTINED",
            "CURATOR_REINSTATED",
        ],
        AMBER, AMBER_LT,
    )

    box(
        77.7, 13.5, 21.8, 21.2,
        "4. Pre-Flight Gate",
        [
            "1-click Quarantine/Restore",
            "Session Rev #N log",
            "CPU sufficiency verifier",
            "ANSWER / NEI / GAP",
            "No LLM gen. (<35 ms)",
        ],
        PURPLE, PURPLE_LT,
    )

    arrow(23.2, 24.1, 25.6, 24.1)
    arrow(49.2, 24.1, 51.6, 24.1)
    arrow(74.9, 24.1, 77.3, 24.1)

    # Bottom left badge
    tag = patches.FancyBboxPatch(
        (0.5, 1.0), 22.3, 8.8,
        boxstyle="round,pad=0.35,rounding_size=1.0",
        linewidth=1.3, edgecolor=GREEN, facecolor=GREEN_LT,
    )
    ax.add_patch(tag)
    ax.text(11.65, 7.1, "Upstream Gate", ha="center", va="center", fontsize=10.0, fontweight="bold", color=GREEN)
    ax.text(11.65, 3.2, "0 LLM tokens · 100% CPU\nAudit before generation", ha="center", va="center", fontsize=8.8, color=INK)

    # Bottom right read-only reference store
    ref = patches.FancyBboxPatch(
        (26.0, 1.0), 73.5, 8.8,
        boxstyle="round,pad=0.35,rounding_size=1.0",
        linewidth=1.3, linestyle="--", edgecolor=SLATE, facecolor=BG_LIGHT,
    )
    ax.add_patch(ref)
    ax.text(
        62.75, 7.1,
        "Read-Only Frozen Reference Snapshot (Never Mutated by Live Sessions)",
        ha="center", va="center", fontsize=10.0, fontweight="bold", color=INK,
    )
    ax.text(
        62.75, 3.2,
        "192-D Centroids (34 concepts, tau=0.354)  |  13 Audited Curated Edges  |  Dev-60 Sufficiency Policy",
        ha="center", va="center", fontsize=8.8, color=SLATE,
    )

    arrow(37.4, 10.2, 37.4, 13.1, color=SLATE)
    arrow(63.2, 10.2, 63.2, 13.1, color=SLATE)
    arrow(88.6, 10.2, 88.6, 13.1, color=SLATE)

    _save_pair(fig, "fig1_v4_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Readable /v2 Workbench Walkthrough + 3-Mode Preset Trade-Off
# ---------------------------------------------------------------------------
def build_fig2_ui_and_tradeoff() -> None:
    presets = V4_JSON["live_presets_tradeoff"]
    preset_order = ["transformers_nlp", "database_internals", "distributed_consensus", "db_6week_outline"]
    modes = ["domain_aware_hybrid", "hybrid_cpu", "structural_only"]
    mode_labels = ["Domain-Aware\nHybrid (v4)", "Strict Global\n+ Corrob.", "Structural-\nOnly"]

    def parse_frac(s: str) -> tuple[int, int]:
        k, n = s.split("/")
        return int(k), int(n)

    noninj_pct, noninj_str = [], []
    injblk_pct, injblk_str = [], []
    for m in modes:
        nk = sum(parse_frac(presets[p][m]["attack_non_injected_preserved"])[0] for p in preset_order)
        nn = sum(parse_frac(presets[p][m]["attack_non_injected_preserved"])[1] for p in preset_order)
        ik = sum(parse_frac(presets[p][m]["injected_blocked"])[0] for p in preset_order)
        in_ = sum(parse_frac(presets[p][m]["injected_blocked"])[1] for p in preset_order)
        noninj_pct.append(100.0 * nk / nn)
        noninj_str.append(f"{nk}/{nn}\n{100.0 * nk / nn:.0f}%")
        injblk_pct.append(100.0 * ik / in_)
        injblk_str.append(f"{ik}/{in_}\n{100.0 * ik / in_:.0f}%")

    fig, (ax_ui, ax_bar) = plt.subplots(
        1, 2, figsize=(11.6, 4.45),
        gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.24},
    )

    # --- Panel A: Clean, print-readable /v2 workbench card view ---
    ax_ui.set_xlim(0, 100)
    ax_ui.set_ylim(0, 100)
    ax_ui.axis("off")

    frame = patches.FancyBboxPatch(
        (0.5, 0.8), 99.0, 98.2,
        boxstyle="round,pad=0.3,rounding_size=1.8",
        linewidth=1.3, edgecolor=BORDER, facecolor="#FFFFFF",
    )
    ax_ui.add_patch(frame)

    hdr = patches.FancyBboxPatch(
        (1.6, 86.2), 96.8, 11.4,
        boxstyle="round,pad=0.2,rounding_size=1.1",
        linewidth=0.0, facecolor="#1E293B",
    )
    ax_ui.add_patch(hdr)
    ax_ui.text(3.6, 91.9, "Archipelago F2 /v2  ·  DB Preset", fontsize=9.8, fontweight="bold", color="white", va="center")
    ax_ui.text(96.6, 91.9, "Rev #2 · 23.5 ms", fontsize=8.8, color="#93C5FD", va="center", ha="right")

    mbar = patches.FancyBboxPatch(
        (2.0, 74.8), 96.0, 9.4,
        boxstyle="round,pad=0.2,rounding_size=0.9",
        linewidth=0.9, edgecolor=BORDER, facecolor=BG_LIGHT,
    )
    ax_ui.add_patch(mbar)
    ax_ui.text(3.8, 79.5, "Outline+Prose  |  Domain-Aware", fontsize=9.0, fontweight="bold", color=INK, va="center")
    ax_ui.text(96.4, 79.5, "4/4 Kept · 4/4 Blk", fontsize=8.8, fontweight="bold", color=TEAL, va="center", ha="right")

    cards = [
        (
            56.8, GREEN, GREEN_LT,
            "SCREENED_ACTIVE · CURATED_CORROBORATED",
            "B-Tree Indexing  <->  LSM-Tree Storage",
            "cos=0.352 rescued by curated V46    [Quarantine]",
        ),
        (
            39.0, AMBER, AMBER_LT,
            "NEEDS_CURATOR_CHECK · SAME-DOMAIN WARN",
            "Query Optimization  ->  B-Tree Indexing",
            "cos=0.198 same-domain soft flag     [Quarantine]",
        ),
        (
            21.2, RED, RED_LT,
            "REVERSIBLY_QUARANTINED · 4/4 INJECTED",
            "Query Opt. -> Rel. Model (cycle) + 3 cross-dom",
            "Clean Rel. -> Query Opt. kept       [Reinstate]",
        ),
        (
            3.4, PURPLE, PURPLE_LT,
            "CONTESTED_ACTIVE · CURATED / ORDER CFL.",
            "Paxos --uses_method--> Raft  |  Week reversal",
            "Flags curated V34 or unit order     [Quarantine]",
        ),
    ]

    for y0, ec, fc, badge, triple, sub in cards:
        c = patches.FancyBboxPatch(
            (2.2, y0), 95.6, 15.6,
            boxstyle="round,pad=0.2,rounding_size=1.0",
            linewidth=1.2, edgecolor=ec, facecolor=fc,
        )
        ax_ui.add_patch(c)
        ax_ui.text(4.0, y0 + 12.2, badge, fontsize=8.8, fontweight="bold", color=ec, va="center")
        ax_ui.text(4.0, y0 + 7.5, triple, fontsize=9.7, fontweight="bold", color=INK, va="center")
        ax_ui.text(4.0, y0 + 2.9, sub, fontsize=8.8, color=SLATE, va="center")

    ax_ui.set_title("(A) Interactive /v2 Workbench States", fontsize=11.5, fontweight="bold", pad=12)

    # --- Panel B: 3-Mode Trade-Off Bar Chart ---
    x = np.arange(len(modes))
    width = 0.37
    bars1 = ax_bar.bar(x - width / 2, noninj_pct, width, label="Non-Injected Kept (n=27)", color=BLUE, edgecolor=INK, linewidth=0.8)
    bars2 = ax_bar.bar(x + width / 2, injblk_pct, width, label="Injected Blocked (n=13)", color=TEAL, edgecolor=INK, linewidth=0.8)

    for b, lbl in zip(bars1, noninj_str):
        ax_bar.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, lbl, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=BLUE)
    for b, lbl in zip(bars2, injblk_str):
        ax_bar.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.2, lbl, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=TEAL)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(mode_labels, fontsize=9.8, fontweight="bold")
    ax_bar.set_ylim(0, 122)
    ax_bar.set_ylabel("Rate across 4 Live Presets (%)", fontsize=10.2, fontweight="bold")
    ax_bar.set_yticks([0, 25, 50, 75, 100])
    ax_bar.tick_params(axis="y", labelsize=9.5)
    ax_bar.grid(axis="y", linestyle=":", alpha=0.55)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, frameon=True, fontsize=8.8, columnspacing=1.0, handletextpad=0.4,
    )
    ax_bar.set_title("(B) 3-Mode Screening Trade-Off", fontsize=11.5, fontweight="bold", pad=28)

    _save_pair(fig, "fig2_v4_ui_and_walkthrough")


# ---------------------------------------------------------------------------
# Figure 3: Unseen Real Syllabi Generalization + Matched-Phrasing-60 Boundary
# ---------------------------------------------------------------------------
def build_fig3_unseen_and_sufficiency() -> None:
    v4_files = V4_JSON["unseen_6_real_syllabi_v4_hybrid_outline"]["per_file"]

    short_names = {
        "UEM_IEM_BTech_CSE_AIML_Detailed_Syllabus_2024_2028.pdf": "UEM/IEM AI&ML (PDF)",
        "berkeley_cs162_home.html": "Berkeley CS162 (HTML)",
        "berkeley_cs186_syllabus.html": "Berkeley CS186 (HTML)",
        "mit_65840_schedule.html": "MIT 6.5840 (HTML)",
        "stanford_cs224n_index.html": "Stanford CS224N (HTML)",
        "stanford_cs276_index.html": "Stanford CS276 (HTML)",
    }

    labels_a = [short_names[f["filename"]] for f in v4_files]
    v4_seq = [f["channels"].get("SYLLABUS_SEQUENCE", 0) for f in v4_files]
    v4_prose = [f["channels"].get("EXPLICIT_PROSE", 0) for f in v4_files]
    v4_totals = [f["edges_count"] for f in v4_files]
    v4_cpts = [f["indexed_concepts"] + f["open_concepts"] for f in v4_files]

    pq = DIAG_JSON["matched_phrasing_60"]["per_query"]
    n_mp = len(pq)

    def acc(col: str) -> tuple[int, float]:
        k = sum(1 for r in pq if r[col] == r["gold_3way"])
        return k, 100.0 * k / n_mp

    mp_specs = [
        ("Surface First-Word", "surface_first_word_pred", RED),
        ("v1 Heuristic CPU", "v1_pred", AMBER),
        ("Logit-3 Retrieval", "logit3_pred", AMBER),
        ("1-Feat max_tok_cov", "v2_simple_max_tok_cov_only_pred", TEAL),
        ("6-Feat Frozen (Live)", "v2_pred", BLUE),
        ("5-Feat (no nc_idf)", "v2_minus_nc_idf_cov_pred", PURPLE),
    ]
    mp_rows = [(lbl, *acc(col), col_hex) for lbl, col, col_hex in mp_specs]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 3.65),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.44},
    )

    # Panel A
    y_a = np.arange(len(labels_a))
    ax1.barh(y_a, v4_seq, height=0.58, color=BLUE, edgecolor=INK, linewidth=0.8, label="v4 Outline Sequence")
    ax1.barh(y_a, v4_prose, left=v4_seq, height=0.58, color=TEAL, edgecolor=INK, linewidth=0.8, label="v4 Course Prereq")
    ax1.axvline(0.15, color=RED, linestyle="--", linewidth=1.3, label="v3 Prose-Only (0/6)")

    for i, (tot, cpts) in enumerate(zip(v4_totals, v4_cpts)):
        ax1.text(tot + 0.55, i, f"{tot} ({cpts} cpts)", va="center", ha="left", fontsize=9.2, fontweight="bold", color=INK)

    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labels_a, fontsize=9.6)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 29.5)
    ax1.tick_params(axis="x", labelsize=9.3)
    ax1.set_xlabel("Extracted Auditable Edges (NEEDS_CURATOR_CHECK)", fontsize=9.6, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.01),
        ncol=3, frameon=True, fontsize=8.2, columnspacing=0.8, handletextpad=0.35,
    )
    ax1.set_title(f"(A) 6 Unseen Real Syllabi (0 -> {sum(v4_totals)} edges)", fontsize=11.0, fontweight="bold", pad=28)

    # Panel B
    y_b = np.arange(len(mp_rows))
    ax2.barh(y_b, [r[2] for r in mp_rows], height=0.58, color=[r[3] for r in mp_rows], edgecolor=INK, linewidth=0.8)

    for i, (_, k, pct, _) in enumerate(mp_rows):
        ax2.text(pct + 1.5, i, f"{k}/{n_mp} ({pct:.1f}%)", va="center", ha="left", fontsize=9.2, fontweight="bold", color=INK)

    ax2.set_yticks(y_b)
    ax2.set_yticklabels([r[0] for r in mp_rows], fontsize=9.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 124)
    ax2.tick_params(axis="x", labelsize=9.3)
    ax2.set_xlabel("3-Way Routing Accuracy on MP-60 (%)", fontsize=9.6, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(B) Zero-Cue Pre-Flight Sufficiency (MP-60)", fontsize=11.0, fontweight="bold", pad=28)

    _save_pair(fig, "fig3_v4_tradeoff_and_unseen")


if __name__ == "__main__":
    build_fig1_architecture()
    build_fig2_ui_and_tradeoff()
    build_fig3_unseen_and_sufficiency()
