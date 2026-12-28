#!/usr/bin/env python3
"""
Generate SIGIR 2027 Demo Track v6 Figure 3 (`fig3_v6_unseen_and_sufficiency.{png,svg}`)
strictly from verified v6 JSON outputs while keeping all historical v5 figures untouched.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARCH = Path(__file__).resolve().parents[1]
FIG_DIR = ARCH / "sigir2027_v2" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

V6_JSON = json.loads((ARCH / "results/v6_complete_benchmarks.json").read_text(encoding="utf-8"))
B30_JSON = json.loads((ARCH / "results/v6_blind_30_audit_summary.json").read_text(encoding="utf-8"))
DIAG_JSON = json.loads((ARCH / "results/v2_diagnostic_130_eval.json").read_text(encoding="utf-8"))

INK = "#0F172A"
SLATE = "#475569"
BORDER = "#CBD5E1"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
AMBER = "#B45309"
RED = "#B91C1C"
PURPLE = "#6D28D9"
GRAY = "#94A3B8"

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
    "axes.edgecolor": BORDER,
    "axes.linewidth": 1.0,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "svg.fonttype": "none",
})


def build_fig3_v6() -> None:
    u6 = V6_JSON["unseen_6_syllabi_3way_and_blind30"]["per_file"]
    short_names = {
        "UEM_IEM_BTech_CSE_AIML_Detailed_Syllabus_2024_2028.pdf": "UEM/IEM AI&ML (PDF)",
        "berkeley_cs162_home.html": "Berkeley CS162 (HTML)",
        "berkeley_cs186_syllabus.html": "Berkeley CS186 (HTML)",
        "mit_65840_schedule.html": "MIT 6.5840 (HTML)",
        "stanford_cs224n_index.html": "Stanford CS224N (HTML)",
        "stanford_cs276_index.html": "Stanford CS276 (HTML)",
    }

    labels_a = [short_names[f["filename"]] for f in u6]
    naive_clean = [
        f["naive_outline_baseline"]["edges_count"]
        - f["naive_outline_baseline"]["edges_touching_admin_or_exam_rows"]
        for f in u6
    ]
    naive_admin = [f["naive_outline_baseline"]["edges_touching_admin_or_exam_rows"] for f in u6]
    naive_tot = [f["naive_outline_baseline"]["edges_count"] for f in u6]
    v6_seq = [f["v6_precedes_in_syllabus"] for f in u6]
    v6_pr = [f["v6_explicit_prose_prereq"] for f in u6]
    v6_tot = [f["v6_total_edges"] for f in u6]

    pq = DIAG_JSON["matched_phrasing_60"]["per_query"]
    n_mp = len(pq)

    def acc(col: str) -> tuple[int, float]:
        k = sum(1 for r in pq if r[col] == r["gold_3way"])
        return k, 100.0 * k / n_mp

    mp_specs = [
        ("First-Word Surface Rule", "surface_first_word_pred", RED),
        ("Legacy Heuristic CPU", "v1_pred", AMBER),
        ("Retrieval-Only Logit-3", "logit3_pred", AMBER),
        ("1-Feat Token Coverage", "v2_simple_max_tok_cov_only_pred", TEAL),
        ("6-Feat Frozen (Live)", "v2_pred", BLUE),
        ("5-Feat (No nc_idf_cov)", "v2_minus_nc_idf_cov_pred", PURPLE),
    ]
    mp_rows = [(lbl, *acc(col), col_hex) for lbl, col, col_hex in mp_specs]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.9, 3.9),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.45},
    )

    y_a = np.arange(len(labels_a))
    h = 0.36
    ax1.barh(y_a - h / 2, naive_clean, height=h, color=GRAY, edgecolor=INK, linewidth=0.7, label="Naive Row (non-admin)")
    ax1.barh(
        y_a - h / 2, naive_admin, left=naive_clean, height=h,
        color="#FCA5A5", edgecolor=RED, linewidth=0.7, hatch="///", label="Naive Admin/Exam Noise",
    )
    ax1.barh(y_a + h / 2, v6_seq, height=h, color=BLUE, edgecolor=INK, linewidth=0.8, label="v6 precedes_in_syllabus (77)")
    ax1.barh(
        y_a + h / 2, v6_pr, left=v6_seq, height=h,
        color=TEAL, edgecolor=INK, linewidth=0.8, label="v6 explicit prerequisite_of (27)",
    )
    ax1.axvline(0.25, color=RED, linestyle="--", linewidth=1.2, label="Prose-Only (0/6)")

    for i, (nt, na, vt, vp) in enumerate(zip(naive_tot, naive_admin, v6_tot, v6_pr)):
        if nt > 0:
            ax1.text(nt + 1.0, i - h / 2, f"{nt} ({na} adm)", va="center", ha="left", fontsize=7.8, color=SLATE)
        else:
            ax1.text(1.0, i - h / 2, "0", va="center", ha="left", fontsize=7.8, color=SLATE)
        lbl_v6 = f"{vt} ({vp} pr)" if vp > 0 else f"{vt}"
        ax1.text(vt + 1.0, i + h / 2, lbl_v6, va="center", ha="left", fontsize=8.3, fontweight="bold", color=BLUE)

    ax1.set_yticks(y_a)
    ax1.set_yticklabels(labels_a, fontsize=9.1)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 79)
    ax1.set_xticks([0, 15, 30, 45, 60])
    ax1.tick_params(axis="x", labelsize=9.0)

    b_cnt = B30_JSON["final_adjudicated_summary"]["overall"]["counts"]
    agree_pct = B30_JSON["inter_annotator_agreement"]["three_class_VALID_AMBIGUOUS_WRONG"]["percent_agreement"]
    ax1.set_xlabel(
        f"Extracted Edges (Dual Blind-30: {b_cnt['VALID']}/30 VALID, {b_cnt['AMBIGUOUS']} AMBIG., {b_cnt['WRONG']} WRONG; {agree_pct:.1f}% agree)",
        fontsize=8.2, fontweight="bold",
    )
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.48, 1.01),
        ncol=2, frameon=True, fontsize=7.4, columnspacing=0.75, handletextpad=0.35,
    )
    ax1.set_title("(A) 6 Unseen Real Syllabi: v6 Dual-Channel Schema", fontsize=10.5, fontweight="bold", pad=44)

    y_b = np.arange(len(mp_rows))
    ax2.barh(y_b, [r[2] for r in mp_rows], height=0.58, color=[r[3] for r in mp_rows], edgecolor=INK, linewidth=0.8)
    for i, (_, k, pct, _) in enumerate(mp_rows):
        ax2.text(pct + 1.8, i, f"{k}/{n_mp} ({pct:.1f}%)", va="center", ha="left", fontsize=8.9, fontweight="bold", color=INK)

    ax2.set_yticks(y_b)
    ax2.set_yticklabels([r[0] for r in mp_rows], fontsize=9.1)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 122)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9.0)
    ax2.axvline(100.0, color=BORDER, linestyle=":", linewidth=1.0)
    ax2.set_xlabel("3-Way Routing Accuracy on 60 Phrasing-Matched Queries", fontsize=8.8, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(B) Pre-Flight Sufficiency Boundary (n = 60)", fontsize=10.5, fontweight="bold", pad=44)

    stem = "fig3_v6_unseen_and_sufficiency"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.svg")


if __name__ == "__main__":
    build_fig3_v6()
