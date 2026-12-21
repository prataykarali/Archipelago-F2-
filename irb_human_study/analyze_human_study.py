#!/usr/bin/env python3
"""
Archipelago F2 — Automated IRB Human Study Analyzer (INF-17 / H4).

Reads a de-identified participant_scores.csv (columns:
  participant_id, ui_arm, task_id, task_type, verification_correct, time_sec, sus_score)
and computes:
  1. Per-arm Verification Accuracy (mean ± SD), Median Task Time, and SUS (mean ± SD).
  2. Paired Wilcoxon signed-rank test + 2,000-resample bootstrap 95% CI:
     Arm A (ARCHIPELAGO_F2) vs Arm B (HYBRID_RRF_UI) on Verification Accuracy.
  3. Two One-Sided Tests (TOST) non-inferiority on SUS (Arm A vs Arm B, margin = 5.0 pts)
     and paired comparison Arm A vs Arm C (STATIC_PROVENANCE_UI).
  4. Ready-to-paste LaTeX paragraph replacing [PENDING HUMAN STUDY] in manuscript/main.tex.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True, help="De-identified participant_scores.csv")
    ap.add_argument("--out-json", type=Path, default=Path("archipelago/results/irb_h4_results.json"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    req_cols = {"participant_id", "ui_arm", "task_id", "verification_correct", "time_sec", "sus_score"}
    missing = req_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Aggregate strictly at the independent unit = participant_id x ui_arm!
    per_p = (
        df.groupby(["participant_id", "ui_arm"], as_index=False)
        .agg(
            acc=("verification_correct", "mean"),
            med_time_s=("time_sec", "median"),
            sus=("sus_score", "mean"),
        )
    )
    piv_acc = per_p.pivot(index="participant_id", columns="ui_arm", values="acc").dropna()
    piv_sus = per_p.pivot(index="participant_id", columns="ui_arm", values="sus").dropna()
    n_participants = len(piv_acc)
    if n_participants < 3:
        raise ValueError(f"Need at least 3 paired participants across all 3 arms; found {n_participants}.")

    a_acc, b_acc, c_acc = (
        piv_acc["ARCHIPELAGO_F2"].values,
        piv_acc["HYBRID_RRF_UI"].values,
        piv_acc["STATIC_PROVENANCE_UI"].values,
    )
    a_sus, b_sus, c_sus = (
        piv_sus["ARCHIPELAGO_F2"].values,
        piv_sus["HYBRID_RRF_UI"].values,
        piv_sus["STATIC_PROVENANCE_UI"].values,
    )

    d_acc_ab, ci_acc_lo, ci_acc_hi = paired_bootstrap_ci(a_acc, b_acc)
    p_acc_ab = 1.0 if np.allclose(a_acc, b_acc) else float(stats.wilcoxon(a_acc - b_acc).pvalue)

    d_sus_ab, ci_sus_ab_lo, ci_sus_ab_hi = paired_bootstrap_ci(a_sus, b_sus)
    # Non-inferiority test: H0: mean(A - B) <= -5.0 vs H1: mean(A - B) > -5.0
    diff_sus_ab = a_sus - b_sus
    se_ab = float(np.std(diff_sus_ab, ddof=1) / np.sqrt(n_participants))
    t_ni = (float(np.mean(diff_sus_ab)) - (-5.0)) / max(se_ab, 1e-9)
    p_ni_sus = float(1.0 - stats.t.cdf(t_ni, df=n_participants - 1))

    d_sus_ac, ci_sus_ac_lo, ci_sus_ac_hi = paired_bootstrap_ci(a_sus, c_sus)
    p_sus_ac = 1.0 if np.allclose(a_sus, c_sus) else float(stats.wilcoxon(a_sus - c_sus).pvalue)

    h4_pass = (d_acc_ab >= 0.10 and p_acc_ab < 0.05 and p_ni_sus < 0.05)

    report = {
        "n_participants": int(n_participants),
        "arm_summary": {
            arm: {
                "verification_acc_mean": round(float(piv_acc[arm].mean()), 4),
                "verification_acc_sd": round(float(piv_acc[arm].std(ddof=1)), 4),
                "sus_mean": round(float(piv_sus[arm].mean()), 2),
                "sus_sd": round(float(piv_sus[arm].std(ddof=1)), 2),
            }
            for arm in ("ARCHIPELAGO_F2", "HYBRID_RRF_UI", "STATIC_PROVENANCE_UI")
        },
        "arm_a_vs_b_verification_acc": {
            "delta_pp": round(d_acc_ab * 100.0, 2),
            "ci95_pp": [round(ci_acc_lo * 100.0, 2), round(ci_acc_hi * 100.0, 2)],
            "wilcoxon_p": round(p_acc_ab, 6),
        },
        "arm_a_vs_b_sus_noninferiority_margin_5pts": {
            "delta_pts": round(d_sus_ab, 2),
            "ci95_pts": [round(ci_sus_ab_lo, 2), round(ci_sus_ab_hi, 2)],
            "noninferiority_p": round(p_ni_sus, 6),
        },
        "arm_a_vs_c_sus_usability": {
            "delta_pts": round(d_sus_ac, 2),
            "ci95_pts": [round(ci_sus_ac_lo, 2), round(ci_sus_ac_hi, 2)],
            "wilcoxon_p": round(p_sus_ac, 6),
        },
        "h4_pre_registered_status": "PASS" if h4_pass else "PARTIAL_OR_FAIL",
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    latex_snippet = (
        f"\\textbf{{H4 (INF-17 Human Study, $n={n_participants}$).}} "
        f"Across $n={n_participants}$ counterbalanced participants, Arm~A (Archipelago~F2) achieved "
        f"{piv_acc['ARCHIPELAGO_F2'].mean()*100:.1f}\\% $\\pm$ {piv_acc['ARCHIPELAGO_F2'].std(ddof=1)*100:.1f}\\% "
        f"source verification accuracy vs.\\ {piv_acc['HYBRID_RRF_UI'].mean()*100:.1f}\\% $\\pm$ {piv_acc['HYBRID_RRF_UI'].std(ddof=1)*100:.1f}\\% "
        f"for Arm~B (Hybrid RRF; $\\Delta = {d_acc_ab*100:+.1f}$\\,pp, 95\\% CI $[{ci_acc_lo*100:+.1f}, {ci_acc_hi*100:+.1f}]$, $p={p_acc_ab:.4f}$), "
        f"while achieving SUS {piv_sus['ARCHIPELAGO_F2'].mean():.1f} $\\pm$ {piv_sus['ARCHIPELAGO_F2'].std(ddof=1):.1f} "
        f"vs.\\ Arm~B ({piv_sus['HYBRID_RRF_UI'].mean():.1f} $\\pm$ {piv_sus['HYBRID_RRF_UI'].std(ddof=1):.1f}; non-inferiority $p={p_ni_sus:.4f}$) "
        f"and Arm~C Static Provenance ({piv_sus['STATIC_PROVENANCE_UI'].mean():.1f} $\\pm$ {piv_sus['STATIC_PROVENANCE_UI'].std(ddof=1):.1f}; "
        f"$\\Delta={d_sus_ac:+.1f}$, $p={p_sus_ac:.4f}$)."
    )
    print("\n=== DROP-IN LATEX PARAGRAPH FOR main.tex ===\n" + latex_snippet)


if __name__ == "__main__":
    main()
