#!/usr/bin/env python3
"""
Deterministic Scorer for Frozen-v8.2 Explicit-Prerequisite Unseen Expansion Audit.

Computes exact VALID / AMBIGUOUS / WRONG fractions, Wilson 95% CIs, per-format & per-file
breakdowns, and optional micro/macro recall from `EXPLICIT_PREREQ_RECALL_TEMPLATE.csv`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = REPO_ROOT / "eval_audit_human" / "v8_2_explicit_prereq_expansion_v2"


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1))


def main() -> int:
    ap = argparse.ArgumentParser(description="Score filled explicit-prerequisite unseen expansion CSV")
    ap.add_argument(
        "--blind-csv", type=Path, default=DEFAULT_DIR / "v8_2_explicit_prereq_ONLY_blind_packet.csv"
    )
    ap.add_argument(
        "--recall-csv", type=Path, default=DEFAULT_DIR / "EXPLICIT_PREREQ_RECALL_TEMPLATE.csv"
    )
    ap.add_argument(
        "--out-json", type=Path, default=DEFAULT_DIR / "v8_2_explicit_prereq_audit_summary.json"
    )
    args = ap.parse_args()

    rows = list(csv.DictReader(args.blind_csv.open("r", encoding="utf-8")))
    counts: Counter[str] = Counter()
    by_fmt: dict[str, Counter[str]] = defaultdict(Counter)
    by_file: dict[str, Counter[str]] = defaultdict(Counter)
    unlabeled: list[str] = []
    for r in rows:
        lbl = (r.get("label") or "").strip().upper()
        if lbl not in {"VALID", "AMBIGUOUS", "WRONG"}:
            unlabeled.append(r["edge_id"])
            continue
        counts[lbl] += 1
        by_fmt[r.get("format", "?")][lbl] += 1
        by_file[r.get("file", "?")][lbl] += 1

    if unlabeled:
        raise SystemExit(
            f"ERROR: {len(unlabeled)} unlabeled/invalid rows (must be VALID, AMBIGUOUS, or WRONG): {unlabeled[:10]}"
        )

    n = len(rows)
    v = counts["VALID"]
    a = counts["AMBIGUOUS"]
    w = counts["WRONG"]
    v_ci = wilson_ci95(v, n)

    summary: dict[str, object] = {
        "n_edges": n,
        "VALID": {"count": v, "pct": round(100.0 * v / n, 1) if n else 0.0, "wilson_ci95_pct": list(v_ci)},
        "AMBIGUOUS": {
            "count": a,
            "pct": round(100.0 * a / n, 1) if n else 0.0,
            "wilson_ci95_pct": list(wilson_ci95(a, n)),
        },
        "WRONG": {
            "count": w,
            "pct": round(100.0 * w / n, 1) if n else 0.0,
            "wilson_ci95_pct": list(wilson_ci95(w, n)),
        },
        "by_format": {k: dict(c) for k, c in sorted(by_fmt.items())},
        "by_file": {k: dict(c) for k, c in sorted(by_file.items())},
    }

    if args.recall_csv.exists():
        r_rows = list(csv.DictReader(args.recall_csv.open("r", encoding="utf-8")))
        filled = [r for r in r_rows if (r.get("true_mandatory_explicit_prereqs") or "").strip().isdigit()]
        if filled:
            tot_true = sum(int(r["true_mandatory_explicit_prereqs"]) for r in filled)
            tot_valid = sum(
                int(r["valid_extracted_explicit_prereqs"] or by_file[r["filename"]]["VALID"])
                for r in filled
            )
            per_file_rec = [
                int(r["valid_extracted_explicit_prereqs"] or by_file[r["filename"]]["VALID"])
                / int(r["true_mandatory_explicit_prereqs"])
                for r in filled
                if int(r["true_mandatory_explicit_prereqs"]) > 0
            ]
            summary["recall"] = {
                "files_with_ground_truth": len(filled),
                "micro_recall_num": tot_valid,
                "micro_recall_den": tot_true,
                "micro_recall_pct": round(100.0 * tot_valid / tot_true, 1) if tot_true else 0.0,
                "macro_recall_pct": round(100.0 * sum(per_file_rec) / len(per_file_rec), 1)
                if per_file_rec
                else 0.0,
            }

    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"EXPLICIT_PROSE Audit Result (n={n}):")
    print(f"  VALID:     {v}/{n} ({round(100.0 * v / n, 1) if n else 0.0}%, Wilson 95% CI [{v_ci[0]}%, {v_ci[1]}%])")
    print(f"  AMBIGUOUS: {a}/{n} ({round(100.0 * a / n, 1) if n else 0.0}%)")
    print(f"  WRONG:     {w}/{n} ({round(100.0 * w / n, 1) if n else 0.0}%)")
    if "recall" in summary:
        rc = summary["recall"]  # type: ignore[assignment]
        print(
            f"  Recall:    {rc['micro_recall_num']}/{rc['micro_recall_den']} "
            f"({rc['micro_recall_pct']}% micro / {rc['macro_recall_pct']}% macro)"
        )
    print(f"Saved: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
