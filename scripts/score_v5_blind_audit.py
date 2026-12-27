#!/usr/bin/env python3
"""
Deterministic scorer for the 30-edge stratified blind unseen-syllabus audit (`seed=2027`).

Accepts either:
  1. A completed CSV (`--csv archipelago/eval_audit_human/v5_unseen_syllabi_blind_30_completed.csv`)
     with `human_label` in {STRICT_PREREQ, VALID_SEQUENCE_ONLY, NOISE_OR_WRONG} (or shortcuts P/S/N), OR
  2. A compact inline mapping string (`--inline "S01:P, S02:S, ..."`).

Computes exact counts, proportions, and 95% Wilson score confidence intervals for:
  - Strict conceptual prerequisite precision (`STRICT_PREREQ / N`)
  - Substantive syllabus-ordering precision (`(STRICT_PREREQ + VALID_SEQUENCE_ONLY) / N`)
  - Noise/error rate (`NOISE_OR_WRONG / N`)
plus per-channel and per-file breakdowns, saving `archipelago/results/v5_blind_30_audit_summary.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

ARCH = Path(__file__).resolve().parents[1]
BLIND_CSV = ARCH / "eval_audit_human/v5_unseen_syllabi_blind_30.csv"
BLIND_KEY = ARCH / "eval_audit_human/v5_unseen_syllabi_blind_30_key.json"
OUT_CSV = ARCH / "eval_audit_human/v5_unseen_syllabi_blind_30_completed.csv"
OUT_JSON = ARCH / "results/v5_blind_30_audit_summary.json"

LABEL_MAP = {
    "P": "STRICT_PREREQ",
    "STRICT_PREREQ": "STRICT_PREREQ",
    "PREREQ": "STRICT_PREREQ",
    "S": "VALID_SEQUENCE_ONLY",
    "VALID_SEQUENCE_ONLY": "VALID_SEQUENCE_ONLY",
    "SEQ": "VALID_SEQUENCE_ONLY",
    "SEQUENCE": "VALID_SEQUENCE_ONLY",
    "N": "NOISE_OR_WRONG",
    "NOISE_OR_WRONG": "NOISE_OR_WRONG",
    "NOISE": "NOISE_OR_WRONG",
    "WRONG": "NOISE_OR_WRONG",
}


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1))


def normalize_label(raw: str) -> str:
    tok = raw.strip().upper().replace("-", "_").replace(" ", "_")
    if tok not in LABEL_MAP:
        raise ValueError(f"Unrecognized blind label {raw!r}; expected P/S/N or STRICT_PREREQ/VALID_SEQUENCE_ONLY/NOISE_OR_WRONG.")
    return LABEL_MAP[tok]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=None, help="Completed CSV with human_label column")
    ap.add_argument("--inline", type=str, default=None, help='Compact string like "S01:P, S02:S, ..."')
    args = ap.parse_args()

    key_data = json.loads(BLIND_KEY.read_text(encoding="utf-8"))
    items = key_data["items"]
    by_id = {it["item_id"]: it for it in items}

    labels: dict[str, str] = {}
    notes: dict[str, str] = {}

    if args.inline:
        for m in re.finditer(r"(S\d{2})\s*[:=\-]\s*([A-Za-z_]+)", args.inline):
            iid = m.group(1).upper()
            labels[iid] = normalize_label(m.group(2))
    elif args.csv:
        with open(args.csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                iid = row["item_id"].strip().upper()
                if row.get("human_label", "").strip():
                    labels[iid] = normalize_label(row["human_label"])
                notes[iid] = row.get("notes", "").strip()
    else:
        raise SystemExit("Provide either --csv or --inline.")

    missing = [iid for iid in by_id if iid not in labels]
    if missing:
        raise SystemExit(f"Missing labels for {len(missing)} items: {missing}")

    # Write completed CSV
    with open(BLIND_CSV, encoding="utf-8") as fin:
        rows = list(csv.DictReader(fin))
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fout:
        w = csv.DictWriter(fout, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            iid = r["item_id"].strip().upper()
            r["human_label"] = labels[iid]
            if notes.get(iid):
                r["notes"] = notes[iid]
            w.writerow(r)

    n = len(items)
    cnt = Counter(labels.values())
    n_p = cnt["STRICT_PREREQ"]
    n_s = cnt["VALID_SEQUENCE_ONLY"]
    n_n = cnt["NOISE_OR_WRONG"]
    n_substantive = n_p + n_s

    per_channel: dict[str, Any] = {}
    for ch in sorted({it["evidence_channel"] for it in items}):
        sub = [it for it in items if it["evidence_channel"] == ch]
        cc = Counter(labels[it["item_id"]] for it in sub)
        sn = len(sub)
        per_channel[ch] = {
            "n": sn,
            "strict_prereq": cc["STRICT_PREREQ"],
            "valid_sequence_only": cc["VALID_SEQUENCE_ONLY"],
            "noise_or_wrong": cc["NOISE_OR_WRONG"],
            "strict_prereq_pct": round(100.0 * cc["STRICT_PREREQ"] / sn, 1),
            "strict_prereq_ci95": list(wilson_ci_95(cc["STRICT_PREREQ"], sn)),
            "substantive_pct": round(100.0 * (cc["STRICT_PREREQ"] + cc["VALID_SEQUENCE_ONLY"]) / sn, 1),
            "substantive_ci95": list(wilson_ci_95(cc["STRICT_PREREQ"] + cc["VALID_SEQUENCE_ONLY"], sn)),
        }

    per_file: dict[str, Any] = {}
    for fn in sorted({it["source_file"] for it in items}):
        sub = [it for it in items if it["source_file"] == fn]
        cc = Counter(labels[it["item_id"]] for it in sub)
        per_file[fn] = {
            "n": len(sub),
            "strict_prereq": cc["STRICT_PREREQ"],
            "valid_sequence_only": cc["VALID_SEQUENCE_ONLY"],
            "noise_or_wrong": cc["NOISE_OR_WRONG"],
        }

    summary = {
        "seed": key_data["seed"],
        "n_labeled": n,
        "total_v5_unseen_edges": key_data["total_v5_unseen_edges"],
        "counts": {
            "STRICT_PREREQ": n_p,
            "VALID_SEQUENCE_ONLY": n_s,
            "NOISE_OR_WRONG": n_n,
        },
        "strict_prereq_precision": {
            "fraction": f"{n_p}/{n}",
            "pct": round(100.0 * n_p / n, 1),
            "wilson_ci95_pct": list(wilson_ci_95(n_p, n)),
        },
        "substantive_syllabus_order_precision": {
            "fraction": f"{n_substantive}/{n}",
            "pct": round(100.0 * n_substantive / n, 1),
            "wilson_ci95_pct": list(wilson_ci_95(n_substantive, n)),
        },
        "noise_or_wrong_rate": {
            "fraction": f"{n_n}/{n}",
            "pct": round(100.0 * n_n / n, 1),
            "wilson_ci95_pct": list(wilson_ci_95(n_n, n)),
        },
        "per_channel": per_channel,
        "per_file": per_file,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved completed CSV -> {OUT_CSV}")
    print(f"Saved summary JSON  -> {OUT_JSON}")


if __name__ == "__main__":
    main()
