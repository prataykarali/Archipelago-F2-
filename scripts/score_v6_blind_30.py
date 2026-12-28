#!/usr/bin/env python3
"""
Deterministic Single- and Dual-Annotator Scorer for Archipelago F2 v6 Blind-30 Audit (seed=2027).

Supports:
  1. Single-annotator scoring:
       python3 archipelago/scripts/score_v6_blind_30.py \
         --annotator-a archipelago/eval_audit_human/v6_unseen_syllabi/v6_blind_30_annotator_A.csv

  2. Dual-annotator inter-annotator agreement (Cohen's kappa) + disagreement export:
       python3 archipelago/scripts/score_v6_blind_30.py \
         --annotator-a archipelago/eval_audit_human/v6_unseen_syllabi/v6_blind_30_annotator_A.csv \
         --annotator-b archipelago/eval_audit_human/v6_unseen_syllabi/v6_blind_30_annotator_B.csv

  3. Dual-annotator kappa + final consensus adjudication summary:
       python3 archipelago/scripts/score_v6_blind_30.py \
         --annotator-a archipelago/eval_audit_human/v6_unseen_syllabi/v6_blind_30_annotator_A.csv \
         --annotator-b archipelago/eval_audit_human/v6_unseen_syllabi/v6_blind_30_annotator_B.csv \
         --adjudicated archipelago/eval_audit_human/v6_unseen_syllabi/v6_blind_30_adjudicated.csv

Outputs:
  - archipelago/results/v6_blind_30_audit_summary.json
  - archipelago/eval_audit_human/v6_unseen_syllabi/v6_disagreements_to_adjudicate.csv (when A & B differ)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

ARCH = Path(__file__).resolve().parents[1]
V6_DIR = ARCH / "eval_audit_human" / "v6_unseen_syllabi"
DEFAULT_KEY = V6_DIR / "v6_unseen_syllabi_blind_30_key.json"
DEFAULT_OUT_JSON = ARCH / "results" / "v6_blind_30_audit_summary.json"
DEFAULT_DISAGREE_CSV = V6_DIR / "v6_disagreements_to_adjudicate.csv"

CLASSES = ("VALID", "AMBIGUOUS", "WRONG")
LABEL_MAP = {
    "V": "VALID",
    "VALID": "VALID",
    "A": "AMBIGUOUS",
    "AMBIGUOUS": "AMBIGUOUS",
    "AMB": "AMBIGUOUS",
    "W": "WRONG",
    "WRONG": "WRONG",
    "NOISE": "WRONG",
    "NOISE_OR_WRONG": "WRONG",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half) * 100.0, 1), round(min(1.0, center + half) * 100.0, 1)]


def normalize_label(raw: str) -> str:
    tok = raw.strip().upper().replace("-", "_").replace(" ", "_")
    if tok not in LABEL_MAP:
        raise ValueError(
            f"Unrecognized human_label {raw!r}; expected VALID/AMBIGUOUS/WRONG (or shortcuts V/A/W)."
        )
    return LABEL_MAP[tok]


def load_annotations(csv_path: Path, expected_ids: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    labels: dict[str, str] = {}
    notes: dict[str, str] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            iid = row["item_id"].strip().upper()
            raw_lbl = (row.get("human_label") or "").strip()
            if raw_lbl:
                labels[iid] = normalize_label(raw_lbl)
            notes[iid] = (row.get("notes") or "").strip()
    missing = [iid for iid in expected_ids if iid not in labels]
    if missing:
        raise SystemExit(f"{csv_path}: missing human_label for {len(missing)} items: {missing}")
    extra = [iid for iid in labels if iid not in set(expected_ids)]
    if extra:
        raise SystemExit(f"{csv_path}: unexpected item_ids not in key: {extra}")
    return labels, notes


def cohens_kappa(y1: list[str], y2: list[str], classes: tuple[str, ...]) -> dict[str, Any]:
    n = len(y1)
    assert n == len(y2) and n > 0
    agree = sum(1 for a, b in zip(y1, y2) if a == b)
    p_o = agree / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    p_e = sum((c1[c] / n) * (c2[c] / n) for c in classes)
    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    matrix = {
        c_a: {c_b: sum(1 for a, b in zip(y1, y2) if a == c_a and b == c_b) for c_b in classes}
        for c_a in classes
    }
    return {
        "n": n,
        "agree_count": agree,
        "percent_agreement": round(100.0 * p_o, 1),
        "expected_agreement": round(100.0 * p_e, 1),
        "cohens_kappa": round(kappa, 4),
        "confusion_matrix_A_rows_B_cols": matrix,
    }


def summarize_subset(items: list[dict[str, Any]], labels: dict[str, str]) -> dict[str, Any]:
    n = len(items)
    cnt = Counter(labels[it["item_id"]] for it in items)
    v, a, w = cnt["VALID"], cnt["AMBIGUOUS"], cnt["WRONG"]
    return {
        "n": n,
        "counts": {"VALID": v, "AMBIGUOUS": a, "WRONG": w},
        "VALID": {"fraction": f"{v}/{n}", "pct": round(100.0 * v / n, 1) if n else 0.0, "wilson_ci95_pct": wilson_ci_95(v, n)},
        "AMBIGUOUS": {"fraction": f"{a}/{n}", "pct": round(100.0 * a / n, 1) if n else 0.0, "wilson_ci95_pct": wilson_ci_95(a, n)},
        "WRONG": {"fraction": f"{w}/{n}", "pct": round(100.0 * w / n, 1) if n else 0.0, "wilson_ci95_pct": wilson_ci_95(w, n)},
    }


def build_breakdown(items: list[dict[str, Any]], labels: dict[str, str]) -> dict[str, Any]:
    per_channel = {
        ch: summarize_subset([it for it in items if it["evidence_channel"] == ch], labels)
        for ch in sorted({it["evidence_channel"] for it in items})
    }
    per_relation = {
        rt: summarize_subset([it for it in items if it["relation_type"] == rt], labels)
        for rt in sorted({it["relation_type"] for it in items})
    }
    per_file = {
        fn: summarize_subset([it for it in items if it["source_file"] == fn], labels)
        for fn in sorted({it["source_file"] for it in items})
    }
    return {
        "overall": summarize_subset(items, labels),
        "per_evidence_channel": per_channel,
        "per_relation_type": per_relation,
        "per_source_file": per_file,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Archipelago F2 v6 blind-30 human audit (single or dual annotator).")
    ap.add_argument("--key", type=Path, default=DEFAULT_KEY, help="Path to v6_unseen_syllabi_blind_30_key.json")
    ap.add_argument("--annotator-a", type=Path, required=True, help="Completed Annotator A CSV")
    ap.add_argument("--annotator-b", type=Path, default=None, help="Optional independent Annotator B CSV for Cohen's kappa")
    ap.add_argument("--adjudicated", type=Path, default=None, help="Optional consensus adjudicated CSV (required for final dual score when A != B)")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON, help="Output summary JSON path")
    args = ap.parse_args()

    key_data = json.loads(args.key.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = key_data["items"]
    expected_ids = [it["item_id"] for it in items]

    labels_a, notes_a = load_annotations(args.annotator_a, expected_ids)

    summary: dict[str, Any] = {
        "version": "archipelago-f2-v6",
        "seed": key_data.get("seed", 2027),
        "n_labeled": len(items),
        "total_v6_unseen_edges": key_data.get("total_v6_unseen_edges"),
        "key_sha256": sha256_file(args.key),
        "annotator_a_csv": str(args.annotator_a),
        "annotator_a_sha256": sha256_file(args.annotator_a),
        "annotator_a_summary": build_breakdown(items, labels_a),
    }

    if args.annotator_b is not None:
        labels_b, notes_b = load_annotations(args.annotator_b, expected_ids)
        y1 = [labels_a[iid] for iid in expected_ids]
        y2 = [labels_b[iid] for iid in expected_ids]
        y1_bin = ["VALID" if v == "VALID" else "NON_VALID" for v in y1]
        y2_bin = ["VALID" if v == "VALID" else "NON_VALID" for v in y2]

        disagreements = [it for it in items if labels_a[it["item_id"]] != labels_b[it["item_id"]]]
        summary["annotator_b_csv"] = str(args.annotator_b)
        summary["annotator_b_sha256"] = sha256_file(args.annotator_b)
        summary["annotator_b_summary"] = build_breakdown(items, labels_b)
        summary["inter_annotator_agreement"] = {
            "three_class_VALID_AMBIGUOUS_WRONG": cohens_kappa(y1, y2, CLASSES),
            "binary_VALID_vs_NON_VALID": cohens_kappa(y1_bin, y2_bin, ("VALID", "NON_VALID")),
            "disagreement_count": len(disagreements),
            "disagreement_item_ids": [it["item_id"] for it in disagreements],
        }

        if disagreements:
            DEFAULT_DISAGREE_CSV.parent.mkdir(parents=True, exist_ok=True)
            with open(DEFAULT_DISAGREE_CSV, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "item_id", "source_file", "head", "relation_type", "tail",
                    "evidence_channel", "quote_span",
                    "annotator_a_label", "annotator_a_notes",
                    "annotator_b_label", "annotator_b_notes",
                    "human_label", "notes",
                ])
                for it in disagreements:
                    iid = it["item_id"]
                    w.writerow([
                        iid, it["source_file"], it["head"], it["relation_type"], it["tail"],
                        it["evidence_channel"], it["quote_span"],
                        labels_a[iid], notes_a[iid],
                        labels_b[iid], notes_b[iid],
                        "", "",
                    ])
            print(f"Wrote {len(disagreements)} disagreements to adjudicate -> {DEFAULT_DISAGREE_CSV}")

        if args.adjudicated is not None:
            labels_adj, _notes_adj = load_annotations(args.adjudicated, expected_ids)
            summary["adjudicated_csv"] = str(args.adjudicated)
            summary["adjudicated_sha256"] = sha256_file(args.adjudicated)
            summary["final_adjudicated_summary"] = build_breakdown(items, labels_adj)
            summary["mode"] = "dual_annotator_adjudicated"
        elif not disagreements:
            summary["final_adjudicated_summary"] = build_breakdown(items, labels_a)
            summary["mode"] = "dual_annotator_unanimous"
        else:
            summary["final_adjudicated_summary"] = None
            summary["mode"] = "dual_annotator_pending_adjudication"
    else:
        summary["final_adjudicated_summary"] = summary["annotator_a_summary"]
        summary["mode"] = "single_annotator"

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved v6 blind-30 summary -> {args.out_json}")


if __name__ == "__main__":
    main()
