#!/usr/bin/env python3
"""Compute inter-annotator agreement between author and a second non-author peer on the 25 explicit prerequisite links."""
import argparse, csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALID_LABELS = {"VALID", "AMBIGUOUS", "WRONG"}
SHORT_MAP = {"V": "VALID", "A": "AMBIGUOUS", "W": "WRONG"}


def norm(val: str) -> str:
    s = (val or "").strip().upper()
    s = SHORT_MAP.get(s, s)
    if s not in VALID_LABELS:
        raise ValueError(f"Invalid label: {val!r} (expected VALID/AMBIGUOUS/WRONG or V/A/W)")
    return s


def cohens_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in VALID_LABELS)
    return 1.0 if pe == 1.0 else (po - pe) / (1.0 - pe)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--author-csv", default=str(ROOT / "eval_audit_human/v8_2_explicit_prereq/v8_2_explicit_prereq_ONLY_blind_packet_FILLED.csv"))
    p.add_argument("--peer-csv", default=str(ROOT / "eval_audit_human/v8_2_explicit_prereq/v8_2_explicit_prereq_annotator_B_blank.csv"))
    p.add_argument("--out-json", default=str(ROOT / "results/v8_2_explicit_prereq_dual_annotator_summary.json"))
    args = p.parse_args()

    a_rows = list(csv.DictReader(open(args.author_csv, encoding="utf-8")))
    b_rows = list(csv.DictReader(open(args.peer_csv, encoding="utf-8")))
    if len(a_rows) != len(b_rows):
        raise SystemExit(f"Row count mismatch: author={len(a_rows)} vs peer={len(b_rows)}")

    a_labels, b_labels, disagreements = [], [], []
    for ra, rb in zip(a_rows, b_rows):
        la = norm(ra.get("label_VALID_AMBIGUOUS_WRONG") or ra.get("label", ""))
        lb = norm(rb.get("label_VALID_AMBIGUOUS_WRONG") or rb.get("label", ""))
        a_labels.append(la)
        b_labels.append(lb)
        if la != lb:
            disagreements.append({"id": ra.get("blind_id") or ra.get("id"), "author": la, "peer": lb})

    n = len(a_labels)
    agree = sum(x == y for x, y in zip(a_labels, b_labels))
    out = {
        "n_edges": n,
        "raw_agreement": f"{agree}/{n} ({100.0 * agree / n:.1f}%)",
        "cohens_kappa": round(cohens_kappa(a_labels, b_labels), 3),
        "author_counts": {k: a_labels.count(k) for k in sorted(VALID_LABELS)},
        "peer_counts": {k: b_labels.count(k) for k in sorted(VALID_LABELS)},
        "disagreements": disagreements,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
