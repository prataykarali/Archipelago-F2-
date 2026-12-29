#!/usr/bin/env python3
"""
Deterministic Single- and Dual-Annotator Scorer for Archipelago F2 v8.2 Frozen Unseen Full-Census Audit (n = 73/73).

Computes:
  - Per-annotator and consensus VALID / AMBIGUOUS / WRONG precision with Wilson 95% CIs
  - Full-schedule adjacency verification rate
  - 3-class and binary (VALID vs. NON-VALID) Cohen's kappa + raw percent agreement
  - Breakdown by evidence_channel (SYLLABUS_SEQUENCE vs EXPLICIT_PROSE) and document format (HTML vs PDF)
  - Exact per-file precision and exact micro/macro recall (since n = 73/73 is a 100% census)
  - Disagreement CSV export for independent peer consensus adjudication (author excluded)
  - Ready-to-paste LaTeX summary snippet for sigir2027_v2/main.tex
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ARCH = Path(__file__).resolve().parents[1]
HELDOUT_DIR = ARCH / "eval_audit_human" / "v8_2_heldout"
DEFAULT_KEY = HELDOUT_DIR / "v8_2_heldout_key.json"
DEFAULT_EVAL = ARCH / "results" / "v8_2_heldout_eval.json"
DEFAULT_ANNOTATOR_A = HELDOUT_DIR / "v8_2_heldout_annotator_A.csv"
DEFAULT_ANNOTATOR_B = HELDOUT_DIR / "v8_2_heldout_annotator_B.csv"
DEFAULT_ADJUDICATED = HELDOUT_DIR / "v8_2_heldout_adjudicated.csv"
DEFAULT_RECALL_JSON = HELDOUT_DIR / "per_file_recall_counts.json"
DEFAULT_OUT_JSON = ARCH / "results" / "v8_2_heldout_audit_summary.json"
DEFAULT_DISAGREE_CSV = HELDOUT_DIR / "v8_2_disagreements_to_adjudicate.csv"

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
}
ADJ_MAP = {
    "Y": "YES",
    "YES": "YES",
    "TRUE": "YES",
    "1": "YES",
    "N": "NO",
    "NO": "NO",
    "FALSE": "NO",
    "0": "NO",
    "NA": "NA",
    "N/A": "NA",
    "": "NA",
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
        raise ValueError(f"Unrecognized label {raw!r}; expected VALID/AMBIGUOUS/WRONG (or V/A/W).")
    return LABEL_MAP[tok]


def normalize_adj(raw: str) -> str:
    tok = raw.strip().upper()
    if tok not in ADJ_MAP:
        raise ValueError(f"Unrecognized full_schedule_adjacent value {raw!r}; expected YES/NO/NA.")
    return ADJ_MAP[tok]


def load_annotations(csv_path: Path, expected_ids: list[str]) -> dict[str, dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bid = (row.get("blind_id") or row.get("item_id") or "").strip().upper()
            raw_lbl = (row.get("label_VALID_AMBIGUOUS_WRONG") or row.get("human_label") or "").strip()
            if not raw_lbl:
                continue
            records[bid] = {
                "label": normalize_label(raw_lbl),
                "adjacent": normalize_adj(row.get("full_schedule_adjacent_YES_NO_NA") or ""),
                "error_category": (row.get("error_category_if_not_valid") or "").strip().upper(),
                "notes": (row.get("notes") or "").strip(),
            }
    missing = [i for i in expected_ids if i not in records]
    if missing:
        raise ValueError(
            f"{csv_path} is missing labels for {len(missing)}/{len(expected_ids)} items: {missing[:10]}"
        )
    return records


def load_recall_truth(recall_json: Path | None, recall_csv: Path | None) -> dict[str, int] | None:
    if recall_json:
        raw = json.loads(recall_json.read_text(encoding="utf-8"))
        return {k: int(v) for k, v in raw.items() if not k.startswith("_") and v is not None}
    if recall_csv:
        out: dict[str, int] = {}
        with open(recall_csv, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fn = (row.get("source_file") or "").strip()
                val = (row.get("ground_truth_valid_edges_INTEGER") or "").strip()
                if fn and val != "":
                    out[fn] = int(val)
        return out or None
    return None


def cohens_kappa(seq_a: list[str], seq_b: list[str], categories: tuple[str, ...]) -> dict[str, Any]:
    n = len(seq_a)
    assert n == len(seq_b) and n > 0
    agree = sum(1 for a, b in zip(seq_a, seq_b) if a == b)
    po = agree / n
    ca, cb = Counter(seq_a), Counter(seq_b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in categories)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    q = len(categories)
    pis = [(ca[c] + cb[c]) / (2.0 * n) for c in categories]
    pe_ac1 = (1.0 / (q - 1)) * sum(p * (1.0 - p) for p in pis) if q > 1 else 0.0
    ac1 = 1.0 if abs(1.0 - pe_ac1) < 1e-12 else (po - pe_ac1) / (1.0 - pe_ac1)
    conf = {r: {c: 0 for c in categories} for r in categories}
    for a, b in zip(seq_a, seq_b):
        conf[a][b] += 1
    return {
        "n": n,
        "agree_count": agree,
        "percent_agreement": round(po * 100.0, 1),
        "expected_agreement": round(pe * 100.0, 1),
        "cohens_kappa": round(kappa, 4),
        "gwets_ac1": round(ac1, 4),
        "confusion_matrix_A_rows_B_cols": conf,
    }


def summarize_records(
    records: dict[str, dict[str, str]],
    key_map: dict[str, dict[str, Any]],
    all_files: list[str],
    extracted_counts: dict[str, int],
    recall_truth: dict[str, int] | None = None,
) -> dict[str, Any]:
    ids = sorted(key_map.keys())

    def block(sub_ids: list[str]) -> dict[str, Any]:
        c = Counter(records[i]["label"] for i in sub_ids)
        m = len(sub_ids)
        out: dict[str, Any] = {"n": m, "counts": {cls: c[cls] for cls in CLASSES}}
        for cls in CLASSES:
            out[cls] = {
                "fraction": f"{c[cls]}/{m}",
                "pct": round(100.0 * c[cls] / m, 1) if m else 0.0,
                "wilson_ci95_pct": wilson_ci_95(c[cls], m),
            }
        return out

    seq_ids = [i for i in ids if key_map[i].get("evidence_channel") == "SYLLABUS_SEQUENCE"]
    adj_counts = Counter(records[i]["adjacent"] for i in seq_ids)
    adj_denom = adj_counts["YES"] + adj_counts["NO"]
    adj_summary = {
        "n_sequence_edges": len(seq_ids),
        "YES": adj_counts["YES"],
        "NO": adj_counts["NO"],
        "NA_or_blank": adj_counts["NA"],
        "adjacent_pct_of_checked": round(100.0 * adj_counts["YES"] / adj_denom, 1) if adj_denom else None,
    }

    by_channel: dict[str, list[str]] = defaultdict(list)
    by_format: dict[str, list[str]] = defaultdict(list)
    by_file: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        by_channel[key_map[i].get("evidence_channel", "UNKNOWN")].append(i)
        by_format[key_map[i].get("format", "UNKNOWN").upper()].append(i)
        by_file[key_map[i].get("source_file", "UNKNOWN")].append(i)

    err_cats = Counter(
        records[i]["error_category"] or "UNSPECIFIED"
        for i in ids
        if records[i]["label"] != "VALID"
    )

    per_file_out: dict[str, Any] = {}
    macro_recalls: list[float] = []
    tot_tp = 0.0
    tot_gt = 0
    for fn in all_files:
        sub = by_file.get(fn, [])
        entry = block(sub) if sub else {
            "n": 0,
            "counts": {c: 0 for c in CLASSES},
            "VALID": {"fraction": "0/0", "pct": None, "wilson_ci95_pct": [0.0, 0.0]},
        }
        entry["total_extracted_in_file"] = extracted_counts.get(fn, 0)
        if recall_truth and fn in recall_truth:
            gt = int(recall_truth[fn])
            entry["ground_truth_valid_edges"] = gt
            if entry["total_extracted_in_file"] == 0:
                tp = 0.0
                rec = 0.0 if gt > 0 else 100.0
            else:
                prec_frac = (entry["counts"]["VALID"] / entry["n"]) if entry["n"] else 0.0
                tp = prec_frac * entry["total_extracted_in_file"]
                rec = round(min(100.0, 100.0 * tp / gt), 1) if gt > 0 else 0.0
            entry["true_positives"] = round(tp, 2)
            entry["recall_pct"] = rec
            macro_recalls.append(rec)
            tot_tp += tp
            tot_gt += gt
        per_file_out[fn] = entry

    summary: dict[str, Any] = {
        "overall": block(ids),
        "full_schedule_adjacency": adj_summary,
        "per_evidence_channel": {ch: block(sids) for ch, sids in sorted(by_channel.items())},
        "per_format": {fmt: block(sids) for fmt, sids in sorted(by_format.items())},
        "per_source_file": per_file_out,
        "error_categories_non_valid": dict(err_cats),
    }
    if recall_truth and tot_gt > 0:
        summary["recall_aggregate"] = {
            "num_files_with_gt": len(macro_recalls),
            "total_ground_truth_valid_edges": tot_gt,
            "total_true_positives": round(tot_tp, 2),
            "micro_recall_pct": round(min(100.0, 100.0 * tot_tp / tot_gt), 1),
            "macro_recall_pct_across_all_files": round(sum(macro_recalls) / len(macro_recalls), 1),
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Score Archipelago F2 v8.2 frozen unseen full-census blind audit. "
        "Running with no arguments uses the bundled repo-relative dual-peer, adjudicated, and recall files."
    )
    ap.add_argument("--key", type=Path, default=DEFAULT_KEY)
    ap.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL)
    ap.add_argument(
        "--annotator-a",
        type=Path,
        default=None,
        help="Peer A blind CSV (defaults to eval_audit_human/v8_2_heldout/v8_2_heldout_annotator_A.csv when omitted).",
    )
    ap.add_argument(
        "--annotator-b",
        type=Path,
        default=None,
        help="Peer B blind CSV (defaults to bundled v8_2_heldout_annotator_B.csv when --annotator-a is omitted).",
    )
    ap.add_argument(
        "--adjudicated",
        type=Path,
        default=None,
        help="Adjudicated consensus CSV (defaults to bundled v8_2_heldout_adjudicated.csv when --annotator-a is omitted).",
    )
    ap.add_argument(
        "--recall-json",
        type=Path,
        default=None,
        help="Per-file recall GT JSON (defaults to bundled per_file_recall_counts.json when neither recall flag is set).",
    )
    ap.add_argument("--recall-csv", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--disagreements-csv", type=Path, default=DEFAULT_DISAGREE_CSV)
    args = ap.parse_args()

    using_default_bundle = args.annotator_a is None
    if args.annotator_a is None:
        args.annotator_a = DEFAULT_ANNOTATOR_A
    if using_default_bundle:
        if args.annotator_b is None and DEFAULT_ANNOTATOR_B.exists():
            args.annotator_b = DEFAULT_ANNOTATOR_B
        if args.adjudicated is None and DEFAULT_ADJUDICATED.exists():
            args.adjudicated = DEFAULT_ADJUDICATED
    if args.recall_json is None and args.recall_csv is None and DEFAULT_RECALL_JSON.exists():
        args.recall_json = DEFAULT_RECALL_JSON

    key_map: dict[str, dict[str, Any]] = json.loads(args.key.read_text(encoding="utf-8"))
    eval_data = json.loads(args.eval_json.read_text(encoding="utf-8"))
    all_files = [f["filename"] for f in eval_data["per_file"]]
    extracted_counts = {f["filename"]: int(f["n_edges"]) for f in eval_data["per_file"]}
    recall_truth = load_recall_truth(args.recall_json, args.recall_csv)

    expected_ids = sorted(key_map.keys())
    rec_a = load_annotations(args.annotator_a, expected_ids)

    out: dict[str, Any] = {
        "parser_version": "v8.2_frozen",
        "parser_sha256": eval_data.get("frozen_parser_sha256"),
        "seed": 2027,
        "census_mode": "100pct_full_census",
        "num_heldout_files": len(all_files),
        "n_audited_edges": len(expected_ids),
        "total_extracted_edges_across_files": eval_data["totals"]["edges"],
        "key_sha256": sha256_file(args.key),
        "annotator_a_csv": str(args.annotator_a),
        "annotator_a_sha256": sha256_file(args.annotator_a),
        "annotator_a_summary": summarize_records(rec_a, key_map, all_files, extracted_counts, recall_truth),
    }

    if args.annotator_b:
        rec_b = load_annotations(args.annotator_b, expected_ids)
        out["annotator_b_csv"] = str(args.annotator_b)
        out["annotator_b_sha256"] = sha256_file(args.annotator_b)
        out["annotator_b_summary"] = summarize_records(rec_b, key_map, all_files, extracted_counts, recall_truth)

        la = [rec_a[i]["label"] for i in expected_ids]
        lb = [rec_b[i]["label"] for i in expected_ids]
        ba = ["VALID" if x == "VALID" else "NON_VALID" for x in la]
        bb = ["VALID" if x == "VALID" else "NON_VALID" for x in lb]

        disagreements = [i for i in expected_ids if rec_a[i]["label"] != rec_b[i]["label"]]
        out["inter_annotator_agreement"] = {
            "three_class_VALID_AMBIGUOUS_WRONG": cohens_kappa(la, lb, CLASSES),
            "binary_VALID_vs_NON_VALID": cohens_kappa(ba, bb, ("VALID", "NON_VALID")),
            "disagreement_count": len(disagreements),
            "disagreement_blind_ids": disagreements,
        }

        if disagreements:
            args.disagreements_csv.parent.mkdir(parents=True, exist_ok=True)
            with open(args.disagreements_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "blind_id", "source_file", "head", "relation_type", "tail", "quote_span",
                    "peer_A_label", "peer_A_adjacent", "peer_A_notes",
                    "peer_B_label", "peer_B_adjacent", "peer_B_notes",
                    "consensus_label", "consensus_adjacent", "consensus_notes",
                ])
                for i in disagreements:
                    m = key_map[i]
                    w.writerow([
                        i, m["source_file"], m["head"], m["relation_type"], m["tail"], m["quote_span"],
                        rec_a[i]["label"], rec_a[i]["adjacent"], rec_a[i]["notes"],
                        rec_b[i]["label"], rec_b[i]["adjacent"], rec_b[i]["notes"],
                        "", "", "",
                    ])
            print(f"Wrote {len(disagreements)} disagreements to {args.disagreements_csv}")

    if args.adjudicated:
        rec_adj = load_annotations(args.adjudicated, expected_ids)
        out["adjudicated_csv"] = str(args.adjudicated)
        out["adjudicated_sha256"] = sha256_file(args.adjudicated)
        out["final_adjudicated_summary"] = summarize_records(
            rec_adj, key_map, all_files, extracted_counts, recall_truth
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved summary to {args.out_json}")

    target = out.get("final_adjudicated_summary") or out["annotator_a_summary"]
    ov = target["overall"]
    v = ov["VALID"]
    adj = target["full_schedule_adjacency"]
    print("\n=== READY-TO-PASTE LATEX SUMMARY ===")
    if "inter_annotator_agreement" in out:
        iaa = out["inter_annotator_agreement"]
        k3 = iaa["three_class_VALID_AMBIGUOUS_WRONG"]
        kb = iaa["binary_VALID_vs_NON_VALID"]
        print(
            f"IAA: raw agreement {k3['agree_count']}/{k3['n']} ({k3['percent_agreement']}\\%), "
            f"Gwet's AC1 $={k3['gwets_ac1']:.4f}$, "
            f"3-class $\\kappa{{=}}{k3['cohens_kappa']:.4f}$, binary $\\kappa{{=}}{kb['cohens_kappa']:.4f}$."
        )
    print(
        f"Precision (VALID): {v['fraction']} ({v['pct']}\\%, Wilson 95\\% CI "
        f"$[{v['wilson_ci95_pct'][0]}\\%, {v['wilson_ci95_pct'][1]}\\%]$); "
        f"AMBIGUOUS: {ov['AMBIGUOUS']['fraction']}; WRONG: {ov['WRONG']['fraction']}."
    )
    print(
        f"Full-schedule adjacency: {adj['YES']}/{adj['YES'] + adj['NO']} "
        f"({adj['adjacent_pct_of_checked']}\\%) sequence edges verified adjacent in full HTML/PDF."
    )
    for fmt, fblock in target["per_format"].items():
        fv = fblock["VALID"]
        print(f"  Format {fmt}: VALID={fv['fraction']} ({fv['pct']}%), Wilson CI={fv['wilson_ci95_pct']}")
    for fn, fdata in target["per_source_file"].items():
        rec_str = f", recall={fdata['recall_pct']}%" if "recall_pct" in fdata else ""
        print(f"  - {fn}: extracted={fdata['total_extracted_in_file']}, VALID={fdata['VALID']['fraction']} ({fdata['VALID']['pct']}%){rec_str}")


if __name__ == "__main__":
    main()
