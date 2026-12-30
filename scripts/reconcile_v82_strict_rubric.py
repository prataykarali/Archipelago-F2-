#!/usr/bin/env python3
"""Reconcile peer re-adjudication on the 10 rubric-sensitive v8.2 heldout edges."""
import argparse, csv, json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adjudicated", default=str(ROOT / "eval_audit_human/v8_2_heldout/v8_2_heldout_adjudicated.csv"))
    p.add_argument("--readj", default=str(ROOT / "eval_audit_human/v8_2_heldout/v8_2_strict_rubric_readjudication_10edges.csv"))
    p.add_argument("--gt-json", default=str(ROOT / "eval_audit_human/v8_2_heldout/per_file_recall_counts.json"))
    p.add_argument("--out-csv", default=str(ROOT / "eval_audit_human/v8_2_heldout/v8_2_heldout_adjudicated_strict_peer.csv"))
    p.add_argument("--out-json", default=str(ROOT / "results/v8_2_heldout_strict_peer_summary.json"))
    args = p.parse_args()

    adj = list(csv.DictReader(open(args.adjudicated, encoding="utf-8")))
    readj = {r["blind_id"]: r for r in csv.DictReader(open(args.readj, encoding="utf-8"))}
    gt = {k: v for k, v in json.loads(Path(args.gt_json).read_text()).items() if not k.startswith("_")}

    missing = [bid for bid, r in readj.items() if r["peer_consensus_strict_label"].strip().upper() not in {"VALID", "AMBIGUOUS", "WRONG"}]
    if missing:
        raise SystemExit(f"ERROR: Unfilled peer_consensus_strict_label for: {missing}")

    updated = []
    for r in adj:
        r2 = dict(r)
        if r["blind_id"] in readj:
            r2["label_VALID_AMBIGUOUS_WRONG"] = readj[r["blind_id"]]["peer_consensus_strict_label"].strip().upper()
            r2["notes"] = (r2.get("notes", "") + " | Strict peer re-adjudication: " + readj[r["blind_id"]]["peer_rationale"].strip()).strip(" |")
        updated.append(r2)

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(adj[0].keys()))
        w.writeheader()
        w.writerows(updated)

    counts = Counter(r["label_VALID_AMBIGUOUS_WRONG"] for r in updated)
    by_file = Counter(r["source_file"] for r in updated if r["label_VALID_AMBIGUOUS_WRONG"] == "VALID")
    tot_gt = sum(gt.values())
    micro = 100.0 * counts["VALID"] / tot_gt
    macro = sum(100.0 * by_file[fn] / g for fn, g in gt.items()) / len(gt)
    summary = {
        "n_edges": len(updated),
        "counts": dict(counts),
        "valid_pct": round(100.0 * counts["VALID"] / len(updated), 1),
        "micro_recall_pct": round(micro, 1),
        "macro_recall_pct": round(macro, 1),
        "per_file_valid": {fn: by_file[fn] for fn in gt},
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
