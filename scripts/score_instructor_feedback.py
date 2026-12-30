#!/usr/bin/env python3
"""Deterministically score completed 5-minute instructor/TA live demo feedback rows."""
import argparse, csv, json, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=str(ROOT / "eval_audit_human/ta_microstudy/instructor_5min_feedback.csv"))
    p.add_argument("--out-json", default=str(ROOT / "results/instructor_5min_feedback_summary.json"))
    args = p.parse_args()

    rows = [r for r in csv.DictReader(open(args.input, encoding="utf-8")) if r["status"].strip().upper() == "COMPLETED"]
    if not rows:
        raise SystemExit("No COMPLETED rows found in instructor_5min_feedback.csv.")
    times = [float(r["time_seconds"]) for r in rows]
    clarity = [float(r["clarity_1to5"]) for r in rows]
    useful = [float(r["usefulness_1to5"]) for r in rows]
    caught = sum(1 for r in rows if r["spotted_and_quarantined_YES_NO"].strip().upper() == "YES")
    adopt = sum(1 for r in rows if r["would_use_preflight_YES_NO"].strip().upper() == "YES")
    out = {
        "n_completed": len(rows),
        "roles": [r["role"] for r in rows],
        "median_time_sec": round(statistics.median(times), 1),
        "quarantine_task_success": f"{caught}/{len(rows)}",
        "median_clarity_1to5": round(statistics.median(clarity), 2),
        "median_usefulness_1to5": round(statistics.median(useful), 2),
        "would_use_preflight": f"{adopt}/{len(rows)}",
        "feedback_quotes": [{"id": r["participant_id"], "role": r["role"], "quote": r["one_sentence_feedback"]} for r in rows],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
