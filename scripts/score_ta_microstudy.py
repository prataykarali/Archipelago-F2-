#!/usr/bin/env python3
"""Deterministic scorer for the Archipelago F2 15-minute TA / Instructor micro-study (Reviewer 2 M3).

Reads eval_audit_human/ta_microstudy/ta_microstudy_log_template.csv (or a filled copy),
strictly filters to rows with status == COMPLETED, validates paired within-subject
completeness (archipelago_v2 vs. manual_text), computes paired time/accuracy/usefulness
statistics, and emits JSON + Markdown + LaTeX summary blocks.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


REQUIRED_COLUMNS = {
    "participant_id",
    "role",
    "status",
    "condition",
    "task_id",
    "order_idx",
    "time_sec",
    "injected_caught",
    "injected_total",
    "clean_preserved",
    "clean_total",
    "study_order_correct",
    "confidence_1_to_5",
    "usefulness_1_to_5",
    "would_use_before_indexing",
    "notes",
}


def _parse_float(val: str, field: str, pid: str) -> float:
    try:
        return float(val.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float for {field} on participant {pid}: {val!r}") from exc


def _parse_int(val: str, field: str, pid: str) -> int:
    try:
        return int(val.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid int for {field} on participant {pid}: {val!r}") from exc


def _parse_bool(val: str, field: str, pid: str) -> bool:
    norm = val.strip().upper()
    if norm in {"YES", "TRUE", "1", "Y"}:
        return True
    if norm in {"NO", "FALSE", "0", "N"}:
        return False
    raise ValueError(f"Invalid boolean for {field} on participant {pid}: {val!r}")


def score_microstudy(csv_path: Path) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("CSV file has no header row.")
        missing_cols = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(f"CSV missing required columns: {sorted(missing_cols)}")

        by_participant: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        pending_rows = 0
        for row in reader:
            status = (row.get("status") or "").strip().upper()
            if status != "COMPLETED":
                pending_rows += 1
                continue
            pid = row["participant_id"].strip()
            cond = row["condition"].strip()
            if cond not in {"archipelago_v2", "manual_text"}:
                raise ValueError(f"Unexpected condition {cond!r} for {pid}")
            if cond in by_participant[pid]:
                raise ValueError(f"Duplicate condition {cond!r} for {pid}")

            rec = {
                "participant_id": pid,
                "role": row["role"].strip(),
                "condition": cond,
                "task_id": row["task_id"].strip(),
                "order_idx": _parse_int(row["order_idx"], "order_idx", pid),
                "time_sec": _parse_float(row["time_sec"], "time_sec", pid),
                "injected_caught": _parse_int(row["injected_caught"], "injected_caught", pid),
                "injected_total": _parse_int(row["injected_total"], "injected_total", pid),
                "clean_preserved": _parse_int(row["clean_preserved"], "clean_preserved", pid),
                "clean_total": _parse_int(row["clean_total"], "clean_total", pid),
                "study_order_correct": _parse_bool(
                    row["study_order_correct"], "study_order_correct", pid
                ),
                "confidence_1_to_5": _parse_float(
                    row["confidence_1_to_5"], "confidence_1_to_5", pid
                ),
                "usefulness_1_to_5": (
                    _parse_float(row["usefulness_1_to_5"], "usefulness_1_to_5", pid)
                    if (row.get("usefulness_1_to_5") or "").strip()
                    else None
                ),
                "would_use_before_indexing": (
                    _parse_bool(row["would_use_before_indexing"], "would_use_before_indexing", pid)
                    if (row.get("would_use_before_indexing") or "").strip()
                    else None
                ),
                "notes": (row.get("notes") or "").strip(),
            }
            if not (0 <= rec["injected_caught"] <= rec["injected_total"]):
                raise ValueError(f"injected_caught out of range for {pid}/{cond}")
            if not (0 <= rec["clean_preserved"] <= rec["clean_total"]):
                raise ValueError(f"clean_preserved out of range for {pid}/{cond}")
            by_participant[pid][cond] = rec

    paired_pids = sorted(
        pid for pid, conds in by_participant.items()
        if "archipelago_v2" in conds and "manual_text" in conds
    )
    incomplete_pids = sorted(set(by_participant.keys()) - set(paired_pids))

    if not paired_pids:
        return {
            "status": "NO_COMPLETED_PARTICIPANTS",
            "n_paired_participants": 0,
            "incomplete_participants": incomplete_pids,
            "pending_rows": pending_rows,
        }

    def summarize_cond(cond_name: str) -> dict[str, Any]:
        recs = [by_participant[pid][cond_name] for pid in paired_pids]
        times = [r["time_sec"] for r in recs]
        inj_caught = sum(r["injected_caught"] for r in recs)
        inj_total = sum(r["injected_total"] for r in recs)
        cln_kept = sum(r["clean_preserved"] for r in recs)
        cln_total = sum(r["clean_total"] for r in recs)
        order_ok = sum(1 for r in recs if r["study_order_correct"])
        confs = [r["confidence_1_to_5"] for r in recs]
        return {
            "n_participants": len(recs),
            "time_sec_median": round(statistics.median(times), 1),
            "time_sec_mean": round(statistics.mean(times), 1),
            "time_sec_min": round(min(times), 1),
            "time_sec_max": round(max(times), 1),
            "injected_caught": inj_caught,
            "injected_total": inj_total,
            "injected_catch_rate_pct": round(100.0 * inj_caught / inj_total, 1),
            "clean_preserved": cln_kept,
            "clean_total": cln_total,
            "clean_preserve_rate_pct": round(100.0 * cln_kept / cln_total, 1),
            "study_order_correct_count": order_ok,
            "study_order_correct_pct": round(100.0 * order_ok / len(recs), 1),
            "confidence_median": round(statistics.median(confs), 2),
            "confidence_mean": round(statistics.mean(confs), 2),
        }

    f2_stats = summarize_cond("archipelago_v2")
    man_stats = summarize_cond("manual_text")

    time_deltas = [
        by_participant[pid]["manual_text"]["time_sec"]
        - by_participant[pid]["archipelago_v2"]["time_sec"]
        for pid in paired_pids
    ]
    time_speedups = [
        by_participant[pid]["manual_text"]["time_sec"]
        / max(by_participant[pid]["archipelago_v2"]["time_sec"], 1e-6)
        for pid in paired_pids
    ]
    usefulness_vals = [
        by_participant[pid]["archipelago_v2"]["usefulness_1_to_5"]
        for pid in paired_pids
        if by_participant[pid]["archipelago_v2"]["usefulness_1_to_5"] is not None
    ]
    adopt_vals = [
        by_participant[pid]["archipelago_v2"]["would_use_before_indexing"]
        for pid in paired_pids
        if by_participant[pid]["archipelago_v2"]["would_use_before_indexing"] is not None
    ]
    f2_first = sum(
        1 for pid in paired_pids if by_participant[pid]["archipelago_v2"]["order_idx"] == 1
    )

    roles = defaultdict(int)
    for pid in paired_pids:
        roles[by_participant[pid]["archipelago_v2"]["role"]] += 1

    use_med = round(statistics.median(usefulness_vals), 2) if usefulness_vals else None
    use_mean = round(statistics.mean(usefulness_vals), 2) if usefulness_vals else None
    adopt_yes = sum(1 for x in adopt_vals if x) if adopt_vals else 0

    latex_snippet = (
        f"\\textbf{{Pilot TA/Instructor Micro-Study ($n{{=}}{len(paired_pids)}$).}} "
        f"In a counterbalanced within-subject pilot ({len(paired_pids)} non-author CS TAs/instructors), "
        f"Archipelago F2 reduced median audit time from {man_stats['time_sec_median']}~s (manual text) "
        f"to {f2_stats['time_sec_median']}~s (median speedup {round(statistics.median(time_speedups), 2)}$\\times$), "
        f"caught {f2_stats['injected_caught']}/{f2_stats['injected_total']} ({f2_stats['injected_catch_rate_pct']}\\%) "
        f"injected attacks vs.\\ {man_stats['injected_caught']}/{man_stats['injected_total']} "
        f"({man_stats['injected_catch_rate_pct']}\\%) manually while preserving "
        f"{f2_stats['clean_preserved']}/{f2_stats['clean_total']} ({f2_stats['clean_preserve_rate_pct']}\\%) clean links "
        f"(vs.\\ {man_stats['clean_preserved']}/{man_stats['clean_total']}), "
        f"and achieved median usefulness {use_med}/5 ({adopt_yes}/{len(adopt_vals)} would use before indexing)."
    )

    return {
        "status": "OK",
        "n_paired_participants": len(paired_pids),
        "roles": dict(roles),
        "counterbalance_f2_first_count": f2_first,
        "incomplete_participants": incomplete_pids,
        "pending_rows": pending_rows,
        "archipelago_v2": f2_stats,
        "manual_text": man_stats,
        "paired_comparison": {
            "median_time_saved_sec": round(statistics.median(time_deltas), 1),
            "mean_time_saved_sec": round(statistics.mean(time_deltas), 1),
            "median_speedup_x": round(statistics.median(time_speedups), 2),
            "faster_with_archipelago_count": sum(1 for d in time_deltas if d > 0),
        },
        "usefulness_1_to_5": {
            "n": len(usefulness_vals),
            "median": use_med,
            "mean": use_mean,
            "min": min(usefulness_vals) if usefulness_vals else None,
            "max": max(usefulness_vals) if usefulness_vals else None,
        },
        "would_use_before_indexing": {
            "yes": adopt_yes,
            "n": len(adopt_vals),
        },
        "latex_snippet": latex_snippet,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score Archipelago F2 TA/instructor micro-study CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("eval_audit_human/ta_microstudy/ta_microstudy_log_template.csv"),
        help="Path to micro-study CSV file.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write JSON summary.",
    )
    args = parser.parse_args()

    result = score_microstudy(args.input)
    print(json.dumps(result, indent=2))
    if args.out_json is not None and result.get("status") == "OK":
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
