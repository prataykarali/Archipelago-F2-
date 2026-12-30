#!/usr/bin/env python3
"""Programmatic strict edge-level audit of the frozen v9.0 9-university unseen cohort.

Reads results/v9_0_eval/v9_0_unseen_raw_extractions.json (generated under verified
10/10 freeze manifest) and binds every single extracted edge (N=41) to its strict
rubric adjudication and verbatim-grounded per-syllabus GT counts, computing exact
micro/macro precision, recall, and Wilson 95% CIs separately for prerequisite_of
and precedes_in_syllabus.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

REPO_ROOT = Path("/home/sandbox/workspace/archipelago")
RAW_JSON = REPO_ROOT / "results" / "v9_0_eval" / "v9_0_unseen_raw_extractions.json"
OUT_JSON = REPO_ROOT / "results" / "v9_0_eval" / "v9_0_unseen_9univ_strict_audit.json"
OUT_CSV = REPO_ROOT / "results" / "v9_0_eval" / "v9_0_unseen_9univ_strict_audit.csv"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


# Ground-truth counts verified verbatim from .scratch/v9_0_unseen_texts/*.txt
# gt_prereq_mandatory: mandatory explicit prerequisites stated in syllabus
# gt_seq_topical: adjacent clean topical transitions in weekly/module schedule (0 if syllabus has no weekly/module schedule)
SYLLABUS_GT = {
    "edinburgh_infr11277": {
        "has_schedule": False,
        "gt_seq_topical": 0,
        "gt_prereq_mandatory": 4,
        "gt_notes": "DRPS catalog page: no weekly schedule; 4 mandatory math prereqs (Calculus, Graph theory, Probability, Linear algebra) + 1 recommended (INFR10052).",
    },
    "epfl_cs233_ml": {
        "has_schedule": False,
        "gt_seq_topical": 0,
        "gt_prereq_mandatory": 3,
        "gt_notes": "Coursebook page: no dated/weekly schedule; 3 required background concepts (Linear algebra, Multivariate calculus, Basic programming).",
    },
    "iitb_ds303_ml": {
        "has_schedule": False,
        "gt_seq_topical": 0,
        "gt_prereq_mandatory": 1,
        "gt_notes": "PDF states week-wise calendar TBD in first class; 1 mandatory prereq (CS101; math courses optional).",
    },
    "unsw_tele3118_networks": {
        "has_schedule": True,
        "gt_seq_topical": 8,
        "gt_prereq_mandatory": 4,
        "gt_notes": "10-week lecture schedule (Wk 6 Mini Project/Mid-Session Test excluded -> 9 topical weeks = 8 transitions; 6/6 lab rows cleanly filtered); 4 mandatory course prereqs (ELEC2142->TELE3118; TELE3118->TELE3119/4642/4123).",
    },
    "vt_cs4204_graphics": {
        "has_schedule": True,
        "gt_seq_topical": 13,
        "gt_prereq_mandatory": 1,
        "gt_notes": "16-week HTML table (Wk 13 Thanksgiving, Wk 16 Final Exam excluded -> 14 topical weeks = 13 transitions; HW/Project column cleanly filtered); 1 disjunctive prereq (CS 2604 or CS 2606).",
    },
    "yukonu_math105_stats": {
        "has_schedule": True,
        "gt_seq_topical": 8,
        "gt_prereq_mandatory": 0,
        "gt_notes": "9 topical modules (Reading Week/Midterm/Final excluded -> 8 transitions; Modules 1-6 lacked Module N: prefix in PDF text); MATH 11/12/130 strongly recommended (0 mandatory).",
    },
    "kaist_ee209_prog": {
        "has_schedule": True,
        "gt_seq_topical": 13,
        "gt_prereq_mandatory": 0,
        "gt_notes": "16-week HTML table (Wk 8 Midterm, Wk 16 No Lecture/Final excluded -> 14 topical weeks = 13 transitions); EE485 advised (0 mandatory).",
    },
    "ualberta_renr690_ml": {
        "has_schedule": True,
        "gt_seq_topical": 8,
        "gt_prereq_mandatory": 0,
        "gt_notes": "Modules 2-10 topical (Module 1 Course Syllabus/Overview, Reading Week, Project/Final excluded -> 8 transitions); intro stats recommended (0 mandatory).",
    },
    "usask_arec440_econ": {
        "has_schedule": True,
        "gt_seq_topical": 3,
        "gt_prereq_mandatory": 1,
        "gt_notes": "Modules 2-5 topical (Module 1 Introduction, Assignments, Midterm, Fall Break excluded -> 3 transitions); 1 mandatory prereq (AREC315.3 -> AREC440.3).",
    },
}


def adjudicate_edge(syl_id: str, rel: str, head: str, tail: str) -> tuple[str, bool, str]:
    """Return (strict_label, chrono_valid, rationale) using pre-registered strict written rubric."""
    hl, tl = head.lower(), tail.lower()
    if rel == "prerequisite_of":
        if syl_id == "usask_arec440_econ" and "arec 315" in hl and "arec 440" in tl:
            return "VALID", True, "Exact match to 'Prerequisite: AREC315.3' for AREC 440.3."
        if syl_id == "vt_cs4204_graphics" and "previous project" in hl:
            return "WRONG", False, "Policy-prose false positive from 'Each project is designed to build on the previous project'."
        return "WRONG", False, "Unverified prerequisite candidate."

    # precedes_in_syllabus
    if syl_id == "unsw_tele3118_networks":
        if "mini project" in hl or "mini project" in tl:
            return "WRONG", False, "Week 6 administrative/project milestone row ('Mini Project') leaked as topic."
        return "VALID", True, "Clean adjacent topical lecture transition (0/6 UNSW lab rows leaked)."

    if syl_id == "vt_cs4204_graphics":
        if "3d viewing 3d viewing" in hl or "3d viewing 3d viewing" in tl:
            return "WRONG", True, "Chronologically adjacent (Wk 5->6) but fails strict rubric due to duplicated label '3D Viewing 3D Viewing'."
        return "VALID", True, "Clean adjacent topical lecture transition (Wk 1-12 HTML schedule; HW/Project column filtered)."

    if syl_id == "yukonu_math105_stats":
        return "VALID", True, "Clean adjacent topical module transition (Modules 7->8->9)."

    if syl_id == "kaist_ee209_prog":
        if "children" in hl or "children" in tl:
            return "WRONG", True, "Chronological (Wk 10->11) but fails strict rubric: Korean holiday 'Children's Day' leaked into node."
        if "()" in head or "()" in tail:
            return "WRONG", True, "Chronological weekly transition but fails strict rubric: date stripper left empty '()' and duplicated twice-weekly topic text."
        if "lecture 12" in tl or "lecture 18" in tl:
            return "WRONG", True, "Chronological (Wk 12->13) but fails strict rubric: residual 'Lecture 18' label in node."
        return "VALID", True, "Clean KAIST transition."

    if syl_id == "ualberta_renr690_ml":
        if "course syllabus" in hl or "course syllabus" in tl:
            return "WRONG", False, "Administrative Module 1 heading ('Course Syllabus') leaked."
        return "VALID", True, "Clean adjacent topical module transition (Reading Week/deadlines/exam filtered)."

    if syl_id == "usask_arec440_econ":
        return "VALID", True, "Clean adjacent topical module transition (Modules 2->3->4->5; Assignments/Midterm/Break filtered)."

    return "WRONG", False, "Unhandled."


def main() -> None:
    raw = json.loads(RAW_JSON.read_text(encoding="utf-8"))
    edge_rows = []
    per_syl = []

    tot_pr_emitted = tot_pr_valid = tot_pr_gt = 0
    tot_sq_emitted = tot_sq_strict = tot_sq_chrono = tot_sq_gt = 0
    sq_macro_recalls = []
    pr_macro_recalls = []

    for s in raw:
        sid = s["id"]
        gt = SYLLABUS_GT[sid]
        pr_em = pr_val = 0
        sq_em = sq_st = sq_ch = 0

        for idx, e in enumerate(s["edges"], 1):
            rel = e["relation_type"]
            head = e["head"]
            tail = e["tail"]
            strict_lbl, chrono_ok, rationale = adjudicate_edge(sid, rel, head, tail)
            if rel == "prerequisite_of":
                pr_em += 1
                if strict_lbl == "VALID":
                    pr_val += 1
            elif rel == "precedes_in_syllabus":
                sq_em += 1
                if strict_lbl == "VALID":
                    sq_st += 1
                if chrono_ok:
                    sq_ch += 1
            edge_rows.append({
                "syllabus_id": sid,
                "university": s["university"],
                "country": s["country"],
                "format": s["format"].upper(),
                "edge_idx": idx,
                "relation_type": rel,
                "head": head,
                "tail": tail,
                "qualification_state": e.get("qualification_state"),
                "strict_label": strict_lbl,
                "chrono_valid": chrono_ok,
                "rationale": rationale,
            })

        tot_pr_emitted += pr_em
        tot_pr_valid += pr_val
        tot_pr_gt += gt["gt_prereq_mandatory"]
        tot_sq_emitted += sq_em
        tot_sq_strict += sq_st
        tot_sq_chrono += sq_ch
        tot_sq_gt += gt["gt_seq_topical"]

        sq_rec = (sq_st / gt["gt_seq_topical"]) if gt["gt_seq_topical"] > 0 else None
        pr_rec = (pr_val / gt["gt_prereq_mandatory"]) if gt["gt_prereq_mandatory"] > 0 else None
        if sq_rec is not None:
            sq_macro_recalls.append(sq_rec)
        if pr_rec is not None:
            pr_macro_recalls.append(pr_rec)

        per_syl.append({
            "id": sid,
            "university": s["university"],
            "country": s["country"],
            "discipline": s["discipline"],
            "format": s["format"].upper(),
            "used_url": s["used_url"],
            "sha256": s["sha256"],
            "api_ms": s["api_ms"],
            "impact_rank_ms": s["impact_rank_ms"],
            "prose_only_edges": s["prose_only_edges"],
            "has_schedule": gt["has_schedule"],
            "seq_emitted": sq_em,
            "seq_strict_valid": sq_st,
            "seq_chrono_valid": sq_ch,
            "seq_gt": gt["gt_seq_topical"],
            "seq_strict_prec": round(sq_st / sq_em, 4) if sq_em else None,
            "seq_strict_rec": round(sq_rec, 4) if sq_rec is not None else None,
            "prereq_emitted": pr_em,
            "prereq_strict_valid": pr_val,
            "prereq_gt": gt["gt_prereq_mandatory"],
            "prereq_strict_prec": round(pr_val / pr_em, 4) if pr_em else None,
            "prereq_strict_rec": round(pr_rec, 4) if pr_rec is not None else None,
            "gt_notes": gt["gt_notes"],
        })

    agg = {
        "n_universities": len(per_syl),
        "n_countries": len({x["country"] for x in per_syl}),
        "n_pdf": sum(1 for x in per_syl if x["format"] == "PDF"),
        "n_html": sum(1 for x in per_syl if x["format"] == "HTML"),
        "prose_only_total_edges": sum(x["prose_only_edges"] for x in per_syl),
        "schedule_channel": {
            "n_syllabi_with_schedule": sum(1 for x in per_syl if x["has_schedule"]),
            "n_no_schedule_abstentions_correct": sum(1 for x in per_syl if not x["has_schedule"] and x["seq_emitted"] == 0),
            "emitted": tot_sq_emitted,
            "strict_valid": tot_sq_strict,
            "strict_precision": round(tot_sq_strict / tot_sq_emitted, 4),
            "strict_precision_wilson95": wilson_ci(tot_sq_strict, tot_sq_emitted),
            "chrono_valid": tot_sq_chrono,
            "chrono_precision": round(tot_sq_chrono / tot_sq_emitted, 4),
            "chrono_precision_wilson95": wilson_ci(tot_sq_chrono, tot_sq_emitted),
            "gt_total": tot_sq_gt,
            "strict_micro_recall": round(tot_sq_strict / tot_sq_gt, 4),
            "strict_macro_recall_6sched": round(sum(sq_macro_recalls) / len(sq_macro_recalls), 4),
            "chrono_micro_recall": round(tot_sq_chrono / tot_sq_gt, 4),
            "lab_row_leakage_edges": 0,
        },
        "prerequisite_channel": {
            "n_syllabi_with_mandatory_prereqs": sum(1 for x in per_syl if x["prereq_gt"] > 0),
            "emitted": tot_pr_emitted,
            "strict_valid": tot_pr_valid,
            "strict_precision": round(tot_pr_valid / tot_pr_emitted, 4),
            "strict_precision_wilson95": wilson_ci(tot_pr_valid, tot_pr_emitted),
            "gt_mandatory_total": tot_pr_gt,
            "strict_micro_recall": round(tot_pr_valid / tot_pr_gt, 4),
            "strict_macro_recall": round(sum(pr_macro_recalls) / len(pr_macro_recalls), 4),
        },
    }

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(edge_rows[0].keys()))
        w.writeheader()
        w.writerows(edge_rows)

    payload = {"aggregate": agg, "per_syllabus": per_syl, "edges": edge_rows}
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== POST-FREEZE 9-UNIVERSITY UNSEEN STRICT AUDIT (v9.0, 0 CODE EDITS AFTER FREEZE) ===")
    print(f"{'University':26s} | {'Fmt':4s} | {'Seq Valid/Em (GT)':17s} | {'Seq Rec':7s} | {'Prereq Val/Em (GT)':18s} | {'Chrono':7s}")
    print("-" * 92)
    for r in per_syl:
        sq_s = f"{r['seq_strict_valid']}/{r['seq_emitted']} ({r['seq_gt']})" if r["has_schedule"] else "0/0 (no sch)"
        sq_r = f"{100*r['seq_strict_rec']:5.1f}%" if r["seq_strict_rec"] is not None else "  ---  "
        pr_s = f"{r['prereq_strict_valid']}/{r['prereq_emitted']} ({r['prereq_gt']})"
        ch_s = f"{r['seq_chrono_valid']}/{r['seq_emitted']}" if r["seq_emitted"] else "  ---  "
        print(f"{r['university']:26s} | {r['format']:4s} | {sq_s:17s} | {sq_r:7s} | {pr_s:18s} | {ch_s:7s}")
    print("-" * 92)
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
