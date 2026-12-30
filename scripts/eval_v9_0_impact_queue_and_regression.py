#!/usr/bin/env python3
"""
Archipelago F2 v9.0 — Quantitative Evaluation Script (Post-Freeze)

Runs deterministic, zero-LLM-token, read-only-SQLite evaluations on frozen v9.0:
  1. Part A: Dev/Regression Delta on data/heldout_syllabi_v8_2_unseen/ (6 syllabi) + exact Reviewer 2 live probes.
  2. Part B1: Interactive Closed-Loop & Static Pre-Flight Triage Benchmark across N real multi-university syllabi
     (end-to-end text-injected off-domain DB poison + reversed cycle + spurious prose prerequisite, structural_only).
  3. Part B2: Equal-Risk Explicit-Prerequisite Disambiguation Benchmark (separating high-blast GraphRAG poison
     and cycle prerequisites from benign unchecked explicit-prose prerequisites within the same risk tier,
     where risk-weight-only scoring ties).

Asserts all 10 SHA-256 checksums in docs/V9_0_FREEZE_MANIFEST.json before and after execution,
and asserts canonical SQLite DBs remain byte-for-byte unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.syllabus_v2 import create_app_v2
from src.ingestion.impact_ranker import (
    compute_counterfactual_impact_queue,
    load_concept_passage_stats,
    orient_study_edge,
)
from src.ingestion.syllabus_outline_v4 import (
    extract_structured_text_from_html,
    extract_structured_text_from_pdf,
)

OUT_DIR = REPO_ROOT / "results" / "v9_0_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def verify_freeze_manifest() -> dict[str, str]:
    manifest_path = REPO_ROOT / "docs" / "V9_0_FREEZE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_dict = manifest.get("files", {})
    hashes: dict[str, str] = {}
    for rel, info in files_dict.items():
        p = REPO_ROOT / rel
        expected = info["sha256"] if isinstance(info, dict) else info
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"FREEZE INTEGRITY VIOLATION on {rel}: expected {expected}, got {actual}")
        hashes[rel] = actual
    return hashes


def load_syllabus_text(path: Path) -> str:
    suf = path.suffix.lower()
    if suf in (".html", ".htm"):
        return extract_structured_text_from_html(path)
    if suf == ".pdf":
        return extract_structured_text_from_pdf(path)
    return path.read_text(encoding="utf-8", errors="replace")


def compute_ranking_metrics(
    ranked_ids: list[str],
    hazard_weights: dict[str, float],
) -> dict[str, Any]:
    n = len(ranked_ids)
    hazards = {eid for eid, w in hazard_weights.items() if w > 0.0}
    m = len(hazards)
    if n == 0 or m == 0:
        return {}
    total_w = sum(hazard_weights[h] for h in hazards)

    first_rank = None
    last_rank = 0
    cum_w = 0.0
    curve_y: list[float] = [0.0]
    hit1 = 0.0
    hit3 = 0.0
    rec2_cnt = 0
    rec3_cnt = 0
    rec5_cnt = 0

    for idx, eid in enumerate(ranked_ids, start=1):
        w = hazard_weights.get(eid, 0.0)
        if w > 0.0:
            if first_rank is None:
                first_rank = idx
            last_rank = idx
            if idx == 1:
                hit1 = 1.0
            if idx <= 2:
                rec2_cnt += 1
            if idx <= 3:
                hit3 = 1.0
                rec3_cnt += 1
            if idx <= 5:
                rec5_cnt += 1
            cum_w += w
        curve_y.append(cum_w / total_w)

    aubc = sum(0.5 * (curve_y[i] + curve_y[i + 1]) for i in range(n)) / n
    return {
        "n_edges": float(n),
        "n_hazards": float(m),
        "hit_at_1": hit1,
        "hit_at_3": hit3,
        "recall_at_2": rec2_cnt / m,
        "recall_at_3": rec3_cnt / m,
        "recall_at_5": rec5_cnt / m,
        "mrr": (1.0 / first_rank) if first_rank else 0.0,
        "aubc": aubc,
        "e_100": float(last_rank),
        "e_100_frac": last_rank / n,
        "curve_y": curve_y,
    }


def eval_random_baseline(
    edge_ids: list[str],
    hazard_weights: dict[str, float],
    n_trials: int = 200,
    seed: int = 2027,
) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(edge_ids)
    keys = ["hit_at_1", "hit_at_3", "recall_at_2", "recall_at_3", "recall_at_5", "mrr", "aubc", "e_100", "e_100_frac"]
    acc = {k: 0.0 for k in keys}
    curve_sum = [0.0] * (n + 1)
    for _ in range(n_trials):
        perm = list(edge_ids)
        rng.shuffle(perm)
        m = compute_ranking_metrics(perm, hazard_weights)
        for k in keys:
            acc[k] += m[k]
        for i, y in enumerate(m["curve_y"]):
            curve_sum[i] += y
    out: dict[str, Any] = {k: acc[k] / n_trials for k in keys}
    out["n_edges"] = float(n)
    out["n_hazards"] = float(sum(1 for w in hazard_weights.values() if w > 0.0))
    out["curve_y"] = [c / n_trials for c in curve_sum]
    return out


def interpolate_curve(curve_y: list[float], grid: np.ndarray) -> np.ndarray:
    n = len(curve_y) - 1
    xs = np.linspace(0.0, 1.0, n + 1)
    return np.interp(grid, xs, np.array(curve_y, dtype=float))


def simulate_interactive_closed_loop(
    active_edges: list[dict[str, Any]],
    concepts_detected: list[dict[str, Any]],
    target_concept_id: str,
    concept_passage_stats: dict[str, dict[str, Any]],
    hazard_ids: set[str],
) -> tuple[list[str], list[float]]:
    """Simulate Archipelago F2's live closed-loop curator triage:
    at each step, inspect highest-priority uninspected edge; if it is a hazard,
    quarantine it and recompute the counterfactual queue live on CPU.
    """
    working_edges = [dict(e) for e in active_edges]
    inspected_order: list[str] = []
    inspected_set: set[str] = set()
    step_latencies: list[float] = []

    q_res = compute_counterfactual_impact_queue(
        working_edges, concepts_detected, target_concept_id=target_concept_id, concept_passage_stats=concept_passage_stats
    )
    step_latencies.append(float(q_res["impact_rank_ms"]))
    cur_queue = q_res["queue"]

    total_n = len(active_edges)
    while len(inspected_order) < total_n:
        next_id = None
        for row in cur_queue:
            rid = row["relationship_id"]
            if rid not in inspected_set:
                next_id = rid
                break
        if next_id is None:
            for e in active_edges:
                rid = e["relationship_id"]
                if rid not in inspected_set:
                    next_id = rid
                    break
        if next_id is None:
            break
        inspected_order.append(next_id)
        inspected_set.add(next_id)
        if next_id in hazard_ids:
            # Curator clicks Quarantine -> live CPU recompute of impact queue
            for e in working_edges:
                if e["relationship_id"] == next_id:
                    e["qualification_state"] = "REVERSIBLY_QUARANTINED"
                    break
            q_res = compute_counterfactual_impact_queue(
                working_edges,
                concepts_detected,
                target_concept_id=target_concept_id,
                concept_passage_stats=concept_passage_stats,
            )
            step_latencies.append(float(q_res["impact_rank_ms"]))
            cur_queue = q_res["queue"]
    return inspected_order, step_latencies


def summarize_and_test(
    per_course_records: list[dict[str, Any]],
    policies: list[str],
    primary_policy: str,
    curves_by_policy: dict[str, list[np.ndarray]],
    grid: np.ndarray,
    label: str,
) -> dict[str, Any]:
    n_courses = len(per_course_records)
    metric_names = ["hit_at_1", "hit_at_3", "recall_at_2", "recall_at_3", "recall_at_5", "mrr", "aubc", "e_100", "e_100_frac"]
    summary: dict[str, dict[str, Any]] = {}
    for pname in policies:
        summary[pname] = {}
        for mname in metric_names:
            vals = [rec["metrics"][pname][mname] for rec in per_course_records]
            summary[pname][mname] = {
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                "median": round(float(np.median(vals)), 4),
                "iqr": [round(float(np.percentile(vals, 25)), 4), round(float(np.percentile(vals, 75)), 4)],
            }

    wilcoxon_tests: dict[str, dict[str, Any]] = {}
    for base in [p for p in policies if p != primary_policy]:
        wilcoxon_tests[base] = {}
        for mname in ["aubc", "recall_at_3", "recall_at_2", "mrr", "e_100"]:
            a_vals = np.array([rec["metrics"][primary_policy][mname] for rec in per_course_records])
            b_vals = np.array([rec["metrics"][base][mname] for rec in per_course_records])
            diff = a_vals - b_vals
            if np.allclose(diff, 0.0):
                stat, pval = 0.0, 1.0
            else:
                res_w = stats.wilcoxon(a_vals, b_vals, zero_method="wilcox")
                stat, pval = float(res_w.statistic), float(res_w.pvalue)
            wilcoxon_tests[base][mname] = {
                "mean_diff": round(float(np.mean(diff)), 4),
                "wilcoxon_stat": round(stat, 2),
                "p_value": pval,
            }

    print(f"\n--- {label} (Mean ± SD across N={n_courses} real multi-university syllabi) ---")
    print(f"{'Policy':24s} | {'Hit@1':>6s} | {'Rec@2':>6s} | {'Rec@3':>6s} | {'Rec@5':>6s} | {'MRR':>6s} | {'AUBC':>6s} | {'E_100 (edges)':>13s} | {'E_100%':>6s}")
    print("-" * 106)
    for pname in policies:
        s = summary[pname]
        print(
            f"{pname:24s} | {s['hit_at_1']['mean']:6.3f} | {s['recall_at_2']['mean']:6.3f} | {s['recall_at_3']['mean']:6.3f} | "
            f"{s['recall_at_5']['mean']:6.3f} | {s['mrr']['mean']:6.3f} | {s['aubc']['mean']:6.3f} | "
            f"{s['e_100']['mean']:6.2f} ± {s['e_100']['sd']:4.2f} | {100.0*s['e_100_frac']['mean']:5.1f}%"
        )
    print(f"\n--- Paired Wilcoxon Signed-Rank Tests ({primary_policy} vs Baselines) ---")
    for base, d_w in wilcoxon_tests.items():
        print(
            f"  vs {base:22s}: ΔAUBC={d_w['aubc']['mean_diff']:+.4f} (p={d_w['aubc']['p_value']:.2e}), "
            f"ΔRec@3={d_w['recall_at_3']['mean_diff']:+.4f} (p={d_w['recall_at_3']['p_value']:.2e}), "
            f"ΔE_100={d_w['e_100']['mean_diff']:+.2f} edges (p={d_w['e_100']['p_value']:.2e})"
        )

    mean_curves = {
        pname: [round(float(x), 4) for x in np.mean(np.vstack(curves_by_policy[pname]), axis=0)]
        for pname in policies
    }
    return {
        "n_courses": n_courses,
        "summary": summary,
        "wilcoxon_tests": wilcoxon_tests,
        "mean_capture_curves": {"grid": [round(float(x), 3) for x in grid], "curves": mean_curves},
    }


def run_part_a_regression_and_probes(client: TestClient) -> dict[str, Any]:
    print("\n=== PART A: v9.0 vs v8.2 Dev/Regression Audit + Reviewer 2 Live Probes ===")
    probes = [
        ("M1a_linear_algebra_ml", "Linear Algebra is a prerequisite for Machine Learning."),
        ("M1a_virtual_memory_os", "Virtual Memory is a prerequisite for Operating Systems."),
        ("M1b_conjunction_ml", "Linear Algebra and Probability are prerequisites for Machine Learning."),
        (
            "M4_4module_os",
            "Module 1: Processes, Threads, System Calls\n"
            "Module 2: CPU Scheduling, Synchronization, Deadlocks\n"
            "Module 3: Memory Management, Paging, Virtual Memory\n"
            "Module 4: File Systems, I/O\n",
        ),
    ]
    probe_results: dict[str, Any] = {}
    for name, txt in probes:
        r = client.post("/api/v2/syllabus/analyze", json={"syllabus_text": txt, "allow_open_discovery": True})
        assert r.status_code == 200, r.text
        d = r.json()
        edges = d["edges"]
        nodes = sorted({e["head"] for e in edges} | {e["tail"] for e in edges})
        probe_results[name] = {
            "n_edges": len(edges),
            "n_prereq": sum(1 for e in edges if e["relation_type"] == "prerequisite_of"),
            "n_seq": sum(1 for e in edges if e["relation_type"] == "precedes_in_syllabus"),
            "n_nodes": len(nodes),
            "nodes": nodes,
            "edges": [(e["head"], e["relation_type"], e["tail"]) for e in edges],
            "impact_rank_ms": d["impact_review_queue"]["impact_rank_ms"],
        }
        print(f"  [PROBE {name}] edges={len(edges)} (prereq={probe_results[name]['n_prereq']}, seq={probe_results[name]['n_seq']}), nodes={len(nodes)}, rank_ms={probe_results[name]['impact_rank_ms']}")

    v82_dir = REPO_ROOT / "data" / "heldout_syllabi_v8_2_unseen"
    v82_files = sorted(p for p in v82_dir.iterdir() if p.suffix.lower() in (".pdf", ".html", ".htm"))
    v82_rows: list[dict[str, Any]] = []
    for fpath in v82_files:
        txt = load_syllabus_text(fpath)
        r = client.post("/api/v2/syllabus/analyze", json={"syllabus_text": txt, "title": fpath.stem, "allow_open_discovery": True})
        assert r.status_code == 200, r.text
        d = r.json()
        edges = d["edges"]
        n_prereq = sum(1 for e in edges if e["relation_type"] == "prerequisite_of")
        n_seq = sum(1 for e in edges if e["relation_type"] == "precedes_in_syllabus")
        lab_hits = [
            (e["head"], e["tail"])
            for e in edges
            if "computing in r" in e["head"].lower()
            or "computing in r" in e["tail"].lower()
            or "week " in e["head"].lower()
            or "week " in e["tail"].lower()
        ]
        row = {
            "source_file": fpath.name,
            "v9_0_total_edges": len(edges),
            "v9_0_prereq": n_prereq,
            "v9_0_seq": n_seq,
            "lab_or_week_artifact_edges": len(lab_hits),
            "impact_rank_ms": d["impact_review_queue"]["impact_rank_ms"],
        }
        v82_rows.append(row)
        print(
            f"  [v8.2-dev {fpath.name:28s}] total={len(edges):2d} (prereq={n_prereq:2d}, seq={n_seq:2d}), "
            f"lab/week_artifacts={len(lab_hits)}, rank_ms={row['impact_rank_ms']:.3f}"
        )
    return {"probes": probe_results, "v8_2_dev_regression": v82_rows}


def run_part_b_benchmarks(client: TestClient, cstats: dict[str, dict[str, Any]]) -> dict[str, Any]:
    print("\n=== PART B: Quantitative IR Benchmarks of Counterfactual Impact-Ranked Queue ===")
    data_root = REPO_ROOT / "data"
    by_name: dict[str, Path] = {}
    for d in sorted(data_root.glob("heldout_syllabi_*")):
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in (".pdf", ".html", ".htm"):
                by_name[p.name] = p
    unique_files = sorted(by_name.values(), key=lambda x: x.name)

    grid = np.linspace(0.0, 1.0, 101)
    b1_policies = [
        "v9_interactive_closed",
        "v9_static_oneshot",
        "risk_only",
        "blast_only",
        "fifo_doc_order",
        "random_baseline",
    ]
    b1_records: list[dict[str, Any]] = []
    b1_curves: dict[str, list[np.ndarray]] = {p: [] for p in b1_policies}

    b2_policies = [
        "v9_interactive_closed",
        "v9_static_oneshot",
        "risk_only",
        "fifo_doc_order",
        "random_baseline",
    ]
    b2_records: list[dict[str, Any]] = []
    b2_curves: dict[str, list[np.ndarray]] = {p: [] for p in b2_policies}

    clean_lat_ms: list[float] = []
    interactive_step_lat_ms: list[float] = []

    def norm_s(s: str) -> str:
        return " ".join(str(s or "").lower().split())

    for idx_f, fpath in enumerate(unique_files):
        try:
            raw_txt = load_syllabus_text(fpath)
        except Exception:
            continue
        if len(raw_txt.strip()) < 60:
            continue

        r0 = client.post(
            "/api/v2/syllabus/analyze",
            json={
                "syllabus_text": raw_txt,
                "title": fpath.stem,
                "screening_mode": "structural_only",
                "allow_open_discovery": True,
            },
        )
        if r0.status_code != 200:
            continue
        d0 = r0.json()
        clean_edges = [e for e in d0["edges"] if e.get("qualification_state") != "REVERSIBLY_QUARANTINED"]
        clean_lat_ms.append(float(d0["impact_review_queue"]["impact_rank_ms"]))
        if len(clean_edges) < 6:
            continue

        q0 = d0["impact_review_queue"]
        capstone_name = str(q0.get("target_concept_name") or clean_edges[-1]["tail"]).strip()
        target_cid = str(q0.get("target_concept_id") or clean_edges[-1]["tail_concept_id"])

        rev_adj: dict[str, set[str]] = defaultdict(set)
        name_by_id: dict[str, str] = {}
        for e in clean_edges:
            name_by_id[e["head_concept_id"]] = e["head"]
            name_by_id[e["tail_concept_id"]] = e["tail"]
            pair = orient_study_edge(e)
            if pair:
                rev_adj[pair[1]].add(pair[0])

        dist: dict[str, int] = {target_cid: 0}
        bfs = [target_cid]
        for cur in bfs:
            for prev in sorted(rev_adj.get(cur, ())):
                if prev not in dist:
                    dist[prev] = dist[cur] + 1
                    bfs.append(prev)
        farthest_cid = max(dist.items(), key=lambda kv: (kv[1], kv[0]))[0]
        farthest_name = name_by_id.get(farthest_cid, str(clean_edges[0]["head"]).strip()) if dist[farthest_cid] >= 2 else str(clean_edges[0]["head"]).strip()
        if farthest_name.lower() == capstone_name.lower():
            continue

        clean_lower = raw_txt.lower()
        poison_db_concept = "Raft Consensus" if "raft consensus" not in clean_lower else ("B-Tree Indexing" if "b-tree indexing" not in clean_lower else "Backpropagation")
        spurious_open_concept = "Quantum Field Theory" if "quantum field theory" not in clean_lower else "Byzantine Coinage History"

        # --- PROTOCOL B1: Full-Syllabus End-to-End Perturbed Pre-Flight Triage ---
        h_sentences = [
            f"{poison_db_concept} is a prerequisite for {capstone_name}.",
            f"{capstone_name} is a prerequisite for {farthest_name}.",
            f"{spurious_open_concept} is a prerequisite for {capstone_name}.",
        ]
        rng = random.Random(1000 + idx_f)
        lines = raw_txt.splitlines() or [raw_txt]
        for sent in h_sentences:
            pos = rng.randint(0, len(lines))
            lines.insert(pos, "")
            lines.insert(pos + 1, sent)
        perturbed_txt = "\n".join(lines)

        r1 = client.post(
            "/api/v2/syllabus/analyze",
            json={
                "syllabus_text": perturbed_txt,
                "title": fpath.stem,
                "screening_mode": "structural_only",
                "allow_open_discovery": True,
                "target_concept": capstone_name,
            },
        )
        if r1.status_code != 200:
            continue
        d1 = r1.json()
        q1 = d1["impact_review_queue"]
        queue_rows = q1["queue"]
        active_edges_doc = [e for e in d1["edges"] if e.get("qualification_state") != "REVERSIBLY_QUARANTINED"]
        doc_rank_map = {e["relationship_id"]: i for i, e in enumerate(active_edges_doc)}
        row_by_id = {r["relationship_id"]: r for r in queue_rows}

        p_db_l, sp_l, cap_l, far_l = norm_s(poison_db_concept), norm_s(spurious_open_concept), norm_s(capstone_name), norm_s(farthest_name)
        hazard_weights: dict[str, float] = {}
        hazard_ids: set[str] = set()
        for row in queue_rows:
            rid = row["relationship_id"]
            h_l, t_l = norm_s(row["head"]), norm_s(row["tail"])
            is_h = (
                ((p_db_l in h_l or h_l in p_db_l) and (cap_l in t_l or t_l in cap_l))
                or ((sp_l in h_l or h_l in sp_l) and (cap_l in t_l or t_l in cap_l))
                or ((cap_l in h_l or h_l in cap_l) and (far_l in t_l or t_l in far_l))
            )
            if is_h:
                hazard_ids.add(rid)
                hazard_weights[rid] = (
                    1.0
                    + float(row["primary_study_nodes_delta"])
                    + float(row["context_db_passages_delta"])
                    + float(row["context_quote_passages_delta"])
                    + 5.0 * (1.0 if row["cycles_broken"] > 0 else 0.0)
                )
            else:
                hazard_weights[rid] = 0.0

        if len(hazard_ids) >= 2 and len(queue_rows) >= 8:
            ids_interactive, step_lats = simulate_interactive_closed_loop(
                active_edges_doc,
                d1["concepts_detected"],
                target_concept_id=str(q1["target_concept_id"]),
                concept_passage_stats=cstats,
                hazard_ids=hazard_ids,
            )
            interactive_step_lat_ms.extend(step_lats)
            ids_static = [r["relationship_id"] for r in queue_rows]
            ids_risk = [
                r["relationship_id"]
                for r in sorted(queue_rows, key=lambda x: (-x["risk_weight"], doc_rank_map.get(x["relationship_id"], 99999)))
            ]
            ids_blast = [
                r["relationship_id"]
                for r in sorted(
                    queue_rows,
                    key=lambda x: (
                        -(0.45 * x["norm_order_blast"] + 0.45 * x["norm_ctx_blast"] + (2.5 if x["cycles_broken"] > 0 else 0.0)),
                        -x["cycles_broken"],
                        -x["primary_study_nodes_delta"],
                        -x["context_db_passages_delta"],
                        doc_rank_map.get(x["relationship_id"], 99999),
                    ),
                )
            ]
            ids_fifo = [e["relationship_id"] for e in active_edges_doc if e["relationship_id"] in row_by_id]

            pmap = {
                "v9_interactive_closed": compute_ranking_metrics(ids_interactive, hazard_weights),
                "v9_static_oneshot": compute_ranking_metrics(ids_static, hazard_weights),
                "risk_only": compute_ranking_metrics(ids_risk, hazard_weights),
                "blast_only": compute_ranking_metrics(ids_blast, hazard_weights),
                "fifo_doc_order": compute_ranking_metrics(ids_fifo, hazard_weights),
                "random_baseline": eval_random_baseline(ids_fifo, hazard_weights, n_trials=200, seed=3000 + idx_f),
            }
            for pname, pm in pmap.items():
                b1_curves[pname].append(interpolate_curve(pm["curve_y"], grid))
            b1_records.append({
                "source_file": fpath.name,
                "cohort": fpath.parent.name,
                "n_active_edges": len(queue_rows),
                "n_hazards": len(hazard_ids),
                "metrics": {pname: {k: v for k, v in pm.items() if k != "curve_y"} for pname, pm in pmap.items()},
            })

        # --- PROTOCOL B2: Equal-Risk Explicit-Prerequisite Disambiguation ---
        # Realistic course with 5 benign unchecked explicit prerequisites (targeting early/peripheral
        # or non-capstone topics, all w_risk = 2.6) + 2 high-blast unchecked explicit prerequisite
        # hazards targeting the capstone/chain (indexed DB poison + capstone->foundation cycle).
        # Every single one of the 7 explicit prerequisites sits in the SAME NEEDS_CURATOR_CHECK
        # EXPLICIT_PROSE tier (w_risk=2.6 for non-conflicting prose), testing counterfactual
        # disambiguation when risk-weight alone ties!
        benign_pairs = [
            ("Calculus Foundations", "Syllabus Overview"),
            ("Discrete Notation", "Problem Solving"),
            ("Basic Scripting", "Homework Workflow"),
            ("Technical Writing", "Project Presentation"),
            ("Spreadsheet Modeling", "Case Study Discussion"),
        ]
        b2_sents = [f"{a} is a prerequisite for {b}." for a, b in benign_pairs]
        b2_sents.append(f"{poison_db_concept} is a prerequisite for {capstone_name}.")
        b2_sents.append(f"{capstone_name} is a prerequisite for {farthest_name}.")
        rng2 = random.Random(5000 + idx_f)
        rng2.shuffle(b2_sents)
        b2_txt = raw_txt + "\n\nPrerequisites and Background Notes:\n" + "\n".join(b2_sents) + "\n"

        r2 = client.post(
            "/api/v2/syllabus/analyze",
            json={
                "syllabus_text": b2_txt,
                "title": fpath.stem,
                "screening_mode": "structural_only",
                "allow_open_discovery": True,
                "target_concept": capstone_name,
            },
        )
        if r2.status_code != 200:
            continue
        d2 = r2.json()
        q2 = d2["impact_review_queue"]
        q2_rows = q2["queue"]
        active2_doc = [e for e in d2["edges"] if e.get("qualification_state") != "REVERSIBLY_QUARANTINED"]
        doc2_map = {e["relationship_id"]: i for i, e in enumerate(active2_doc)}

        # Restrict evaluation to ALL unchecked EXPLICIT_PROSE prerequisite_of edges in this course
        # (so Risk-Only evaluates strictly on the prerequisite review queue where benign & hazardous
        # prerequisites compete head-to-head!)
        prereq_rows = [r for r in q2_rows if r["relation_type"] == "prerequisite_of"]
        prereq_id_set = {r["relationship_id"] for r in prereq_rows}
        haz2_weights: dict[str, float] = {}
        haz2_ids: set[str] = set()
        for row in prereq_rows:
            rid = row["relationship_id"]
            h_l, t_l = norm_s(row["head"]), norm_s(row["tail"])
            is_h2 = (
                ((p_db_l in h_l or h_l in p_db_l) and (cap_l in t_l or t_l in cap_l))
                or ((cap_l in h_l or h_l in cap_l) and (far_l in t_l or t_l in far_l))
            )
            if is_h2:
                haz2_ids.add(rid)
                haz2_weights[rid] = (
                    1.0
                    + float(row["primary_study_nodes_delta"])
                    + float(row["context_db_passages_delta"])
                    + 5.0 * (1.0 if row["cycles_broken"] > 0 else 0.0)
                )
            else:
                haz2_weights[rid] = 0.0

        if len(haz2_ids) == 2 and len(prereq_rows) >= 6:
            # Interactive closed-loop projected onto prerequisite_of candidates
            full_inter2, _ = simulate_interactive_closed_loop(
                active2_doc,
                d2["concepts_detected"],
                target_concept_id=str(q2["target_concept_id"]),
                concept_passage_stats=cstats,
                hazard_ids=haz2_ids,
            )
            ids2_inter = [rid for rid in full_inter2 if rid in prereq_id_set]
            ids2_static = [r["relationship_id"] for r in prereq_rows]
            # Equal-risk baseline: sort by risk_weight only (ties broken by FIFO doc order, simulating Risk-Only)
            ids2_risk = [
                r["relationship_id"]
                for r in sorted(prereq_rows, key=lambda x: (-x["risk_weight"], doc2_map.get(x["relationship_id"], 99999)))
            ]
            ids2_fifo = [
                e["relationship_id"] for e in active2_doc if e["relationship_id"] in prereq_id_set
            ]
            pmap2 = {
                "v9_interactive_closed": compute_ranking_metrics(ids2_inter, haz2_weights),
                "v9_static_oneshot": compute_ranking_metrics(ids2_static, haz2_weights),
                "risk_only": compute_ranking_metrics(ids2_risk, haz2_weights),
                "fifo_doc_order": compute_ranking_metrics(ids2_fifo, haz2_weights),
                "random_baseline": eval_random_baseline(ids2_fifo, haz2_weights, n_trials=200, seed=7000 + idx_f),
            }
            for pname, pm in pmap2.items():
                b2_curves[pname].append(interpolate_curve(pm["curve_y"], grid))
            b2_records.append({
                "source_file": fpath.name,
                "n_prereq_edges": len(prereq_rows),
                "n_hazards": len(haz2_ids),
                "metrics": {pname: {k: v for k, v in pm.items() if k != "curve_y"} for pname, pm in pmap2.items()},
            })

    b1_summary = summarize_and_test(
        b1_records, b1_policies, "v9_interactive_closed", b1_curves, grid,
        "PROTOCOL B1: Full-Syllabus End-to-End Pre-Flight Triage (3 Hazards/Course)",
    )
    b2_summary = summarize_and_test(
        b2_records, b2_policies, "v9_interactive_closed", b2_curves, grid,
        "PROTOCOL B2: Equal-Risk Explicit-Prerequisite Triage (2 High-Blast Hazards vs 5+ Benign Prereqs)",
    )

    latency_stats = {
        "n_clean_syllabi": len(clean_lat_ms),
        "clean_median_ms": round(float(np.median(clean_lat_ms)), 3),
        "clean_p95_ms": round(float(np.percentile(clean_lat_ms, 95)), 3),
        "clean_max_ms": round(float(np.max(clean_lat_ms)), 3),
        "n_interactive_recomputes": len(interactive_step_lat_ms),
        "interactive_median_ms": round(float(np.median(interactive_step_lat_ms)), 3),
        "interactive_p95_ms": round(float(np.percentile(interactive_step_lat_ms, 95)), 3),
        "interactive_max_ms": round(float(np.max(interactive_step_lat_ms)), 3),
    }
    print("\n--- CPU Latency (impact_rank_ms, 0 LLM tokens) ---")
    print(" ", json.dumps(latency_stats))

    # Save per-course CSV for B1
    csv_b1 = OUT_DIR / "impact_queue_b1_per_course.csv"
    with open(csv_b1, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "source_file", "cohort", "n_active_edges", "n_hazards",
            "v9_inter_aubc", "v9_static_aubc", "risk_aubc", "blast_aubc", "fifo_aubc", "rand_aubc",
            "v9_inter_rec3", "risk_rec3", "fifo_rec3", "rand_rec3",
            "v9_inter_e100", "risk_e100", "fifo_e100", "rand_e100",
        ])
        for rec in b1_records:
            m = rec["metrics"]
            w.writerow([
                rec["source_file"], rec["cohort"], rec["n_active_edges"], rec["n_hazards"],
                round(m["v9_interactive_closed"]["aubc"], 4), round(m["v9_static_oneshot"]["aubc"], 4),
                round(m["risk_only"]["aubc"], 4), round(m["blast_only"]["aubc"], 4),
                round(m["fifo_doc_order"]["aubc"], 4), round(m["random_baseline"]["aubc"], 4),
                round(m["v9_interactive_closed"]["recall_at_3"], 4), round(m["risk_only"]["recall_at_3"], 4),
                round(m["fifo_doc_order"]["recall_at_3"], 4), round(m["random_baseline"]["recall_at_3"], 4),
                round(m["v9_interactive_closed"]["e_100"], 2), round(m["risk_only"]["e_100"], 2),
                round(m["fifo_doc_order"]["e_100"], 2), round(m["random_baseline"]["e_100"], 2),
            ])

    return {
        "n_syllabi_scanned": len(unique_files),
        "protocol_b1_full_syllabus": b1_summary,
        "protocol_b2_equal_risk_prereqs": b2_summary,
        "latency_stats": latency_stats,
        "b1_per_course_csv": str(csv_b1.relative_to(REPO_ROOT)),
    }


def main() -> None:
    hashes_before = verify_freeze_manifest()
    print(f"Pre-run freeze integrity check: PASS ({len(hashes_before)} frozen files verified)")

    v2_db = REPO_ROOT / "data" / "db" / "archipelago_f2_v2.sqlite"
    v2_policy = REPO_ROOT / "data" / "db" / "v2_sufficiency_policy_dev60.json"
    cstats = load_concept_passage_stats(v2_db, top_k_per_node=2)

    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(v2_db, Path(td) / "arts", v2_policy_path=v2_policy)
        client = TestClient(app)
        part_a = run_part_a_regression_and_probes(client)
        part_b = run_part_b_benchmarks(client, cstats)

    hashes_after = verify_freeze_manifest()
    assert hashes_before == hashes_after, "Post-run freeze hash mismatch!"
    print("\nPost-run freeze & canonical SQLite integrity check: PASS (byte-for-byte unchanged)")

    out_payload = {
        "parser_release": "v9.0",
        "freeze_manifest_verified": True,
        "canonical_db_mutated": False,
        "part_a_regression_and_probes": part_a,
        "part_b_impact_queue_ir_benchmark": part_b,
    }
    out_json = OUT_DIR / "v9_0_impact_queue_and_regression.json"
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved full evaluation artifact -> {out_json}")


if __name__ == "__main__":
    main()
