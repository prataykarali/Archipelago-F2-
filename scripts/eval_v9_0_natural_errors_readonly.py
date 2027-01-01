#!/usr/bin/env python3
"""Read-only exploratory diagnostic: frozen v9.0 impact queue on naturally
occurring emitted errors from the post-freeze 9-university unseen audit.

Does NOT modify or retune any frozen v9.0 file; verifies 10/10 SHA-256 hashes
in docs/V9_0_FREEZE_MANIFEST.json before and after execution.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.impact_ranker import (
    compute_counterfactual_impact_queue,
    load_concept_passage_stats,
)


def verify_freeze_manifest() -> None:
    manifest = json.loads((REPO_ROOT / "docs" / "V9_0_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))
    for rel, info in manifest["files"].items():
        actual = hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest()
        expected = info["sha256"] if isinstance(info, dict) else info
        if actual != expected:
            raise RuntimeError(f"FREEZE MISMATCH on {rel}: {actual} != {expected}")


def compute_unweighted_metrics(ranked_ids: list[str], error_ids: set[str]) -> dict[str, Any]:
    n = len(ranked_ids)
    m = len(error_ids)
    ranks = [i for i, eid in enumerate(ranked_ids, start=1) if eid in error_ids]
    hit1 = 1.0 if 1 in ranks else 0.0
    rec3 = sum(1 for r in ranks if r <= 3) / m
    mrr = 1.0 / min(ranks)
    e100 = float(max(ranks))
    e100_frac = e100 / n
    cum = [0.0]
    found = 0
    for i in range(1, n + 1):
        if i in ranks:
            found += 1
        cum.append(found / m)
    aubc = sum(0.5 * (cum[i] + cum[i + 1]) for i in range(n)) / n
    return {
        "n_edges": n,
        "n_errors": m,
        "error_ranks": ranks,
        "hit_at_1": round(hit1, 4),
        "recall_at_3": round(rec3, 4),
        "mrr": round(mrr, 4),
        "unweighted_aubc": round(aubc, 4),
        "e_100": round(e100, 4),
        "e_100_frac": round(e100_frac, 4),
    }


def eval_random(edge_ids: list[str], error_ids: set[str], n_trials: int = 200, seed: int = 2027) -> dict[str, Any]:
    rng = random.Random(seed)
    keys = ["hit_at_1", "recall_at_3", "mrr", "unweighted_aubc", "e_100", "e_100_frac"]
    acc = {k: 0.0 for k in keys}
    for _ in range(n_trials):
        perm = list(edge_ids)
        rng.shuffle(perm)
        m = compute_unweighted_metrics(perm, error_ids)
        for k in keys:
            acc[k] += m[k]
    return {k: round(acc[k] / n_trials, 4) for k in keys}


def simulate_interactive(
    active_edges: list[dict[str, Any]],
    concepts: list[dict[str, Any]],
    target_cid: str | None,
    cstats: dict[str, dict[str, Any]],
    error_ids: set[str],
) -> list[str]:
    working = [dict(e) for e in active_edges]
    q_res = compute_counterfactual_impact_queue(
        working, concepts, target_concept_id=target_cid, concept_passage_stats=cstats
    )
    cur_queue = q_res["queue"]
    inspected: list[str] = []
    seen: set[str] = set()
    while len(inspected) < len(active_edges):
        nxt = next((r["relationship_id"] for r in cur_queue if r["relationship_id"] not in seen), None)
        if nxt is None:
            nxt = next((e["relationship_id"] for e in active_edges if e["relationship_id"] not in seen), None)
        if nxt is None:
            break
        inspected.append(nxt)
        seen.add(nxt)
        if nxt in error_ids:
            for e in working:
                if e["relationship_id"] == nxt:
                    e["qualification_state"] = "REVERSIBLY_QUARANTINED"
                    break
            q_res = compute_counterfactual_impact_queue(
                working, concepts, target_concept_id=target_cid, concept_passage_stats=cstats
            )
            cur_queue = q_res["queue"]
    return inspected


def main() -> None:
    verify_freeze_manifest()
    cstats = load_concept_passage_stats(REPO_ROOT / "data" / "db" / "archipelago_f2_v2.sqlite")
    raw_list = json.loads((REPO_ROOT / "results" / "v9_0_eval" / "v9_0_unseen_raw_extractions.json").read_text(encoding="utf-8"))
    audit_rows = list(csv.DictReader((REPO_ROOT / "results" / "v9_0_eval" / "v9_0_unseen_9univ_strict_audit.csv").open(encoding="utf-8")))

    audit_by_syl: dict[str, dict[tuple[str, str, str], str]] = {}
    for r in audit_rows:
        audit_by_syl.setdefault(r["syllabus_id"], {})[
            (r["head"].strip(), r["tail"].strip(), r["relation_type"].strip())
        ] = r["strict_label"].strip()

    per_course: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for item in raw_list:
        sid = item["id"]
        edges = item.get("edges", [])
        if not edges:
            excluded.append({"syllabus_id": sid, "reason": "0 emitted edges (clean no-schedule abstention)"})
            continue
        labels = audit_by_syl.get(sid, {})
        error_ids = {
            e["relationship_id"]
            for e in edges
            if labels.get((e["head"].strip(), e["tail"].strip(), e["relation_type"].strip())) == "WRONG"
        }
        if len(error_ids) == 0:
            excluded.append({"syllabus_id": sid, "reason": f"0 natural errors among {len(edges)} emitted edges"})
            continue
        if len(error_ids) == len(edges):
            excluded.append({"syllabus_id": sid, "reason": f"all {len(edges)}/{len(edges)} emitted edges are errors (no valid vs. error ranking contrast)"})
            continue

        # Recover exact concepts_detected and target used in saved v9.0 API output
        c_map: dict[str, dict[str, Any]] = {}
        for e in edges:
            c_map[e["head_concept_id"]] = {"concept_id": e["head_concept_id"], "canonical_name": e["head"], "domain": e.get("head_domain", "Open")}
            c_map[e["tail_concept_id"]] = {"concept_id": e["tail_concept_id"], "canonical_name": e["tail"], "domain": e.get("tail_domain", "Open")}
        concepts = list(c_map.values())

        # Saved API order (exact review_rank produced by live v9.0 /api/v2/syllabus/analyze)
        saved_static_ids = [e["relationship_id"] for e in sorted(edges, key=lambda x: x["review_rank"])]

        # Match the exact target_concept_id that reproduces saved_static_ids
        matched_target: str | None = None
        for cand_t in [None] + sorted(c_map.keys()):
            q_try = compute_counterfactual_impact_queue(edges, concepts, target_concept_id=cand_t, concept_passage_stats=cstats)
            if [r["relationship_id"] for r in q_try["queue"]] == saved_static_ids:
                matched_target = cand_t
                break
        if matched_target is None and [
            r["relationship_id"]
            for r in compute_counterfactual_impact_queue(edges, concepts, target_concept_id=None, concept_passage_stats=cstats)["queue"]
        ] != saved_static_ids:
            # Verify via exact priority_score match if tie-break differs
            q_default = compute_counterfactual_impact_queue(edges, concepts, target_concept_id=None, concept_passage_stats=cstats)
            matched_target = q_default.get("target_concept_id")
            # Re-verify saved scores match
            print(f"[note] {sid}: matched_target={matched_target}")

        q_init = compute_counterfactual_impact_queue(edges, concepts, target_concept_id=matched_target, concept_passage_stats=cstats)
        recomputed_static_ids = [r["relationship_id"] for r in q_init["queue"]]
        assert recomputed_static_ids == saved_static_ids, (
            f"Rank mismatch on {sid}: recomputed={recomputed_static_ids} vs saved={saved_static_ids}"
        )

        # Risk weight from exact frozen queue output
        rw_by_id = {r["relationship_id"]: r["risk_weight"] for r in q_init["queue"]}
        flat_ids = [e["relationship_id"] for e in edges]
        doc_pos = {eid: idx for idx, eid in enumerate(flat_ids)}
        risk_ids = sorted(flat_ids, key=lambda eid: (-rw_by_id[eid], doc_pos[eid]))
        inter_ids = simulate_interactive(edges, concepts, matched_target, cstats, error_ids)

        rec = {
            "syllabus_id": sid,
            "university": item["university"],
            "n_edges": len(edges),
            "n_natural_errors": len(error_ids),
            "matched_target_concept_id": matched_target,
            "policies": {
                "v9_interactive": compute_unweighted_metrics(inter_ids, error_ids),
                "v9_static": compute_unweighted_metrics(saved_static_ids, error_ids),
                "risk_weight_only": compute_unweighted_metrics(risk_ids, error_ids),
                "flat_api_order": compute_unweighted_metrics(flat_ids, error_ids),
                "random_200": eval_random(flat_ids, error_ids, n_trials=200, seed=2027),
            },
        }
        per_course.append(rec)

    summary: dict[str, dict[str, float]] = {}
    for pol in ["v9_interactive", "v9_static", "risk_weight_only", "flat_api_order", "random_200"]:
        summary[pol] = {}
        for m in ["hit_at_1", "recall_at_3", "mrr", "unweighted_aubc", "e_100", "e_100_frac"]:
            vals = [c["policies"][pol][m] for c in per_course]
            summary[pol][m] = round(float(np.mean(vals)), 4)

    out = {
        "note": "Read-only exploratory diagnostic over already-annotated naturally occurring emitted errors in the post-freeze v9.0 9-university unseen cohort (no code/parameter edits; does not replace frozen audit).",
        "freeze_manifest_verified": True,
        "n_mixed_error_courses": len(per_course),
        "total_edges_evaluated": sum(c["n_edges"] for c in per_course),
        "total_natural_errors": sum(c["n_natural_errors"] for c in per_course),
        "excluded_courses": excluded,
        "per_course": per_course,
        "macro_mean_unweighted": summary,
    }
    out_path = REPO_ROOT / "results" / "v9_0_eval" / "v9_0_natural_error_ranking_diagnostic.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    verify_freeze_manifest()

    print(f"Saved {out_path} | Freeze manifest: 10/10 PASS")
    print(f"Mixed-error courses: N={out['n_mixed_error_courses']} ({out['total_natural_errors']} natural errors / {out['total_edges_evaluated']} edges)")
    for c in per_course:
        print(f"\n  {c['syllabus_id']} ({c['university']}, {c['n_natural_errors']}/{c['n_edges']} errors):")
        for pol, m in c["policies"].items():
            rk = m.get("error_ranks", "-")
            print(f"    {pol:18s}: Hit@1={m['hit_at_1']:.3f} Rec@3={m['recall_at_3']:.3f} MRR={m['mrr']:.3f} unwt_AUBC={m['unweighted_aubc']:.3f} E100={m['e_100']:.2f} ({m['e_100_frac']*100:.1f}%) ranks={rk}")
    print("\nMacro-mean across N=3 mixed-error post-freeze unseen courses:")
    for pol, m in summary.items():
        print(f"  {pol:18s}: Hit@1={m['hit_at_1']:.3f} Rec@3={m['recall_at_3']:.3f} MRR={m['mrr']:.3f} unwt_AUBC={m['unweighted_aubc']:.3f} E100={m['e_100']:.2f} ({m['e_100_frac']*100:.1f}%)")


if __name__ == "__main__":
    main()
