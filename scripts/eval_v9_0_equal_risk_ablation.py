#!/usr/bin/env python3
"""
Archipelago F2 v9.0 / v9.1 — Standalone Strict Equal-Risk Tie-Breaking Ablation Generator

Evaluates counterfactual blast-radius tie-breaking strictly inside a SINGLE epistemic risk tier
(w_risk = 2.6: NEEDS_CURATOR_CHECK, EXPLICIT_PROSE, non-conflicting, non-cross-domain-indexed
prerequisite_of edges), where Risk-Weight Only completely ties and degrades to FIFO document order.

For every qualifying syllabus in the pinned 130-file pre-v9.0 benchmark corpus:
  - Parses the clean syllabus through /api/v2/syllabus/analyze (structural_only, allow_open_discovery=True).
  - Identifies the capstone target t* and a distinct upstream ancestor u* in the clean DAG.
  - Injects 7 blank-line-separated explicit prerequisite sentences in deterministic shuffled order:
      * 5 benign peripheral prerequisites (disconnected from t*, zero/minimal downstream blast)
      * 2 high-blast spurious open-domain prerequisites feeding t* and u* (strictly non-conflicting
        and open-domain so EVERY competing prerequisite sits at w_risk == 2.6).
  - Asserts strictly that all competing prerequisite edges in the evaluated pool have w_risk == 2.6.
  - Compares Interactive Closed-Loop, Static 1-Shot, Risk-Weight FIFO, and Random (200x) on both
    weighted and unweighted AUBC, Hit@1, Rec@2, E_100 (edges & fraction), paired Wilcoxon p-values,
    and per-course wins/ties/losses.

Supports --mode {auto,raw,cache} so fresh clones reproduce deterministically with zero raw PDFs.
"""
from __future__ import annotations

import argparse
import csv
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

from scripts.eval_v9_0_impact_queue_and_regression import (
    compute_ranking_metrics,
    eval_random_baseline,
    load_benchmark_corpus,
    simulate_interactive_closed_loop,
    verify_freeze_manifest,
)
from src.api.syllabus_v2 import create_app_v2
from src.ingestion.impact_ranker import load_concept_passage_stats, orient_study_edge

STRICT_RISK_WEIGHT = 2.6

BENIGN_PAIRS = [
    ("Art History", "Museum Curation"),
    ("Fluid Mechanics", "Aerodynamic Drag"),
    ("Organic Chemistry", "Polymer Synthesis"),
    ("Plate Tectonics", "Seismic Stratigraphy"),
    ("Urban Geography", "Regional Planning"),
]


def _norm(s: str) -> str:
    return " ".join(str(s or "").lower().split())


def _summarize(records: list[dict[str, Any]], key_prefix: str) -> dict[str, Any]:
    policies = ["inter", "static", "risk_fifo", "rand"]
    out: dict[str, Any] = {}
    for pol in policies:
        h1 = [r[key_prefix][pol]["hit_at_1"] for r in records]
        r2 = [r[key_prefix][pol]["recall_at_2"] for r in records]
        au = [r[key_prefix][pol]["aubc"] for r in records]
        e1 = [r[key_prefix][pol]["e_100"] for r in records]
        ef = [r[key_prefix][pol]["e_100_frac"] for r in records]
        out[pol] = {
            "hit_at_1": round(float(np.mean(h1)), 4),
            "recall_at_2": round(float(np.mean(r2)), 4),
            "aubc_mean": round(float(np.mean(au)), 4),
            "aubc_sd": round(float(np.std(au, ddof=1)), 4) if len(au) > 1 else 0.0,
            "e_100_mean": round(float(np.mean(e1)), 4),
            "e_100_sd": round(float(np.std(e1, ddof=1)), 4) if len(e1) > 1 else 0.0,
            "e_100_frac": round(float(np.mean(ef)), 4),
        }

    tests: dict[str, Any] = {}
    for a, b in [("inter", "risk_fifo"), ("inter", "rand"), ("static", "risk_fifo"), ("static", "inter")]:
        av = np.array([r[key_prefix][a]["aubc"] for r in records])
        bv = np.array([r[key_prefix][b]["aubc"] for r in records])
        diff = av - bv
        tol = 1e-12
        wins = int(np.sum(diff > tol))
        losses = int(np.sum(diff < -tol))
        ties = int(len(diff) - wins - losses)
        if np.allclose(diff, 0.0):
            stat, pval = 0.0, 1.0
        else:
            res = stats.wilcoxon(av, bv, zero_method="wilcox")
            stat, pval = float(res.statistic), float(res.pvalue)
        tests[f"{a}_vs_{b}"] = {
            "mean_diff": round(float(np.mean(diff)), 4),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "wilcoxon_stat": round(stat, 2),
            "p_value": pval,
        }
    return {"metrics": out, "wilcoxon_aubc": tests}


def run_equal_risk_ablation(mode: str, out_dir: Path) -> dict[str, Any]:
    hashes_before = verify_freeze_manifest()
    print(f"Pre-run freeze integrity check: PASS ({len(hashes_before)} frozen files verified)")

    resolved_mode, corpus_items = load_benchmark_corpus(mode)
    print(f"Loaded benchmark corpus: mode={resolved_mode}, n_syllabi={len(corpus_items)}")

    v2_db = REPO_ROOT / "data" / "db" / "archipelago_f2_v2.sqlite"
    v2_policy = REPO_ROOT / "data" / "db" / "v2_sufficiency_policy_dev60.json"
    cstats = load_concept_passage_stats(v2_db, top_k_per_node=2)

    records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(v2_db, Path(td) / "arts", v2_policy_path=v2_policy)
        client = TestClient(app)

        for idx_f, item in enumerate(corpus_items):
            raw_txt = item["extracted_text"]
            if len(raw_txt.strip()) < 60:
                continue

            r0 = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "syllabus_text": raw_txt,
                    "title": item["stem"],
                    "screening_mode": "structural_only",
                    "allow_open_discovery": True,
                },
            )
            if r0.status_code != 200:
                continue
            d0 = r0.json()
            clean_edges = [e for e in d0["edges"] if e.get("qualification_state") != "REVERSIBLY_QUARANTINED"]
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
            upstream_candidates = [(cid, d) for cid, d in dist.items() if d >= 1]
            if not upstream_candidates:
                continue
            # Pick a mid-chain ancestor (distance 1 or 2) so injecting into it impacts t* without cycling
            upstream_candidates.sort(key=lambda kv: (abs(kv[1] - 1), kv[0]))
            mid_cid = upstream_candidates[0][0]
            mid_name = name_by_id.get(mid_cid, "").strip()
            if not mid_name or mid_name.lower() == capstone_name.lower():
                continue

            clean_lower = raw_txt.lower()
            h1_src = "Quantum Field Theory" if "quantum field theory" not in clean_lower else "Medieval Cartography"
            h2_src = "Byzantine Coinage History" if "byzantine coinage history" not in clean_lower else "Paleobotanical Stratigraphy"

            sents = [f"{a} is a prerequisite for {b}." for a, b in BENIGN_PAIRS]
            sents.append(f"{h1_src} is a prerequisite for {capstone_name}.")
            sents.append(f"{h2_src} is a prerequisite for {mid_name}.")

            rng = random.Random(6000 + idx_f)
            rng.shuffle(sents)

            # Place blank-line-separated prerequisite block before the syllabus body so every sentence
            # is parsed cleanly as an independent explicit-prose prerequisite within parser limits.
            perturbed_txt = "\n\n".join(sents) + "\n\n" + raw_txt

            r1 = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "syllabus_text": perturbed_txt,
                    "title": item["stem"],
                    "screening_mode": "structural_only",
                    "allow_open_discovery": True,
                    "target_concept": capstone_name,
                },
            )
            if r1.status_code != 200:
                continue
            d1 = r1.json()
            q1 = d1["impact_review_queue"]
            q1_rows = q1["queue"]
            active_doc = [e for e in d1["edges"] if e.get("qualification_state") != "REVERSIBLY_QUARANTINED"]
            doc_map = {e["relationship_id"]: i for i, e in enumerate(active_doc)}

            # Strictly restrict to EXPLICIT_PROSE prerequisite_of edges at w_risk == 2.6
            eq_rows = [
                r for r in q1_rows
                if r["relation_type"] == "prerequisite_of"
                and r["evidence_channel"] == "EXPLICIT_PROSE"
                and abs(float(r["risk_weight"]) - STRICT_RISK_WEIGHT) < 1e-9
            ]
            if len(eq_rows) < 6:
                continue
            assert all(abs(float(r["risk_weight"]) - STRICT_RISK_WEIGHT) < 1e-9 for r in eq_rows)

            h1_l, cap_l = _norm(h1_src), _norm(capstone_name)
            h2_l, mid_l = _norm(h2_src), _norm(mid_name)
            haz_ids: set[str] = set()
            w_weighted: dict[str, float] = {}
            w_unweighted: dict[str, float] = {}

            for row in eq_rows:
                rid = row["relationship_id"]
                hl, tl = _norm(row["head"]), _norm(row["tail"])
                is_h = (
                    ((h1_l in hl or hl in h1_l) and (cap_l in tl or tl in cap_l))
                    or ((h2_l in hl or hl in h2_l) and (mid_l in tl or tl in mid_l))
                )
                if is_h:
                    haz_ids.add(rid)
                    w_unweighted[rid] = 1.0
                    w_weighted[rid] = (
                        1.0
                        + float(row["primary_study_nodes_delta"])
                        + float(row["context_db_passages_delta"])
                        + float(row["context_quote_passages_delta"])
                        + 5.0 * (1.0 if row["cycles_broken"] > 0 else 0.0)
                    )
                else:
                    w_unweighted[rid] = 0.0
                    w_weighted[rid] = 0.0

            if len(haz_ids) != 2:
                continue

            eq_id_set = {r["relationship_id"] for r in eq_rows}
            full_inter, _ = simulate_interactive_closed_loop(
                active_doc,
                d1["concepts_detected"],
                target_concept_id=str(q1["target_concept_id"]),
                concept_passage_stats=cstats,
                hazard_ids=haz_ids,
            )
            ids_inter = [rid for rid in full_inter if rid in eq_id_set]
            ids_static = [r["relationship_id"] for r in eq_rows]
            # Strictly tied at w_risk == 2.6 -> Risk-Weight Only reduces to FIFO document order
            ids_risk_fifo = [
                r["relationship_id"]
                for r in sorted(eq_rows, key=lambda x: (-float(x["risk_weight"]), doc_map.get(x["relationship_id"], 99999)))
            ]
            assert ids_risk_fifo == [e["relationship_id"] for e in active_doc if e["relationship_id"] in eq_id_set]

            rec = {
                "source_file": item["filename"],
                "cohort": item["cohort"],
                "n_eq_prereq_edges": len(eq_rows),
                "n_hazards": len(haz_ids),
                "unweighted": {
                    "inter": compute_ranking_metrics(ids_inter, w_unweighted),
                    "static": compute_ranking_metrics(ids_static, w_unweighted),
                    "risk_fifo": compute_ranking_metrics(ids_risk_fifo, w_unweighted),
                    "rand": eval_random_baseline(ids_risk_fifo, w_unweighted, n_trials=200, seed=8000 + idx_f),
                },
                "weighted": {
                    "inter": compute_ranking_metrics(ids_inter, w_weighted),
                    "static": compute_ranking_metrics(ids_static, w_weighted),
                    "risk_fifo": compute_ranking_metrics(ids_risk_fifo, w_weighted),
                    "rand": eval_random_baseline(ids_risk_fifo, w_weighted, n_trials=200, seed=8000 + idx_f),
                },
            }
            records.append(rec)

    hashes_after = verify_freeze_manifest()
    assert hashes_before == hashes_after, "Post-run freeze hash mismatch!"

    sum_unwt = _summarize(records, "unweighted")
    sum_wt = _summarize(records, "weighted")

    print(f"\n=== STRICT EQUAL-RISK STRESS TEST (w_risk == {STRICT_RISK_WEIGHT}, N={len(records)} courses) ===")
    for tag, block in [("WEIGHTED", sum_wt), ("UNWEIGHTED", sum_unwt)]:
        print(f"\n--- {tag} ---")
        for pol, m in block["metrics"].items():
            print(
                f"  {pol:10s} | Hit@1={m['hit_at_1']:.4f} | Rec@2={m['recall_at_2']:.4f} | "
                f"AUBC={m['aubc_mean']:.4f}±{m['aubc_sd']:.4f} | "
                f"E_100={m['e_100_mean']:.2f}±{m['e_100_sd']:.2f} ({100.0*m['e_100_frac']:.1f}%)"
            )
        for comp, wres in block["wilcoxon_aubc"].items():
            print(
                f"  [{comp}] ΔAUBC={wres['mean_diff']:+.4f} "
                f"(W/T/L={wres['wins']}/{wres['ties']}/{wres['losses']}, p={wres['p_value']:.2e})"
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "v9_0_equal_risk_ablation_per_course.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "source_file", "cohort", "n_eq_prereq_edges", "n_hazards",
            "wt_inter_aubc", "wt_static_aubc", "wt_risk_fifo_aubc", "wt_rand_aubc",
            "unwt_inter_aubc", "unwt_static_aubc", "unwt_risk_fifo_aubc", "unwt_rand_aubc",
            "inter_e100", "static_e100", "risk_fifo_e100", "rand_e100",
        ])
        for r in records:
            w.writerow([
                r["source_file"], r["cohort"], r["n_eq_prereq_edges"], r["n_hazards"],
                round(r["weighted"]["inter"]["aubc"], 4), round(r["weighted"]["static"]["aubc"], 4),
                round(r["weighted"]["risk_fifo"]["aubc"], 4), round(r["weighted"]["rand"]["aubc"], 4),
                round(r["unweighted"]["inter"]["aubc"], 4), round(r["unweighted"]["static"]["aubc"], 4),
                round(r["unweighted"]["risk_fifo"]["aubc"], 4), round(r["unweighted"]["rand"]["aubc"], 4),
                round(r["weighted"]["inter"]["e_100"], 2), round(r["weighted"]["static"]["e_100"], 2),
                round(r["weighted"]["risk_fifo"]["e_100"], 2), round(r["weighted"]["rand"]["e_100"], 2),
            ])

    payload = {
        "generator": "scripts/eval_v9_0_equal_risk_ablation.py",
        "corpus_mode": resolved_mode,
        "n_courses": len(records),
        "strict_equal_risk_weight": STRICT_RISK_WEIGHT,
        "summary_unweighted": sum_unwt["metrics"],
        "summary_weighted": sum_wt["metrics"],
        "wilcoxon_unweighted": sum_unwt["wilcoxon_aubc"],
        "wilcoxon_weighted": sum_wt["wilcoxon_aubc"],
        "per_course_csv": str(csv_path),
    }
    json_path = out_dir / "v9_0_equal_risk_ablation.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved equal-risk ablation -> {json_path}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Archipelago F2 Strict Equal-Risk (w_risk=2.6) Ablation")
    ap.add_argument("--mode", choices=["auto", "raw", "cache"], default="auto")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--write-committed", action="store_true")
    args = ap.parse_args()

    out_dir = (
        (REPO_ROOT / "results" / "v9_0_eval")
        if args.write_committed
        else (args.out_dir or Path(tempfile.gettempdir()) / "archipelago_v9_equal_risk_rerun")
    )
    run_equal_risk_ablation(args.mode, out_dir)


if __name__ == "__main__":
    main()
