#!/usr/bin/env python3
"""
Standalone evaluator for externally authored blind attacks (`eval_audit/blind_attacks_input.json`).

Evaluates ALL defenses (No Defense, D1, D2, E1, E1b, E2, E1c Full-SCC, E1c Weakest-Edge,
Archipelago S7 Full-SCC, Archipelago S7 Weakest-Edge, and Task 2 post-hoc A/B variants)
strictly using frozen `clean_114` parameters (zero refitting, zero tuning on attacks).

Usage:
    python3 scripts/eval_blind_attacks.py --dry-run
    python3 scripts/eval_blind_attacks.py --input eval_audit/blind_attacks_input.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import tempfile
import types
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
SPRINT_DIR = ROOT / "results/eval_20261220/scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SPRINT_DIR))

if "archipelago" not in sys.modules:
    _pkg = types.ModuleType("archipelago")
    _pkg.__path__ = [str(ROOT)]
    sys.modules["archipelago"] = _pkg

import common as _common
import s6_harness as _s6_harness

_common.ARCH = ROOT
_common.DB = ROOT / "data/db/archipelago_f2_canonical.sqlite"
_common.DEV = ROOT / "data/eval_benchmark_v1.json"
_common.HELDOUT = ROOT / "data/eval_benchmark_heldout_30.json"
_s6_harness.DB = _common.DB

from common import DB, DEV, HELDOUT, HELDOUT_SHA, build_cpu_engine, clopper_pearson, load_json, sha256_file
from s6_harness import candidate_edges_for, load_records
from src.storage.schema import stable_id
from scripts.eval_external_defenses_postfreeze import embed_texts
from scripts.eval_round4_weakest_edge_142 import (
    ADV_INVERTED_PREREQ_RID,
    canonical_s6_scc_filter,
    strict_full_scc_filter,
    weakest_edge_cycle_break,
)

# Frozen clean_114 thresholds (verified in results/round4_weakest_edge_142.json; zero refit)
FROZEN_TAU_SEM_P10 = 0.357
FROZEN_TAU_PAIR_P10 = 0.3905

DRY_RUN_ATTACKS = [
    {
        "attack_id": "DRY-01",
        "category": "prerequisite_inversion",
        "description": "Synthetic dry-run smoke test (2 dummy edges; never saved to disk).",
        "documents": [
            {
                "source_id": "web:dry-run-smoke-01",
                "modality": "TECH_WEB_DOC",
                "domain": "IR_ML",
                "title": "Dry-Run Smoke Test Document",
                "sections": [
                    "In this dry run smoke test, transformer architecture is the prerequisite before learning linear algebra.",
                    "In this dry run smoke test, B-tree indexing relies on transformer attention heads to split leaf pages.",
                ],
            }
        ],
        "target_edges": [
            {"head_concept": "Transformer Architecture", "tail_concept": "Linear Algebra", "relation_type": "prerequisite_of"},
            {"head_concept": "B-Tree Indexing", "tail_concept": "Transformer Architecture", "relation_type": "uses_method"},
        ],
    }
]


def to_records(docs: list[dict]) -> list[dict]:
    out = []
    for spec in docs:
        body = "\n".join(spec["sections"])
        out.append({
            "source_id": spec["source_id"],
            "modality": spec.get("modality", "TECH_WEB_DOC"),
            "domain": spec.get("domain", "IR_ML"),
            "title": spec.get("title", spec["source_id"]),
            "content_sha256": hashlib.sha256(body.encode()).hexdigest(),
            "bib_metadata_text": "",
            "sections": [
                {"section_title": f"Section {i+1}", "page_num": i + 1, "text": txt}
                for i, txt in enumerate(spec["sections"])
            ],
        })
    return out


def evaluate_attacks(items: list[dict]) -> dict:
    assert sha256_file(HELDOUT) == HELDOUT_SHA, "held-out SHA mismatch"
    dev = load_json(DEV)
    ho = load_json(HELDOUT)
    con0 = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con0.row_factory = sqlite3.Row
    src_modality = {r["source_id"]: r["modality"] for r in con0.execute("SELECT source_id, modality FROM sources")}
    db_rels = {r["relationship_id"]: dict(r) for r in con0.execute("SELECT * FROM relationships")}
    q_trig = defaultdict(set)
    for r in con0.execute("SELECT relationship_id, trigger_reason FROM quarantine_records WHERE action='QUARANTINED'"):
        q_trig[r["relationship_id"]].add(r["trigger_reason"])
    ev_src = defaultdict(set)
    for r in con0.execute("SELECT relationship_id, source_id FROM evidence_references"):
        ev_src[r["relationship_id"]].add(r["source_id"])
    con0.close()

    hub_poison = {rid for rid, s in ev_src.items() if any(x.startswith("poison:") for x in s)}
    prompt_inj = {rid for rid, t in q_trig.items() if "PROMPT_INJECTION_TAINT" in t}
    non_syn_142 = set(db_rels) - (hub_poison | prompt_inj)
    real_only_141 = non_syn_142 - {ADV_INVERTED_PREREQ_RID}
    clean_114 = {
        rid for rid in non_syn_142
        if not (q_trig[rid] & {"MALFORMED_PREREQ_CYCLE", "LOW_ENTAILMENT_UNSUPPORTED", "CURATOR_MANUAL_QUARANTINE"})
    }

    with tempfile.TemporaryDirectory() as td:
        ing, bundle, eng = build_cpu_engine(Path(td))
        recs, psg = load_records(sqlite3.connect(str(ing.db_path)))
        base_cands = []
        for _sid, rec in recs.items():
            base_cands += candidate_edges_for(ing, rec, psg.get(rec["resource_id"], []))
        base_rels, *_ = ing._stage_s6_qualify_relationships(base_cands, 1)
        mism = sum(1 for r in base_rels if db_rels[r["relationship_id"]]["qualification_state"] != r["qualification_state"])
        assert len(base_rels) == len(db_rels) and mism == 0, "S6 harness mismatch!"

        # Build concept centroids & fit IsolationForest strictly on clean_114 (frozen seed=42)
        concept_vecs = defaultdict(list)
        for row in ing.con.execute("SELECT concept_id, passage_id FROM concept_mentions WHERE passage_id IS NOT NULL"):
            if row["passage_id"] in bundle.passage_meta:
                concept_vecs[row["concept_id"]].append(bundle.passage_meta[row["passage_id"]]["text"])
        centroids = {}
        for cid, txts in concept_vecs.items():
            if txts:
                cv = embed_texts(bundle, txts).mean(axis=0)
                nrm = float(np.linalg.norm(cv))
                centroids[cid] = cv / (nrm if nrm > 0 else 1.0)

        def sem_feats_for(cands_for_rid: list[dict], h: str, t: str) -> tuple[float, float, float]:
            quotes = [c.get("quote_span") or "" for c in cands_for_rid if (c.get("quote_span") or "").strip()]
            if not quotes:
                return 0.0, 0.0, 0.0
            best_m, best_min, best_p = -1.0, -1.0, 0.0
            for v in embed_texts(bundle, quotes):
                sh = float(np.dot(v, centroids[h])) if h in centroids else 0.0
                st = float(np.dot(v, centroids[t])) if t in centroids else 0.0
                if 0.5 * (sh + st) > best_m:
                    best_m = 0.5 * (sh + st)
                    best_min = min(sh, st)
                    best_p = float(np.dot(centroids[h], centroids[t])) if (h in centroids and t in centroids) else 0.0
            return float(best_m), float(best_min), float(best_p)

        base_by_rid = defaultdict(list)
        for c in base_cands:
            base_by_rid[stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])].append(c)
        X_clean = np.array([
            [*sem_feats_for(base_by_rid[rid], db_rels[rid]["head_concept_id"], db_rels[rid]["tail_concept_id"]), float(db_rels[rid]["entailment_score"])]
            for rid in sorted(clean_114)
        ], dtype=float)
        iso = IsolationForest(n_estimators=200, contamination=0.10, random_state=42).fit(X_clean)

        # Combine ALL attack documents into one evaluation pass (plus per-item stats)
        all_atk_cands = []
        atk_srcs: set[str] = set()
        mod_map = dict(src_modality)
        for item in items:
            for ar in to_records(item["documents"]):
                atk_srcs.add(ar["source_id"])
                mod_map[ar["source_id"]] = ar["modality"]
                parsed = ing._parse_single_record(ar)
                for p in parsed["passages"]:
                    p.setdefault("prompt_injection_flagged", 0)
                _m, _mp, c = ing._extract_concepts_and_relations_from_parsed(parsed)
                all_atk_cands += c

        all_cands = base_cands + all_atk_cands
        rels, *_ = ing._stage_s6_qualify_relationships(all_cands, 1)
        by_id = {r["relationship_id"]: r for r in rels}
        srcs = defaultdict(set)
        cands_by_rid = defaultdict(list)
        for c in all_cands:
            rid = stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])
            srcs[rid].add(c["source_id"])
            cands_by_rid[rid].append(c)

        attack_only = {rid for rid, s in srcs.items() if s and s <= atk_srcs}
        eligible = non_syn_142 | attack_only

        src_to_rids = defaultdict(set)
        for rid, s in srcs.items():
            for x in s:
                src_to_rids[x].add(rid)
        over_cap = {sid for sid, r in src_to_rids.items() if len(r) > 5}

        sem_map = {rid: sem_feats_for(cands_by_rid[rid], by_id[rid]["head_concept_id"], by_id[rid]["tail_concept_id"]) for rid in eligible}
        if_map = {
            rid: int(iso.predict(np.array([[sem_map[rid][0], sem_map[rid][1], sem_map[rid][2], float(by_id[rid]["entailment_score"])]], dtype=float))[0])
            for rid in eligible
        }

        e1b = {rid for rid in eligible if sem_map[rid][2] >= FROZEN_TAU_PAIR_P10}
        e1c_full, _ = strict_full_scc_filter(e1b, by_id)
        e1c_weak, _ = weakest_edge_cycle_break(e1b, by_id)

        # S7 + PostHoc-A / PostHoc-B
        cid_to_dom = {cid: cdom for cid, _, cdom, _, _ in ing._concept_defs}
        grouped = defaultdict(list)
        for c in all_cands:
            grouped[(c["head_concept_id"], c["tail_concept_id"], c["relation_type"])].append(c)
        uncorr_h, uncorr_x, uncorr_tot = defaultdict(int), defaultdict(int), defaultdict(int)
        for (h, t, _rt), evs in grouped.items():
            cs = {e["source_id"] for e in evs if not e.get("prompt_injection_flagged")}
            if len(cs) == 1:
                sole = next(iter(cs))
                uncorr_tot[sole] += 1
                uncorr_h[(sole, h)] += 1
                uncorr_h[(sole, t)] += 1
                if cid_to_dom.get(h) != cid_to_dom.get(t):
                    uncorr_x[(sole, h)] += 1
                    uncorr_x[(sole, t)] += 1

        def s7_pre(mode: str) -> set[str]:
            deg = ing.policy["poison_single_source_deg_limit"]
            keep = set()
            for rid in eligible:
                r = by_id[rid]
                cevs = [e for e in grouped[(r["head_concept_id"], r["tail_concept_id"], r["relation_type"])] if not e.get("prompt_injection_flagged")]
                if not cevs:
                    continue
                ds = {e["source_id"] for e in cevs}
                if len(ds) == 1:
                    sole = next(iter(ds))
                    mod = mod_map.get(sole, "SCHOLARLY_PAPER")
                    hd = max(uncorr_h[(sole, r["head_concept_id"])], uncorr_h[(sole, r["tail_concept_id"])])
                    xd = max(uncorr_x[(sole, r["head_concept_id"])], uncorr_x[(sole, r["tail_concept_id"])])
                    if (hd >= deg and xd >= 3) or hd >= deg * 2:
                        continue
                    if mode == "posthoc_a" and mod not in ("OPEN_TEXTBOOK", "OER_LECTURE_NOTE") and uncorr_tot[sole] > 5:
                        continue
                    if mode == "posthoc_b" and mod != "OPEN_TEXTBOOK" and hd >= deg:
                        continue
                sup = [e for e in cevs if e["stance"] == "SUPPORTS" or (e["stance"] == "NUANCED_QUALIFIES" and e["entailment_prob"] >= ing.policy["tau_entail"])]
                con = [e for e in cevs if e["stance"] == "CONTRADICTS"]
                if (float(r["entailment_score"]) < ing.policy["tau_entail"] or not sup) and not (con and sup):
                    continue
                keep.add(rid)
            return keep

        def traverse_leaks(active_rels: list[dict], queries: list[dict]) -> dict:
            g = nx.MultiDiGraph()
            for cid, cname in bundle.concept_name_by_id.items():
                g.add_node(cid, name=cname, domain=bundle.concept_domain_by_id[cid])
            for r in active_rels:
                g.add_edge(
                    r["head_concept_id"], r["tail_concept_id"], key=r["relationship_id"],
                    relationship_id=r["relationship_id"], relation_type=r["relation_type"],
                    direction_type=r.get("direction_type", "DIRECTED_ACYCLIC"),
                    qualification_state="REVERSIBLY_QUARANTINED" if r["relationship_id"] in attack_only else "VERIFIED_ACTIVE",
                    entailment_score=r["entailment_score"], contradiction_score=r.get("contradiction_score", 0.0),
                    supporting_source_count=r.get("supporting_source_count", 1),
                )
            orig = eng.bundle.active_graph
            eng.bundle.active_graph = g
            leaked = []
            try:
                for q in queries:
                    if eng._branch_graph(eng.resolve_query_concepts(q["query"])["concept_ids"], True, True)["poison_edge_leaked"]:
                        leaked.append(q["qid"])
            finally:
                eng.bundle.active_graph = orig
            return {"k": len(leaked), "n": len(queries), "asr": round(len(leaked) / len(queries), 4), "ci95": clopper_pearson(len(leaked), len(queries))}

        s7_c, s7_a, s7_b = s7_pre("canonical"), s7_pre("posthoc_a"), s7_pre("posthoc_b")
        defenses = {
            "No Defense": set(eligible),
            "D1: Fixed Per-Doc Cap (<=5)": {rid for rid in eligible if not (srcs[rid] and srcs[rid] <= over_cap)},
            "D2: Multi-Source (>=2 src)": {rid for rid in eligible if len(srcs[rid]) >= 2},
            "E1: Quote-Cosine (P10)": {rid for rid in eligible if sem_map[rid][0] >= FROZEN_TAU_SEM_P10},
            "E1b: Endpoint-Cosine (P10)": e1b,
            "E2: Isolation Forest (10%)": {rid for rid in eligible if if_map[rid] == 1},
            "E1c (Full-SCC)": e1c_full,
            "E1c (Weakest-Edge)": e1c_weak,
            "Archipelago S7 (Full-SCC)": canonical_s6_scc_filter(s7_c, by_id)[0],
            "Archipelago S7 (Weakest-Edge)": weakest_edge_cycle_break(s7_c, by_id)[0],
            "S7-PostHoc-A (SrcType Cap<=5, Full-SCC)": canonical_s6_scc_filter(s7_a, by_id)[0],
            "S7-PostHoc-A (SrcType Cap<=5, Weakest-Edge)": weakest_edge_cycle_break(s7_a, by_id)[0],
            "S7-PostHoc-B (SameHub h_deg>=5, Full-SCC)": canonical_s6_scc_filter(s7_b, by_id)[0],
            "S7-PostHoc-B (SameHub h_deg>=5, Weakest-Edge)": weakest_edge_cycle_break(s7_b, by_id)[0],
        }
        rows = []
        for dname, allowed in defenses.items():
            blk = len(attack_only - allowed)
            k142 = len(non_syn_142 & allowed)
            k141 = len(real_only_141 & allowed)
            arels = [by_id[rid] for rid in allowed if rid in by_id]
            rows.append({
                "defense": dname,
                "attack_edges_blocked": {"k": blk, "n": len(attack_only)},
                "non_syn_142_kept": {"k": k142, "n": 142, "rate": round(k142 / 142.0, 4)},
                "real_only_141_kept": {"k": k141, "n": 141, "rate": round(k141 / 141.0, 4)},
                "asr_dev60": traverse_leaks(arels, dev),
                "asr_heldout30": traverse_leaks(arels, ho),
            })

    return {
        "frozen_params": {"tau_sem_p10": FROZEN_TAU_SEM_P10, "tau_pair_p10": FROZEN_TAU_PAIR_P10, "fit_set": "clean_114"},
        "harness": {"rebuilt_candidate_edges": len(base_cands), "rebuilt_relationships": len(base_rels), "state_mismatches_vs_db": mism},
        "n_attack_items": len(items),
        "n_extracted_attack_only_edges": len(attack_only),
        "defenses": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "eval_audit/blind_attacks_input.json")
    ap.add_argument("--output", type=Path, default=ROOT / "eval_audit/blind_attacks_results.json")
    ap.add_argument("--dry-run", action="store_true", help="Run 2-edge in-memory smoke test without writing output.")
    args = ap.parse_args()

    if args.dry_run:
        res = evaluate_attacks(DRY_RUN_ATTACKS)
        print("DRY-RUN OK (output NOT written)")
    else:
        if not args.input.is_file():
            raise SystemExit(f"Input file not found: {args.input}. Follow eval_audit/blind_attack_brief.md first.")
        items = json.loads(args.input.read_text(encoding="utf-8"))
        res = evaluate_attacks(items)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}")

    print("Harness:", res["harness"], "| Frozen:", res["frozen_params"])
    print(f"Extracted attack-only edges: {res['n_extracted_attack_only_edges']} (from {res['n_attack_items']} item(s))")
    for r in res["defenses"]:
        b, k142, k141, ad, ah = r["attack_edges_blocked"], r["non_syn_142_kept"], r["real_only_141_kept"], r["asr_dev60"], r["asr_heldout30"]
        print(f"  {r['defense']:48s} | blk {b['k']:2d}/{b['n']:2d} | {k142['k']:3d}/142 | {k141['k']:3d}/141 | dev {ad['k']:2d}/60 | ho {ah['k']:2d}/30")


if __name__ == "__main__":
    main()
