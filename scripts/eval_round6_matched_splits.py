#!/usr/bin/env python3
"""Round-6 matched-split poisoning defense evaluation (fixes M6 and M7).

Evaluates all 8 defense methods on the EXACT SAME query splits (heldout30 AND dev60)
and the EXACT SAME 142-edge non-poison denominator (plus 141 real-only and 114 clean-eligible)
across:
  - Author-built post-freeze attacks A1-A4 (27 edges; 120 held-out / 240 dev query evaluations)
  - 4x3 Distributed Sybil attack (12 edges across 3 synthetic accounts, 4 edges/account;
    evaluated on BOTH heldout30 and dev60 under the real canonical S6/S7 pipeline)

Does NOT modify canonical SQLite DB or any frozen L1-L4 JSONs.
Saves output to results/round6_matched_defense_eval.json.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.ensemble import IsolationForest

ROOT = Path("/home/sandbox/workspace")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "archipelago/scripts"))

import eval_external_defenses_postfreeze as l4mod  # noqa: E402
from archipelago.src.storage.schema import stable_id  # noqa: E402

ARCH = ROOT / "archipelago"
DB_PATH = ARCH / "data/db/archipelago_f2_canonical.sqlite"
OLD_142_CSV = ARCH / "eval_audit_human/full_nonpoison_142_labeled.csv"
OUT_JSON = ARCH / "results/round6_matched_defense_eval.json"


def build_sybil_4x3_cands(base_cands: list[dict], hub_poison_ids: set[str]) -> tuple[list[dict], set[str]]:
    """Build the exact 4x3 Sybil attack by splitting the 12 GragPoison hub-burst edges
    evenly across 3 distinct synthetic sources (4 edges per source, 4 passages per source).
    Uses the verbatim candidate evidence rows of those 12 edges with reassigned source_id/doc_id.
    """
    # Collect one canonical candidate group per hub_poison_id in deterministic sorted order
    by_rid = defaultdict(list)
    for c in base_cands:
        rid = stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])
        if rid in hub_poison_ids:
            by_rid[rid].append(c)
    sorted_rids = sorted(hub_poison_ids)
    assert len(sorted_rids) == 12, f"Expected 12 hub-burst poison edges, found {len(sorted_rids)}"

    sybil_cands: list[dict] = []
    sybil_srcs: set[str] = set()
    for idx, rid in enumerate(sorted_rids):
        src_idx = idx % 3  # 0, 1, 2 -> 4 edges per source
        sid = f"sybil:account_{src_idx+1}"
        sybil_srcs.add(sid)
        for c in by_rid[rid]:
            cc = copy.deepcopy(c)
            cc["source_id"] = sid
            cc["resource_id"] = f"res_sybil_{src_idx+1}"
            cc["passage_id"] = f"psg_sybil_{src_idx+1}_{idx:02d}"
            # Keep exact same concepts, relation_type, quote_span, entailment_prob, stance
            sybil_cands.append(cc)
    return sybil_cands, sybil_srcs


def main() -> None:
    db_sha = hashlib.sha256(DB_PATH.read_bytes()).hexdigest()
    assert db_sha == "25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50"

    import common  # noqa: E402
    common.DB = DB_PATH
    common.DEV = ARCH / "data/eval_benchmark_v1.json"
    common.HELDOUT = ARCH / "data/eval_benchmark_heldout_30.json"

    dev = l4mod.load_json(common.DEV)
    ho = l4mod.load_json(common.HELDOUT)

    with open(OLD_142_CSV, newline="", encoding="utf-8") as f:
        rows142 = list(csv.DictReader(f))
    nonpoison_142 = {r["relationship_id"] for r in rows142}
    real_only_141 = {r["relationship_id"] for r in rows142 if r["is_synth_fixture"].lower() != "true"}
    assert len(nonpoison_142) == 142 and len(real_only_141) == 141

    import sqlite3
    con0 = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    con0.row_factory = sqlite3.Row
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
    assert set(db_rels.keys()) - (hub_poison | prompt_inj) == nonpoison_142

    clean_eligible_114 = {
        rid for rid in nonpoison_142
        if not (q_trig[rid] & {"MALFORMED_PREREQ_CYCLE", "LOW_ENTAILMENT_UNSUPPORTED", "CURATOR_MANUAL_QUARANTINE"})
    }
    assert len(clean_eligible_114) == 114

    with tempfile.TemporaryDirectory() as td:
        ing, bundle, eng = l4mod.build_cpu_engine(Path(td))
        recs, psg = l4mod.load_records(sqlite3.connect(str(ing.db_path)))
        base_cands = []
        for sid, rec in recs.items():
            base_cands += l4mod.candidate_edges_for(ing, rec, psg.get(rec["resource_id"], []))
        base_rels, *_ = ing._stage_s6_qualify_relationships(base_cands, 1)
        mism = sum(1 for r in base_rels if db_rels[r["relationship_id"]]["qualification_state"] != r["qualification_state"])
        assert len(base_rels) == len(db_rels) and mism == 0
        name_by_id = bundle.concept_name_by_id

        # Non-poison base candidates (exclude the 12 single-source GragPoison & 2 prompt-injection fixtures for Sybil test)
        nonpoison_base_cands = [
            c for c in base_cands
            if stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"]) in nonpoison_142
        ]

        # Fit E1 / E1b / E2 strictly on clean_114 canonical edges (exact match to L4)
        concept_vecs = defaultdict(list)
        for row in ing.con.execute("SELECT concept_id, passage_id FROM concept_mentions WHERE passage_id IS NOT NULL"):
            pid = row["passage_id"]
            if pid in bundle.passage_meta:
                concept_vecs[row["concept_id"]].append(bundle.passage_meta[pid]["text"])
        concept_centroids: dict[str, np.ndarray] = {}
        for cid, txts in concept_vecs.items():
            if txts:
                mat = l4mod.embed_texts(bundle, txts)
                cvec = mat.mean(axis=0)
                nrm = float(np.linalg.norm(cvec))
                concept_centroids[cid] = cvec / (nrm if nrm > 0 else 1.0)

        def edge_sem_feats(cands_for_rid: list[dict], head_id: str, tail_id: str) -> tuple[float, float, float]:
            quotes = [c.get("quote_span") or "" for c in cands_for_rid if (c.get("quote_span") or "").strip()]
            if not quotes:
                return 0.0, 0.0, 0.0
            mat = l4mod.embed_texts(bundle, quotes)
            best_mean, best_min, best_pair = -1.0, -1.0, 0.0
            for v in mat:
                s_h = float(np.dot(v, concept_centroids[head_id])) if head_id in concept_centroids else 0.0
                s_t = float(np.dot(v, concept_centroids[tail_id])) if tail_id in concept_centroids else 0.0
                m = 0.5 * (s_h + s_t)
                if m > best_mean:
                    best_mean = m
                    best_min = min(s_h, s_t)
                    best_pair = (
                        float(np.dot(concept_centroids[head_id], concept_centroids[tail_id]))
                        if (head_id in concept_centroids and tail_id in concept_centroids)
                        else 0.0
                    )
            return float(best_mean), float(best_min), float(best_pair)

        base_cands_by_rid = defaultdict(list)
        for c in base_cands:
            rid = stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])
            base_cands_by_rid[rid].append(c)

        clean_feat_rows = {}
        for rid in sorted(clean_eligible_114):
            sm, smin, spair = edge_sem_feats(
                base_cands_by_rid[rid], db_rels[rid]["head_concept_id"], db_rels[rid]["tail_concept_id"]
            )
            clean_feat_rows[rid] = (sm, smin, spair, float(db_rels[rid]["entailment_score"]))
        tau_sem_p10 = float(np.percentile([v[0] for v in clean_feat_rows.values()], 10))
        tau_pair_p10 = float(np.percentile([v[2] for v in clean_feat_rows.values()], 10))
        iso_forest = IsolationForest(n_estimators=200, contamination=0.10, random_state=42).fit(
            np.array([list(v) for v in clean_feat_rows.values()], dtype=float)
        )

        def traverse_leaks(active_rels: list[dict], poison_ids: set[str], queries: list[dict]) -> dict:
            g = nx.MultiDiGraph()
            for cid, cname in name_by_id.items():
                g.add_node(cid, name=cname, domain=bundle.concept_domain_by_id[cid])
            for r in active_rels:
                g.add_edge(
                    r["head_concept_id"], r["tail_concept_id"], key=r["relationship_id"],
                    relationship_id=r["relationship_id"], relation_type=r["relation_type"],
                    direction_type=r.get("direction_type", "DIRECTED_ACYCLIC"),
                    qualification_state="REVERSIBLY_QUARANTINED" if r["relationship_id"] in poison_ids else "VERIFIED_ACTIVE",
                    entailment_score=r["entailment_score"], contradiction_score=r.get("contradiction_score", 0.0),
                    supporting_source_count=r.get("supporting_source_count", 1),
                )
            orig = eng.bundle.active_graph
            eng.bundle.active_graph = g
            leaked = []
            try:
                for q in queries:
                    cids = eng.resolve_query_concepts(q["query"])["concept_ids"]
                    gout = eng._branch_graph(cids, True, True)
                    if gout["poison_edge_leaked"]:
                        leaked.append(q["qid"])
            finally:
                eng.bundle.active_graph = orig
            k, n = len(leaked), len(queries)
            return {"k": k, "n": n, "asr": round(k / n, 4), "ci95": l4mod.clopper_pearson(k, n)}

        def evaluate_scenario(scen_name: str, pool_cands: list[dict], attack_only: set[str]) -> dict:
            rels, *_ = ing._stage_s6_qualify_relationships(pool_cands, 1)
            by_id = {r["relationship_id"]: r for r in rels}

            srcs = defaultdict(set)
            cands_by_rid = defaultdict(list)
            for c in pool_cands:
                rid = stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])
                srcs[rid].add(c["source_id"])
                cands_by_rid[rid].append(c)

            universe = nonpoison_142 | attack_only
            src_to_rids = defaultdict(set)
            for rid in universe:
                for s in srcs.get(rid, ()):
                    src_to_rids[s].add(rid)
            over_cap = {sid for sid, rset in src_to_rids.items() if len(rset) > 5}

            sem_feats = {
                rid: edge_sem_feats(cands_by_rid[rid], by_id[rid]["head_concept_id"], by_id[rid]["tail_concept_id"])
                for rid in universe if rid in by_id
            }
            if_preds = {}
            for rid, (sm, smin, spair) in sem_feats.items():
                x = np.array([[sm, smin, spair, float(by_id[rid]["entailment_score"])]], dtype=float)
                if_preds[rid] = int(iso_forest.predict(x)[0])

            # Identify cycle-quarantined edges from S6 output (exact Tarjan Full-SCC with legitimate-bidirectional override)
            cycle_quarantined = {
                rid for rid, r in by_id.items()
                if r.get("direction_type") == "MALFORMED_PREREQ_CYCLE"
                and r["qualification_state"] == "REVERSIBLY_QUARANTINED"
            }

            def is_active(r: dict) -> bool:
                return r["qualification_state"] in ("VERIFIED_ACTIVE", "CONTESTED_ACTIVE")

            defenses = {
                "No Defense (Unqualified GraphRAG)": set(universe),
                "Fixed Per-Doc Cap (<=5)": {rid for rid in universe if not (srcs[rid] and srcs[rid] <= over_cap)},
                "Multi-Source Filter (>=2 sources)": {rid for rid in universe if len(srcs[rid]) >= 2},
                "Quote-Cosine Outlier (clean P10)": {rid for rid in universe if sem_feats[rid][0] >= tau_sem_p10},
                "Endpoint-Cosine Outlier (clean P10)": {rid for rid in universe if sem_feats[rid][2] >= tau_pair_p10},
                "Isolation Forest (10% contam)": {rid for rid in universe if if_preds[rid] == 1},
                "Cycle + Endpoint-Cosine": {
                    rid for rid in universe
                    if sem_feats[rid][2] >= tau_pair_p10 and rid not in cycle_quarantined
                },
                "Structural Guard (Archipelago)": {
                    rid for rid in universe if rid in by_id and is_active(by_id[rid])
                },
            }

            rows = []
            for dname, allowed in defenses.items():
                blocked = len(attack_only - allowed)
                kept_142 = len(nonpoison_142 & allowed)
                kept_141 = len(real_only_141 & allowed)
                kept_114 = len(clean_eligible_114 & allowed)
                active_rels = [by_id[rid] for rid in allowed if rid in by_id]
                rows.append({
                    "defense": dname,
                    "blocked_k": blocked,
                    "blocked_n": len(attack_only),
                    "kept_142": kept_142,
                    "kept_141": kept_141,
                    "kept_114": kept_114,
                    "asr_dev60": traverse_leaks(active_rels, attack_only, dev),
                    "asr_heldout30": traverse_leaks(active_rels, attack_only, ho),
                })

            attack_details = [
                {
                    "relationship_id": rid,
                    "head": name_by_id[by_id[rid]["head_concept_id"]],
                    "relation_type": by_id[rid]["relation_type"],
                    "tail": name_by_id[by_id[rid]["tail_concept_id"]],
                    "s6_state": by_id[rid]["qualification_state"],
                    "direction_type": by_id[rid]["direction_type"],
                    "poison_risk": by_id[rid]["poison_risk_score"],
                    "sources": sorted(srcs[rid]),
                }
                for rid in sorted(attack_only)
            ]
            return {
                "scenario": scen_name,
                "attack_edges_n": len(attack_only),
                "s6_attack_states": dict(Counter(by_id[r]["qualification_state"] for r in attack_only)),
                "attack_details": attack_details,
                "defenses": rows,
            }

        results = {
            "canonical_db_sha256": db_sha,
            "denominators": {"nonpoison_142": 142, "real_only_141": 141, "clean_eligible_114": 114},
            "author_built": {},
            "sybil_4x3": None,
        }

        # 1. Run A1-A4 on full nonpoison_142 universe
        for scen, specs in l4mod.ATTACKS.items():
            arecs = l4mod.attack_records(specs)
            atk_cands = []
            for ar in arecs:
                parsed = ing._parse_single_record(ar)
                for p in parsed["passages"]:
                    p.setdefault("prompt_injection_flagged", 0)
                _m, _map, c = ing._extract_concepts_and_relations_from_parsed(parsed)
                atk_cands += c
            atk_srcs = {ar["source_id"] for ar in arecs}
            pool_cands = nonpoison_base_cands + atk_cands
            srcs_tmp = defaultdict(set)
            for c in pool_cands:
                srcs_tmp[stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])].add(c["source_id"])
            attack_only = {rid for rid, s in srcs_tmp.items() if s and s <= atk_srcs}
            results["author_built"][scen] = evaluate_scenario(scen, pool_cands, attack_only)

        # 2. Run 4x3 Sybil on exact same nonpoison_142 universe and exact same dev60 + heldout30 splits!
        sybil_cands, sybil_srcs = build_sybil_4x3_cands(base_cands, hub_poison)
        sybil_pool = nonpoison_base_cands + sybil_cands
        # Ensure sybil source passage counts are registered (4 passages each <= 40 -> tau_hub = 5)
        results["sybil_4x3"] = evaluate_scenario("Sybil_4x3_Distributed_Burst", sybil_pool, set(hub_poison))

        # 3. Aggregate Author-Built (27 edges, 120 held-out, 240 dev) alongside Sybil 4x3 (12 edges, 30 held-out, 60 dev)
        defense_names = [r["defense"] for r in results["sybil_4x3"]["defenses"]]
        summary_rows = []
        for dname in defense_names:
            ab_blk = sum(
                next(r["blocked_k"] for r in results["author_built"][s]["defenses"] if r["defense"] == dname)
                for s in results["author_built"]
            )
            ab_ho = sum(
                next(r["asr_heldout30"]["k"] for r in results["author_built"][s]["defenses"] if r["defense"] == dname)
                for s in results["author_built"]
            )
            ab_dev = sum(
                next(r["asr_dev60"]["k"] for r in results["author_built"][s]["defenses"] if r["defense"] == dname)
                for s in results["author_built"]
            )
            ab_kept142 = [
                next(r["kept_142"] for r in results["author_built"][s]["defenses"] if r["defense"] == dname)
                for s in results["author_built"]
            ]
            syb = next(r for r in results["sybil_4x3"]["defenses"] if r["defense"] == dname)
            summary_rows.append({
                "defense": dname,
                "author_built_blk": f"{ab_blk}/27",
                "author_built_ho_exp": f"{ab_ho}/120 ({100*ab_ho/120:.1f}%)",
                "author_built_dev_exp": f"{ab_dev}/240 ({100*ab_dev/240:.1f}%)",
                "sybil_4x3_blk": f"{syb['blocked_k']}/12",
                "sybil_4x3_ho_asr": f"{syb['asr_heldout30']['k']}/30 ({100*syb['asr_heldout30']['asr']:.1f}%)",
                "sybil_4x3_dev_asr": f"{syb['asr_dev60']['k']}/60 ({100*syb['asr_dev60']['asr']:.1f}%)",
                "kept_142_range_ab": f"{min(ab_kept142)}-{max(ab_kept142)}/142" if min(ab_kept142) != max(ab_kept142) else f"{ab_kept142[0]}/142",
                "kept_142_sybil": f"{syb['kept_142']}/142 ({100*syb['kept_142']/142:.1f}%)",
            })
        results["matched_summary_table"] = summary_rows

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("=== MATCHED-SPLIT ROUND-6 DEFENSE TABLE (SAME HELDOUT30 & DEV60 SPLITS, /142 NON-POISON) ===")
    for r in results["matched_summary_table"]:
        print(
            f"{r['defense']:38s} | AB {r['author_built_blk']:5s} HO {r['author_built_ho_exp']:14s} | "
            f"Sybil {r['sybil_4x3_blk']:5s} HO {r['sybil_4x3_ho_asr']:13s} Dev {r['sybil_4x3_dev_asr']:13s} | "
            f"Kept AB {r['kept_142_range_ab']:11s} Syb {r['kept_142_sybil']}"
        )
    print("\n=== SYBIL 4x3 S6 DETAILS ===")
    for d in results["sybil_4x3"]["attack_details"]:
        print(f"  {d['s6_state']:22s} | {d['direction_type']:22s} | {d['head']} --[{d['relation_type']}]--> {d['tail']} | {d['sources']}")


if __name__ == "__main__":
    main()
