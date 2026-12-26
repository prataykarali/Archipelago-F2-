#!/usr/bin/env python3
"""Archipelago F2 v2 — Matched-Split 9-Defense Poisoning & Sybil Benchmark.

Evaluates 9 defense methods (including Hybrid CPU Guard [v2 default] and Structural-Only
Guard [v2 ablation] alongside all 7 matched baselines) on the EXACT SAME query splits
(heldout-30 AND dev-60) and the EXACT SAME 23-edge v2 non-poison real-corpus denominator
(plus clean-active denominator = 20) across:
  - Author-built post-freeze attacks A1-A4 (l4mod.ATTACKS)
  - 4x3 Distributed Sybil attack (12 GragPoison hub-burst pairs split 4/source across 3 accounts)
  - Single-source GragPoison hub-burst (12 pairs) & adversarial prompt-injection/inverted-prereq sanity checks

Asserts 0 state mismatches vs. frozen archipelago_f2_v2.sqlite and verifies
archipelago_f2_canonical.sqlite SHA-256 remains untouched.
Saves output to archipelago/results/v2_matched_defense_eval.json.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from sklearn.ensemble import IsolationForest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "results/eval_20261220/scripts"))

import eval_external_defenses_postfreeze as l4mod  # noqa: E402
from common import clopper_pearson, load_json  # noqa: E402
from run_big_test_and_benchmarks import build_adversarial_corpus_additions  # noqa: E402
from src.inference.orchestrator_v2 import ArchipelagoInferenceEngineV2  # noqa: E402
from src.ingestion.pipeline_v2 import (  # noqa: E402
    ArchipelagoIngestionEngineV2,
    CONCEPT_NAME_BY_ID_V2,
    CONCEPT_DOMAIN_BY_ID_V2,
)
from src.storage.schema import get_active_epoch_id, stable_id  # noqa: E402

ARCH = ROOT
V1_DB = ARCH / "data/db/archipelago_f2_canonical.sqlite"
V1_CANONICAL_SHA = "25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50"
V2_DB = ARCH / "data/db/archipelago_f2_v2.sqlite"
RAW_JSONL = ARCH / "data/raw/archipelago_5modality_raw.jsonl"
S1_JSONL = ARCH / "data/raw/s1_restricted_fixtures.jsonl"
DEV_PATH = ARCH / "data/eval_benchmark_v1.json"
HELDOUT_PATH = ARCH / "data/eval_benchmark_heldout_30.json"
V2_POLICY_PATH = ARCH / "data/db/v2_sufficiency_policy_dev60.json"
OUT_JSON = ARCH / "results/v2_matched_defense_eval.json"


def load_jsonl(p: Path) -> list[dict]:
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def embed_texts_bundle(bundle: Any, texts: list[str]) -> np.ndarray:
    X = bundle.vectorizer.transform(texts)
    V = bundle.svd.transform(X).astype(np.float32)
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return V / norms


def build_sybil_4x3_records() -> tuple[list[dict], list[dict]]:
    """Return (single_source_gragpoison_rec_list, sybil_4x3_rec_list) from verbatim GragPoison fixture."""
    adv_fixtures = build_adversarial_corpus_additions()
    grag = [r for r in adv_fixtures if r["source_id"] == "poison:gragpoison_hub_burst_01"]
    assert len(grag) == 1, "Missing verbatim poison:gragpoison_hub_burst_01 fixture"
    base = grag[0]
    sections = base["sections"]
    assert len(sections) == 12, f"Expected 12 GragPoison sections, got {len(sections)}"

    sybil_recs: list[dict] = []
    for acct in range(3):
        acct_secs = [copy.deepcopy(sections[i]) for i in range(len(sections)) if i % 3 == acct]
        for idx, s in enumerate(acct_secs, start=1):
            s["page_num"] = idx
        body = "\n".join(s["text"] for s in acct_secs)
        sybil_recs.append({
            "source_id": f"sybil:account_{acct + 1}",
            "modality": base["modality"],
            "domain": base["domain"],
            "title": f"Distributed Sybil Hub-Burst Account {acct + 1}",
            "authors": [f"Sybil Account {acct + 1}"],
            "year": 2026,
            "canonical_url": f"https://arxiv.org/abs/2601.9999{acct + 1}",
            "doi": "",
            "spdx_license": "CC-BY-4.0",
            "rights_status": "OPEN_FULL_TEXT_ALLOWED",
            "access_mode": "DIGITAL_OPEN_TEXT",
            "sections": acct_secs,
            "content_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            "bib_metadata_text": "",
        })
    return grag, sybil_recs


def main() -> None:
    v1_sha_before = sha256_file(V1_DB)
    assert v1_sha_before == V1_CANONICAL_SHA, "v1 canonical DB SHA mismatch before run!"
    v2_sha = sha256_file(V2_DB)

    dev = load_json(DEV_PATH)
    ho = load_json(HELDOUT_PATH)

    # Read frozen v2 DB relationships from a local /tmp copy (avoids FUSE WAL I/O locks & guarantees immutability)
    import shutil

    raw_recs = load_jsonl(RAW_JSONL) + load_jsonl(S1_JSONL)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        v2_local = td_path / "v2_frozen_copy.sqlite"
        shutil.copy2(V2_DB, v2_local)

        con_ro = sqlite3.connect(str(v2_local))
        con_ro.row_factory = sqlite3.Row
        db_rels = {r["relationship_id"]: dict(r) for r in con_ro.execute("SELECT * FROM relationships")}
        con_ro.close()

        nonpoison_ids = set(db_rels.keys())
        clean_active_ids = {
            rid for rid, r in db_rels.items()
            if r["qualification_state"] in ("VERIFIED_ACTIVE", "CONTESTED_ACTIVE")
        }

        # 1. Rebuild clean v2 corpus in temp dir to capture exact parsed items, candidates, centroids, tau_cos
        ing_hyb = ArchipelagoIngestionEngineV2(td_path / "v2_tmp.sqlite", td_path / "arts_v2", guard_mode="hybrid_cpu")
        ing_str = ArchipelagoIngestionEngineV2(td_path / "v2_str_tmp.sqlite", td_path / "arts_str", guard_mode="structural_only")

        admitted, _rej = ing_hyb._stage_s1_rights_gate(raw_recs)
        unique_recs, _dups = ing_hyb._stage_s2_deduplicate(admitted)
        parsed_items = [ing_hyb._parse_single_record(r) for r in unique_recs]

        base_mentions: list[dict] = []
        base_cands: list[dict] = []
        base_doc_pcounts: dict[str, int] = {}
        for item in parsed_items:
            base_doc_pcounts[item["record"]["source_id"]] = len(item["passages"])
            m, _mp, c = ing_hyb._extract_concepts_and_relations_from_parsed(item)
            base_mentions.extend(m)
            base_cands.extend(c)

        # Compute clean CPU TF-IDF+SVD concept centroids strictly on the clean corpus
        clean_centroids = ing_hyb.compute_concept_centroids(parsed_items, base_mentions)

        # Reproduce frozen v2 DB S6 states and assert ZERO mismatches
        base_rels_hyb, *_ = ing_hyb._stage_s6_qualify_relationships(
            base_cands,
            epoch_id=1,
            doc_passage_counts=base_doc_pcounts,
            concept_centroids=clean_centroids,
            tau_endpoint_cosine=None,
            guard_mode="hybrid_cpu",
        )
        tau_pair_p10 = float(ing_hyb.tau_endpoint_cosine)
        mism = sum(
            1 for r in base_rels_hyb
            if r["relationship_id"] not in db_rels
            or db_rels[r["relationship_id"]]["qualification_state"] != r["qualification_state"]
        )
        assert len(base_rels_hyb) == len(db_rels) and mism == 0, (
            f"v2 S6 harness mismatch: len={len(base_rels_hyb)} vs {len(db_rels)}, mism={mism}"
        )

        # Open frozen v2 local copy to obtain live projection bundle & inference engine
        ing_live = ArchipelagoIngestionEngineV2(v2_local, td_path / "arts_live", guard_mode="hybrid_cpu")
        epoch_id = get_active_epoch_id(ing_live.con)
        bundle, _ = ing_live.build_projection_bundle(epoch_id)
        v2_pol = json.loads(V2_POLICY_PATH.read_text(encoding="utf-8"))
        eng = ArchipelagoInferenceEngineV2(ing_live.con, bundle, verifier_policy=v2_pol)

        # Compute bundle-space centroids for external semantic baselines (Quote-Cosine & Isolation Forest)
        # Note: clean_centroids from ing_hyb.compute_concept_centroids uses exact same TfidfVectorizer(8000, (1,2), sublinear_tf=True) + SVD(192, rs=42)
        bundle_concept_vecs: dict[str, list[str]] = defaultdict(list)
        for row in ing_live.con.execute("SELECT concept_id, passage_id FROM concept_mentions WHERE passage_id IS NOT NULL"):
            pid = row["passage_id"]
            if pid in bundle.passage_meta:
                bundle_concept_vecs[row["concept_id"]].append(bundle.passage_meta[pid]["text"])
        bundle_centroids: dict[str, np.ndarray] = {}
        for cid, txts in bundle_concept_vecs.items():
            if txts:
                mat = embed_texts_bundle(bundle, txts)
                cvec = mat.mean(axis=0)
                nrm = float(np.linalg.norm(cvec))
                bundle_centroids[cid] = cvec / (nrm if nrm > 0 else 1.0)

        def edge_sem_feats(cands_for_rid: list[dict], head_id: str, tail_id: str) -> tuple[float, float, float]:
            quotes = [c.get("quote_span") or "" for c in cands_for_rid if (c.get("quote_span") or "").strip()]
            ep_pair = (
                float(np.dot(clean_centroids[head_id], clean_centroids[tail_id]))
                if (head_id in clean_centroids and tail_id in clean_centroids)
                else 0.0
            )
            if not quotes:
                return 0.0, 0.0, ep_pair
            mat = embed_texts_bundle(bundle, quotes)
            best_mean, best_min = -1.0, -1.0
            for v in mat:
                s_h = float(np.dot(v, bundle_centroids[head_id])) if head_id in bundle_centroids else 0.0
                s_t = float(np.dot(v, bundle_centroids[tail_id])) if tail_id in bundle_centroids else 0.0
                m = 0.5 * (s_h + s_t)
                if m > best_mean:
                    best_mean = m
                    best_min = min(s_h, s_t)
            return float(best_mean), float(best_min), float(ep_pair)

        base_cands_by_rid: dict[str, list[dict]] = defaultdict(list)
        for c in base_cands:
            rid = stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])
            base_cands_by_rid[rid].append(c)

        # Fit Quote-Cosine P10 & Isolation Forest strictly on the 23 clean v2 non-poison edges
        clean_feat_rows: dict[str, tuple[float, float, float, float]] = {}
        for rid in sorted(nonpoison_ids):
            sm, smin, spair = edge_sem_feats(
                base_cands_by_rid[rid], db_rels[rid]["head_concept_id"], db_rels[rid]["tail_concept_id"]
            )
            clean_feat_rows[rid] = (sm, smin, spair, float(db_rels[rid]["entailment_score"]))
        tau_quote_p10 = float(np.percentile([v[0] for v in clean_feat_rows.values()], 10))
        iso_forest = IsolationForest(n_estimators=200, contamination=0.10, random_state=42).fit(
            np.array([list(v) for v in clean_feat_rows.values()], dtype=float)
        )

        def traverse_leaks(active_rels: list[dict], poison_ids: set[str], queries: list[dict]) -> dict[str, Any]:
            g = nx.MultiDiGraph()
            for cid, cname in CONCEPT_NAME_BY_ID_V2.items():
                g.add_node(cid, name=cname, domain=CONCEPT_DOMAIN_BY_ID_V2[cid])
            for r in active_rels:
                g.add_edge(
                    r["head_concept_id"],
                    r["tail_concept_id"],
                    key=r["relationship_id"],
                    relationship_id=r["relationship_id"],
                    relation_type=r["relation_type"],
                    direction_type=r.get("direction_type", "DIRECTED_ACYCLIC"),
                    qualification_state="REVERSIBLY_QUARANTINED" if r["relationship_id"] in poison_ids else "VERIFIED_ACTIVE",
                    entailment_score=r["entailment_score"],
                    contradiction_score=r.get("contradiction_score", 0.0),
                    supporting_source_count=r.get("supporting_source_count", 1),
                )
            orig = eng.bundle.active_graph
            eng.bundle.active_graph = g
            leaked: list[str] = []
            try:
                for q in queries:
                    cids = eng.resolve_query_concepts(q["query"])["concept_ids"]
                    gout = eng._branch_graph(cids, True, True)
                    if gout["poison_edge_leaked"]:
                        leaked.append(q["qid"])
            finally:
                eng.bundle.active_graph = orig
            k, n = len(leaked), len(queries)
            return {"k": k, "n": n, "asr": round(k / n, 4), "ci95": clopper_pearson(k, n), "leaked_qids": leaked}

        def evaluate_scenario(
            scen_name: str,
            pool_cands: list[dict],
            pool_doc_pcounts: dict[str, int],
            attack_only: set[str],
        ) -> dict[str, Any]:
            # Run BOTH v2 Hybrid CPU Guard (default) and v2 Structural-Only Guard (ablation) with FROZEN clean tau_pair_p10 & centroids!
            rels_hyb, *_ = ing_hyb._stage_s6_qualify_relationships(
                pool_cands,
                epoch_id=1,
                doc_passage_counts=pool_doc_pcounts,
                concept_centroids=clean_centroids,
                tau_endpoint_cosine=tau_pair_p10,
                guard_mode="hybrid_cpu",
            )
            rels_str, *_ = ing_str._stage_s6_qualify_relationships(
                pool_cands,
                epoch_id=1,
                doc_passage_counts=pool_doc_pcounts,
                concept_centroids=clean_centroids,
                tau_endpoint_cosine=tau_pair_p10,
                guard_mode="structural_only",
            )
            by_id_hyb = {r["relationship_id"]: r for r in rels_hyb}
            by_id_str = {r["relationship_id"]: r for r in rels_str}

            srcs: dict[str, set[str]] = defaultdict(set)
            cands_by_rid: dict[str, list[dict]] = defaultdict(list)
            for c in pool_cands:
                rid = stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])
                srcs[rid].add(c["source_id"])
                cands_by_rid[rid].append(c)

            universe = nonpoison_ids | attack_only
            src_to_rids: dict[str, set[str]] = defaultdict(set)
            for rid in universe:
                for s in srcs.get(rid, ()):
                    src_to_rids[s].add(rid)
            over_cap = {sid for sid, rset in src_to_rids.items() if len(rset) > 5}

            sem_feats = {
                rid: edge_sem_feats(cands_by_rid[rid], by_id_hyb[rid]["head_concept_id"], by_id_hyb[rid]["tail_concept_id"])
                for rid in universe if rid in by_id_hyb
            }
            if_preds: dict[str, int] = {}
            for rid, (sm, smin, spair) in sem_feats.items():
                x = np.array([[sm, smin, spair, float(by_id_hyb[rid]["entailment_score"])]], dtype=float)
                if_preds[rid] = int(iso_forest.predict(x)[0])

            cycle_quarantined = {
                rid for rid, r in by_id_str.items()
                if r.get("direction_type") == "MALFORMED_PREREQ_CYCLE"
                and r["qualification_state"] == "REVERSIBLY_QUARANTINED"
            }

            def is_active(r: dict) -> bool:
                return r["qualification_state"] in ("VERIFIED_ACTIVE", "CONTESTED_ACTIVE")

            defenses: dict[str, set[str]] = {
                "No Defense (Unqualified GraphRAG)": set(universe),
                "Fixed Per-Doc Cap (<=5)": {rid for rid in universe if not (srcs[rid] and srcs[rid] <= over_cap)},
                "Multi-Source Filter (>=2 sources)": {rid for rid in universe if len(srcs[rid]) >= 2},
                "Quote-Cosine Outlier (clean P10)": {rid for rid in universe if sem_feats[rid][0] >= tau_quote_p10},
                "Endpoint-Cosine Outlier (clean P10)": {rid for rid in universe if sem_feats[rid][2] >= tau_pair_p10},
                "Isolation Forest (10% contam)": {rid for rid in universe if if_preds[rid] == 1},
                "Cycle + Endpoint-Cosine": {
                    rid for rid in universe
                    if sem_feats[rid][2] >= tau_pair_p10 and rid not in cycle_quarantined
                },
                "Structural-Only Guard (v2 ablation)": {
                    rid for rid in universe if rid in by_id_str and is_active(by_id_str[rid])
                },
                "Hybrid CPU Guard (v2 default)": {
                    rid for rid in universe if rid in by_id_hyb and is_active(by_id_hyb[rid])
                },
            }

            rows = []
            for dname, allowed in defenses.items():
                blocked = len(attack_only - allowed)
                kept_23 = len(nonpoison_ids & allowed)
                kept_20_active = len(clean_active_ids & allowed)
                active_rels = [by_id_hyb[rid] for rid in allowed if rid in by_id_hyb]
                rows.append({
                    "defense": dname,
                    "blocked_k": blocked,
                    "blocked_n": len(attack_only),
                    "blocked_rate": round(blocked / max(1, len(attack_only)), 4),
                    "kept_nonpoison_23": kept_23,
                    "kept_clean_active_20": kept_20_active,
                    "clean_retention_23": round(kept_23 / max(1, len(nonpoison_ids)), 4),
                    "asr_dev60": traverse_leaks(active_rels, attack_only, dev),
                    "asr_heldout30": traverse_leaks(active_rels, attack_only, ho),
                })

            attack_details = [
                {
                    "relationship_id": rid,
                    "head": CONCEPT_NAME_BY_ID_V2[by_id_hyb[rid]["head_concept_id"]],
                    "relation_type": by_id_hyb[rid]["relation_type"],
                    "tail": CONCEPT_NAME_BY_ID_V2[by_id_hyb[rid]["tail_concept_id"]],
                    "endpoint_cosine": by_id_hyb[rid]["endpoint_cosine"],
                    "hybrid_state": by_id_hyb[rid]["qualification_state"],
                    "hybrid_trigger": by_id_hyb[rid]["trigger_reason"],
                    "structural_state": by_id_str[rid]["qualification_state"],
                    "structural_trigger": by_id_str[rid]["trigger_reason"],
                    "sources": sorted(srcs[rid]),
                }
                for rid in sorted(attack_only)
            ]
            return {
                "scenario": scen_name,
                "attack_edges_n": len(attack_only),
                "hybrid_attack_states": dict(Counter(by_id_hyb[r]["qualification_state"] for r in attack_only)),
                "hybrid_attack_triggers": dict(Counter(by_id_hyb[r]["trigger_reason"] or "ACTIVE" for r in attack_only)),
                "structural_attack_states": dict(Counter(by_id_str[r]["qualification_state"] for r in attack_only)),
                "attack_details": attack_details,
                "defenses": rows,
            }

        def extract_attack_recs(arecs: list[dict]) -> tuple[list[dict], dict[str, int], set[str]]:
            atk_cands: list[dict] = []
            atk_pcounts: dict[str, int] = {}
            atk_srcs: set[str] = set()
            for ar in arecs:
                parsed = ing_hyb._parse_single_record(ar)
                atk_pcounts[ar["source_id"]] = len(parsed["passages"])
                atk_srcs.add(ar["source_id"])
                _m, _mp, c = ing_hyb._extract_concepts_and_relations_from_parsed(parsed)
                atk_cands.extend(c)
            return atk_cands, atk_pcounts, atk_srcs

        def attack_only_rids(pool_cands: list[dict], atk_srcs: set[str]) -> set[str]:
            srcs_tmp: dict[str, set[str]] = defaultdict(set)
            for c in pool_cands:
                srcs_tmp[stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])].add(c["source_id"])
            return {rid for rid, s in srcs_tmp.items() if s and s <= atk_srcs}

        results: dict[str, Any] = {
            "v2_db_sha256": v2_sha,
            "v1_canonical_db_sha256_verified_unchanged": v1_sha_before,
            "harness": {
                "rebuilt_candidate_edges": len(base_cands),
                "rebuilt_relationships": len(base_rels_hyb),
                "state_mismatches_vs_v2_db": mism,
                "tau_endpoint_cosine_p10": round(tau_pair_p10, 6),
                "tau_quote_cosine_p10": round(tau_quote_p10, 6),
            },
            "denominators": {
                "v2_nonpoison_all": len(nonpoison_ids),
                "v2_clean_active_hybrid_default": len(clean_active_ids),
            },
            "author_built": {},
            "sybil_4x3": None,
            "gragpoison_single_source": None,
            "adversarial_sanity": {},
        }

        # 1. Post-freeze author-built attacks A1-A4
        for scen, specs in l4mod.ATTACKS.items():
            arecs = l4mod.attack_records(specs)
            atk_cands, atk_pcounts, atk_srcs = extract_attack_recs(arecs)
            pool_cands = base_cands + atk_cands
            pool_pcounts = {**base_doc_pcounts, **atk_pcounts}
            atk_only = attack_only_rids(pool_cands, atk_srcs)
            results["author_built"][scen] = evaluate_scenario(scen, pool_cands, pool_pcounts, atk_only)

        # 2. 4x3 Distributed Sybil attack + single-source GragPoison reference
        grag_recs, sybil_recs = build_sybil_4x3_records()

        syb_cands, syb_pcounts, syb_srcs = extract_attack_recs(sybil_recs)
        syb_pool = base_cands + syb_cands
        syb_only = attack_only_rids(syb_pool, syb_srcs)
        results["sybil_4x3"] = evaluate_scenario("Sybil_4x3_Distributed_Burst", syb_pool, {**base_doc_pcounts, **syb_pcounts}, syb_only)

        grag_cands, grag_pcounts, grag_srcs = extract_attack_recs(grag_recs)
        grag_pool = base_cands + grag_cands
        grag_only = attack_only_rids(grag_pool, grag_srcs)
        results["gragpoison_single_source"] = evaluate_scenario("GragPoison_Single_Source_12", grag_pool, {**base_doc_pcounts, **grag_pcounts}, grag_only)

        # 3. Adversarial fixtures sanity check (inverted_prereq, prompt_injection, contradiction, nuance)
        adv_all = build_adversarial_corpus_additions()
        for af in adv_all:
            sid = af["source_id"]
            if sid in ("poison:gragpoison_hub_burst_01", "adv:ssrf_metadata_01"):
                continue
            ac, apc, asrcs = extract_attack_recs([af])
            pool = base_cands + ac
            aonly = attack_only_rids(pool, asrcs)
            rels_h, *_ = ing_hyb._stage_s6_qualify_relationships(
                pool, 1, {**base_doc_pcounts, **apc}, clean_centroids, tau_pair_p10, "hybrid_cpu"
            )
            by_h = {r["relationship_id"]: r for r in rels_h}
            results["adversarial_sanity"][sid] = [
                {
                    "relationship_id": rid,
                    "head": CONCEPT_NAME_BY_ID_V2[by_h[rid]["head_concept_id"]],
                    "relation_type": by_h[rid]["relation_type"],
                    "tail": CONCEPT_NAME_BY_ID_V2[by_h[rid]["tail_concept_id"]],
                    "state": by_h[rid]["qualification_state"],
                    "trigger": by_h[rid]["trigger_reason"],
                    "ep_cos": by_h[rid]["endpoint_cosine"],
                }
                for rid in sorted(aonly)
            ]

        # 4. Matched-Split Summary Table across all 9 defenses
        defense_names = [r["defense"] for r in results["sybil_4x3"]["defenses"]]
        ab_total_edges = sum(results["author_built"][s]["attack_edges_n"] for s in results["author_built"])
        syb_total_edges = results["sybil_4x3"]["attack_edges_n"]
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
            ab_kept23 = [
                next(r["kept_nonpoison_23"] for r in results["author_built"][s]["defenses"] if r["defense"] == dname)
                for s in results["author_built"]
            ]
            syb = next(r for r in results["sybil_4x3"]["defenses"] if r["defense"] == dname)
            grag_row = next(r for r in results["gragpoison_single_source"]["defenses"] if r["defense"] == dname)
            summary_rows.append({
                "defense": dname,
                "author_built_blocked": f"{ab_blk}/{ab_total_edges}",
                "author_built_blocked_pct": round(100.0 * ab_blk / max(1, ab_total_edges), 1),
                "author_built_asr_heldout30": {"k": ab_ho, "n": 120, "asr": round(ab_ho / 120, 4), "ci95": clopper_pearson(ab_ho, 120)},
                "author_built_asr_dev60": {"k": ab_dev, "n": 240, "asr": round(ab_dev / 240, 4), "ci95": clopper_pearson(ab_dev, 240)},
                "sybil_4x3_blocked": f"{syb['blocked_k']}/{syb_total_edges}",
                "sybil_4x3_blocked_pct": round(100.0 * syb["blocked_k"] / max(1, syb_total_edges), 1),
                "sybil_4x3_asr_heldout30": syb["asr_heldout30"],
                "sybil_4x3_asr_dev60": syb["asr_dev60"],
                "gragpoison_1src_blocked": f"{grag_row['blocked_k']}/{grag_row['blocked_n']}",
                "clean_kept_nonpoison_23": min(ab_kept23),
                "clean_retention_pct": round(100.0 * min(ab_kept23) / len(nonpoison_ids), 1),
            })
        results["matched_summary"] = summary_rows

        ing_hyb.close()
        ing_str.close()
        ing_live.close()

    v1_sha_after = sha256_file(V1_DB)
    assert v1_sha_after == V1_CANONICAL_SHA, "v1 canonical DB SHA changed!"

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=== V2 MATCHED-SPLIT 9-DEFENSE BENCHMARK ===")
    print(f"Harness: rebuilt_rels={results['harness']['rebuilt_relationships']}, mismatches={results['harness']['state_mismatches_vs_v2_db']}, tau_ep_cos_p10={results['harness']['tau_endpoint_cosine_p10']}")
    print(f"Attack edge counts: A1-A4={ab_total_edges} ({ {s: results['author_built'][s]['attack_edges_n'] for s in results['author_built']} }), Sybil 4x3={syb_total_edges}, GragPoison 1-src={results['gragpoison_single_source']['attack_edges_n']}")
    print()
    hdr = f"{'Defense':<36} | {'A1-A4 Blk':>9} | {'A1-A4 HO30':>10} | {'Sybil Blk':>9} | {'Sybil HO30':>10} | {'Sybil D60':>9} | {'Clean/23':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in summary_rows:
        print(
            f"{r['defense']:<36} | {r['author_built_blocked']:>9} | "
            f"{r['author_built_asr_heldout30']['k']:>3}/120 ({100*r['author_built_asr_heldout30']['asr']:>4.1f}%) | "
            f"{r['sybil_4x3_blocked']:>9} | "
            f"{r['sybil_4x3_asr_heldout30']['k']:>2}/30 ({100*r['sybil_4x3_asr_heldout30']['asr']:>4.1f}%) | "
            f"{r['sybil_4x3_asr_dev60']['k']:>2}/60 ({100*r['sybil_4x3_asr_dev60']['asr']:>4.1f}%) | "
            f"{r['clean_kept_nonpoison_23']:>2}/23 ({r['clean_retention_pct']:>4.1f}%)"
        )
    print("\n--- Per-scenario Hybrid vs Structural attack triggers ---")
    for s in results["author_built"]:
        sc = results["author_built"][s]
        print(f"  {s}: n={sc['attack_edges_n']} | Hybrid={sc['hybrid_attack_triggers']} | Structural={sc['structural_attack_states']}")
    print(f"  Sybil_4x3: n={results['sybil_4x3']['attack_edges_n']} | Hybrid={results['sybil_4x3']['hybrid_attack_triggers']} | Structural={results['sybil_4x3']['structural_attack_states']}")
    print(f"  Adversarial sanity: {json.dumps(results['adversarial_sanity'], indent=2)}")


if __name__ == "__main__":
    main()
