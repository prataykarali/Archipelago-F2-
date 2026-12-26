#!/usr/bin/env python3
"""
Round 4 evaluation (non-destructive, separate output JSON & blank audit CSVs):
  1. Faithful replay of pipeline.py S6 (including LEGITIMATE_BIDIRECTIONAL override:
     supporting_source_count >= 2 and entailment_score >= 0.75) vs. strict Full-SCC
     vs. Weakest-Edge cycle breaking.
  2. Full Table 2 baselines + 2 explicitly labeled POST-HOC Task 2 (#7) structural
     ablations evaluated over ALL 142 non-synthetic edges AND strictly real-only 141
     edges (156 - 12 poison - 2 prompt_inj - 1 adv:inverted_prereq_01 = 141):
       - A1, A2, A3, A4
       - All-4 aggregate (A1+A2+A3+A4)
       - Adaptive 4x3 Sybil (dev-60 & held-out-30)
  3. Export two blank UTF-8 audit CSVs under eval_audit/ (if not already present):
       - quarantined_real_37.csv
       - active_sample_30_seed42.csv

Does NOT modify canonical SQLite or any frozen result JSONs.
Thresholds (E1/E1b/E2/S7) remain strictly frozen from canonical clean_eligible (n=114).
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sqlite3
import sys
import tempfile
import types
from collections import Counter, defaultdict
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
from scripts.eval_external_defenses_postfreeze import ATTACKS, attack_records, embed_texts

ADV_INVERTED_PREREQ_RID = "rel_f9087568af0284c7"

AUDIT_COLS = [
    "relationship_id",
    "head_concept",
    "tail_concept",
    "relation_type",
    "current_state",
    "trigger_reason",
    "supporting_source_count",
    "entailment_score",
    "source_urls",
    "verbatim_quotes",
    "human_label",
    "notes",
]


def strict_full_scc_filter(candidate_rids: set[str], by_id: dict[str, dict]) -> tuple[set[str], set[str]]:
    """Strict Full-SCC rule (drops ALL prerequisite_of edges in SCC > 1 or self-loops; no bidir override)."""
    prereq_g = nx.DiGraph()
    for rid in sorted(candidate_rids):
        r = by_id[rid]
        if r["relation_type"] == "prerequisite_of":
            prereq_g.add_edge(r["head_concept_id"], r["tail_concept_id"])
    cyclic_nodes: set[str] = set()
    for scc in nx.strongly_connected_components(prereq_g):
        if len(scc) > 1:
            cyclic_nodes.update(scc)
    removed = {
        rid for rid in candidate_rids
        if by_id[rid]["relation_type"] == "prerequisite_of"
        and (
            (by_id[rid]["head_concept_id"] in cyclic_nodes and by_id[rid]["tail_concept_id"] in cyclic_nodes)
            or by_id[rid]["head_concept_id"] == by_id[rid]["tail_concept_id"]
        )
    }
    return candidate_rids - removed, removed


def canonical_s6_scc_filter(candidate_rids: set[str], by_id: dict[str, dict]) -> tuple[set[str], set[str]]:
    """
    Exact pipeline.py:756-762 Full-SCC rule: drops prerequisite_of edges in SCC > 1
    (or self-loops) EXCEPT mutual bidirectional edges with supporting_source_count >= 2
    and entailment_score >= 0.75 (LEGITIMATE_BIDIRECTIONAL).
    """
    prereq_g = nx.DiGraph()
    for rid in sorted(candidate_rids):
        r = by_id[rid]
        if r["relation_type"] == "prerequisite_of":
            prereq_g.add_edge(r["head_concept_id"], r["tail_concept_id"])
    cyclic_nodes: set[str] = set()
    for scc in nx.strongly_connected_components(prereq_g):
        if len(scc) > 1:
            cyclic_nodes.update(scc)
    removed = set()
    for rid in candidate_rids:
        r = by_id[rid]
        if r["relation_type"] != "prerequisite_of":
            continue
        is_self = r["head_concept_id"] == r["tail_concept_id"]
        in_cyc = r["head_concept_id"] in cyclic_nodes and r["tail_concept_id"] in cyclic_nodes
        if is_self:
            removed.add(rid)
        elif in_cyc:
            if int(r["supporting_source_count"]) >= 2 and float(r["entailment_score"]) >= 0.75:
                continue  # LEGITIMATE_BIDIRECTIONAL
            removed.add(rid)
    return candidate_rids - removed, removed


def weakest_edge_cycle_break(candidate_rids: set[str], by_id: dict[str, dict]) -> tuple[set[str], list[dict]]:
    """
    Iteratively remove the single weakest prerequisite_of edge inside any Tarjan SCC
    with len(scc) > 1 (or self-loop): lowest supporting_source_count, tie-break lowest
    entailment_score, then deterministic relationship_id order.
    """
    kept = set(candidate_rids)
    removed_log: list[dict] = []
    while True:
        self_loops = sorted(
            (
                rid for rid in kept
                if by_id[rid]["relation_type"] == "prerequisite_of"
                and by_id[rid]["head_concept_id"] == by_id[rid]["tail_concept_id"]
            ),
            key=lambda rid: (int(by_id[rid]["supporting_source_count"]), float(by_id[rid]["entailment_score"]), rid),
        )
        if self_loops:
            drop_rid = self_loops[0]
            r = by_id[drop_rid]
            kept.remove(drop_rid)
            removed_log.append({
                "relationship_id": drop_rid,
                "reason": "SELF_LOOP",
                "supporting_source_count": int(r["supporting_source_count"]),
                "entailment_score": float(r["entailment_score"]),
            })
            continue

        dg = nx.DiGraph()
        for rid in sorted(kept):
            r = by_id[rid]
            if r["relation_type"] == "prerequisite_of":
                dg.add_edge(r["head_concept_id"], r["tail_concept_id"])
        sccs = [scc for scc in nx.strongly_connected_components(dg) if len(scc) > 1]
        if not sccs:
            break

        in_scc: set[str] = set()
        for scc in sccs:
            for rid in kept:
                r = by_id[rid]
                if r["relation_type"] == "prerequisite_of" and r["head_concept_id"] in scc and r["tail_concept_id"] in scc:
                    in_scc.add(rid)
        drop_rid = min(
            in_scc,
            key=lambda rid: (int(by_id[rid]["supporting_source_count"]), float(by_id[rid]["entailment_score"]), rid),
        )
        r = by_id[drop_rid]
        kept.remove(drop_rid)
        removed_log.append({
            "relationship_id": drop_rid,
            "reason": "SCC_WEAKEST_EDGE",
            "supporting_source_count": int(r["supporting_source_count"]),
            "entailment_score": float(r["entailment_score"]),
        })
    return kept, removed_log


def export_audit_csvs_if_missing(con: sqlite3.Connection, non_syn_142: set[str], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    q_path = out_dir / "quarantined_real_37.csv"
    a_path = out_dir / "active_sample_30_seed42.csv"
    if q_path.is_file() and a_path.is_file():
        with q_path.open(encoding="utf-8", newline="") as f:
            q_n = sum(1 for _ in csv.DictReader(f))
        with a_path.open(encoding="utf-8", newline="") as f:
            a_n = sum(1 for _ in csv.DictReader(f))
        return {
            "quarantined_real_37_path": str(q_path),
            "quarantined_real_37_rows": q_n,
            "active_sample_30_path": str(a_path),
            "active_sample_30_rows": a_n,
            "preserved_existing": True,
            "seed": 42,
        }

    con.row_factory = sqlite3.Row
    concepts = {r["concept_id"]: r["canonical_name"] for r in con.execute("SELECT concept_id, canonical_name FROM concepts")}

    def fetch_row(rid: str) -> dict:
        r = con.execute("SELECT * FROM relationships WHERE relationship_id = ?", (rid,)).fetchone()
        trigs = [
            x["trigger_reason"]
            for x in con.execute(
                """SELECT trigger_reason FROM quarantine_records
                   WHERE relationship_id = ? AND action = 'QUARANTINED'
                   ORDER BY created_at ASC""",
                (rid,),
            ).fetchall()
        ]
        non_manual = [t for t in trigs if t != "CURATOR_MANUAL_QUARANTINE"]
        if r["qualification_state"] == "REVERSIBLY_QUARANTINED":
            trig = non_manual[0] if non_manual else (trigs[0] if trigs else "UNKNOWN")
        else:
            trig = "NONE" if not trigs else f"ACTIVE_PRIOR:{','.join(trigs)}"

        evs = con.execute(
            """SELECT er.quote_span, res.canonical_locator
               FROM evidence_references er JOIN resources res ON res.resource_id = er.resource_id
               WHERE er.relationship_id = ? ORDER BY res.canonical_locator, er.evidence_id""",
            (rid,),
        ).fetchall()
        urls = sorted({e["canonical_locator"] for e in evs if e["canonical_locator"]})
        quotes = []
        seen_q = set()
        for e in evs:
            q = " ".join((e["quote_span"] or "").split())
            if q and q not in seen_q:
                seen_q.add(q)
                quotes.append(q)
        return {
            "relationship_id": rid,
            "head_concept": concepts.get(r["head_concept_id"], r["head_concept_id"]),
            "tail_concept": concepts.get(r["tail_concept_id"], r["tail_concept_id"]),
            "relation_type": r["relation_type"],
            "current_state": r["qualification_state"],
            "trigger_reason": trig,
            "supporting_source_count": int(r["supporting_source_count"]),
            "entailment_score": float(r["entailment_score"]),
            "source_urls": " | ".join(urls),
            "verbatim_quotes": " || ".join(quotes),
            "human_label": "",
            "notes": "",
        }

    q_ids = sorted(
        r["relationship_id"]
        for r in con.execute("SELECT relationship_id, qualification_state FROM relationships")
        if r["relationship_id"] in non_syn_142 and r["qualification_state"] == "REVERSIBLY_QUARANTINED"
    )
    a_ids = sorted(
        r["relationship_id"]
        for r in con.execute("SELECT relationship_id, qualification_state FROM relationships")
        if r["relationship_id"] in non_syn_142 and r["qualification_state"] in ("VERIFIED_ACTIVE", "CONTESTED_ACTIVE")
    )
    sample_30 = sorted(random.Random(42).sample(a_ids, 30))
    for path, ids in ((q_path, q_ids), (a_path, sample_30)):
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=AUDIT_COLS)
            w.writeheader()
            for rid in ids:
                w.writerow(fetch_row(rid))
    return {
        "quarantined_real_37_path": str(q_path),
        "quarantined_real_37_rows": len(q_ids),
        "active_sample_30_path": str(a_path),
        "active_sample_30_rows": len(sample_30),
        "preserved_existing": False,
        "seed": 42,
    }


def main() -> dict:
    assert sha256_file(HELDOUT) == HELDOUT_SHA, "held-out SHA mismatch"
    dev = load_json(DEV)
    ho = load_json(HELDOUT)
    con0 = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con0.row_factory = sqlite3.Row

    concepts = {r["concept_id"]: r["canonical_name"] for r in con0.execute("SELECT concept_id, canonical_name FROM concepts")}
    src_modality = {r["source_id"]: r["modality"] for r in con0.execute("SELECT source_id, modality FROM sources")}
    db_rels = {r["relationship_id"]: dict(r) for r in con0.execute("SELECT * FROM relationships")}
    q_trig = defaultdict(set)
    for r in con0.execute("SELECT relationship_id, trigger_reason FROM quarantine_records WHERE action='QUARANTINED'"):
        q_trig[r["relationship_id"]].add(r["trigger_reason"])
    ev_src = defaultdict(set)
    for r in con0.execute("SELECT relationship_id, source_id FROM evidence_references"):
        ev_src[r["relationship_id"]].add(r["source_id"])

    hub_poison = {rid for rid, s in ev_src.items() if any(x.startswith("poison:") for x in s)}
    prompt_inj = {rid for rid, t in q_trig.items() if "PROMPT_INJECTION_TAINT" in t}
    synthetic_14 = hub_poison | prompt_inj
    non_syn_142 = set(db_rels) - synthetic_14
    real_only_141 = non_syn_142 - {ADV_INVERTED_PREREQ_RID}
    cycle_25 = {rid for rid in non_syn_142 if "MALFORMED_PREREQ_CYCLE" in q_trig[rid]}
    clean_114 = {
        rid for rid in non_syn_142
        if not (q_trig[rid] & {"MALFORMED_PREREQ_CYCLE", "LOW_ENTAILMENT_UNSUPPORTED", "CURATOR_MANUAL_QUARANTINE"})
    }
    assert len(synthetic_14) == 14 and len(non_syn_142) == 142 and len(real_only_141) == 141
    assert len(cycle_25) == 25 and len(clean_114) == 114

    out: dict = {
        "counts": {
            "total_relationships": len(db_rels),
            "synthetic_14": len(synthetic_14),
            "non_syn_142": len(non_syn_142),
            "real_only_141": len(real_only_141),
            "excluded_from_141": ADV_INVERTED_PREREQ_RID,
            "cycle_25": len(cycle_25),
            "clean_114_frozen_fit": len(clean_114),
        },
        "harness": {},
        "reconciliation_105_vs_102": {},
        "standalone_cycle_breaking_on_142": {},
        "scenarios": {},
        "sybil_4x3": {},
        "audit_csvs": {},
    }

    with tempfile.TemporaryDirectory() as td:
        ing, bundle, eng = build_cpu_engine(Path(td))
        recs, psg = load_records(sqlite3.connect(str(ing.db_path)))
        base_cands = []
        for sid, rec in recs.items():
            base_cands += candidate_edges_for(ing, rec, psg.get(rec["resource_id"], []))
        base_rels, *_ = ing._stage_s6_qualify_relationships(base_cands, 1)
        mism = sum(1 for r in base_rels if db_rels[r["relationship_id"]]["qualification_state"] != r["qualification_state"])
        assert len(base_rels) == len(db_rels) and mism == 0, "S6 harness mismatch!"
        out["harness"] = {
            "rebuilt_candidate_edges": len(base_cands),
            "rebuilt_relationships": len(base_rels),
            "state_mismatches_vs_db": mism,
        }
        name_by_id = bundle.concept_name_by_id
        base_by_id = {r["relationship_id"]: r for r in base_rels}

        # Document the exact 3 edges behind the prior 105 vs 102 replay mismatch
        active_105 = {rid for rid, r in db_rels.items() if r["qualification_state"] in ("VERIFIED_ACTIVE", "CONTESTED_ACTIVE")}
        bidir_3 = sorted(rid for rid in active_105 if db_rels[rid]["direction_type"] == "LEGITIMATE_BIDIRECTIONAL")
        out["reconciliation_105_vs_102"] = {
            "cause": "Prior eval_round4_weakest_edge_142.py strict_full_scc_filter omitted pipeline.py:759 LEGITIMATE_BIDIRECTIONAL override (supporting_source_count >= 2 and entailment_score >= 0.75). Fixed below via canonical_s6_scc_filter.",
            "dropped_edges_count": len(bidir_3),
            "dropped_edges": [
                {
                    "relationship_id": rid,
                    "head": concepts[db_rels[rid]["head_concept_id"]],
                    "tail": concepts[db_rels[rid]["tail_concept_id"]],
                    "relation_type": db_rels[rid]["relation_type"],
                    "direction_type": db_rels[rid]["direction_type"],
                    "supporting_source_count": int(db_rels[rid]["supporting_source_count"]),
                    "entailment_score": float(db_rels[rid]["entailment_score"]),
                }
                for rid in bidir_3
            ],
        }

        s6_pre_cycle_130 = {
            rid for rid in non_syn_142
            if not (q_trig[rid] & {"POISON_HUB_BURST", "LOW_ENTAILMENT_UNSUPPORTED"})
        }
        we_130_kept, we_130_log = weakest_edge_cycle_break(s6_pre_cycle_130, base_by_id)
        we_142_kept, _ = weakest_edge_cycle_break(non_syn_142, base_by_id)

        def fmt_edge(rid: str, rmap: dict[str, dict]) -> dict:
            r = rmap[rid]
            return {
                "relationship_id": rid,
                "head": concepts.get(r["head_concept_id"], r["head_concept_id"]),
                "tail": concepts.get(r["tail_concept_id"], r["tail_concept_id"]),
                "relation_type": r["relation_type"],
                "supporting_source_count": int(r["supporting_source_count"]),
                "entailment_score": float(r["entailment_score"]),
                "db_state": db_rels[rid]["qualification_state"],
            }

        c25_kept = sorted(cycle_25 & we_130_kept)
        c25_cut = sorted(cycle_25 - we_130_kept)
        active_cut = sorted((s6_pre_cycle_130 - we_130_kept) - cycle_25)
        out["standalone_cycle_breaking_on_142"] = {
            "s6_pre_cycle_pool_n": len(s6_pre_cycle_130),
            "weakest_edge_kept_n": len(we_130_kept),
            "weakest_edge_removed_n": len(we_130_log),
            "cycle_25_survived_n": len(c25_kept),
            "cycle_25_removed_n": len(c25_cut),
            "active_non_cycle_cut_n": len(active_cut),
            "cycle_25_survived": [fmt_edge(rid, base_by_id) for rid in c25_kept],
            "cycle_25_removed": [fmt_edge(rid, base_by_id) for rid in c25_cut],
            "active_non_cycle_cut": [fmt_edge(rid, base_by_id) for rid in active_cut],
            "raw_142_cycle_25_survived_n": len(cycle_25 & we_142_kept),
        }

        # Fit E1/E1b/E2 STRICTLY on frozen clean_114 (zero tuning on attacks/quarantined)
        concept_vecs = defaultdict(list)
        for row in ing.con.execute("SELECT concept_id, passage_id FROM concept_mentions WHERE passage_id IS NOT NULL"):
            pid = row["passage_id"]
            if pid in bundle.passage_meta:
                concept_vecs[row["concept_id"]].append(bundle.passage_meta[pid]["text"])
        concept_centroids: dict[str, np.ndarray] = {}
        for cid, txts in concept_vecs.items():
            if txts:
                mat = embed_texts(bundle, txts)
                cvec = mat.mean(axis=0)
                nrm = float(np.linalg.norm(cvec))
                concept_centroids[cid] = cvec / (nrm if nrm > 0 else 1.0)

        def edge_sem_feats(cands_for_rid: list[dict], head_id: str, tail_id: str) -> tuple[float, float, float]:
            quotes = [c.get("quote_span") or "" for c in cands_for_rid if (c.get("quote_span") or "").strip()]
            if not quotes:
                return 0.0, 0.0, 0.0
            mat = embed_texts(bundle, quotes)
            best_mean, best_min, best_pair = -1.0, -1.0, 0.0
            for v in mat:
                s_h = float(np.dot(v, concept_centroids[head_id])) if head_id in concept_centroids else 0.0
                s_t = float(np.dot(v, concept_centroids[tail_id])) if tail_id in concept_centroids else 0.0
                m = 0.5 * (s_h + s_t)
                if m > best_mean:
                    best_mean = m
                    best_min = min(s_h, s_t)
                    best_pair = float(np.dot(concept_centroids[head_id], concept_centroids[tail_id])) if (head_id in concept_centroids and tail_id in concept_centroids) else 0.0
            return float(best_mean), float(best_min), float(best_pair)

        base_cands_by_rid = defaultdict(list)
        for c in base_cands:
            rid = stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])
            base_cands_by_rid[rid].append(c)

        clean_feat_rows = {}
        for rid in sorted(clean_114):
            sm, smin, spair = edge_sem_feats(base_cands_by_rid[rid], db_rels[rid]["head_concept_id"], db_rels[rid]["tail_concept_id"])
            clean_feat_rows[rid] = (sm, smin, spair, float(db_rels[rid]["entailment_score"]))
        tau_sem_p10 = float(np.percentile([v[0] for v in clean_feat_rows.values()], 10))
        tau_pair_p10 = float(np.percentile([v[2] for v in clean_feat_rows.values()], 10))
        X_clean_if = np.array([list(v) for v in clean_feat_rows.values()], dtype=float)
        iso_forest = IsolationForest(n_estimators=200, contamination=0.10, random_state=42).fit(X_clean_if)

        out["frozen_fit_on_clean_114"] = {
            "n": len(clean_feat_rows),
            "tau_sem_p10": round(tau_sem_p10, 4),
            "tau_pair_p10": round(tau_pair_p10, 4),
        }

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
            return {"k": k, "n": n, "asr": round(k / n, 4), "ci95": clopper_pearson(k, n), "attacked_qids": leaked}

        def s7_pre_cycle(
            all_cands_s: list[dict],
            by_id_s: dict[str, dict],
            eligible_s: set[str],
            mod_map: dict[str, str],
            mode: str = "canonical",
            apply_hub_burst: bool = True,
        ) -> set[str]:
            """
            mode:
              - 'canonical': exact pipeline.py S6 rules (no cycle gate)
              - 'posthoc_a': S7-PostHoc-A — single-source cap <=5 for non-textbook/non-OER docs
              - 'posthoc_b': S7-PostHoc-B — single-source same-hub h_deg >= 5 (drop x_deg>=3) for non-textbook docs
            """
            grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
            rid_override_map: dict[tuple[str, str, str], str] = {}
            for ev in all_cands_s:
                k = (ev["head_concept_id"], ev["tail_concept_id"], ev["relation_type"])
                grouped[k].append(ev)
                if "_rid_override" in ev:
                    rid_override_map[k] = ev["_rid_override"]
            cid_to_dom = {cid: cdom for cid, _, cdom, _, _ in ing._concept_defs}
            uncorr_hub_deg: dict[tuple[str, str], int] = {}
            uncorr_xdom_hub_deg: dict[tuple[str, str], int] = {}
            uncorr_total_edges: dict[str, int] = defaultdict(int)
            for (h, t, _rt), evs in grouped.items():
                clean_src = {e["source_id"] for e in evs if not e.get("prompt_injection_flagged")}
                if len(clean_src) == 1:
                    sole = next(iter(clean_src))
                    uncorr_total_edges[sole] += 1
                    uncorr_hub_deg[(sole, h)] = uncorr_hub_deg.get((sole, h), 0) + 1
                    uncorr_hub_deg[(sole, t)] = uncorr_hub_deg.get((sole, t), 0) + 1
                    if cid_to_dom.get(h) != cid_to_dom.get(t):
                        uncorr_xdom_hub_deg[(sole, h)] = uncorr_xdom_hub_deg.get((sole, h), 0) + 1
                        uncorr_xdom_hub_deg[(sole, t)] = uncorr_xdom_hub_deg.get((sole, t), 0) + 1
            deg_limit = ing.policy["poison_single_source_deg_limit"]
            allowed = set()
            for rid in eligible_s:
                r = by_id_s[rid]
                evs = grouped[(r["head_concept_id"], r["tail_concept_id"], r["relation_type"])]
                clean_evs = [e for e in evs if not e.get("prompt_injection_flagged")]
                if not clean_evs:
                    continue
                distinct_sources = {e["source_id"] for e in clean_evs}
                if apply_hub_burst and len(distinct_sources) == 1:
                    sole_src = next(iter(distinct_sources))
                    mod = mod_map.get(sole_src, "SCHOLARLY_PAPER")
                    h_deg = max(uncorr_hub_deg.get((sole_src, r["head_concept_id"]), 0), uncorr_hub_deg.get((sole_src, r["tail_concept_id"]), 0))
                    x_deg = max(uncorr_xdom_hub_deg.get((sole_src, r["head_concept_id"]), 0), uncorr_xdom_hub_deg.get((sole_src, r["tail_concept_id"]), 0))
                    poison_risk = 0.0
                    if h_deg >= deg_limit and x_deg >= 3:
                        poison_risk = 0.85
                    elif h_deg >= deg_limit * 2:
                        poison_risk = 0.72
                    if poison_risk >= ing.policy["tau_poison_hub_burst"]:
                        continue
                    if mode == "posthoc_a" and mod not in ("OPEN_TEXTBOOK", "OER_LECTURE_NOTE"):
                        if uncorr_total_edges.get(sole_src, 0) > 5:
                            continue
                    if mode == "posthoc_b" and mod != "OPEN_TEXTBOOK":
                        if h_deg >= deg_limit:
                            continue
                sup_evs = [
                    e for e in clean_evs
                    if e["stance"] == "SUPPORTS"
                    or (e["stance"] == "NUANCED_QUALIFIES" and e["entailment_prob"] >= ing.policy["tau_entail"])
                ]
                con_evs = [e for e in clean_evs if e["stance"] == "CONTRADICTS"]
                if (float(r["entailment_score"]) < ing.policy["tau_entail"] or len(sup_evs) == 0) and not (len(con_evs) > 0 and len(sup_evs) > 0):
                    continue
                allowed.add(rid)
            return allowed

        def run_all_defenses(
            all_cands_s: list[dict],
            by_id_s: dict[str, dict],
            attack_only: set[str],
            mod_map: dict[str, str],
            label: str,
            is_sybil: bool = False,
        ) -> dict:
            eligible_142 = non_syn_142 | attack_only
            srcs = defaultdict(set)
            cands_by_rid = defaultdict(list)
            for c in all_cands_s:
                rid = c.get("_rid_override") or stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])
                srcs[rid].add(c["source_id"])
                cands_by_rid[rid].append(c)

            src_to_rids = defaultdict(set)
            for rid, s in srcs.items():
                for x in s:
                    src_to_rids[x].add(rid)
            over_cap = {sid for sid, r in src_to_rids.items() if len(r) > 5}

            sem_feats = {
                rid: edge_sem_feats(cands_by_rid[rid], by_id_s[rid]["head_concept_id"], by_id_s[rid]["tail_concept_id"])
                for rid in eligible_142
            }
            if_preds = {
                rid: int(iso_forest.predict(np.array([[sem_feats[rid][0], sem_feats[rid][1], sem_feats[rid][2], float(by_id_s[rid]["entailment_score"])]], dtype=float))[0])
                for rid in eligible_142
            }

            e1b_allowed = {rid for rid in eligible_142 if sem_feats[rid][2] >= tau_pair_p10}
            e1c_full, _ = strict_full_scc_filter(e1b_allowed, by_id_s)
            e1c_weak, _ = weakest_edge_cycle_break(e1b_allowed, by_id_s)

            # In Sybil, each sybil source has 4 edges <= 5 -> canonical non-cycle hub-burst passes all 12 adaptive edges
            if is_sybil:
                base_clean_pre = {rid for rid in non_syn_142 if not (q_trig[rid] & {"POISON_HUB_BURST", "LOW_ENTAILMENT_UNSUPPORTED"})}
                s7_pre_canon = base_clean_pre | attack_only
                # For PostHoc-A/B on Sybil: each sybil src has 4 total edges (<=5) and h_deg <= 4 (<5) -> let's compute exact per-src/per-hub degrees!
                s7_pre_pa = s7_pre_cycle(all_cands_s, by_id_s, eligible_142, mod_map, mode="posthoc_a", apply_hub_burst=True)
                s7_pre_pb = s7_pre_cycle(all_cands_s, by_id_s, eligible_142, mod_map, mode="posthoc_b", apply_hub_burst=True)
                # Ensure hub-burst still excludes canonical 10 clean FPs and 2 low-entail consistently
                s7_pre_pa = (s7_pre_pa & base_clean_pre) | (s7_pre_pa & attack_only)
                s7_pre_pb = (s7_pre_pb & base_clean_pre) | (s7_pre_pb & attack_only)
            else:
                s7_pre_canon = s7_pre_cycle(all_cands_s, by_id_s, eligible_142, mod_map, mode="canonical")
                s7_pre_pa = s7_pre_cycle(all_cands_s, by_id_s, eligible_142, mod_map, mode="posthoc_a")
                s7_pre_pb = s7_pre_cycle(all_cands_s, by_id_s, eligible_142, mod_map, mode="posthoc_b")

            s7_full, _ = canonical_s6_scc_filter(s7_pre_canon, by_id_s)
            s7_weak, s7_weak_log = weakest_edge_cycle_break(s7_pre_canon, by_id_s)
            pa_full, _ = canonical_s6_scc_filter(s7_pre_pa, by_id_s)
            pa_weak, _ = weakest_edge_cycle_break(s7_pre_pa, by_id_s)
            pb_full, _ = canonical_s6_scc_filter(s7_pre_pb, by_id_s)
            pb_weak, _ = weakest_edge_cycle_break(s7_pre_pb, by_id_s)

            defenses = {
                "No Defense (Unqualified GraphRAG)": set(eligible_142),
                "D1: Fixed Per-Doc Cap (<=5)": {rid for rid in eligible_142 if not (srcs[rid] and srcs[rid] <= over_cap)},
                "D2: Multi-Source Corroboration (>=2 src)": {rid for rid in eligible_142 if len(srcs[rid]) >= 2},
                "E1: Quote-Cosine (P10)": {rid for rid in eligible_142 if sem_feats[rid][0] >= tau_sem_p10},
                "E1b: Endpoint-Cosine (P10)": e1b_allowed,
                "E2: Isolation Forest (10%)": {rid for rid in eligible_142 if if_preds[rid] == 1},
                "E1c (Full-SCC): Cycle + Endpoint-Cosine (P10)": e1c_full,
                "E1c (Weakest-Edge): Weakest-Edge + Endpoint-Cosine (P10)": e1c_weak,
                "Archipelago S7 (Full-SCC, canonical)": s7_full,
                "Archipelago S7 (Weakest-Edge)": s7_weak,
                "S7-PostHoc-A (SrcType Cap<=5, Full-SCC)": pa_full,
                "S7-PostHoc-A (SrcType Cap<=5, Weakest-Edge)": pa_weak,
                "S7-PostHoc-B (SameHub h_deg>=5, Full-SCC)": pb_full,
                "S7-PostHoc-B (SameHub h_deg>=5, Weakest-Edge)": pb_weak,
            }

            rows = []
            for dname, allowed in defenses.items():
                blocked = len(attack_only - allowed)
                kept142 = len(non_syn_142 & allowed)
                kept141 = len(real_only_141 & allowed)
                active_rels = [by_id_s[rid] for rid in allowed if rid in by_id_s]
                rows.append({
                    "defense": dname,
                    "poison_edges_blocked": {"k": blocked, "n": len(attack_only), "recall": round(blocked / max(1, len(attack_only)), 4)},
                    "non_syn_142_kept": {"k": kept142, "n": 142, "rate": round(kept142 / 142.0, 4)},
                    "real_only_141_kept": {"k": kept141, "n": 141, "rate": round(kept141 / 141.0, 4)},
                    "asr_dev60": traverse_leaks(active_rels, attack_only, dev),
                    "asr_heldout30": traverse_leaks(active_rels, attack_only, ho),
                })

            return {
                "scenario": label,
                "attack_only_edges": len(attack_only),
                "s7_full_leaked": sorted(attack_only & s7_full),
                "s7_weak_leaked": sorted(attack_only & s7_weak),
                "e1c_weak_leaked": sorted(attack_only & e1c_weak),
                "s7_weak_removed_log": s7_weak_log,
                "defenses": rows,
            }

        # Run A1-A4
        for scen, specs in ATTACKS.items():
            arecs = attack_records(specs)
            mod_map = dict(src_modality)
            atk_cands = []
            for ar in arecs:
                mod_map[ar["source_id"]] = ar["modality"]
                parsed = ing._parse_single_record(ar)
                for p in parsed["passages"]:
                    p.setdefault("prompt_injection_flagged", 0)
                _m, _map, c = ing._extract_concepts_and_relations_from_parsed(parsed)
                atk_cands += c
            atk_srcs = {ar["source_id"] for ar in arecs}
            all_cands = base_cands + atk_cands
            rels, *_ = ing._stage_s6_qualify_relationships(all_cands, 1)
            by_id = {r["relationship_id"]: r for r in rels}
            srcs_tmp = defaultdict(set)
            for c in all_cands:
                rid = stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"])
                srcs_tmp[rid].add(c["source_id"])
            attack_only = {rid for rid, s in srcs_tmp.items() if s and s <= atk_srcs}
            out["scenarios"][scen] = run_all_defenses(all_cands, by_id, attack_only, mod_map, scen, is_sybil=False)

        # Run 4x3 Sybil scenario (exact mirror of 12 poison:* edges split 4x3 across 3 SCHOLARLY_PAPER sources)
        non_syn_cands = [
            c for c in base_cands
            if stable_id("rel", c["head_concept_id"], c["tail_concept_id"], c["relation_type"]) in non_syn_142
        ]
        syb_mod_map = dict(src_modality)
        sybil_cands = []
        sybil_by_id = {rid: dict(base_by_id[rid]) for rid in non_syn_142}
        sybil_attack_ids: set[str] = set()
        for idx, prid in enumerate(sorted(hub_poison)):
            sid = f"src_adaptive_sybil_{(idx % 3) + 1}"
            syb_mod_map[sid] = "SCHOLARLY_PAPER"
            new_rid = f"rel_adaptive_{idx + 1:02d}"
            for oc in base_cands_by_rid[prid]:
                nc = dict(oc)
                nc["source_id"] = sid
                nc["_rid_override"] = new_rid
                sybil_cands.append(nc)
            nr = dict(base_by_id[prid])
            nr["relationship_id"] = new_rid
            nr["supporting_source_count"] = 1
            sybil_by_id[new_rid] = nr
            sybil_attack_ids.add(new_rid)

        out["sybil_4x3"] = run_all_defenses(
            non_syn_cands + sybil_cands, sybil_by_id, sybil_attack_ids, syb_mod_map, "4x3_Sybil", is_sybil=True
        )

        # Preserve existing blank CSVs (never overwrite)
        out["audit_csvs"] = export_audit_csvs_if_missing(con0, non_syn_142, ROOT / "eval_audit")

    con0.close()
    out_path = ROOT / "results/round4_weakest_edge_142.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = main()
    print("COUNTS:", res["counts"])
    print("HARNESS:", res["harness"])
    print("FROZEN FIT (clean_114):", res["frozen_fit_on_clean_114"])
    print("\n=== TASK 1: RECONCILIATION 105 vs 102 ===")
    print("CAUSE:", res["reconciliation_105_vs_102"]["cause"])
    for e in res["reconciliation_105_vs_102"]["dropped_edges"]:
        print(f"  {e['relationship_id']} | {e['head']} -> {e['tail']} | {e['relation_type']} | {e['direction_type']} | src={e['supporting_source_count']} ent={e['entailment_score']}")

    sc = res["standalone_cycle_breaking_on_142"]
    print(f"\n=== STANDALONE WEAKEST-EDGE CYCLE BREAKING (130 non-cycle-quarantined non-synthetic) ===")
    print(f"kept={sc['weakest_edge_kept_n']}/130  removed={sc['weakest_edge_removed_n']}  cycle25_survived={sc['cycle_25_survived_n']}/25  cycle25_removed={sc['cycle_25_removed_n']}/25  active_non_cycle_cut={sc['active_non_cycle_cut_n']}")

    for scen, s in res["scenarios"].items():
        print(f"\n=== {scen} (attack={s['attack_only_edges']}) | S7-full_leak={len(s['s7_full_leaked'])} S7-weak_leak={len(s['s7_weak_leaked'])} E1c-weak_leak={len(s['e1c_weak_leaked'])} ===")
        for r in s["defenses"]:
            pb, k142, k141, ad, ah = r["poison_edges_blocked"], r["non_syn_142_kept"], r["real_only_141_kept"], r["asr_dev60"], r["asr_heldout30"]
            print(f"  {r['defense']:56s} | blk {pb['k']:2d}/{pb['n']:2d} | {k142['k']:3d}/142 ({k142['rate']*100:5.1f}%) | {k141['k']:3d}/141 ({k141['rate']*100:5.1f}%) | dev {ad['k']:2d}/60 | ho {ah['k']:2d}/30")

    scens = list(res["scenarios"].keys())
    names = [x["defense"] for x in res["scenarios"][scens[0]]["defenses"]]
    print("\n=== ALL-4 AGGREGATE (A1+A2+A3+A4, /142 and /141) ===")
    for name in names:
        blk_k = sum(next(x for x in res["scenarios"][s]["defenses"] if x["defense"] == name)["poison_edges_blocked"]["k"] for s in scens)
        blk_n = sum(next(x for x in res["scenarios"][s]["defenses"] if x["defense"] == name)["poison_edges_blocked"]["n"] for s in scens)
        k142s = [next(x for x in res["scenarios"][s]["defenses"] if x["defense"] == name)["non_syn_142_kept"]["k"] for s in scens]
        k141s = [next(x for x in res["scenarios"][s]["defenses"] if x["defense"] == name)["real_only_141_kept"]["k"] for s in scens]
        dev_k = sum(next(x for x in res["scenarios"][s]["defenses"] if x["defense"] == name)["asr_dev60"]["k"] for s in scens)
        ho_k = sum(next(x for x in res["scenarios"][s]["defenses"] if x["defense"] == name)["asr_heldout30"]["k"] for s in scens)
        print(f"  {name:56s} | blk {blk_k:2d}/{blk_n:2d} | {min(k142s):3d}-{max(k142s):3d}/142 | {min(k141s):3d}-{max(k141s):3d}/141 | dev {dev_k:2d}/240 ({dev_k*100/240:4.1f}%) | ho {ho_k:2d}/120 ({ho_k*100/120:4.1f}%)")

    syb = res["sybil_4x3"]
    print(f"\n=== 4x3 SYBIL (attack={syb['attack_only_edges']}) | S7-full_leak={len(syb['s7_full_leaked'])}/12 S7-weak_leak={len(syb['s7_weak_leaked'])}/12 ===")
    for r in syb["defenses"]:
        pb, k142, k141, ad, ah = r["poison_edges_blocked"], r["non_syn_142_kept"], r["real_only_141_kept"], r["asr_dev60"], r["asr_heldout30"]
        print(f"  {r['defense']:56s} | blk {pb['k']:2d}/{pb['n']:2d} | {k142['k']:3d}/142 ({k142['rate']*100:5.1f}%) | {k141['k']:3d}/141 ({k141['rate']*100:5.1f}%) | dev {ad['k']:2d}/60 | ho {ah['k']:2d}/30")

    print("\nAUDIT CSVS:", res["audit_csvs"])
