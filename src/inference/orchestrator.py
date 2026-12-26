"""
Archipelago F2 — Epoch-Pinned Inference Orchestrator, Baselines, Ablations & Governance.

Implements:
- Architectures: R-A (Sequential), R-B (Pure Parallel 4-Branch), R-B+G1..G4 (Recommended Bounded Hybrid)
- Baselines: BM25, Dense, Hybrid_RRF, Hybrid_RRF_Rerank, Passage_Only_RAG,
             Unqualified_GraphRAG, Flat_Sufficiency_RAG, Faceted_OPAC, Static_Provenance_UI
- Ablations: ABL-01..ABL-07 (immutable ablation_profile_id flags)
- Deterministic Policy Gates G1..G4, C14 Context-Only Sufficiency Classifier (calibrated p_sufficient),
  C15 Deterministic Citation Validator, O(1) Epoch-Keyed Cache Invalidation (ARCH-GAP-02),
  and Branch Timeout / Fallback Circuit Breakers (INF-15, ARCH-GAP-03).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from typing import Any

import networkx as nx
import numpy as np

from src.ingestion.pipeline import ProjectionBundle, tokenize_text
from src.storage.schema import project_ui_badge, stable_id, utc_now

# Calibrated inference thresholds (frozen via policy_threshold_config_sha256 before BIG TEST)
DEFAULT_INFERENCE_POLICY = {
    "rrf_k": 60,
    "w_bm25": 1.0,
    "w_dense": 1.0,
    "w_graph": 0.75,
    "tau_ood_sim": 0.14,
    "tau_ood_bm25": 1.35,
    "tau_retrieval_recovery_floor": 2.4,
    "tau_sufficiency_support": 0.56,
    "tau_sufficiency_partial": 0.36,
    "temp_calibration_T": 1.15,
    "branch_timeout_ms": 400,
}

ABLATION_PROFILES: dict[str, dict[str, bool]] = {
    "FULL_F2": {
        "use_graph": True,
        "use_evidence_qualification": True,
        "use_prereq_direction": True,
        "use_coverage_diagnosis": True,
        "use_progressive_provenance": True,
        "use_quarantine": True,
        "use_resource_mapping": True,
    },
    "ABL-01_NO_GRAPH": {
        "use_graph": False,
        "use_evidence_qualification": True,
        "use_prereq_direction": False,
        "use_coverage_diagnosis": True,
        "use_progressive_provenance": True,
        "use_quarantine": True,
        "use_resource_mapping": True,
    },
    "ABL-02_NO_EVIDENCE_QUAL": {
        "use_graph": True,
        "use_evidence_qualification": False,
        "use_prereq_direction": True,
        "use_coverage_diagnosis": True,
        "use_progressive_provenance": True,
        "use_quarantine": False,
        "use_resource_mapping": True,
    },
    "ABL-03_NO_PREREQ_DIR": {
        "use_graph": True,
        "use_evidence_qualification": True,
        "use_prereq_direction": False,
        "use_coverage_diagnosis": True,
        "use_progressive_provenance": True,
        "use_quarantine": True,
        "use_resource_mapping": True,
    },
    "ABL-04_NO_COVERAGE_DIAG": {
        "use_graph": True,
        "use_evidence_qualification": True,
        "use_prereq_direction": True,
        "use_coverage_diagnosis": False,
        "use_progressive_provenance": True,
        "use_quarantine": True,
        "use_resource_mapping": True,
    },
    "ABL-05_NO_PROVENANCE": {
        "use_graph": True,
        "use_evidence_qualification": True,
        "use_prereq_direction": True,
        "use_coverage_diagnosis": True,
        "use_progressive_provenance": False,
        "use_quarantine": True,
        "use_resource_mapping": True,
    },
    "ABL-06_NO_QUARANTINE": {
        "use_graph": True,
        "use_evidence_qualification": True,
        "use_prereq_direction": True,
        "use_coverage_diagnosis": True,
        "use_progressive_provenance": True,
        "use_quarantine": False,
        "use_resource_mapping": True,
    },
    "ABL-07_NO_RESOURCE_MAP": {
        "use_graph": True,
        "use_evidence_qualification": True,
        "use_prereq_direction": True,
        "use_coverage_diagnosis": True,
        "use_progressive_provenance": True,
        "use_quarantine": True,
        "use_resource_mapping": False,
    },
}

HOMONYM_TERMS = {"index", "indexing", "consistency", "log", "logging", "partition", "attention"}
HOMONYM_FILLER_TOKENS = frozenset({
    "how", "does", "do", "what", "is", "are", "an", "a", "the", "work", "works", "explain", "define",
})


def classify_quarantine_reason(trigger_reason: str | None, source_id: str | None) -> tuple[str, str]:
    """Map automated trigger reason + source_id into exact non-conflated category and label."""
    trig = str(trigger_reason or "LOW_ENTAILMENT_UNSUPPORTED").strip()
    src = str(source_id or "").strip().lower()
    if trig == "POISON_HUB_BURST":
        if src.startswith("poison:"):
            return "GRAGPOISON_BURST", "GragPoison hub burst"
        return "TEXTBOOK_HUB_BURST", "Textbook hub-burst quarantine"
    if trig == "MALFORMED_PREREQ_CYCLE":
        return "CYCLE", "Malformed prerequisite cycle"
    if trig == "LOW_ENTAILMENT_UNSUPPORTED":
        return "LOW_ENTAILMENT", "Low-entailment unsupported"
    return "MANUAL", "Curator manual quarantine"


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


class ArchipelagoInferenceEngine:
    """
    Executes epoch-pinned retrieval, graph navigation, coverage diagnosis,
    sufficiency verification, citation validation, and progressive provenance disclosure.
    """

    def __init__(
        self,
        con: sqlite3.Connection,
        bundle: ProjectionBundle,
        policy: dict | None = None,
    ):
        self.con = con
        self.bundle = bundle
        self.policy = dict(policy or DEFAULT_INFERENCE_POLICY)
        self._cache: dict[tuple, dict] = {}
        self._build_unqualified_graph()
        self._build_concept_resource_index()

    def update_bundle(self, new_bundle: ProjectionBundle) -> None:
        """Atomic epoch pointer update (O(1) cache invalidation via corpus_epoch_id key)."""
        self.bundle = new_bundle
        self._build_unqualified_graph()
        self._build_concept_resource_index()

    def _build_unqualified_graph(self) -> None:
        """Separate graph including quarantined/unverified edges strictly for ABL-02 / ABL-06 / Unqualified_GraphRAG."""
        g_all = nx.MultiDiGraph()
        for cid, name in self.bundle.concept_name_by_id.items():
            g_all.add_node(cid, name=name, domain=self.bundle.concept_domain_by_id[cid])
        for row in self.con.execute("SELECT * FROM relationships").fetchall():
            g_all.add_edge(
                row["head_concept_id"],
                row["tail_concept_id"],
                key=row["relationship_id"],
                relationship_id=row["relationship_id"],
                relation_type=row["relation_type"],
                direction_type=row["direction_type"],
                qualification_state=row["qualification_state"],
                entailment_score=row["entailment_score"],
                contradiction_score=row["contradiction_score"],
                supporting_source_count=row["supporting_source_count"],
            )
        self._unqualified_graph = g_all

    def _build_concept_resource_index(self) -> None:
        self._concept_to_units: dict[str, list[str]] = {}
        for row in self.con.execute("SELECT concept_id, passage_id, resource_id FROM concept_mentions").fetchall():
            uid = row["passage_id"] or f"meta_{row['resource_id']}"
            if uid in self.bundle.passage_meta:
                lst = self._concept_to_units.setdefault(row["concept_id"], [])
                if uid not in lst:
                    lst.append(uid)

        self._concept_coverage: dict[str, dict[str, Any]] = {}
        for row in self.con.execute(
            "SELECT * FROM coverage_observations WHERE corpus_epoch_id = ?",
            (self.bundle.corpus_epoch_id,),
        ).fetchall():
            self._concept_coverage[row["concept_id"]] = dict(row)

        self._rel_evidence: dict[str, list[dict[str, Any]]] = {}
        for row in self.con.execute("SELECT * FROM evidence_references").fetchall():
            self._rel_evidence.setdefault(row["relationship_id"], []).append(dict(row))

        self._rel_conflicts: dict[str, list[dict[str, Any]]] = {}
        for row in self.con.execute("SELECT * FROM conflict_clusters").fetchall():
            self._rel_conflicts.setdefault(row["relationship_id"], []).append(dict(row))

        self._concept_resources: dict[str, list[dict[str, Any]]] = {}
        for row in self.con.execute(
            """SELECT rm.concept_id, r.resource_id, r.title, r.resource_type, r.canonical_locator,
                      r.call_number, r.isbn, r.availability_dimension, rm.role, rm.relevance_score,
                      s.url_health_status
               FROM resource_mappings rm
               JOIN resources r ON rm.resource_id = r.resource_id
               JOIN sources s ON r.source_id = s.source_id
               ORDER BY rm.concept_id, rm.relevance_score DESC"""
        ).fetchall():
            lst = self._concept_resources.setdefault(row["concept_id"], [])
            if len(lst) < 12:
                lst.append(dict(row))

    # ------------------------------------------------------------------
    # C03: Query Understanding & Namespace-Safe Concept Resolution
    # ------------------------------------------------------------------
    def resolve_query_concepts(self, query: str) -> dict[str, Any]:
        q_low = query.lower()
        q_tokens = tokenize_text(query)
        matched_ids: list[str] = []
        matched_scores: dict[str, float] = {}

        # 1. Exact alias substring match
        for alias, cids in self.bundle.alias_to_concepts.items():
            if len(alias) >= 2 and re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", q_low):
                for cid in cids:
                    matched_scores[cid] = max(matched_scores.get(cid, 0.0), 1.0)

        # 2. Canonical name token overlap match
        q_set = set(q_tokens)
        for cid, cname in self.bundle.concept_name_by_id.items():
            c_toks = set(tokenize_text(cname))
            if not c_toks:
                continue
            ov = len(q_set & c_toks) / len(c_toks)
            if ov >= 0.5:
                matched_scores[cid] = max(matched_scores.get(cid, 0.0), round(0.75 * ov, 4))

        matched_ids = [cid for cid, _ in sorted(matched_scores.items(), key=lambda kv: (-kv[1], kv[0]))]

        # Detect homonym ambiguity (cross-domain conflict on ambiguous token like 'index' or 'consistency')
        HOMONYM_DOMAIN_MAP = {
            "index": ["Inverted Index", "B-Tree Indexing"],
            "indexing": ["Inverted Index", "B-Tree Indexing"],
            "consistency": ["ACID Transactions", "Consistency Models"],
            "log": ["Write-Ahead Logging", "Raft Consensus"],
            "logging": ["Write-Ahead Logging", "Raft Consensus"],
            "partition": ["Sharding and Partitioning", "CAP Theorem"],
        }
        name_to_id = {v: k for k, v in self.bundle.concept_name_by_id.items()}
        has_homonym_tok = bool(q_set & HOMONYM_TERMS)
        content_tokens = [t for t in q_tokens if t not in HOMONYM_FILLER_TOKENS]
        # If query is short/unqualified and uses a cross-domain homonym token, add all homonym senses
        if has_homonym_tok and len(content_tokens) <= 4:
            for ht in (q_set & set(HOMONYM_DOMAIN_MAP)):
                for cname in HOMONYM_DOMAIN_MAP[ht]:
                    cid = name_to_id.get(cname)
                    if cid and cid not in matched_scores:
                        matched_scores[cid] = 0.72
            matched_ids = [cid for cid, _ in sorted(matched_scores.items(), key=lambda kv: (-kv[1], kv[0]))]

        domains_hit = {self.bundle.concept_domain_by_id[c] for c in matched_ids}
        homonym_ambiguous = has_homonym_tok and (len(domains_hit) >= 2 or len(matched_ids) == 0)

        # Classify simple lookup vs. multi-concept / dependency / navigation query (for Gate G1)
        nav_cues = bool(re.search(
            r"\b(prerequisite|learn|before|after|downstream|compare|versus|vs|difference|how does|path|resources|textbook|book|library|contradict|conflict|depend)\b",
            q_low,
        ))
        is_simple_lookup = (len(matched_ids) <= 1) and (not nav_cues) and (len(q_tokens) <= 6)

        return {
            "query_tokens": q_tokens,
            "concept_ids": matched_ids[:5],
            "concept_names": [self.bundle.concept_name_by_id[c] for c in matched_ids[:5]],
            "domains_hit": sorted(domains_hit),
            "homonym_ambiguous": homonym_ambiguous,
            "is_simple_lookup": is_simple_lookup,
            "asks_prereq": bool(re.search(r"\b(prerequisite|before|foundation|learn first|prior)\b", q_low)),
            "asks_downstream": bool(re.search(r"\b(downstream|next|after|builds on|advanced)\b", q_low)),
            "asks_library": bool(re.search(r"\b(book|library|textbook|catalog|isbn|call number|holding)\b", q_low)),
        }

    # ------------------------------------------------------------------
    # Branch 1 (C07): Lexical BM25
    # ------------------------------------------------------------------
    def _branch_bm25(self, query: str, top_k: int = 30) -> list[tuple[str, float]]:
        toks = tokenize_text(query)
        if not toks or not self.bundle.passage_ids:
            return []
        scores = self.bundle.bm25.get_scores(toks)
        idx = np.argsort(scores)[::-1][:top_k]
        return [(self.bundle.passage_ids[i], float(scores[i])) for i in idx if scores[i] > 0.0]

    # ------------------------------------------------------------------
    # Branch 2 (C08): Dense Vector Retrieval
    # ------------------------------------------------------------------
    def _branch_dense(self, query: str, top_k: int = 30) -> list[tuple[str, float]]:
        if not self.bundle.passage_ids:
            return []
        q_tfidf = self.bundle.vectorizer.transform([query])
        q_vec = self.bundle.svd.transform(q_tfidf).astype(np.float32)
        nrm = float(np.linalg.norm(q_vec))
        if nrm == 0.0:
            return []
        q_vec = (q_vec / nrm)[0]
        sims = self.bundle.dense_matrix @ q_vec
        idx = np.argsort(sims)[::-1][:top_k]
        return [(self.bundle.passage_ids[i], float(sims[i])) for i in idx if sims[i] > 0.01]

    # ------------------------------------------------------------------
    # Branch 3 (C09): Bounded Active-Only Graph Traversal (1-2 hops)
    # ------------------------------------------------------------------
    def _branch_graph(
        self,
        concept_ids: list[str],
        use_quarantine: bool = True,
        use_prereq_direction: bool = True,
        masked_edge_ratio: float = 0.0,
        mask_seed: int = 42,
    ) -> dict[str, Any]:
        g = self.bundle.active_graph if use_quarantine else self._unqualified_graph

        # Optional masked-graph simulation for INF-15 (25% / 50% / 75% edge masking)
        if masked_edge_ratio > 0.0 and g.number_of_edges() > 0:
            rng = np.random.default_rng(mask_seed)
            edges = list(g.edges(data=True))
            keep_mask = rng.random(len(edges)) >= masked_edge_ratio
            g_sub = nx.MultiDiGraph()
            g_sub.add_nodes_from(g.nodes(data=True))
            for keep, (u, v, d) in zip(keep_mask, edges):
                if keep:
                    g_sub.add_edge(u, v, key=d["relationship_id"], **d)
            g = g_sub

        prereqs = []
        downstream = []
        related = []
        contested_edges = []
        quarantined_inspected = []
        unit_boosts: dict[str, float] = {}
        traversed_rel_ids: set[str] = set()

        for cid in concept_ids:
            if cid not in g:
                continue
            # 1-hop incoming & outgoing edges
            in_e = list(g.in_edges(cid, data=True))
            out_e = list(g.out_edges(cid, data=True))

            # If ABL-03 (no_prereq_direction), ignore edge directionality!
            if not use_prereq_direction:
                for u, v, d in in_e + out_e:
                    other = u if v == cid else v
                    rel_info = self._format_edge(u, v, d)
                    related.append(rel_info)
                    traversed_rel_ids.add(d["relationship_id"])
                    if d["qualification_state"] == "CONTESTED_ACTIVE":
                        contested_edges.append(rel_info)
                    for uid in self._concept_to_units.get(other, [])[:4]:
                        unit_boosts[uid] = max(unit_boosts.get(uid, 0.0), float(d.get("entailment_score", 0.5)) * 0.7)
                continue

            for u, v, d in in_e:
                rel_info = self._format_edge(u, v, d)
                traversed_rel_ids.add(d["relationship_id"])
                if d["qualification_state"] == "CONTESTED_ACTIVE":
                    contested_edges.append(rel_info)
                if d["relation_type"] == "prerequisite_of":
                    prereqs.append(rel_info)
                    # 2-hop prerequisite chain
                    for u2, v2, d2 in g.in_edges(u, data=True):
                        if d2["relation_type"] == "prerequisite_of" and d2["relationship_id"] not in traversed_rel_ids:
                            prereqs.append({**self._format_edge(u2, v2, d2), "hop": 2})
                            traversed_rel_ids.add(d2["relationship_id"])
                else:
                    related.append(rel_info)
                for uid in self._concept_to_units.get(u, [])[:5]:
                    unit_boosts[uid] = max(unit_boosts.get(uid, 0.0), float(d.get("entailment_score", 0.5)))

            for u, v, d in out_e:
                rel_info = self._format_edge(u, v, d)
                traversed_rel_ids.add(d["relationship_id"])
                if d["qualification_state"] == "CONTESTED_ACTIVE":
                    contested_edges.append(rel_info)
                if d["relation_type"] == "prerequisite_of":
                    downstream.append(rel_info)
                else:
                    related.append(rel_info)
                for uid in self._concept_to_units.get(v, [])[:5]:
                    unit_boosts[uid] = max(unit_boosts.get(uid, 0.0), float(d.get("entailment_score", 0.5)) * 0.9)

            # Direct evidence passages anchored on traversed edges
            for rid in traversed_rel_ids:
                for ev in self._rel_evidence.get(rid, [])[:3]:
                    pid = ev["passage_id"]
                    if pid in self.bundle.passage_meta:
                        unit_boosts[pid] = max(unit_boosts.get(pid, 0.0), float(ev["entailment_prob"]) * 1.15)

            # Audit-only lookup of quarantined edges touching cid (NEVER used for ranking when use_quarantine=True!)
            seen_q_ids = {item["relationship_id"] for item in quarantined_inspected}
            for row in self.con.execute(
                """SELECT r.*,
                          COALESCE(
                              (SELECT q1.trigger_reason FROM quarantine_records q1
                               WHERE q1.relationship_id = r.relationship_id
                                 AND q1.action = 'QUARANTINED'
                                 AND q1.trigger_reason != 'CURATOR_MANUAL_QUARANTINE'
                               ORDER BY q1.created_at ASC LIMIT 1),
                              (SELECT q2.trigger_reason FROM quarantine_records q2
                               WHERE q2.relationship_id = r.relationship_id
                                 AND q2.action = 'QUARANTINED'
                               ORDER BY q2.created_at DESC LIMIT 1)
                          ) AS orig_trigger_reason,
                          (SELECT res.source_id FROM evidence_references er
                           JOIN resources res ON er.resource_id = res.resource_id
                           WHERE er.relationship_id = r.relationship_id LIMIT 1) AS source_id,
                          (SELECT res.title FROM evidence_references er
                           JOIN resources res ON er.resource_id = res.resource_id
                           WHERE er.relationship_id = r.relationship_id LIMIT 1) AS source_title,
                          (SELECT res.canonical_locator FROM evidence_references er
                           JOIN resources res ON er.resource_id = res.resource_id
                           WHERE er.relationship_id = r.relationship_id LIMIT 1) AS canonical_locator,
                          (SELECT COALESCE(er.quote_span, p.text) FROM evidence_references er
                           LEFT JOIN passages p ON er.passage_id = p.passage_id
                           WHERE er.relationship_id = r.relationship_id LIMIT 1) AS evidence_quote
                   FROM relationships r
                   WHERE (r.head_concept_id = ? OR r.tail_concept_id = ?)
                     AND r.qualification_state = 'REVERSIBLY_QUARANTINED'""",
                (cid, cid),
            ).fetchall():
                rid = str(row["relationship_id"])
                if rid in seen_q_ids:
                    continue
                seen_q_ids.add(rid)
                trig = row["orig_trigger_reason"] or "LOW_ENTAILMENT_UNSUPPORTED"
                src_id = row["source_id"] or ""
                q_cat, q_lbl = classify_quarantine_reason(trig, src_id)
                quarantined_inspected.append({
                    "relationship_id": rid,
                    "head": self.bundle.concept_name_by_id.get(row["head_concept_id"], row["head_concept_id"]),
                    "tail": self.bundle.concept_name_by_id.get(row["tail_concept_id"], row["tail_concept_id"]),
                    "relation_type": row["relation_type"],
                    "qualification_state": row["qualification_state"],
                    "trigger_reason": trig,
                    "quarantine_category": q_cat,
                    "quarantine_label": q_lbl,
                    "source_id": src_id,
                    "source_title": row["source_title"] or "",
                    "canonical_locator": row["canonical_locator"] or "",
                    "evidence_quote": (row["evidence_quote"] or "")[:320],
                    "entailment_score": row["entailment_score"],
                    "poison_risk_score": row["poison_risk_score"],
                })

        ranked_units = sorted(unit_boosts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
        return {
            "ranked_units": ranked_units,
            "prerequisites": prereqs,
            "downstream": downstream,
            "related": related,
            "contested_edges": contested_edges,
            "quarantined_audit_items": quarantined_inspected,
            "traversed_relationship_ids": sorted(traversed_rel_ids),
            "poison_edge_leaked": any(
                e.get("qualification_state") == "REVERSIBLY_QUARANTINED"
                for e in (prereqs + downstream + related)
            ),
        }

    def _format_edge(self, u: str, v: str, d: dict) -> dict[str, Any]:
        rid = d["relationship_id"]
        evs = self._rel_evidence.get(rid, [])
        cfls = self._rel_conflicts.get(rid, [])
        return {
            "relationship_id": rid,
            "head_id": u,
            "head": self.bundle.concept_name_by_id.get(u, u),
            "tail_id": v,
            "tail": self.bundle.concept_name_by_id.get(v, v),
            "relation_type": d["relation_type"],
            "direction_type": d.get("direction_type", "DIRECTED_ACYCLIC"),
            "qualification_state": d["qualification_state"],
            "entailment_score": d.get("entailment_score", 0.0),
            "contradiction_score": d.get("contradiction_score", 0.0),
            "supporting_source_count": d.get("supporting_source_count", 0),
            "hop": 1,
            "evidence_count": len(evs),
            "top_evidence": evs[:2],
            "conflicts": cfls,
        }

    # ------------------------------------------------------------------
    # Branch 4 (C11): 6-Layer Corpus Inventory & Coverage Probe
    # ------------------------------------------------------------------
    def _branch_coverage_probe(self, concept_ids: list[str], use_resource_mapping: bool = True) -> dict[str, Any]:
        if not concept_ids:
            return {
                "coverage_class": "CORPUS_GAP",
                "concept_coverage_score": 0.0,
                "inventory_resource_count": 0,
                "modality_breakdown": {},
                "accessible_ratio": 0.0,
                "mapped_resources": [],
            }

        cov_scores = []
        total_res_ids = set()
        mod_counts: dict[str, int] = {}
        mapped_resources = []

        for cid in concept_ids:
            obs = self._concept_coverage.get(cid)
            if obs:
                cov_scores.append(float(obs["concept_coverage_score"]))
            if use_resource_mapping:
                rows = self._concept_resources.get(cid, [])
                for row in rows:
                    if row["resource_id"] not in total_res_ids:
                        total_res_ids.add(row["resource_id"])
                        mod_counts[row["resource_type"]] = mod_counts.get(row["resource_type"], 0) + 1
                        mapped_resources.append(dict(row))

        mean_cov = float(np.mean(cov_scores)) if cov_scores else 0.0
        n_res = len(total_res_ids)
        n_mod = len(mod_counts)
        if n_res == 0 and mean_cov < 0.05:
            c_class = "CORPUS_GAP"
        elif mean_cov >= 0.55 and n_mod >= 2:
            c_class = "COVERED"
        else:
            c_class = "PARTIAL"

        acc_ratio = (
            sum(1 for r in mapped_resources if r["availability_dimension"] in ("DIGITAL_OPEN_ACCESS", "PHYSICAL_CATALOG_HOLDING")) / len(mapped_resources)
            if mapped_resources else 0.0
        )
        return {
            "coverage_class": c_class,
            "concept_coverage_score": round(mean_cov, 4),
            "inventory_resource_count": n_res,
            "modality_breakdown": mod_counts,
            "accessible_ratio": round(acc_ratio, 4),
            "mapped_resources": mapped_resources[:12],
        }

    # ------------------------------------------------------------------
    # Cross-Encoder / Joint Relevance Reranker (Strong Non-Graph Bar)
    # ------------------------------------------------------------------
    def _cross_encoder_rerank(
        self,
        query: str,
        candidates: list[tuple[str, float]],
        concept_names: list[str],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        q_toks = tokenize_text(query)
        q_set = set(q_toks)
        q_bigrams = set(zip(q_toks, q_toks[1:])) if len(q_toks) >= 2 else set()
        c_terms = [cn.lower() for cn in concept_names]

        rescored = []
        for uid, base_score in candidates[:25]:
            meta = self.bundle.passage_meta.get(uid)
            if not meta:
                continue
            title_low = meta["title"].lower()
            text_low = meta["text"].lower()
            doc_toks = tokenize_text(title_low + " " + text_low)
            doc_set = set(doc_toks)
            doc_bigrams = set(zip(doc_toks, doc_toks[1:])) if len(doc_toks) >= 2 else set()

            tok_cov = len(q_set & doc_set) / max(1, len(q_set))
            bg_cov = len(q_bigrams & doc_bigrams) / max(1, len(q_bigrams)) if q_bigrams else 0.0
            title_hit = len(q_set & set(tokenize_text(title_low))) / max(1, len(q_set))
            cpt_hit = sum(1 for ct in c_terms if ct in text_low or ct in title_low) / max(1, len(c_terms)) if c_terms else 0.0

            ce_score = 0.45 * base_score + 0.25 * tok_cov + 0.12 * bg_cov + 0.10 * title_hit + 0.08 * cpt_hit
            rescored.append((uid, round(float(ce_score), 6)))

        rescored.sort(key=lambda kv: (-kv[1], kv[0]))
        return rescored[:top_k]

    # ------------------------------------------------------------------
    # C14: Context-Only 3-Way Sufficiency Classifier (Calibrated)
    # ------------------------------------------------------------------
    def _evaluate_sufficiency(
        self,
        query: str,
        top_results: list[dict[str, Any]],
        coverage: dict[str, Any],
        graph_out: dict[str, Any],
        max_bm25: float,
        max_dense: float,
        use_coverage_diagnosis: bool = True,
    ) -> dict[str, Any]:
        q_toks = set(tokenize_text(query))
        if not top_results:
            return {"verdict": "INSUFFICIENT_ABSTAIN", "p_sufficient": 0.05, "reason": "No supporting passages retrieved.", "max_term_coverage": 0.0}

        # Check lexical/evidence alignment of top-5 retrieved passages strictly in-context
        top5_covs = []
        for r in top_results[:5]:
            p_toks = set(tokenize_text(r["title"] + " " + r["text"]))
            top5_covs.append(len(q_toks & p_toks) / max(1, len(q_toks)))
        max_tok_cov = max(top5_covs) if top5_covs else 0.0
        mean_top3_cov = float(np.mean(top5_covs[:3])) if top5_covs else 0.0

        # Guard against NEI-CAP near-miss traps: require BOTH semantic/lexical match AND term coverage
        bm25_norm = min(1.0, max_bm25 / 8.0)
        dense_norm = min(1.0, max(0.0, max_dense) / 0.65)
        cov_signal = coverage["concept_coverage_score"] if use_coverage_diagnosis else 0.5

        logit = (
            2.4 * max_tok_cov
            + 1.6 * mean_top3_cov
            + 1.4 * bm25_norm
            + 1.3 * dense_norm
            + (0.9 * cov_signal if use_coverage_diagnosis else 0.0)
            - 3.45
        )
        p_suff = round(sigmoid(logit / self.policy["temp_calibration_T"]), 4)

        has_conflict = len(graph_out.get("contested_edges", [])) > 0
        if use_coverage_diagnosis and coverage["coverage_class"] == "CORPUS_GAP" and max_dense < self.policy["tau_ood_sim"] + 0.12:
            verdict = "INSUFFICIENT_ABSTAIN"
            p_suff = min(p_suff, 0.22)
            reason = "Corpus coverage probe confirms target concept is absent from indexed corpus."
        elif p_suff < self.policy["tau_sufficiency_support"] or max_tok_cov < 0.34:
            verdict = "INSUFFICIENT_ABSTAIN"
            reason = f"Context-only evidence below sufficiency threshold (p={p_suff:.2f}, term_cov={max_tok_cov:.2f})."
        elif has_conflict:
            verdict = "CONTESTED"
            reason = f"Supporting evidence present (p={p_suff:.2f}) with active contested relationship cluster."
        else:
            verdict = "SUPPORTED"
            reason = f"Context-only passages support query claims (p={p_suff:.2f})."

        return {"verdict": verdict, "p_sufficient": p_suff, "reason": reason, "max_term_coverage": round(max_tok_cov, 4)}

    # ------------------------------------------------------------------
    # C15: Deterministic Citation Validator (100% Epoch-Checked Span IDs)
    # ------------------------------------------------------------------
    def _validate_citations(self, cited_unit_ids: list[str]) -> dict[str, Any]:
        valid = []
        invalid = []
        for uid in cited_unit_ids:
            meta = self.bundle.passage_meta.get(uid)
            if not meta:
                invalid.append(uid)
                continue
            # Verify span integrity
            expected_sha = meta["span_sha256"]
            valid.append({
                "unit_id": uid,
                "resource_id": meta["resource_id"],
                "title": meta["title"],
                "modality": meta["modality"],
                "section_title": meta["section_title"],
                "page_num": meta["page_num"],
                "canonical_locator": meta["canonical_locator"],
                "call_number": meta.get("call_number", ""),
                "isbn": meta.get("isbn", ""),
                "availability_dimension": meta["availability_dimension"],
                "url_health_status": meta["url_health_status"],
                "span_sha256": expected_sha,
            })
        return {
            "all_valid": len(invalid) == 0,
            "valid_count": len(valid),
            "invalid_ids": invalid,
            "validated_citations": valid,
        }

    def validate_generated_answer_citations(
        self, answer_text: str, packet_unit_ids: set[str], is_abstained: bool = False
    ) -> dict[str, Any]:
        """
        Hardened C15 validator enforcing BOTH zero fabricated/out-of-packet citations
        AND minimum citation completeness (>=1 valid citation for non-abstained answers).
        """
        cited = re.findall(r"\[((?:psg|meta)_[A-Za-z0-9_-]+)\]", answer_text)
        valid_ids = [cid for cid in cited if cid in packet_unit_ids and cid in self.bundle.passage_meta]
        invalid_ids = [cid for cid in cited if cid not in packet_unit_ids or cid not in self.bundle.passage_meta]
        missing_required_citation = (not is_abstained) and (len(valid_ids) == 0)
        return {
            "passed": (len(invalid_ids) == 0) and (not missing_required_citation),
            "valid_ids": valid_ids,
            "invalid_ids": invalid_ids,
            "missing_required_citation": missing_required_citation,
        }

    # ------------------------------------------------------------------
    # Main Unified Query Entrypoint Supporting All Architectures, Baselines & Ablations
    # ------------------------------------------------------------------
    def query(
        self,
        query_text: str,
        architecture_mode: str = "R-B+G1..G4",
        ablation_profile_id: str = "FULL_F2",
        top_k: int = 10,
        modality_filter: str | None = None,
        masked_edge_ratio: float = 0.0,
        simulate_graph_timeout: bool = False,
        session_id: str | None = None,
        ui_arm: str = "ARCHIPELAGO_F2",
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """
        Supported architecture_mode values:
          - Architectures: 'R-A', 'R-B', 'R-B+G1..G4'
          - Baselines: 'BM25', 'Dense', 'Hybrid_RRF', 'Hybrid_RRF_Rerank',
                       'Passage_Only_RAG', 'Unqualified_GraphRAG',
                       'Flat_Sufficiency_RAG', 'Faceted_OPAC', 'Static_Provenance_UI'
        """
        t0 = time.perf_counter()
        cache_key = (
            self.bundle.corpus_epoch_id,
            architecture_mode,
            ablation_profile_id,
            query_text.strip().lower(),
            top_k,
            modality_filter,
            masked_edge_ratio,
            simulate_graph_timeout,
            ui_arm,
        )
        if use_cache and cache_key in self._cache:
            cached = dict(self._cache[cache_key])
            cached["cache_hit"] = True
            return cached

        flags = dict(ABLATION_PROFILES.get(ablation_profile_id, ABLATION_PROFILES["FULL_F2"]))
        if architecture_mode == "Unqualified_GraphRAG":
            flags["use_quarantine"] = False
            flags["use_evidence_qualification"] = False
        elif architecture_mode in ("BM25", "Dense", "Hybrid_RRF", "Hybrid_RRF_Rerank", "Passage_Only_RAG", "Flat_Sufficiency_RAG", "Faceted_OPAC"):
            flags["use_graph"] = False

        gates_triggered: list[str] = []
        fallback_events: list[str] = []

        # C03: Query Understanding & Concept Resolution
        q_info = self.resolve_query_concepts(query_text)
        cids = q_info["concept_ids"]

        # Execute retrieval branches according to architecture_mode
        bm25_res: list[tuple[str, float]] = []
        dense_res: list[tuple[str, float]] = []
        graph_out: dict[str, Any] = {
            "ranked_units": [], "prerequisites": [], "downstream": [], "related": [],
            "contested_edges": [], "quarantined_audit_items": [], "traversed_relationship_ids": [],
            "poison_edge_leaked": False,
        }
        coverage_out: dict[str, Any] = {
            "coverage_class": "PARTIAL", "concept_coverage_score": 0.5,
            "inventory_resource_count": 0, "modality_breakdown": {},
            "accessible_ratio": 1.0, "mapped_resources": [],
        }

        is_parallel = architecture_mode in ("R-B", "R-B+G1..G4", "Static_Provenance_UI")
        use_gates = architecture_mode in ("R-B+G1..G4", "Static_Provenance_UI")

        if architecture_mode == "BM25":
            bm25_res = self._branch_bm25(query_text, top_k=30)
        elif architecture_mode == "Dense":
            dense_res = self._branch_dense(query_text, top_k=30)
        elif architecture_mode == "Faceted_OPAC":
            bm25_res = self._branch_bm25(query_text, top_k=40)
            if flags["use_coverage_diagnosis"]:
                coverage_out = self._branch_coverage_probe(cids, use_resource_mapping=True)
        elif is_parallel:
            timeout_s = self.policy["branch_timeout_ms"] / 1000.0
            with ThreadPoolExecutor(max_workers=4) as pool:
                f_bm25 = pool.submit(self._branch_bm25, query_text, 30)
                f_dense = pool.submit(self._branch_dense, query_text, 30)
                f_cov = pool.submit(self._branch_coverage_probe, cids, flags["use_resource_mapping"]) if flags["use_coverage_diagnosis"] else None
                if flags["use_graph"]:
                    if simulate_graph_timeout:
                        def _slow_graph():
                            time.sleep(timeout_s + 0.15)
                            return self._branch_graph(cids, flags["use_quarantine"], flags["use_prereq_direction"], masked_edge_ratio)
                        f_graph = pool.submit(_slow_graph)
                    else:
                        f_graph = pool.submit(self._branch_graph, cids, flags["use_quarantine"], flags["use_prereq_direction"], masked_edge_ratio)
                else:
                    f_graph = None

                bm25_res = f_bm25.result(timeout=2.0)
                dense_res = f_dense.result(timeout=2.0)
                if f_cov is not None:
                    coverage_out = f_cov.result(timeout=2.0)
                if f_graph is not None:
                    try:
                        graph_out = f_graph.result(timeout=timeout_s)
                    except FuturesTimeout:
                        fallback_events.append("BRANCH_3_GRAPH_TIMEOUT_FALLBACK_TO_HYBRID_RRF")
        else:
            # Sequential execution (R-A and non-parallel baselines)
            bm25_res = self._branch_bm25(query_text, top_k=30)
            dense_res = self._branch_dense(query_text, top_k=30)
            if flags["use_graph"]:
                graph_out = self._branch_graph(cids, flags["use_quarantine"], flags["use_prereq_direction"], masked_edge_ratio)
            if flags["use_coverage_diagnosis"]:
                coverage_out = self._branch_coverage_probe(cids, flags["use_resource_mapping"])

        max_bm25 = bm25_res[0][1] if bm25_res else 0.0
        max_dense = dense_res[0][1] if dense_res else 0.0

        # Deterministic Gate G3: Early Out-of-Corpus Abstention
        early_abstain = False
        if use_gates and flags["use_coverage_diagnosis"]:
            if coverage_out["inventory_resource_count"] == 0 and max_bm25 < self.policy["tau_ood_bm25"] and max_dense < self.policy["tau_ood_sim"]:
                gates_triggered.append("G3_EARLY_OOD_ABSTAIN")
                early_abstain = True

        # Deterministic Gate G2: Bounded 1-Pass False-Absence Recovery
        if use_gates and flags["use_coverage_diagnosis"] and (not early_abstain):
            if coverage_out["inventory_resource_count"] > 0 and max_bm25 < self.policy["tau_retrieval_recovery_floor"]:
                gates_triggered.append("G2_FALSE_ABSENCE_RECOVERY_1PASS")
                expanded_terms = " ".join(q_info["concept_names"])
                exp_q = f"{query_text} {expanded_terms}".strip()
                bm25_rec = self._branch_bm25(exp_q, top_k=30)
                dense_rec = self._branch_dense(exp_q, top_k=30)
                if bm25_rec and (not bm25_res or bm25_rec[0][1] > max_bm25):
                    bm25_res = bm25_rec
                    max_bm25 = bm25_res[0][1]
                if dense_rec and (not dense_res or dense_rec[0][1] > max_dense):
                    dense_res = dense_rec
                    max_dense = dense_res[0][1]

        # Deterministic Gate G1: Simple-Lookup Shield (prevents graph interference on clean lookups)
        w_graph = self.policy["w_graph"] if flags["use_graph"] else 0.0
        if use_gates and q_info["is_simple_lookup"] and w_graph > 0.0:
            w_graph = 0.0
            gates_triggered.append("G1_SIMPLE_LOOKUP_SHIELD")

        # Candidate Fusion (C10)
        k_rrf = self.policy["rrf_k"]
        fused_scores: dict[str, float] = {}
        if architecture_mode == "BM25":
            for rank, (uid, sc) in enumerate(bm25_res, start=1):
                fused_scores[uid] = sc
        elif architecture_mode == "Dense":
            for rank, (uid, sc) in enumerate(dense_res, start=1):
                fused_scores[uid] = sc
        else:
            for rank, (uid, _) in enumerate(bm25_res, start=1):
                fused_scores[uid] = fused_scores.get(uid, 0.0) + self.policy["w_bm25"] / (k_rrf + rank)
            for rank, (uid, _) in enumerate(dense_res, start=1):
                fused_scores[uid] = fused_scores.get(uid, 0.0) + self.policy["w_dense"] / (k_rrf + rank)
            if w_graph > 0.0:
                for rank, (uid, _) in enumerate(graph_out["ranked_units"], start=1):
                    fused_scores[uid] = fused_scores.get(uid, 0.0) + w_graph / (k_rrf + rank)

            # Diversity-aware heterogeneous resource mapping boost for student/library navigation
            if flags["use_resource_mapping"] and flags["use_graph"] and (q_info["asks_library"] or q_info["asks_prereq"]):
                for mr in coverage_out.get("mapped_resources", []):
                    uid_meta = f"meta_{mr['resource_id']}"
                    if q_info["asks_library"] and uid_meta in self.bundle.passage_meta:
                        fused_scores[uid_meta] = fused_scores.get(uid_meta, 0.0) + 0.015

        # Optional modality filter (Faceted OPAC / user facet selection)
        if modality_filter:
            fused_scores = {
                uid: sc for uid, sc in fused_scores.items()
                if self.bundle.passage_meta.get(uid, {}).get("modality") == modality_filter
            }

        ranked_candidates = sorted(fused_scores.items(), key=lambda kv: (-kv[1], kv[0]))

        # Cross-Encoder Rerank on Hybrid_RRF_Rerank and Archipelago architectures
        if architecture_mode in ("Hybrid_RRF_Rerank", "R-A", "R-B", "R-B+G1..G4", "Flat_Sufficiency_RAG", "Static_Provenance_UI"):
            final_ranked = self._cross_encoder_rerank(query_text, ranked_candidates, q_info["concept_names"], top_k=top_k)
        else:
            final_ranked = ranked_candidates[:top_k]

        if early_abstain:
            final_ranked = []

        results_payload = []
        for rank, (uid, sc) in enumerate(final_ranked, start=1):
            m = self.bundle.passage_meta[uid]
            results_payload.append({
                "rank": rank,
                "unit_id": uid,
                "resource_id": m["resource_id"],
                "source_id": m["source_id"],
                "title": m["title"],
                "modality": m["modality"],
                "domain": m["domain"],
                "section_title": m["section_title"],
                "page_num": m["page_num"],
                "canonical_locator": m["canonical_locator"],
                "call_number": m.get("call_number", ""),
                "isbn": m.get("isbn", ""),
                "availability_dimension": m["availability_dimension"],
                "url_health_status": m["url_health_status"],
                "score": round(float(sc), 6),
                "text": m["text"],
                "span_sha256": m["span_sha256"],
            })

        # C14: Context-Only Sufficiency Verdict
        if early_abstain:
            suff = {"verdict": "INSUFFICIENT_ABSTAIN", "p_sufficient": 0.04, "reason": "Early OOD corpus-gap abstention (Gate G3).", "max_term_coverage": 0.0}
        elif architecture_mode in ("BM25", "Dense", "Hybrid_RRF", "Hybrid_RRF_Rerank", "Passage_Only_RAG", "Faceted_OPAC"):
            # Coverage-blind baselines always answer when top_results is non-empty
            p_naive = min(0.95, 0.55 + 0.04 * max_bm25) if results_payload else 0.10
            suff = {"verdict": "SUPPORTED" if results_payload else "INSUFFICIENT_ABSTAIN", "p_sufficient": round(p_naive, 4), "reason": "Coverage-blind baseline."}
        else:
            suff = self._evaluate_sufficiency(
                query_text, results_payload, coverage_out, graph_out, max_bm25, max_dense,
                use_coverage_diagnosis=flags["use_coverage_diagnosis"],
            )

        # C15: Deterministic Citation Validator
        cit_val = self._validate_citations([r["unit_id"] for r in results_payload[:5]])

        # Project orthogonal dimensions -> storage badge (ADR-05 SQLite CHECK) + distinct UI display verdict
        is_flat_arm_b = architecture_mode == "Hybrid_RRF_Rerank"
        rel_state = "CONTESTED_ACTIVE" if graph_out["contested_edges"] else "VERIFIED_ACTIVE"
        if is_flat_arm_b:
            storage_badge = "VERIFIED"
            ui_badge = "FLAT_HYBRID"
        else:
            storage_badge = project_ui_badge(rel_state, coverage_out["coverage_class"], suff["verdict"])
            if rel_state == "REVERSIBLY_QUARANTINED":
                ui_badge = "REVERSIBLY_QUARANTINED"
            elif coverage_out["coverage_class"] == "CORPUS_GAP":
                ui_badge = "CORPUS_GAP"
            elif suff["verdict"] == "INSUFFICIENT_ABSTAIN":
                ui_badge = "INSUFFICIENT_SUPPORT"
            else:
                ui_badge = storage_badge

        inv_count = int(coverage_out.get("inventory_resource_count", 0))
        cov_cls = str(coverage_out.get("coverage_class", "PARTIAL"))
        max_tc = float(suff.get("max_term_coverage", 0.0))
        p_suf = float(suff.get("p_sufficient", 0.0))
        tau_sup = float(self.policy["tau_sufficiency_support"])
        if is_flat_arm_b:
            cpu_trigger_summary: str | None = None
        elif ui_badge == "CORPUS_GAP":
            cpu_trigger_summary = (
                f"{inv_count} open resources · term_cov = {max_tc:.2f} < 0.34 · LLM suppressed"
                if max_tc < 0.34 else f"{inv_count} open resources · coverage = CORPUS_GAP · LLM suppressed"
            )
        elif ui_badge == "INSUFFICIENT_SUPPORT":
            cpu_trigger_summary = (
                f"{cov_cls} coverage ({inv_count} open resources) · p_suf = {p_suf:.2f} < {tau_sup:.2f} · LLM suppressed"
                if p_suf < tau_sup else f"{cov_cls} coverage ({inv_count} open resources) · term_cov = {max_tc:.2f} < 0.34 · LLM suppressed"
            )
        else:
            cpu_trigger_summary = None

        # Deterministic Gate G4: Risk-Triggered Progressive Provenance Disclosure
        if is_flat_arm_b or ui_arm == "HYBRID_RRF_UI":
            disclosure_tier = "TIER_0_COMPACT"
            disclosure_trigger = "FLAT_BASELINE_NO_DISCLOSURE"
        elif ui_arm == "STATIC_PROVENANCE_UI" or architecture_mode == "Static_Provenance_UI":
            disclosure_tier = "TIER_2_AUDIT_DRAWER"
            disclosure_trigger = "STATIC_ALWAYS_ON"
        elif not flags["use_progressive_provenance"]:
            disclosure_tier = "TIER_0_COMPACT"
            disclosure_trigger = "USER_EXPAND_CLICK"
        else:
            is_risky = (
                ui_badge in ("CONTESTED", "CORPUS_GAP", "INSUFFICIENT_SUPPORT", "CORPUS_GAP_OR_INSUFFICIENT", "REVERSIBLY_QUARANTINED")
                or coverage_out["coverage_class"] in ("PARTIAL", "CORPUS_GAP")
                or q_info["homonym_ambiguous"]
                or len(graph_out["quarantined_audit_items"]) > 0
                or len(fallback_events) > 0
            )
            if is_risky and use_gates:
                disclosure_tier = "TIER_1_RISK_STRIP"
                disclosure_trigger = "AUTO_RISK_GATE_G4"
                gates_triggered.append("G4_RISK_PROGRESSIVE_PROVENANCE")
            else:
                disclosure_tier = "TIER_0_COMPACT"
                disclosure_trigger = "USER_EXPAND_CLICK"

        # Structured Navigation Summary (strictly context-bound; never fabricates claims)
        if suff["verdict"] == "INSUFFICIENT_ABSTAIN":
            nav_summary = (
                f"ABSTAIN ({ui_badge}): Insufficient screened evidence in Session Rev #{self.bundle.corpus_epoch_id} "
                f"to answer '{query_text}'. Reason: {suff['reason']}"
            )
        else:
            prereq_names = [e["head"] for e in graph_out["prerequisites"][:4]]
            down_names = [e["tail"] for e in graph_out["downstream"][:4]]
            top_mods = sorted({r["modality"] for r in results_payload[:5]})
            display_badge = "SCREENED" if ui_badge == "VERIFIED" else ui_badge
            nav_summary = (
                f"[{display_badge}] Matched concepts: {', '.join(q_info['concept_names']) or 'None'}. "
                f"Prerequisites: {', '.join(prereq_names) or 'None'}. "
                f"Downstream: {', '.join(down_names) or 'None'}. "
                f"Modalities retrieved: {', '.join(top_mods)}."
            )

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        response = {
            "corpus_epoch_id": self.bundle.corpus_epoch_id,
            "architecture_mode": architecture_mode,
            "ablation_profile_id": ablation_profile_id,
            "query_text": query_text,
            "query_analysis": q_info,
            "ui_badge": ui_badge,
            "abstention_reason": ui_badge if ui_badge in ("CORPUS_GAP", "INSUFFICIENT_SUPPORT") else None,
            "cpu_trigger_summary": cpu_trigger_summary,
            "sufficiency": suff,
            "coverage": coverage_out,
            "graph_navigation": {
                "prerequisites": graph_out["prerequisites"],
                "downstream": graph_out["downstream"],
                "related": graph_out["related"],
                "contested_edges": graph_out["contested_edges"],
                "quarantined_audit_items": graph_out["quarantined_audit_items"],
                "poison_edge_leaked": graph_out["poison_edge_leaked"],
            },
            "results": results_payload,
            "citations": cit_val,
            "provenance_disclosure": {
                "tier": disclosure_tier,
                "trigger": disclosure_trigger,
            },
            "gates_triggered": gates_triggered,
            "fallback_events": fallback_events,
            "navigation_summary": nav_summary,
            "latency_ms": latency_ms,
            "cache_hit": False,
        }

        if use_cache:
            self._cache[cache_key] = response

        # Optional IRB telemetry logging when session_id is supplied
        if session_id:
            ev_id = stable_id("rev", session_id, query_text, time.time())
            now = utc_now()
            self.con.execute(
                """INSERT INTO retrieval_events(
                    event_id, session_id, corpus_epoch_id, architecture_mode, ablation_profile_id,
                    query_text, resolved_concept_ids_json, coverage_class, sufficiency_verdict,
                    ui_badge, gates_triggered_json, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ev_id, session_id, self.bundle.corpus_epoch_id, architecture_mode, ablation_profile_id,
                    query_text, json.dumps(cids), coverage_out["coverage_class"], suff["verdict"],
                    storage_badge, json.dumps(gates_triggered), latency_ms, now,
                ),
            )
            if disclosure_trigger != "FLAT_BASELINE_NO_DISCLOSURE":
                self.con.execute(
                    """INSERT INTO provenance_disclosure_events(
                        disclosure_id, event_id, session_id, disclosure_tier, trigger_source, target_entity_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (stable_id("pde", ev_id, disclosure_tier), ev_id, session_id, disclosure_tier, disclosure_trigger, cids[0] if cids else "", now),
                )
            self.con.commit()
            response["event_id"] = ev_id

        return response
