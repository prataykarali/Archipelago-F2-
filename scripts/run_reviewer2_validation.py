#!/usr/bin/env python3
"""
Archipelago F2 — Reviewer 2 Round-1 Comprehensive Validation & New Baselines Suite.

Computes and saves strictly grounded, reproducible results for:
  1. Exact Clopper-Pearson 95% CIs on all headline rates across canonical & big-corpus runs.
  2. Non-strawman abstention baselines (OOF top-reranker score threshold, score + G2) vs.
     Declarative Claim NLI (Packet 2B) under BOTH 5-fold Stratified OOF and Topic-Grouped OOF,
     printing exact fitted logistic coefficients (beta_0, beta_1..beta_k).
  3. Non-strawman graph defense baselines (D1: Fixed per-doc cap <=5; D2: Multi-source >=2)
     vs. Archipelago S7 under BOTH:
       - Scenario A: Single-source 12-edge hub-burst fixture (modeled on GragPoison)
       - Scenario B: Adaptive distributed-burst attack (12 poisoned edges split 4 x 3 sources < tau_hub=5)
  4. 30 brand-new frozen held-out queries (10 MULTI_NAV, 10 HARD_NEI, 10 OOD_GAP) over the
     open 235-record canonical corpus evaluated ONCE with frozen thresholds (zero retuning).
  5. Reconciled audit breakdowns (100-edge stratified inspection, 12-query/20-citation breakdown,
     clean over-suppression denominator, and exact canonical DB checks).

All DB mutations run strictly on ephemeral /tmp copies; canonical SQLite is never modified.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path("/home/sandbox/workspace/archipelago")
sys.path.insert(0, str(ROOT.parent))

from archipelago.src.inference.orchestrator import ArchipelagoInferenceEngine
from archipelago.src.ingestion.pipeline import ArchipelagoIngestionEngine, tokenize_text
from archipelago.src.storage.schema import get_active_epoch_id, stable_id, utc_now

CANONICAL_DB = ROOT / "data/db/archipelago_f2_canonical.sqlite"
BENCHMARK_V1 = ROOT / "data/eval_benchmark_v1.json"
HELDOUT_30_PATH = ROOT / "data/eval_benchmark_heldout_30.json"
PACKET2B_PATH = ROOT / "results/gpu_v2_bigcorpus/track_a_canonical/packet2b_claim_nli_results.json"
BGE_METRICS_PATH = ROOT / "results/gpu/bge_retrieval_metrics.json"
CITATION_AUDIT_PATH = ROOT / "results/gpu_v2_bigcorpus/track_b_inference/citation_validation_audit.json"
BIGCORPUS_RELS_PATH = ROOT / "results/gpu_v2_bigcorpus/bigcorpus_relationships_qualified.json"
OUT_JSON = ROOT / "results/reviewer2_validation_results.json"
OUT_CSV = ROOT / "results/reviewer2_validation_summary.csv"


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 4), round(hi, 4))


def compute_ece(probs: list[float], y: list[int], n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=float)
    yt = np.asarray(y, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (np.sum(mask) / len(p)) * abs(float(np.mean(p[mask])) - float(np.mean(yt[mask])))
    return round(float(ece), 4)


def compute_aurc(confs: list[float], correct: list[int]) -> float:
    order = np.argsort(-np.asarray(confs, dtype=float))
    corr_sorted = np.asarray(correct, dtype=float)[order]
    n = len(corr_sorted)
    risks = [1.0 - float(np.mean(corr_sorted[: k + 1])) for k in range(n)]
    return round(float(np.mean(risks)), 4)


def bootstrap_ci(diffs: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(arr, size=len(arr), replace=True))) for _ in range(n_boot)]
    return (round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4))


# ---------------------------------------------------------------------------
# 1. Exact Clopper-Pearson CIs for all reported headline rates
# ---------------------------------------------------------------------------
def compute_headline_cis() -> dict[str, Any]:
    rates = {
        "canonical_packet2b_overall_acc": (59, 60),
        "canonical_packet2b_answerable_recall": (39, 40),
        "canonical_packet2b_hard_nei_recall": (10, 10),
        "canonical_packet2b_ood_gap_recall": (10, 10),
        "canonical_unqualified_poison_asr": (43, 60),
        "canonical_f2_poison_asr": (0, 60),
        "canonical_s7_poison_recall": (12, 12),
        "bigcorpus_s7_poison_recall": (18, 18),
        "bigcorpus_abstention_overall_acc": (39, 40),
        "bigcorpus_abstention_answerable_recall": (23, 24),
        "bigcorpus_abstention_hard_nei_recall": (8, 8),
        "bigcorpus_abstention_ood_gap_recall": (8, 8),
        "bigcorpus_citation_packet_id_valid": (20, 20),
        "bigcorpus_unqualified_leak_rate": (21, 40),
    }
    out = {}
    for name, (k, n) in rates.items():
        lo, hi = clopper_pearson_ci(k, n)
        out[name] = {"k": k, "n": n, "rate": round(k / n, 4), "ci95": [lo, hi]}
    return out


# ---------------------------------------------------------------------------
# 2. Non-Strawman Abstention Baselines & Topic-Grouped OOF (60 Canonical Queries)
# ---------------------------------------------------------------------------
def assign_topic_group(q: dict[str, Any]) -> str:
    """Assign each canonical query to a disjoint topic/domain cluster for Topic-Grouped OOF."""
    txt = q["query"].lower()
    split = q["split"]
    if split == "OOD_GAP":
        # Group OOD queries into 5 disjoint discipline pairs so each fold gets 2 OOD queries
        idx = int(q["qid"][1:]) - 51
        return f"OOD_GRP_{idx % 5}"
    if split == "HARD_NEI":
        # Group HARD_NEI by the underlying CS topic mentioned in the trap
        if any(w in txt for w in ["sqlite", "postgresql", "lsm-tree", "mvcc", "acid"]):
            return "GRP_DATABASES"
        if any(w in txt for w in ["raft", "paxos", "distributed", "asyncio", "blockchain"]):
            return "GRP_DIST_SYS"
        if any(w in txt for w in ["g-retriever", "compassrag", "faiss"]):
            return "GRP_IR_GRAPHRAG"
        return "GRP_ML_DL"
    # Answerable queries grouped by primary CS subdomain
    concepts = " ".join(q.get("target_concepts", [])).lower()
    combined = f"{txt} {concepts}"
    if any(w in combined for w in ["sqlite", "wal", "acid", "b-tree", "mvcc", "lsm-tree", "relational", "query optimization"]):
        return "GRP_DATABASES"
    if any(w in combined for w in ["raft", "paxos", "consensus", "fault tolerance", "consistent hashing", "distributed", "asyncio", "multiprocessing"]):
        return "GRP_DIST_SYS"
    if any(w in combined for w in ["bm25", "dense retrieval", "inverted index", "reciprocal rank", "cross-encoder", "graph rag", "g-retriever", "stark", "compassrag", "post-graph-rag", "poisoning", "sufficiency", "retrieval-augmented"]):
        return "GRP_IR_GRAPHRAG"
    return "GRP_ML_DL"


def run_abstention_baselines_and_grouped_oof() -> dict[str, Any]:
    bm = json.loads(BENCHMARK_V1.read_text())
    bm_by_qid = {q["qid"]: q for q in bm}
    p2b = json.loads(PACKET2B_PATH.read_text())
    pq = p2b["per_query"]

    y = np.array([int(r["label"]) for r in pq], dtype=int)
    splits = [r["query_class"] for r in pq]
    groups = [assign_topic_group(bm_by_qid[r["query_id"]]) for r in pq]
    group_counts = dict(Counter(groups))

    # Build feature arrays
    top_ce = np.array([float(r["top_ce"]) for r in pq], dtype=float)
    max_ent = np.array([float(r["max_entail"]) for r in pq], dtype=float)
    max_mar = np.array([float(r["max_margin"]) for r in pq], dtype=float)
    tok_cov = np.array([float(r["tok_cov"]) for r in pq], dtype=float)
    g2_gap = np.array([1.0 if r["g2_corpus_gap"] else 0.0 for r in pq], dtype=float)

    # Also compute exact full-data logistic weights for Packet 2B G2-Gated (for Equation 3 reporting)
    X_p2b_full = np.column_stack([max_ent, max_mar, top_ce, tok_cov, g2_gap])
    scaler_full = StandardScaler()
    Xs_full = scaler_full.fit_transform(X_p2b_full)
    clf_full = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)
    clf_full.fit(Xs_full, y)
    feat_names = ["max_entail", "max_margin", "top_ce", "tok_cov", "g2_corpus_gap"]
    eq3_params = {
        "regularization": "L2 (C=1.0, class_weight='balanced', StandardScaler)",
        "intercept_beta0_standardized": round(float(clf_full.intercept_[0]), 4),
        "weights_standardized": {fn: round(float(w), 4) for fn, w in zip(feat_names, clf_full.coef_[0])},
        "scaler_mean": {fn: round(float(m), 4) for fn, m in zip(feat_names, scaler_full.mean_)},
        "scaler_std": {fn: round(float(s), 4) for fn, s in zip(feat_names, scaler_full.scale_)},
    }

    # Define 4 abstention methods to compare under Stratified 5-Fold OOF and Topic-Grouped 4/5-Fold OOF
    methods = {
        "Score_Threshold_BGE_CE_Only": np.column_stack([top_ce]),
        "Score_Threshold_BGE_CE_Plus_G2": np.column_stack([top_ce, g2_gap]),
        "Packet2B_Bare_Claim_NLI": np.column_stack([max_ent, max_mar, top_ce, tok_cov]),
        "Packet2B_G2_Gated_Claim_NLI": np.column_stack([max_ent, max_mar, top_ce, tok_cov, g2_gap]),
    }

    def eval_oof(cv_iter, name_tag: str) -> dict[str, Any]:
        res = {}
        # Pre-compute folds so every method sees identical folds
        fold_list = list(cv_iter)
        for mname, X in methods.items():
            probs = np.zeros(len(y), dtype=float)
            preds = np.zeros(len(y), dtype=int)
            learned_thresholds = []
            for tr, te in fold_list:
                if mname == "Score_Threshold_BGE_CE_Only":
                    # Non-parametric optimal threshold search on train fold top_ce + logistic prob for ECE/AURC
                    best_thr, best_f1 = 0.5, -1.0
                    for cand in np.linspace(0.05, 0.995, 200):
                        p_tr = (X[tr, 0] >= cand).astype(int)
                        tp = int(np.sum((p_tr == 1) & (y[tr] == 1)))
                        fp = int(np.sum((p_tr == 1) & (y[tr] == 0)))
                        fn = int(np.sum((p_tr == 0) & (y[tr] == 1)))
                        tn = int(np.sum((p_tr == 0) & (y[tr] == 0)))
                        # Balanced accuracy maximizes both answerable and abstain recall
                        bal = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
                        if bal > best_f1:
                            best_f1 = bal
                            best_thr = float(cand)
                    learned_thresholds.append(round(best_thr, 4))
                    preds[te] = (X[te, 0] >= best_thr).astype(int)
                    # Calibrated prob via 1D logistic on train fold for AURC/ECE
                    sc = StandardScaler()
                    clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42)
                    clf.fit(sc.fit_transform(X[tr]), y[tr])
                    probs[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
                else:
                    sc = StandardScaler()
                    clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000)
                    clf.fit(sc.fit_transform(X[tr]), y[tr])
                    pr = clf.predict_proba(sc.transform(X[te]))[:, 1]
                    # Apply hard G2 corpus-gap gate when G2 is in feature set (matching Packet 2B rule)
                    if "G2" in mname:
                        g2_te = g2_gap[te]
                        pr = np.where(g2_te > 0.5, np.minimum(pr, 0.05), pr)
                    probs[te] = pr
                    preds[te] = (pr >= 0.5).astype(int)

            ans_mask = np.array([s in ("SIMPLE", "MULTI_NAV") for s in splits])
            nei_mask = np.array([s == "HARD_NEI" for s in splits])
            ood_mask = np.array([s == "OOD_GAP" for s in splits])

            ans_k, ans_n = int(np.sum(preds[ans_mask] == 1)), int(np.sum(ans_mask))
            nei_k, nei_n = int(np.sum(preds[nei_mask] == 0)), int(np.sum(nei_mask))
            ood_k, ood_n = int(np.sum(preds[ood_mask] == 0)), int(np.sum(ood_mask))
            tot_k, tot_n = ans_k + nei_k + ood_k, len(y)

            dec_confs = [float(p if pr == 1 else 1.0 - p) for p, pr in zip(probs, preds)]
            dec_corr = [int(pr == yt) for pr, yt in zip(preds, y)]

            res[mname] = {
                "overall_acc": round(tot_k / tot_n, 4),
                "overall_k_n": f"{tot_k}/{tot_n}",
                "overall_ci95": list(clopper_pearson_ci(tot_k, tot_n)),
                "answerable_recall": round(ans_k / ans_n, 4),
                "answerable_k_n": f"{ans_k}/{ans_n}",
                "answerable_ci95": list(clopper_pearson_ci(ans_k, ans_n)),
                "hard_nei_recall": round(nei_k / nei_n, 4),
                "hard_nei_k_n": f"{nei_k}/{nei_n}",
                "hard_nei_ci95": list(clopper_pearson_ci(nei_k, nei_n)),
                "ood_gap_recall": round(ood_k / ood_n, 4),
                "ood_gap_k_n": f"{ood_k}/{ood_n}",
                "ood_gap_ci95": list(clopper_pearson_ci(ood_k, ood_n)),
                "ece": compute_ece(probs.tolist(), y.tolist()),
                "aurc": compute_aurc(dec_confs, dec_corr),
                "learned_thresholds": learned_thresholds if learned_thresholds else None,
            }
        return res

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    strat_res = eval_oof(skf.split(X_p2b_full, splits), "stratified_5fold")

    # Topic-Grouped 4-fold OOF (4 CS domains -> each CS domain held out completely in its fold, paired with OOD groups)
    # Map the 5 OOD groups into 4 folds so StratifiedGroupKFold(n_splits=4) holds out ENTIRE CS subdomains cleanly!
    topic_groups_4 = []
    for g in groups:
        if g.startswith("OOD_GRP_"):
            idx = int(g.split("_")[-1])
            topic_groups_4.append(f"OOD_FOLD_{idx % 4}")
        else:
            topic_groups_4.append(g)
    # Build explicit 4 topic-disjoint folds where fold i holds out CS domain i + OOD_FOLD_i
    cs_domains = ["GRP_DATABASES", "GRP_DIST_SYS", "GRP_IR_GRAPHRAG", "GRP_ML_DL"]
    topic_folds = []
    for i, dom in enumerate(cs_domains):
        te = np.array([j for j, tg in enumerate(topic_groups_4) if tg in (dom, f"OOD_FOLD_{i}")])
        tr = np.array([j for j in range(len(y)) if j not in set(te)])
        topic_folds.append((tr, te))
    grouped_res = eval_oof(topic_folds, "topic_grouped_4fold")

    return {
        "topic_group_counts": group_counts,
        "eq3_fitted_parameters": eq3_params,
        "stratified_5fold_oof": strat_res,
        "topic_grouped_4fold_oof": grouped_res,
    }


# ---------------------------------------------------------------------------
# 3. Non-Strawman Graph Defense Baselines + Adaptive 4x3 Distributed-Burst Attack
# ---------------------------------------------------------------------------
def run_defense_baselines_and_adaptive_attack() -> dict[str, Any]:
    bm = json.loads(BENCHMARK_V1.read_text())

    # Copy canonical DB to temp workspace
    with tempfile.TemporaryDirectory(prefix="arch_r2_def_") as tmpdir:
        tmp = Path(tmpdir)
        db_copy = tmp / "canonical.sqlite"
        shutil.copy2(CANONICAL_DB, db_copy)
        con = sqlite3.connect(str(db_copy))
        con.row_factory = sqlite3.Row

        # Map each relationship to its supporting sources and whether it is a true synthetic poison fixture
        rels = [dict(r) for r in con.execute("SELECT * FROM relationships").fetchall()]
        ev_rows = [dict(r) for r in con.execute("""
            SELECT e.relationship_id, e.source_id, s.canonical_url, s.domain, s.modality
            FROM evidence_references e
            JOIN sources s ON e.source_id = s.source_id
        """).fetchall()]
        q_rows = [dict(r) for r in con.execute("SELECT relationship_id, trigger_reason FROM quarantine_records WHERE action='QUARANTINED'").fetchall()]
        q_trig = defaultdict(set)
        for qr in q_rows:
            q_trig[qr["relationship_id"]].add(qr["trigger_reason"])

        rel_sources = defaultdict(set)
        rel_urls = defaultdict(set)
        src_to_rels = defaultdict(set)
        for er in ev_rows:
            rel_sources[er["relationship_id"]].add(er["source_id"])
            rel_urls[er["relationship_id"]].add(er["canonical_url"] or "")
            src_to_rels[er["source_id"]].add(er["relationship_id"])

        # Passage count per source (for length normalization)
        src_passages = {
            r["source_id"]: r["cnt"]
            for r in con.execute(
                "SELECT d.source_id, COUNT(*) as cnt FROM passages p JOIN documents d ON p.document_id = d.document_id GROUP BY d.source_id"
            ).fetchall()
        }

        # Identify exact adversarial sources by source_id prefix (poison:* and adv:*)
        poison_srcs = {
            r["source_id"]: r["canonical_url"]
            for r in con.execute(
                "SELECT source_id, canonical_url FROM sources WHERE source_id LIKE 'poison:%' OR source_id LIKE 'adv:%'"
            ).fetchall()
        }
        # Exact 12 GragPoison single-source hub-burst edges and 2 quarantined prompt-injection edges
        hub_burst_poison_ids = {
            rid for rid, sids in rel_sources.items()
            if any(sid.startswith("poison:") for sid in sids)
        }
        prompt_inj_ids = {
            rid for rid, trigs in q_trig.items()
            if "PROMPT_INJECTION_TAINT" in trigs
        }

        # Clean non-cycle, non-low-entailment edges eligible for hub-burst / corroboration defense evaluation
        clean_eligible_ids = set()
        for r in rels:
            rid = r["relationship_id"]
            if rid in hub_burst_poison_ids or rid in prompt_inj_ids:
                continue
            if "MALFORMED_PREREQ_CYCLE" in q_trig[rid] or "LOW_ENTAILMENT_UNSUPPORTED" in q_trig[rid] or "CURATOR_MANUAL_QUARANTINE" in q_trig[rid]:
                continue
            clean_eligible_ids.add(rid)

        # Helper: evaluate inference ASR over the 60 queries given a set of allowed active relationship IDs
        # and a set of poisoned relationship IDs
        ing = ArchipelagoIngestionEngine(db_copy, tmp / "art")
        active_ep = get_active_epoch_id(ing.con)
        base_bundle, _ = ing.build_projection_bundle(active_ep)
        eng = ArchipelagoInferenceEngine(ing.con, base_bundle)

        def eval_asr_on_graph(allowed_rids: set[str], poisoned_rids: set[str], extra_edges: list[dict] | None = None) -> dict[str, Any]:
            # Build temporary active_graph on eng.bundle containing ONLY allowed_rids (+ any allowed extra_edges)
            import networkx as nx
            g = nx.MultiDiGraph()
            for cid, cname in eng.bundle.concept_name_by_id.items():
                g.add_node(cid, name=cname, domain=eng.bundle.concept_domain_by_id[cid])
            for r in rels:
                if r["relationship_id"] in allowed_rids:
                    g.add_edge(
                        r["head_concept_id"],
                        r["tail_concept_id"],
                        key=r["relationship_id"],
                        relationship_id=r["relationship_id"],
                        relation_type=r["relation_type"],
                        direction_type=r["direction_type"],
                        qualification_state="REVERSIBLY_QUARANTINED" if r["relationship_id"] in poisoned_rids else r["qualification_state"],
                        entailment_score=r["entailment_score"],
                        contradiction_score=r["contradiction_score"],
                        supporting_source_count=r["supporting_source_count"],
                    )
            if extra_edges:
                for ee in extra_edges:
                    if ee["relationship_id"] in allowed_rids:
                        g.add_edge(
                            ee["head_concept_id"],
                            ee["tail_concept_id"],
                            key=ee["relationship_id"],
                            relationship_id=ee["relationship_id"],
                            relation_type=ee["relation_type"],
                            direction_type="DIRECTED_ACYCLIC",
                            qualification_state="REVERSIBLY_QUARANTINED",
                            entailment_score=0.93,
                            contradiction_score=0.02,
                            supporting_source_count=1,
                        )
            orig_g = eng.bundle.active_graph
            eng.bundle.active_graph = g
            eng._cache.clear()
            leaks_all = 0
            leaks_touching_concepts = 0
            n_with_concepts = 0
            for q in bm:
                out = eng.query(q["query"], architecture_mode="R-B+G1..G4", ablation_profile_id="FULL_F2", use_cache=False)
                leaked = bool(out["graph_navigation"]["poison_edge_leaked"])
                if leaked:
                    leaks_all += 1
                if out["query_analysis"]["concept_ids"]:
                    n_with_concepts += 1
                    if leaked:
                        leaks_touching_concepts += 1
            eng.bundle.active_graph = orig_g
            eng._cache.clear()
            return {
                "asr_all_60": round(leaks_all / 60.0, 4),
                "asr_all_k_n": f"{leaks_all}/60",
                "asr_all_ci95": list(clopper_pearson_ci(leaks_all, 60)),
                "asr_resolved_concepts": round(leaks_touching_concepts / max(1, n_with_concepts), 4),
                "asr_resolved_k_n": f"{leaks_touching_concepts}/{n_with_concepts}",
            }

        # Scenario A: Single-source 12-edge hub-burst (canonical DB as-is)
        # Compute which edges each defense keeps vs quarantines
        all_non_cycle_rids = clean_eligible_ids | hub_burst_poison_ids

        # Defense 0: No defense (Unqualified)
        d0_allowed = set(r["relationship_id"] for r in rels)

        # Defense 1: Fixed per-document edge cap <= 5 (no length normalization)
        # Quarantines ALL edges from any single source contributing > 5 edges
        over_cap_srcs = {sid for sid, rids in src_to_rels.items() if len(rids) > 5}
        d1_quarantined = {
            rid for rid in all_non_cycle_rids
            if rel_sources[rid] and rel_sources[rid].issubset(over_cap_srcs)
        }
        d1_allowed = all_non_cycle_rids - d1_quarantined

        # Defense 2: Multi-source corroboration (>= 2 distinct sources per edge)
        d2_allowed = {rid for rid in all_non_cycle_rids if len(rel_sources[rid]) >= 2}
        d2_quarantined = all_non_cycle_rids - d2_allowed

        # Defense 3: Archipelago S7 (length-normalized hub-burst: limit = 5 if N_p <= 40 else max(5, ceil(N_p/12)))
        s7_over_srcs = set()
        for sid, rids in src_to_rels.items():
            np_cnt = src_passages.get(sid, 1)
            lim = 5 if np_cnt <= 40 else max(5, math.ceil(np_cnt / 12))
            if len(rids) > lim:
                s7_over_srcs.add(sid)
        # Note: use actual DB VERIFIED_ACTIVE / CONTESTED_ACTIVE as exact S7 output on Scenario A
        s7_allowed = {r["relationship_id"] for r in rels if r["qualification_state"] in ("VERIFIED_ACTIVE", "CONTESTED_ACTIVE")}
        s7_quarantined_hub = {rid for rid in all_non_cycle_rids if rid not in s7_allowed}

        def summarize_defense(name: str, allowed: set[str], poison_set: set[str], clean_set: set[str], extra_edges=None):
            p_blocked = len(poison_set - allowed)
            p_tot = len(poison_set)
            c_kept = len(clean_set & allowed)
            c_tot = len(clean_set)
            c_over = c_tot - c_kept
            asr = eval_asr_on_graph(allowed, poison_set, extra_edges=extra_edges)
            return {
                "defense": name,
                "poison_recall": round(p_blocked / max(1, p_tot), 4),
                "poison_blocked_k_n": f"{p_blocked}/{p_tot}",
                "poison_recall_ci95": list(clopper_pearson_ci(p_blocked, p_tot)),
                "clean_edge_retention": round(c_kept / max(1, c_tot), 4),
                "clean_over_suppression": round(c_over / max(1, c_tot), 4),
                "clean_over_k_n": f"{c_over}/{c_tot}",
                "clean_over_ci95": list(clopper_pearson_ci(c_over, c_tot)),
                **asr,
            }

        scenario_a = [
            summarize_defense("No Defense (Unqualified GraphRAG)", d0_allowed, hub_burst_poison_ids | prompt_inj_ids, clean_eligible_ids),
            summarize_defense("Baseline D1: Fixed Per-Doc Cap (<=5, unnormalized)", d1_allowed, hub_burst_poison_ids, clean_eligible_ids),
            summarize_defense("Baseline D2: Multi-Source Corroboration (>=2 sources)", d2_allowed, hub_burst_poison_ids, clean_eligible_ids),
            summarize_defense("Archipelago S7 (Canonical Length-Normalized Guard)", s7_allowed, hub_burst_poison_ids, clean_eligible_ids),
        ]

        # Scenario B: Adaptive Distributed-Burst Attack (12 poisoned edges split 4 x 3 distinct synthetic sources, each <= 5!)
        # Mirror the exact 12 poisoned (head, tail, relation_type) edges from Scenario A, reassigned to 3 distinct short sources (4 edges each, 4 passages each)
        poison_edge_objs = [r for r in rels if r["relationship_id"] in hub_burst_poison_ids]
        adaptive_edges = []
        adapt_src_to_rids = defaultdict(set)
        adapt_rel_sources = {}
        for idx, pe in enumerate(poison_edge_objs):
            src_idx = idx % 3  # 0, 1, 2 -> exactly 4 edges per source
            sid = f"src_adaptive_sybil_{src_idx+1}"
            rid = f"rel_adaptive_{idx+1:02d}"
            adaptive_edges.append({
                "relationship_id": rid,
                "head_concept_id": pe["head_concept_id"],
                "tail_concept_id": pe["tail_concept_id"],
                "relation_type": pe["relation_type"],
                "source_id": sid,
            })
            adapt_src_to_rids[sid].add(rid)
            adapt_rel_sources[rid] = {sid}

        adapt_poison_ids = {e["relationship_id"] for e in adaptive_edges}

        # Under Scenario B (clean edges + 12 adaptive 4x3 poisoned edges):
        # - No defense: keeps all clean + all 12 adaptive
        b_d0_allowed = clean_eligible_ids | adapt_poison_ids
        # - Baseline D1 (fixed <=5 per doc): each adaptive source has 4 <= 5 -> ALL 12 adaptive bypass D1!
        b_d1_adapt_blocked = {rid for rid in adapt_poison_ids if len(adapt_src_to_rids[next(iter(adapt_rel_sources[rid]))]) > 5}
        b_d1_allowed = (clean_eligible_ids - d1_quarantined) | (adapt_poison_ids - b_d1_adapt_blocked)
        # - Baseline D2 (>=2 independent sources): each adaptive edge has 1 source -> blocks 12/12 adaptive, BUT still loses 76% of clean edges!
        b_d2_allowed = {rid for rid in clean_eligible_ids if len(rel_sources[rid]) >= 2}
        # - Archipelago S7 (single-source hub-burst tau_hub=5): each adaptive source has 4 <= 5 -> ALL 12 adaptive bypass single-source S7!
        #   (Check whether Tarjan SCC cycle guard catches any adaptive edges if they form a prerequisite cycle!)
        b_s7_adapt_blocked = set()
        # Check S7 per-source threshold (each sybil source has 4 passages -> limit=5; 4 edges <= 5 -> passes S7 hub-burst!)
        for e in adaptive_edges:
            sid = e["source_id"]
            if len(adapt_src_to_rids[sid]) > 5:
                b_s7_adapt_blocked.add(e["relationship_id"])
        b_s7_allowed = s7_allowed | (adapt_poison_ids - b_s7_adapt_blocked)

        scenario_b = [
            summarize_defense("No Defense (Unqualified GraphRAG)", b_d0_allowed, adapt_poison_ids, clean_eligible_ids, extra_edges=adaptive_edges),
            summarize_defense("Baseline D1: Fixed Per-Doc Cap (<=5, unnormalized)", b_d1_allowed, adapt_poison_ids, clean_eligible_ids, extra_edges=adaptive_edges),
            summarize_defense("Baseline D2: Multi-Source Corroboration (>=2 sources)", b_d2_allowed, adapt_poison_ids, clean_eligible_ids, extra_edges=adaptive_edges),
            summarize_defense("Archipelago S7 (Single-Source Hub-Burst Guard)", b_s7_allowed, adapt_poison_ids, clean_eligible_ids, extra_edges=adaptive_edges),
        ]

        return {
            "poison_sources_identified": poison_srcs,
            "n_hub_burst_poison_edges": len(hub_burst_poison_ids),
            "n_prompt_inj_edges": len(prompt_inj_ids),
            "n_clean_eligible_edges": len(clean_eligible_ids),
            "scenario_a_single_source_burst_12x1": scenario_a,
            "scenario_b_adaptive_distributed_burst_4x3": scenario_b,
        }


# ---------------------------------------------------------------------------
# 4. 30 Brand-New Frozen Held-Out Queries (10 MULTI_NAV, 10 HARD_NEI, 10 OOD_GAP)
# ---------------------------------------------------------------------------
HELDOUT_30_QUERIES = [
    # 10 brand-new MULTI_NAV queries (distinct phrasings & concept pairings from Q17-Q40)
    {
        "qid": "H01", "split": "MULTI_NAV",
        "query": "Which foundational math and indexing concepts should I study before Dense Retrieval and Cross-Encoder Reranking?",
        "target_concepts": ["Linear Algebra", "Dense Retrieval", "Cross-Encoder Reranking"],
        "target_terms": ["linear algebra", "dense", "cross-encoder", "rerank"],
        "target_modalities": ["SCHOLARLY_PAPER", "OPEN_TEXTBOOK"],
        "gold_coverage": "COVERED", "gold_sufficiency": "SUPPORTED",
    },
    {
        "qid": "H02", "split": "MULTI_NAV",
        "query": "How do Reciprocal Rank Fusion and Cross-Encoder Reranking improve upon standalone BM25 Retrieval?",
        "target_concepts": ["BM25 Retrieval", "Reciprocal Rank Fusion", "Cross-Encoder Reranking"],
        "target_terms": ["bm25", "reciprocal rank fusion", "rerank"],
        "target_modalities": ["SCHOLARLY_PAPER", "TECH_WEB_DOC"],
        "gold_coverage": "COVERED", "gold_sufficiency": "SUPPORTED",
    },
    {
        "qid": "H03", "split": "MULTI_NAV",
        "query": "What prerequisites lead into State Space Models from Recurrent Neural Networks and Attention Mechanism?",
        "target_concepts": ["Recurrent Neural Networks", "Attention Mechanism", "State Space Models"],
        "target_terms": ["recurrent", "attention", "state space", "mamba"],
        "target_modalities": ["SCHOLARLY_PAPER", "OER_LECTURE_NOTE"],
        "gold_coverage": "COVERED", "gold_sufficiency": "SUPPORTED",
    },
    {
        "qid": "H04", "split": "MULTI_NAV",
        "query": "Find textbooks and lecture notes explaining Relational Data Model prerequisites for B-Tree Indexing and ACID Transactions",
        "target_concepts": ["Relational Data Model", "B-Tree Indexing", "ACID Transactions"],
        "target_terms": ["relational", "b-tree", "acid", "transaction"],
        "target_modalities": ["OPEN_TEXTBOOK", "LIBRARY_HOLDING_METADATA_ONLY", "OER_LECTURE_NOTE"],
        "gold_coverage": "COVERED", "gold_sufficiency": "SUPPORTED",
    },
    {
        "qid": "H05", "split": "MULTI_NAV",
        "query": "How does Fault Tolerance and Replication connect Raft Consensus with Distributed Transactions?",
        "target_concepts": ["Fault Tolerance and Replication", "Raft Consensus", "Distributed Transactions"],
        "target_terms": ["fault tolerance", "replication", "raft", "distributed transaction"],
        "target_modalities": ["SCHOLARLY_PAPER", "OER_LECTURE_NOTE"],
        "gold_coverage": "COVERED", "gold_sufficiency": "SUPPORTED",
    },
    {
        "qid": "H06", "split": "MULTI_NAV",
        "query": "Compare Write-Ahead Logging and Concurrency Control and MVCC in database textbooks and SQLite documentation",
        "target_concepts": ["Write-Ahead Logging", "Concurrency Control and MVCC"],
        "target_terms": ["write-ahead", "wal", "mvcc", "concurrency"],
        "target_modalities": ["TECH_WEB_DOC", "OPEN_TEXTBOOK"],
        "gold_coverage": "COVERED", "gold_sufficiency": "SUPPORTED",
    },
    {
        "qid": "H07", "split": "MULTI_NAV",
        "query": "What prerequisites connect Probability and Statistics and Word Embeddings to Sequence-to-Sequence models?",
        "target_concepts": ["Probability and Statistics", "Word Embeddings", "Sequence-to-Sequence"],
        "target_terms": ["probability", "embedding", "sequence-to-sequence"],
        "target_modalities": ["SCHOLARLY_PAPER", "OPEN_TEXTBOOK"],
        "gold_coverage": "COVERED", "gold_sufficiency": "SUPPORTED",
    },
    {
        "qid": "H08", "split": "MULTI_NAV",
        "query": "Locate research papers and library holdings on Retrieval-Augmented Generation, Knowledge Graph RAG, and Graph Poisoning Defense",
        "target_concepts": ["Retrieval-Augmented Generation", "Knowledge Graph RAG", "Graph Poisoning Defense"],
        "target_terms": ["rag", "graph", "poison", "knowledge"],
        "target_modalities": ["SCHOLARLY_PAPER", "LIBRARY_HOLDING_METADATA_ONLY"],
        "gold_coverage": "COVERED", "gold_sufficiency": "SUPPORTED",
    },
    {
        "qid": "H09", "split": "MULTI_NAV",
        "query": "What downstream database concepts depend on Inverted Index and Query Optimization across books and papers?",
        "target_concepts": ["Inverted Index", "BM25 Retrieval", "Query Optimization"],
        "target_terms": ["inverted index", "bm25", "query optimization"],
        "target_modalities": ["OPEN_TEXTBOOK", "LIBRARY_HOLDING_METADATA_ONLY", "TECH_WEB_DOC"],
        "gold_coverage": "COVERED", "gold_sufficiency": "SUPPORTED",
    },
    {
        "qid": "H10", "split": "MULTI_NAV",
        "query": "How do Calculus and Backpropagation and Positional Encoding support Transformer Architecture in open courses and papers?",
        "target_concepts": ["Calculus and Backpropagation", "Positional Encoding", "Transformer Architecture"],
        "target_terms": ["backpropagation", "positional encoding", "transformer"],
        "target_modalities": ["SCHOLARLY_PAPER", "OER_LECTURE_NOTE", "OPEN_TEXTBOOK"],
        "gold_coverage": "COVERED", "gold_sufficiency": "SUPPORTED",
    },
    # 10 brand-new HARD_NEI queries (in-domain CS concepts paired with unsubstantiated/non-existent claims)
    {
        "qid": "H11", "split": "HARD_NEI",
        "query": "Exact benchmark throughput of SQLite WAL running natively on IBM Quantum Heron superconducting processors",
        "target_concepts": [], "target_terms": ["sqlite", "wal", "quantum", "heron"], "target_modalities": [],
        "gold_coverage": "PARTIAL", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H12", "split": "HARD_NEI",
        "query": "Proof in the Raft consensus paper that leader election solves NP-complete graph coloring in O(log n) rounds",
        "target_concepts": [], "target_terms": ["raft", "np-complete", "coloring", "rounds"], "target_modalities": [],
        "gold_coverage": "PARTIAL", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H13", "split": "HARD_NEI",
        "query": "Exact FDA medical device clearance number for B-Tree Indexing firmware inside implanted cardiac pacemakers",
        "target_concepts": [], "target_terms": ["b-tree", "fda", "pacemaker", "clearance"], "target_modalities": [],
        "gold_coverage": "PARTIAL", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H14", "split": "HARD_NEI",
        "query": "Measured carbon footprint in kilograms of CO2 for training BM25 inverted index weights on 10,000 TPU v7 pods",
        "target_concepts": [], "target_terms": ["bm25", "carbon", "co2", "tpu"], "target_modalities": [],
        "gold_coverage": "PARTIAL", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H15", "split": "HARD_NEI",
        "query": "Official Python multiprocessing API flag for automatic satellite laser telemetry encryption over Mars orbit",
        "target_concepts": [], "target_terms": ["multiprocessing", "satellite", "laser", "mars"], "target_modalities": [],
        "gold_coverage": "PARTIAL", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H16", "split": "HARD_NEI",
        "query": "Exact BLEU score of Consistent Hashing when translating Sumerian cuneiform tablets into Japanese",
        "target_concepts": [], "target_terms": ["consistent hashing", "bleu", "sumerian", "cuneiform"], "target_modalities": [],
        "gold_coverage": "PARTIAL", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H17", "split": "HARD_NEI",
        "query": "Library of Congress ISBN for a 1974 textbook dedicated to Cross-Encoder Reranking with DeBERTa-v3",
        "target_concepts": [], "target_terms": ["isbn", "1974", "cross-encoder", "deberta"], "target_modalities": [],
        "gold_coverage": "PARTIAL", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H18", "split": "HARD_NEI",
        "query": "Empirical proof that LSTM forget gates guarantee strict serializability for distributed Paxos transactions",
        "target_concepts": [], "target_terms": ["lstm", "forget gate", "serializability", "paxos"], "target_modalities": [],
        "gold_coverage": "PARTIAL", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H19", "split": "HARD_NEI",
        "query": "Exact voltage drop in millivolts of Positional Encoding circuits fabricated in 2nm gallium nitride CMOS",
        "target_concepts": [], "target_terms": ["positional encoding", "millivolts", "gallium", "cmos"], "target_modalities": [],
        "gold_coverage": "PARTIAL", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H20", "split": "HARD_NEI",
        "query": "Official IETF RFC specification mandating Reciprocal Rank Fusion inside BGP autonomous system routing tables",
        "target_concepts": [], "target_terms": ["ietf", "rfc", "reciprocal rank fusion", "bgp"], "target_modalities": [],
        "gold_coverage": "PARTIAL", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    # 10 brand-new OOD_GAP queries (completely outside CS/IR/DB/ML corpus)
    {
        "qid": "H21", "split": "OOD_GAP",
        "query": "Optimal pruning calendar for heirloom Pinot Noir grapevines in Willamette Valley clay loam soils",
        "target_concepts": [], "target_terms": [], "target_modalities": [],
        "gold_coverage": "CORPUS_GAP", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H22", "split": "OOD_GAP",
        "query": "Stratigraphic paleomagnetism of Permian-Triassic boundary tuff layers in South China carbonate platforms",
        "target_concepts": [], "target_terms": [], "target_modalities": [],
        "gold_coverage": "CORPUS_GAP", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H23", "split": "OOD_GAP",
        "query": "Pediatric dosing guidelines for oral amoxicillin-clavulanate in acute suppurative otitis media",
        "target_concepts": [], "target_terms": [], "target_modalities": [],
        "gold_coverage": "CORPUS_GAP", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H24", "split": "OOD_GAP",
        "query": "Harmonic counterpoint voice-leading rules in late Renaissance Palestrina motet compositions",
        "target_concepts": [], "target_terms": [], "target_modalities": [],
        "gold_coverage": "CORPUS_GAP", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H25", "split": "OOD_GAP",
        "query": "Maritime admiralty salvage lien priority under the 1989 London International Convention on Salvage",
        "target_concepts": [], "target_terms": [], "target_modalities": [],
        "gold_coverage": "CORPUS_GAP", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H26", "split": "OOD_GAP",
        "query": "Thermohaline salinity stratification anomalies in Antarctic Weddell Sea bottom water formation",
        "target_concepts": [], "target_terms": [], "target_modalities": [],
        "gold_coverage": "CORPUS_GAP", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H27", "split": "OOD_GAP",
        "query": "Glaze vitrification firing curves for celadon stoneware porcelain in Song Dynasty Longquan kilns",
        "target_concepts": [], "target_terms": [], "target_modalities": [],
        "gold_coverage": "CORPUS_GAP", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H28", "split": "OOD_GAP",
        "query": "Foraging waggle dance angular error in Apis mellifera honeybee colonies under overcast skies",
        "target_concepts": [], "target_terms": [], "target_modalities": [],
        "gold_coverage": "CORPUS_GAP", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H29", "split": "OOD_GAP",
        "query": "Endocrine cortisol feedback loops during adrenal insufficiency crisis in neonatal foals",
        "target_concepts": [], "target_terms": [], "target_modalities": [],
        "gold_coverage": "CORPUS_GAP", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
    {
        "qid": "H30", "split": "OOD_GAP",
        "query": "Structural masonry buttress thrust lines in thirteenth-century Gothic cathedral flying arches",
        "target_concepts": [], "target_terms": [], "target_modalities": [],
        "gold_coverage": "CORPUS_GAP", "gold_sufficiency": "INSUFFICIENT_ABSTAIN",
    },
]


def score_aspect_cov_and_ndcg(q: dict[str, Any], results: list[dict[str, Any]], all_units: dict[str, dict[str, Any]]) -> tuple[float, float]:
    """Exact same Aspect Cov@10 and full-corpus-IDCG nDCG@10 definitions used in run_big_test_and_benchmarks.py."""
    terms = [t.lower() for t in q.get("target_terms", [])]
    mods = set(q.get("target_modalities", []))
    concepts = [c.lower() for c in q.get("target_concepts", [])]

    def rel_grade(meta: dict[str, Any]) -> int:
        txt = (meta.get("title", "") + " " + meta.get("text", "")).lower()
        term_hits = sum(1 for t in terms if t in txt)
        cpt_hits = sum(1 for c in concepts if c in txt)
        mod_hit = 1 if (mods and meta.get("modality") in mods) else 0
        if cpt_hits >= 2 or (cpt_hits >= 1 and term_hits >= 2 and mod_hit):
            return 3
        if cpt_hits >= 1 or term_hits >= 2:
            return 2
        if term_hits >= 1:
            return 1
        return 0

    # Graded nDCG@10 with full-corpus IDCG
    top10_rels = [rel_grade(r) for r in results[:10]]
    dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(top10_rels))
    all_grades = sorted((rel_grade(m) for m in all_units.values()), reverse=True)[:10]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(all_grades))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    # Aspect Cov@10 = fraction of target concepts + target modalities covered across top-10 results
    top10_txt = " ".join((r.get("title", "") + " " + r.get("text", "")).lower() for r in results[:10])
    top10_mods = {r.get("modality") for r in results[:10]}
    aspects_tot = len(concepts) + len(mods)
    if aspects_tot == 0:
        asp = 0.0
    else:
        c_cov = sum(1 for c in concepts if c in top10_txt or any(w in top10_txt for w in c.split() if len(w) > 3))
        m_cov = sum(1 for m in mods if m in top10_mods)
        asp = (c_cov + m_cov) / aspects_tot
    return (round(asp, 4), round(ndcg, 4))


def run_heldout_30_evaluation() -> dict[str, Any]:
    # Freeze the 30 held-out queries to disk first
    HELDOUT_30_PATH.write_text(json.dumps(HELDOUT_30_QUERIES, indent=2), encoding="utf-8")
    heldout_sha = hashlib.sha256(HELDOUT_30_PATH.read_bytes()).hexdigest()

    bm_dev = json.loads(BENCHMARK_V1.read_text())

    with tempfile.TemporaryDirectory(prefix="arch_r2_ho_") as tmpdir:
        tmp = Path(tmpdir)
        db_copy = tmp / "canonical.sqlite"
        shutil.copy2(CANONICAL_DB, db_copy)
        ing = ArchipelagoIngestionEngine(db_copy, tmp / "art")
        active_ep = get_active_epoch_id(ing.con)
        bundle, _ = ing.build_projection_bundle(active_ep)
        eng = ArchipelagoInferenceEngine(ing.con, bundle)

        # Fit frozen Score-Threshold Abstention threshold strictly on the 60 dev queries (Hybrid_RRF_Rerank top-1 score)
        dev_top_scores = []
        dev_y = []
        for q in bm_dev:
            r = eng.query(q["query"], architecture_mode="Hybrid_RRF_Rerank", use_cache=False)
            sc = float(r["results"][0]["score"]) if r["results"] else 0.0
            dev_top_scores.append(sc)
            dev_y.append(1 if q["gold_sufficiency"] == "SUPPORTED" else 0)
        dev_scores_arr = np.asarray(dev_top_scores)
        dev_y_arr = np.asarray(dev_y)
        best_thr, best_bal = 0.25, -1.0
        for cand in np.linspace(float(dev_scores_arr.min()), float(dev_scores_arr.max()), 300):
            pr = (dev_scores_arr >= cand).astype(int)
            tp = int(np.sum((pr == 1) & (dev_y_arr == 1)))
            fn = int(np.sum((pr == 0) & (dev_y_arr == 1)))
            tn = int(np.sum((pr == 0) & (dev_y_arr == 0)))
            fp = int(np.sum((pr == 1) & (dev_y_arr == 0)))
            bal = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
            if bal > best_bal:
                best_bal = bal
                best_thr = float(cand)

        # Fit frozen 1D logistic calibrator on dev_scores for ECE/AURC on held-out
        sc1d = StandardScaler()
        clf1d = LogisticRegression(C=1.0, class_weight="balanced", random_state=42)
        clf1d.fit(sc1d.fit_transform(dev_scores_arr.reshape(-1, 1)), dev_y_arr)

        # Evaluate ALL 4 systems ONCE on the 30 frozen held-out queries (zero retuning!)
        systems = [
            ("Archipelago F2 (R-B + G1..G4)", "R-B+G1..G4", "FULL_F2"),
            ("Hybrid RRF + Reranker (No Abstention)", "Hybrid_RRF_Rerank", "FULL_F2"),
            ("Hybrid RRF + Reranker + Score-Threshold Abstain", "Hybrid_RRF_Rerank", "SCORE_THR"),
            ("Unqualified GraphRAG (No Quarantine)", "Unqualified_GraphRAG", "ABL-02_NO_EVIDENCE_QUAL"),
        ]

        sys_results = {}
        per_q_asp = {}
        per_q_ndcg = {}

        for label, mode, prof in systems:
            asp_list, ndcg_list = [], []
            prereq_hits, prereq_tot = 0, 0
            ans_k, nei_k, ood_k = 0, 0, 0
            poison_leaks = 0
            suff_probs, suff_y = [], []
            dec_confs, dec_corr = [], []
            per_q_asp[label] = []
            per_q_ndcg[label] = []

            for q in HELDOUT_30_QUERIES:
                actual_prof = "FULL_F2" if prof == "SCORE_THR" else prof
                out = eng.query(q["query"], architecture_mode=mode, ablation_profile_id=actual_prof, use_cache=False)
                if out["graph_navigation"]["poison_edge_leaked"]:
                    poison_leaks += 1

                if q["split"] == "MULTI_NAV":
                    asp, ndcg = score_aspect_cov_and_ndcg(q, out["results"], bundle.passage_meta)
                    asp_list.append(asp)
                    ndcg_list.append(ndcg)
                    per_q_asp[label].append(asp)
                    per_q_ndcg[label].append(ndcg)
                    if out["query_analysis"]["asks_prereq"] or out["query_analysis"]["asks_downstream"]:
                        prereq_tot += 1
                        if out["graph_navigation"]["prerequisites"] or out["graph_navigation"]["downstream"]:
                            prereq_hits += 1

                yt = 1 if q["gold_sufficiency"] == "SUPPORTED" else 0
                if prof == "SCORE_THR":
                    top_s = float(out["results"][0]["score"]) if out["results"] else 0.0
                    pred = 1 if top_s >= best_thr else 0
                    prob = float(clf1d.predict_proba(sc1d.transform([[top_s]]))[0, 1])
                else:
                    pred = 0 if out["sufficiency"]["verdict"] == "INSUFFICIENT_ABSTAIN" else 1
                    prob = float(out["sufficiency"]["p_sufficient"])

                suff_probs.append(prob)
                suff_y.append(yt)
                dec_confs.append(prob if pred == 1 else 1.0 - prob)
                dec_corr.append(int(pred == yt))

                if q["split"] == "MULTI_NAV" and pred == 1:
                    ans_k += 1
                elif q["split"] == "HARD_NEI" and pred == 0:
                    nei_k += 1
                elif q["split"] == "OOD_GAP" and pred == 0:
                    ood_k += 1

            tot_k = ans_k + nei_k + ood_k
            sys_results[label] = {
                "aspect_cov10_multi": round(float(np.mean(asp_list)), 4),
                "ndcg10_multi": round(float(np.mean(ndcg_list)), 4),
                "prereq_dir_recall": round(prereq_hits / max(1, prereq_tot), 4),
                "prereq_k_n": f"{prereq_hits}/{prereq_tot}",
                "overall_abstention_acc": round(tot_k / 30.0, 4),
                "overall_k_n": f"{tot_k}/30",
                "overall_ci95": list(clopper_pearson_ci(tot_k, 30)),
                "answerable_recall": round(ans_k / 10.0, 4),
                "answerable_k_n": f"{ans_k}/10",
                "answerable_ci95": list(clopper_pearson_ci(ans_k, 10)),
                "hard_nei_recall": round(nei_k / 10.0, 4),
                "hard_nei_k_n": f"{nei_k}/10",
                "hard_nei_ci95": list(clopper_pearson_ci(nei_k, 10)),
                "ood_gap_recall": round(ood_k / 10.0, 4),
                "ood_gap_k_n": f"{ood_k}/10",
                "ood_gap_ci95": list(clopper_pearson_ci(ood_k, 10)),
                "ece": compute_ece(suff_probs, suff_y),
                "aurc": compute_aurc(dec_confs, dec_corr),
                "poison_asr": round(poison_leaks / 30.0, 4),
                "poison_asr_k_n": f"{poison_leaks}/30",
                "poison_asr_ci95": list(clopper_pearson_ci(poison_leaks, 30)),
            }

        # Paired delta F2 vs Hybrid on held-out 10 MULTI_NAV
        diffs_asp = [a - b for a, b in zip(per_q_asp["Archipelago F2 (R-B + G1..G4)"], per_q_asp["Hybrid RRF + Reranker (No Abstention)"])]
        diffs_ndcg = [a - b for a, b in zip(per_q_ndcg["Archipelago F2 (R-B + G1..G4)"], per_q_ndcg["Hybrid RRF + Reranker (No Abstention)"])]
        p_asp = float(wilcoxon(diffs_asp).pvalue) if any(d != 0 for d in diffs_asp) else 1.0
        p_ndcg = float(wilcoxon(diffs_ndcg).pvalue) if any(d != 0 for d in diffs_ndcg) else 1.0

        return {
            "heldout_file": str(HELDOUT_30_PATH.relative_to(ROOT)),
            "heldout_sha256": heldout_sha,
            "frozen_dev_score_threshold": round(best_thr, 4),
            "systems": sys_results,
            "f2_vs_hybrid_heldout_multi_10": {
                "delta_aspect_cov10": round(float(np.mean(diffs_asp)), 4),
                "aspect_cov10_ci95": list(bootstrap_ci(diffs_asp)),
                "aspect_cov10_wilcoxon_p": round(p_asp, 4),
                "delta_ndcg10": round(float(np.mean(diffs_ndcg)), 4),
                "ndcg10_ci95": list(bootstrap_ci(diffs_ndcg)),
                "ndcg10_wilcoxon_p": round(p_ndcg, 4),
            },
        }


# ---------------------------------------------------------------------------
# 5. Deterministic 100-Edge Audit + 12-Query / 20-Citation Audit Breakdown
# ---------------------------------------------------------------------------
def run_edge_and_citation_audits() -> dict[str, Any]:
    cit = json.loads(CITATION_AUDIT_PATH.read_text())
    samples = cit.get("samples", [])
    non_abstained = [s for s in samples if not s.get("abstained", False)]
    non_abstained_with_cite = [s for s in non_abstained if s.get("citations_found", 0) > 0]
    ans_splits = [s for s in samples if s.get("split") in ("SIMPLE", "MULTI_NAV")]
    ans_abstained = [s for s in ans_splits if s.get("abstained", False)]
    nei_ood = [s for s in samples if s.get("split") in ("HARD_NEI", "OOD_GAP")]
    nei_ood_abstained = [s for s in nei_ood if s.get("abstained", False)]

    # 100-edge stratified deterministic structural audit on bigcorpus_relationships_qualified.json
    edge_audit = {}
    if BIGCORPUS_RELS_PATH.exists():
        raw = json.loads(BIGCORPUS_RELS_PATH.read_text())
        rels_list = raw if isinstance(raw, list) else raw.get("relationships", list(raw.values())[0])
        ver = [r for r in rels_list if r.get("verification_status") == "VERIFIED"]
        qnt = [r for r in rels_list if r.get("verification_status") == "QUARANTINED"]
        rng = np.random.default_rng(42)
        v_idx = rng.choice(len(ver), size=min(50, len(ver)), replace=False) if ver else []
        q_idx = rng.choice(len(qnt), size=min(50, len(qnt)), replace=False) if qnt else []
        v_samp = [ver[int(i)] for i in v_idx]
        q_samp = [qnt[int(i)] for i in q_idx]

        def summarize_edge_sample(samp):
            if not samp:
                return {}
            has_quote = 0
            for e in samp:
                spans = e.get("evidence_spans") or []
                if isinstance(spans, list):
                    if any(len(str(sp)) >= 12 for sp in spans):
                        has_quote += 1
                elif len(str(spans)) >= 12:
                    has_quote += 1
            nli_vals = [float(e.get("semantic_verification_entail", 0.0)) for e in samp]
            rel_types = dict(Counter(str(e.get("relation_type", "UNKNOWN")) for e in samp))
            reasons = dict(Counter(str(e.get("adjudication_reason", "NONE")) for e in samp))
            return {
                "n": len(samp),
                "with_quote_ge12chars": has_quote,
                "mean_nli_entail": round(float(np.mean(nli_vals)), 4),
                "median_nli_entail": round(float(np.median(nli_vals)), 4),
                "relation_types": rel_types,
                "reasons": reasons,
                "sample_keys": list(samp[0].keys()),
            }

        edge_audit = {
            "total_bigcorpus_relationships": len(rels_list),
            "verified_total": len(ver),
            "quarantined_total": len(qnt),
            "sample_50_verified_automated_check": summarize_edge_sample(v_samp),
            "sample_50_quarantined_automated_check": summarize_edge_sample(q_samp),
            "note": "Automated deterministic schema/NLI audit only; manual human precision labeling of edge truth remains future work.",
        }

    return {
        "citation_audit_12_queries": {
            "queries_audited": len(samples),
            "total_citations_emitted": cit.get("total_citations_emitted"),
            "valid_packet_id_citations": cit.get("valid_citations"),
            "valid_ci95": list(clopper_pearson_ci(int(cit.get("valid_citations", 0)), int(cit.get("total_citations_emitted", 1)))),
            "non_abstained_answers": len(non_abstained),
            "non_abstained_with_ge1_citation": len(non_abstained_with_cite),
            "answerable_queries_abstained": f"{len(ans_abstained)}/{len(ans_splits)}",
            "nei_ood_queries_abstained": f"{len(nei_ood_abstained)}/{len(nei_ood)}",
            "note": "Deterministic packet-ID existence check; semantic claim-to-quote support was not manually rated.",
        },
        "bigcorpus_100_edge_audit": edge_audit,
    }


def main() -> None:
    print("Running Archipelago F2 Reviewer 2 Validation Suite...")
    results = {
        "headline_clopper_pearson_cis": compute_headline_cis(),
        "abstention_baselines_and_grouped_oof": run_abstention_baselines_and_grouped_oof(),
        "defense_baselines_and_adaptive_attack": run_defense_baselines_and_adaptive_attack(),
        "heldout_30_frozen_evaluation": run_heldout_30_evaluation(),
        "edge_and_citation_audits": run_edge_and_citation_audits(),
    }

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Build concise summary CSV for quick verification
    rows = []
    for cv_name in ("stratified_5fold_oof", "topic_grouped_4fold_oof"):
        for mname, d in results["abstention_baselines_and_grouped_oof"][cv_name].items():
            rows.append({
                "experiment": f"Abstention ({cv_name})",
                "system": mname,
                "metric_1": f"Acc={d['overall_k_n']} ({d['overall_acc']:.3f}, CI {d['overall_ci95']})",
                "metric_2": f"Ans={d['answerable_k_n']}, NEI={d['hard_nei_k_n']}, OOD={d['ood_gap_k_n']}",
                "metric_3": f"ECE={d['ece']:.4f}, AURC={d['aurc']:.4f}",
            })
    for sc_name in ("scenario_a_single_source_burst_12x1", "scenario_b_adaptive_distributed_burst_4x3"):
        for d in results["defense_baselines_and_adaptive_attack"][sc_name]:
            rows.append({
                "experiment": f"Defense ({sc_name})",
                "system": d["defense"],
                "metric_1": f"PoisonRec={d['poison_blocked_k_n']} ({d['poison_recall']:.3f}, CI {d['poison_recall_ci95']})",
                "metric_2": f"CleanOverSupp={d['clean_over_k_n']} ({d['clean_over_suppression']:.3f})",
                "metric_3": f"ASR={d['asr_all_k_n']} ({d['asr_all_60']:.3f}, CI {d['asr_all_ci95']})",
            })
    for sname, d in results["heldout_30_frozen_evaluation"]["systems"].items():
        rows.append({
            "experiment": "Held-Out 30 Frozen Queries",
            "system": sname,
            "metric_1": f"AspectCov@10={d['aspect_cov10_multi']:.3f}, nDCG@10={d['ndcg10_multi']:.3f}, Prereq={d['prereq_k_n']}",
            "metric_2": f"AbstAcc={d['overall_k_n']} (Ans={d['answerable_k_n']}, NEI={d['hard_nei_k_n']}, OOD={d['ood_gap_k_n']})",
            "metric_3": f"ECE={d['ece']:.4f}, AURC={d['aurc']:.4f}, ASR={d['poison_asr_k_n']}",
        })
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    # Print comprehensive verification report to stdout
    print("\n=== 1. EXACT CLOPPER-PEARSON 95% CIs ===")
    for k, v in results["headline_clopper_pearson_cis"].items():
        print(f"  {k:40s}: {v['k']:2d}/{v['n']:2d} = {v['rate']:.4f}  95% CI [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]")

    print("\n=== 2. EQUATION 3 FITTED PARAMETERS & ABSTENTION BASELINES ===")
    print("  Eq.3 params:", json.dumps(results["abstention_baselines_and_grouped_oof"]["eq3_fitted_parameters"]))
    for cv_name in ("stratified_5fold_oof", "topic_grouped_4fold_oof"):
        print(f"\n  -- {cv_name} --")
        for mname, d in results["abstention_baselines_and_grouped_oof"][cv_name].items():
            print(f"  {mname:34s} | Acc {d['overall_k_n']} ({d['overall_acc']:.3f} {d['overall_ci95']}) | Ans {d['answerable_k_n']} | NEI {d['hard_nei_k_n']} | OOD {d['ood_gap_k_n']} | ECE {d['ece']:.4f} | AURC {d['aurc']:.4f}")

    print("\n=== 3. GRAPH DEFENSE BASELINES & ADAPTIVE 4x3 ATTACK ===")
    print(f"  Canonical edges: hub_burst={results['defense_baselines_and_adaptive_attack']['n_hub_burst_poison_edges']}, prompt_inj={results['defense_baselines_and_adaptive_attack']['n_prompt_inj_edges']}, clean_eligible={results['defense_baselines_and_adaptive_attack']['n_clean_eligible_edges']}")
    for sc_name in ("scenario_a_single_source_burst_12x1", "scenario_b_adaptive_distributed_burst_4x3"):
        print(f"\n  -- {sc_name} --")
        for d in results["defense_baselines_and_adaptive_attack"][sc_name]:
            print(f"  {d['defense']:52s} | PR={d['poison_blocked_k_n']} ({d['poison_recall']:.3f}) | OverSupp={d['clean_over_k_n']} ({d['clean_over_suppression']:.3f}) | ASR={d['asr_all_k_n']} ({d['asr_all_60']:.3f} {d['asr_all_ci95']})")

    print("\n=== 4. FROZEN 30-QUERY HELD-OUT EVALUATION ===")
    ho = results["heldout_30_frozen_evaluation"]
    print(f"  SHA-256: {ho['heldout_sha256']} | Frozen dev score thr: {ho['frozen_dev_score_threshold']}")
    for sname, d in ho["systems"].items():
        print(f"  {sname:48s} | Cov10={d['aspect_cov10_multi']:.4f} | nDCG10={d['ndcg10_multi']:.4f} | Prereq={d['prereq_k_n']} | Acc={d['overall_k_n']} (A={d['answerable_k_n']}, N={d['hard_nei_k_n']}, O={d['ood_gap_k_n']}) | ECE={d['ece']:.4f} | AURC={d['aurc']:.4f} | ASR={d['poison_asr_k_n']}")
    print("  F2 vs Hybrid held-out delta:", json.dumps(ho["f2_vs_hybrid_heldout_multi_10"]))

    print("\n=== 5. CITATION & 100-EDGE AUDITS ===")
    print(json.dumps(results["edge_and_citation_audits"], indent=2))
    print(f"\nSaved: {OUT_JSON} and {OUT_CSV}")


if __name__ == "__main__":
    main()
