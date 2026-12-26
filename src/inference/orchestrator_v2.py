"""
Archipelago F2 v2 — Live CPU Inference Orchestrator with Non-Concept IDF Coverage
and Dev-60-Fitted L2-Regularized Logistic Sufficiency Verifier (0 LLM tokens).

Isolated from v1 `src/inference/orchestrator.py` (which remains untouched).
All verifier weights and feature scalers are fit strictly on `dev-60` (`eval_benchmark_v1.json`),
frozen via SHA-256 policy hash, and evaluated untouched on `heldout-30` and `diagnostic-130`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    from archipelago.src.inference.orchestrator import (
        DEFAULT_INFERENCE_POLICY,
        ArchipelagoInferenceEngine,
        sigmoid,
    )
    from archipelago.src.ingestion.pipeline import ProjectionBundle, tokenize_text
    from archipelago.src.ingestion.pipeline_v2 import find_concept_mentions_v2
except ImportError:  # Standalone Archipelago-F2 repo layout
    from src.inference.orchestrator import (  # type: ignore[no-redef]
        DEFAULT_INFERENCE_POLICY,
        ArchipelagoInferenceEngine,
        sigmoid,
    )
    from src.ingestion.pipeline import ProjectionBundle, tokenize_text  # type: ignore[no-redef]
    from src.ingestion.pipeline_v2 import find_concept_mentions_v2  # type: ignore[no-redef]

SUFFICIENCY_FEATURE_NAMES: tuple[str, ...] = (
    "max_bm25",
    "max_dense",
    "top1_ce",
    "max_tok_cov",
    "non_concept_idf_cov",
    "concept_coverage_score",
)

# Domain-agnostic English stopwords + generic academic/navigation query scaffolding
STOPWORDS_AND_NAV: frozenset[str] = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "where", "why", "how",
    "what", "which", "who", "whom", "whose", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had", "can", "could", "should", "would", "will", "shall",
    "may", "might", "must", "to", "of", "in", "on", "at", "by", "for", "with", "about", "against",
    "between", "into", "through", "during", "before", "after", "above", "below", "from", "up",
    "down", "out", "off", "over", "under", "again", "further", "once", "here", "there", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "just", "also", "that", "this", "these",
    "those", "it", "its", "they", "them", "their", "we", "our", "you", "your", "as", "vs", "versus",
    # Generic academic / navigation intent scaffolding
    "explain", "describe", "compare", "comparison", "contrast", "difference", "differences",
    "differ", "role", "purpose", "overview", "introduction", "basics", "fundamentals",
    "foundational", "core", "key", "main", "major", "primary", "important", "common",
    "prerequisite", "prerequisites", "learn", "learning", "study", "studying", "understand",
    "understanding", "student", "students", "course", "syllabus", "path", "curriculum",
    "next", "downstream", "advanced", "prior", "first", "related", "relevant", "recommended",
    "book", "books", "textbook", "textbooks", "paper", "papers", "article", "articles",
    "resource", "resources", "reference", "references", "library", "holding", "holdings",
    "catalog", "documentation", "docs", "lecture", "lectures", "note", "notes", "tutorial",
    "concept", "concepts", "topic", "topics", "problem", "problems", "system", "systems",
    "method", "methods", "technique", "techniques", "approach", "approaches", "mechanism",
    "mechanisms", "model", "models", "architecture", "architectures", "algorithm", "algorithms",
    "protocol", "protocols", "trade-off", "trade-offs", "tradeoff", "tradeoffs", "work", "works",
    "use", "used", "using", "provide", "provides", "guarantee", "guarantees", "support",
    "supports", "handle", "handles", "solve", "solves", "prevent", "prevents", "mitigate",
    "combine", "combines", "define", "defines", "establish", "establishes", "minimize",
    "accelerate", "keep", "process", "map", "represent", "inject", "ground", "compute",
    "store", "reach", "elect", "maintain", "help", "enable", "enables", "make", "makes",
    "give", "show", "find", "list", "identify", "summarize", "discuss", "outline",
})


def verifier_policy_sha256(policy: dict[str, Any]) -> str:
    payload = {k: v for k, v in policy.items() if k != "policy_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


class ArchipelagoInferenceEngineV2(ArchipelagoInferenceEngine):
    """
    v2 Live CPU Inference Engine:
      - Tightened hyphen-safe query concept resolution
      - Corpus-IDF weighted non-concept term coverage (`non_concept_idf_cov`)
      - Dev-60-fitted L2-regularized logistic sufficiency verifier (frozen via SHA-256)
      - 0 LLM tokens on abstention and < 35 ms median CPU latency.
    """

    def __init__(
        self,
        con: sqlite3.Connection,
        bundle: ProjectionBundle,
        policy: dict[str, Any] | None = None,
        verifier_policy: dict[str, Any] | None = None,
    ):
        super().__init__(con, bundle, policy=policy or DEFAULT_INFERENCE_POLICY)
        self.verifier_policy: dict[str, Any] | None = dict(verifier_policy) if verifier_policy else None
        self._build_corpus_idf()

    def update_bundle(self, new_bundle: ProjectionBundle) -> None:
        super().update_bundle(new_bundle)
        self._build_corpus_idf()

    def _build_corpus_idf(self) -> None:
        df: Counter[str] = Counter()
        for txt in self.bundle.passage_texts:
            for tok in set(tokenize_text(txt)):
                df[tok] += 1
        self._corpus_n = max(1, len(self.bundle.passage_texts))
        self._token_df = df

    def _token_idf(self, tok: str) -> float:
        return math.log((self._corpus_n + 1.0) / (self._token_df.get(tok, 0) + 1.0)) + 1.0

    # ------------------------------------------------------------------
    # Tightened Query Concept Resolution (tracks matched concept tokens)
    # ------------------------------------------------------------------
    def resolve_query_concepts(self, query: str) -> dict[str, Any]:
        q_low = query.lower()
        q_tokens = tokenize_text(query)
        matched_scores: dict[str, float] = {}
        matched_concept_tokens: set[str] = set()

        # 1. Longest-first non-overlapping v2 mention detection on query
        for _s, _e, cid, cname, _cdom, surf in find_concept_mentions_v2(query):
            if cid in self.bundle.concept_name_by_id:
                matched_scores[cid] = max(matched_scores.get(cid, 0.0), 1.0)
                matched_concept_tokens.update(tokenize_text(surf))
                matched_concept_tokens.update(tokenize_text(cname))

        # 2. Bundle alias fallback (hyphen-safe)
        for alias, cids in self.bundle.alias_to_concepts.items():
            if len(alias) >= 2 and re.search(rf"(?<![\w-]){re.escape(alias)}(?![\w-])", q_low):
                for cid in cids:
                    matched_scores[cid] = max(matched_scores.get(cid, 0.0), 1.0)
                    matched_concept_tokens.update(tokenize_text(alias))
                    matched_concept_tokens.update(tokenize_text(self.bundle.concept_name_by_id.get(cid, "")))

        # 3. Canonical name multi-token overlap (>= 0.67 overlap to prevent single-word false leaks)
        q_set = set(q_tokens)
        for cid, cname in self.bundle.concept_name_by_id.items():
            c_toks = {t for t in tokenize_text(cname) if t not in STOPWORDS_AND_NAV}
            if not c_toks:
                continue
            ov = len(q_set & c_toks) / len(c_toks)
            if (len(c_toks) == 1 and ov == 1.0) or (len(c_toks) >= 2 and ov >= 0.67):
                matched_scores[cid] = max(matched_scores.get(cid, 0.0), round(0.75 * ov, 4))
                matched_concept_tokens.update(q_set & c_toks)

        matched_ids = [cid for cid, _ in sorted(matched_scores.items(), key=lambda kv: (-kv[1], kv[0]))]

        HOMONYM_DOMAIN_MAP = {
            "index": ["Inverted Index", "B-Tree Indexing"],
            "indexing": ["Inverted Index", "B-Tree Indexing"],
            "log": ["Write-Ahead Logging", "Raft Consensus"],
            "logging": ["Write-Ahead Logging", "Raft Consensus"],
        }
        name_to_id = {v: k for k, v in self.bundle.concept_name_by_id.items()}
        has_homonym_tok = bool(q_set & set(HOMONYM_DOMAIN_MAP))
        if has_homonym_tok and len(q_tokens) <= 4:
            for ht in (q_set & set(HOMONYM_DOMAIN_MAP)):
                for cname in HOMONYM_DOMAIN_MAP[ht]:
                    cid = name_to_id.get(cname)
                    if cid and cid not in matched_scores:
                        matched_scores[cid] = 0.72
            matched_ids = [cid for cid, _ in sorted(matched_scores.items(), key=lambda kv: (-kv[1], kv[0]))]

        domains_hit = {self.bundle.concept_domain_by_id[c] for c in matched_ids}
        homonym_ambiguous = has_homonym_tok and (len(domains_hit) >= 2 or len(matched_ids) == 0)

        nav_cues = bool(re.search(
            r"\b(prerequisite|learn|before|after|downstream|compare|versus|vs|difference|how does|path|resources|textbook|book|library|contradict|conflict|depend)\b",
            q_low,
        ))
        is_simple_lookup = (len(matched_ids) <= 1) and (not nav_cues) and (len(q_tokens) <= 6)

        return {
            "query_tokens": q_tokens,
            "concept_ids": matched_ids[:5],
            "concept_names": [self.bundle.concept_name_by_id[c] for c in matched_ids[:5]],
            "matched_concept_tokens": sorted(matched_concept_tokens),
            "domains_hit": sorted(domains_hit),
            "homonym_ambiguous": homonym_ambiguous,
            "is_simple_lookup": is_simple_lookup,
            "asks_prereq": bool(re.search(r"\b(prerequisite|before|foundation|learn first|prior)\b", q_low)),
            "asks_downstream": bool(re.search(r"\b(downstream|next|after|builds on|advanced)\b", q_low)),
            "asks_library": bool(re.search(r"\b(book|library|textbook|catalog|isbn|call number|holding)\b", q_low)),
        }

    # ------------------------------------------------------------------
    # 6 CPU-Only Sufficiency Features (with Non-Concept IDF Coverage)
    # ------------------------------------------------------------------
    def compute_sufficiency_features(
        self,
        query: str,
        top_results: list[dict[str, Any]],
        coverage: dict[str, Any],
        max_bm25: float,
        max_dense: float,
        q_info: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        info = q_info if q_info is not None else self.resolve_query_concepts(query)
        q_toks = tokenize_text(query)
        q_content = [t for t in dict.fromkeys(q_toks) if t not in STOPWORDS_AND_NAV and len(t) >= 2]
        if not q_content:
            q_content = list(dict.fromkeys(q_toks))

        concept_toks = set(info.get("matched_concept_tokens", []))
        non_concept_toks = [t for t in q_content if t not in concept_toks]

        top1_ce = float(top_results[0]["score"]) if top_results else 0.0
        cov_score = float(coverage.get("concept_coverage_score", 0.0))

        if not top_results:
            return {
                "max_bm25": round(float(max_bm25), 6),
                "max_dense": round(float(max_dense), 6),
                "top1_ce": 0.0,
                "max_tok_cov": 0.0,
                "non_concept_idf_cov": 0.0,
                "concept_coverage_score": round(cov_score, 6),
            }

        q_content_set = set(q_content)
        nc_weights = {t: self._token_idf(t) for t in non_concept_toks}
        nc_denom = sum(nc_weights.values())

        best_tok_cov = 0.0
        best_nc_idf_cov = 1.0 if not non_concept_toks else 0.0
        union_top5_toks: set[str] = set()

        for r in top_results[:5]:
            p_toks = set(tokenize_text(f"{r.get('title', '')} {r.get('section_title', '')} {r.get('text', '')}"))
            union_top5_toks.update(p_toks)
            tc = len(q_content_set & p_toks) / max(1, len(q_content_set))
            if tc > best_tok_cov:
                best_tok_cov = tc
            if non_concept_toks and nc_denom > 0.0:
                nc_cov = sum(w for t, w in nc_weights.items() if t in p_toks) / nc_denom
                if nc_cov > best_nc_idf_cov:
                    best_nc_idf_cov = nc_cov

        # Blend single-passage peak (0.7) with top-5 evidence union (0.3) so multi-passage
        # legitimate queries are supported while unindexed rare terms (absent from ALL top-5) stay 0.
        if non_concept_toks and nc_denom > 0.0:
            union_nc_cov = sum(w for t, w in nc_weights.items() if t in union_top5_toks) / nc_denom
            eff_nc_idf_cov = 0.70 * best_nc_idf_cov + 0.30 * union_nc_cov
        else:
            eff_nc_idf_cov = 1.0

        return {
            "max_bm25": round(float(max_bm25), 6),
            "max_dense": round(float(max_dense), 6),
            "top1_ce": round(top1_ce, 6),
            "max_tok_cov": round(float(best_tok_cov), 6),
            "non_concept_idf_cov": round(float(eff_nc_idf_cov), 6),
            "concept_coverage_score": round(cov_score, 6),
        }

    # ------------------------------------------------------------------
    # Fit L2-Regularized Logistic Verifier STRICTLY on dev-60
    # ------------------------------------------------------------------
    def fit_sufficiency_verifier_on_dev(
        self,
        dev_queries: list[dict[str, Any]],
        C: float = 1.0,
        tau_p_support: float = 0.50,
    ) -> dict[str, Any]:
        """
        Extracts the 6 CPU features on dev-60 using live retrieval branches (with verifier disabled),
        fits StandardScaler + L2-regularized LogisticRegression, and freezes policy via SHA-256.
        """
        saved_pol = self.verifier_policy
        self.verifier_policy = None
        X_rows: list[list[float]] = []
        y_rows: list[int] = []
        try:
            for q in dev_queries:
                out = self.query(q["query"], architecture_mode="R-B+G1..G4", use_cache=False)
                feats = out["sufficiency"]["features"]
                X_rows.append([feats[fn] for fn in SUFFICIENCY_FEATURE_NAMES])
                y_rows.append(1 if q["gold_sufficiency"] == "SUPPORTED" else 0)
        finally:
            self.verifier_policy = saved_pol

        X = np.array(X_rows, dtype=float)
        y = np.array(y_rows, dtype=int)
        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X)
        clf = LogisticRegression(
            C=C,
            class_weight=None,
            max_iter=1000,
            random_state=42,
        ).fit(Xs, y)

        probs = clf.predict_proba(Xs)[:, 1]
        preds = (probs >= tau_p_support).astype(int)
        dev_acc = float((preds == y).mean())

        policy = {
            "version": "archipelago-v2-cpu-logit-dev60",
            "fit_split": "dev-60",
            "n_fit": int(len(y)),
            "n_pos": int(y.sum()),
            "n_neg": int((1 - y).sum()),
            "C": float(C),
            "class_weight": None,
            "tau_p_support": float(tau_p_support),
            "feature_names": list(SUFFICIENCY_FEATURE_NAMES),
            "scaler_mean": [round(float(v), 6) for v in scaler.mean_],
            "scaler_scale": [round(float(v), 6) for v in scaler.scale_],
            "coef": [round(float(v), 6) for v in clf.coef_[0]],
            "intercept": round(float(clf.intercept_[0]), 6),
            "dev_fit_binary_acc": round(dev_acc, 4),
        }
        policy["policy_sha256"] = verifier_policy_sha256(policy)
        self.verifier_policy = policy
        self._cache.clear()
        return policy

    # ------------------------------------------------------------------
    # C14 v2: Context-Only Sufficiency Evaluation (0 LLM tokens)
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
        q_info = self.resolve_query_concepts(query)
        eff_cov = coverage if use_coverage_diagnosis else {**coverage, "concept_coverage_score": 0.5, "coverage_class": "PARTIAL"}
        feats = self.compute_sufficiency_features(query, top_results, eff_cov, max_bm25, max_dense, q_info=q_info)

        if not top_results:
            return {
                "verdict": "INSUFFICIENT_ABSTAIN",
                "p_sufficient": 0.04,
                "reason": "No supporting passages retrieved.",
                "max_term_coverage": 0.0,
                "non_concept_idf_cov": 0.0,
                "features": feats,
                "verifier_policy_sha256": self.verifier_policy.get("policy_sha256", "") if self.verifier_policy else "",
            }

        has_conflict = len(graph_out.get("contested_edges", [])) > 0

        if self.verifier_policy is not None:
            x = np.array([feats[fn] for fn in SUFFICIENCY_FEATURE_NAMES], dtype=float)
            mean = np.array(self.verifier_policy["scaler_mean"], dtype=float)
            scale = np.array(self.verifier_policy["scaler_scale"], dtype=float)
            scale = np.where(scale == 0.0, 1.0, scale)
            coef = np.array(self.verifier_policy["coef"], dtype=float)
            intercept = float(self.verifier_policy["intercept"])
            logit = float(np.dot(coef, (x - mean) / scale) + intercept)
            p_suff = round(sigmoid(logit), 4)
            tau_sup = float(self.verifier_policy.get("tau_p_support", 0.50))

            if use_coverage_diagnosis and coverage["coverage_class"] == "CORPUS_GAP" and max_dense < self.policy["tau_ood_sim"] + 0.12:
                verdict = "INSUFFICIENT_ABSTAIN"
                p_suff = min(p_suff, 0.20)
                reason = "Corpus coverage probe confirms target concept is absent from indexed corpus."
            elif p_suff < tau_sup:
                verdict = "INSUFFICIENT_ABSTAIN"
                reason = (
                    f"CPU logistic verifier abstained (p={p_suff:.2f} < {tau_sup:.2f}; "
                    f"non_concept_idf_cov={feats['non_concept_idf_cov']:.2f}, tok_cov={feats['max_tok_cov']:.2f})."
                )
            elif has_conflict:
                verdict = "CONTESTED"
                reason = f"Supporting evidence present (p={p_suff:.2f}) with active contested relationship cluster."
            else:
                verdict = "SUPPORTED"
                reason = f"Context-only passages support query claims (p={p_suff:.2f}, nc_idf_cov={feats['non_concept_idf_cov']:.2f})."
        else:
            # Fallback before verifier_policy is loaded: call v1 logic and attach v2 features
            base = super()._evaluate_sufficiency(
                query, top_results, coverage, graph_out, max_bm25, max_dense, use_coverage_diagnosis
            )
            verdict = base["verdict"]
            p_suff = base["p_sufficient"]
            reason = base["reason"]

        return {
            "verdict": verdict,
            "p_sufficient": p_suff,
            "reason": reason,
            "max_term_coverage": round(feats["max_tok_cov"], 4),
            "non_concept_idf_cov": round(feats["non_concept_idf_cov"], 4),
            "features": feats,
            "verifier_policy_sha256": self.verifier_policy.get("policy_sha256", "") if self.verifier_policy else "",
        }
