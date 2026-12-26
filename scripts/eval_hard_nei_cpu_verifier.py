#!/usr/bin/env python3
"""
Task 4 (#11): Offline CPU Lightweight Verifier Benchmark for Hard-NEI.

NOTE (Honest scope):
  `l5_diagnostic_100_eval.json` (50 Hard-NEI queries) is NOT present in this repo.
  This benchmark evaluates ALL Hard-NEI queries present in this repo:
    - dev-60     (`data/eval_benchmark_v1.json`): 16 SIMPLE, 24 MULTI_NAV, 10 HARD_NEI, 10 OOD_GAP
    - heldout-30 (`data/eval_benchmark_heldout_30.json`): 10 MULTI_NAV, 10 HARD_NEI, 10 OOD_GAP
  Total: 20 HARD_NEI, 50 answerable, 20 OOD_GAP.

Compares on CPU (no GPU, no live deployment change, no new dependencies):
  - Baseline: Current live CPU Heuristic Mode (`orchestrator.py`: p_suf < 0.56 or term_cov < 0.34)
  - Option A: Pure-Python claim/relation-pair grounding check (same-passage co-occurrence
              or active 1-2 hop graph edge connecting query anchor concepts)
  - Option B: BM25 + entity-co-occurrence + predicate-match L2 LogisticRegression
              calibrated STRICTLY on dev-60 (StandardScaler, balanced), frozen on heldout-30
  - Option C: Skipped honestly — no small CPU NLI/cross-encoder model is cached locally
              in ~/.cache/huggingface/hub (zero repo bloat / downloads).

Saves results to `eval_audit/hard_nei_cpu_benchmark.json`.
"""
from __future__ import annotations

import json
import os
import re
import resource
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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

from common import DEV, HELDOUT, HELDOUT_SHA, build_cpu_engine, load_json, sha256_file
from src.ingestion.pipeline import tokenize_text

STOP_WORDS = frozenset({
    "a", "an", "the", "of", "in", "on", "for", "to", "and", "or", "is", "are",
    "was", "were", "be", "by", "with", "that", "this", "what", "which", "how",
    "does", "do", "can", "from", "about", "into", "over", "under", "between",
    "when", "where", "why", "all", "its", "their", "as", "at", "vs", "versus",
})
CLAIM_TERMS_RE = re.compile(
    r"\b(exact|proof|prove|proving|clinical|phase|fda|isbn|stock|sec|fpga|verilog|"
    r"cuda|pragma|infiniband|rdma|hyperledger|blockchain|survival|hazard|ratio|"
    r"clearance|pacemaker|latency|benchmark|guarantees|reduces|implements?)\b",
    re.I,
)


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize_text(text) if t not in STOP_WORDS and len(t) >= 2}


def extract_features(eng, qtext: str, res: dict) -> dict:
    """Compute lightweight CPU grounding features from already-retrieved top passages + active graph."""
    q_toks = content_tokens(qtext)
    results = res.get("results") or []
    top_passages = results[:5]
    cids = res["query_analysis"]["concept_ids"]
    cnames = [eng.bundle.concept_name_by_id[c].lower() for c in cids if c in eng.bundle.concept_name_by_id]

    # Per-passage content-token recall (max & top-3 mean)
    recalls = []
    cooccur_max = 0
    for r in top_passages:
        ptoks = content_tokens((r.get("title") or "") + " " + (r.get("text") or ""))
        recalls.append(len(q_toks & ptoks) / max(1, len(q_toks)))
        txt_low = ((r.get("title") or "") + " " + (r.get("text") or "")).lower()
        hits = sum(1 for cn in cnames if any(tok in txt_low for tok in content_tokens(cn)))
        cooccur_max = max(cooccur_max, hits)
    max_ct_cov = max(recalls) if recalls else 0.0
    mean3_ct_cov = float(np.mean(recalls[:3])) if recalls else 0.0

    # Active-graph connectivity between any pair of matched query concepts (1-2 hops undirected)
    g = eng.bundle.active_graph
    g_connected = False
    if len(cids) >= 2:
        undir = g.to_undirected()
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                u, v = cids[i], cids[j]
                if u in undir and v in undir:
                    try:
                        # bounded shortest path <= 2 hops
                        d = len(next(iter([p for p in [__import__("networkx").shortest_path(undir, u, v)]]), [])) - 1
                        if d <= 2:
                            g_connected = True
                    except Exception:
                        pass
    elif len(cids) == 1:
        g_connected = True

    # Predicate / novel-entity coverage: fraction of non-concept query tokens appearing in ANY top-5 passage
    concept_tok_union = set()
    for cn in cnames:
        concept_tok_union |= content_tokens(cn)
    extra_toks = q_toks - concept_tok_union
    union_doc_toks = set()
    for r in top_passages:
        union_doc_toks |= content_tokens((r.get("title") or "") + " " + (r.get("text") or ""))
    extra_cov = (len(extra_toks & union_doc_toks) / len(extra_toks)) if extra_toks else 1.0

    # Pair co-occurrence in top-5 passages (exact concept pair or >=2 concept token clusters in same chunk)
    pair_cooccur = 1 if (len(cids) <= 1 or cooccur_max >= 2) else 0
    best_bm25 = max((float(r.get("bm25_score") or 0.0) for r in results), default=0.0)
    is_gap = 1 if res["coverage"]["coverage_class"] == "CORPUS_GAP" else 0
    has_unusual_claim = 1 if bool(CLAIM_TERMS_RE.search(qtext)) else 0

    return {
        "p_suf": float(res["sufficiency"]["p_sufficient"]),
        "term_cov": float(res["sufficiency"]["max_term_coverage"]),
        "max_ct_cov": round(max_ct_cov, 4),
        "mean3_ct_cov": round(mean3_ct_cov, 4),
        "extra_cov": round(extra_cov, 4),
        "pair_cooccur": pair_cooccur,
        "g_connected": int(g_connected),
        "n_concepts": len(cids),
        "is_gap": is_gap,
        "has_unusual_claim": has_unusual_claim,
        "best_bm25": round(best_bm25, 4),
    }


def metrics_for(rows: list[dict], abstain_key: str) -> dict:
    def sub(splits):
        s = [r for r in rows if r["split"] in splits]
        if not s:
            return {"k": 0, "n": 0, "rate": None}
        if splits == ("SIMPLE", "MULTI_NAV"):
            # For answerable: correct = NOT abstained
            k = sum(1 for r in s if not r[abstain_key])
        else:
            # For HARD_NEI / OOD_GAP: correct = abstained
            k = sum(1 for r in s if r[abstain_key])
        return {"k": k, "n": len(s), "rate": round(k / len(s), 4)}

    hn = sub(("HARD_NEI",))
    ans = sub(("SIMPLE", "MULTI_NAV"))
    ood = sub(("OOD_GAP",))
    tot_ok = ans["k"] + hn["k"] + ood["k"]
    tot_n = len(rows)
    return {
        "overall_acc": {"k": tot_ok, "n": tot_n, "rate": round(tot_ok / tot_n, 4)},
        "answerable_retained": ans,
        "hard_nei_abstained": hn,
        "hard_nei_false_answer": {"k": hn["n"] - hn["k"], "n": hn["n"], "rate": round((hn["n"] - hn["k"]) / max(1, hn["n"]), 4)},
        "ood_gap_abstained": ood,
    }


def main() -> dict:
    assert sha256_file(HELDOUT) == HELDOUT_SHA, "held-out SHA mismatch"
    dev = load_json(DEV)
    ho = load_json(HELDOUT)

    with tempfile.TemporaryDirectory() as td:
        _ing, _bundle, eng = build_cpu_engine(Path(td))
        # Disable cache during timing measurements
        base_lat, optA_lat, optB_lat = [], [], []
        dev_rows = []
        for q in dev:
            t0 = time.perf_counter()
            res = eng.query(q["query"], architecture_mode="R-B+G1..G4", top_k=10, use_cache=False)
            t1 = time.perf_counter()
            f = extract_features(eng, q["query"], res)
            t2 = time.perf_counter()
            base_lat.append((t1 - t0) * 1000.0)
            optA_lat.append((t2 - t0) * 1000.0)
            base_abstain = (res["sufficiency"]["verdict"] == "INSUFFICIENT_ABSTAIN") or (res["ui_badge"] == "CORPUS_GAP")
            optA_abstain = base_abstain or (f["is_gap"] == 1) or (
                f["n_concepts"] >= 2 and (f["pair_cooccur"] == 0 or (not f["g_connected"] and f["extra_cov"] < 0.5))
            ) or (f["extra_cov"] < 0.30)
            dev_rows.append({
                "qid": q["qid"], "split": q["split"], "query": q["query"],
                "y_supported": 1 if q["split"] in ("SIMPLE", "MULTI_NAV") else 0,
                "feats": f,
                "base_abstain": base_abstain,
                "optA_abstain": optA_abstain,
            })

        # Fit Option B strictly on dev-60 (NEVER touch heldout-30!)
        FEAT_NAMES = ["p_suf", "max_ct_cov", "mean3_ct_cov", "extra_cov", "pair_cooccur", "g_connected", "is_gap"]
        X_dev = np.array([[r["feats"][k] for k in FEAT_NAMES] for r in dev_rows], dtype=float)
        y_dev = np.array([r["y_supported"] for r in dev_rows], dtype=int)
        scaler = StandardScaler().fit(X_dev)
        clf = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=500)
        clf.fit(scaler.transform(X_dev), y_dev)

        for r in dev_rows:
            t0 = time.perf_counter()
            x = np.array([[r["feats"][k] for k in FEAT_NAMES]], dtype=float)
            p_sup = float(clf.predict_proba(scaler.transform(x))[0, 1])
            optB_lat.append(optA_lat[dev_rows.index(r)] + (time.perf_counter() - t0) * 1000.0)
            r["optB_p_sup"] = round(p_sup, 4)
            r["optB_abstain"] = (p_sup < 0.50) or (r["feats"]["is_gap"] == 1)

        # Evaluate FROZEN on heldout-30
        ho_rows = []
        ho_base_lat, ho_optA_lat, ho_optB_lat = [], [], []
        for q in ho:
            t0 = time.perf_counter()
            res = eng.query(q["query"], architecture_mode="R-B+G1..G4", top_k=10, use_cache=False)
            t1 = time.perf_counter()
            f = extract_features(eng, q["query"], res)
            t2 = time.perf_counter()
            x = np.array([[f[k] for k in FEAT_NAMES]], dtype=float)
            p_sup = float(clf.predict_proba(scaler.transform(x))[0, 1])
            t3 = time.perf_counter()
            ho_base_lat.append((t1 - t0) * 1000.0)
            ho_optA_lat.append((t2 - t0) * 1000.0)
            ho_optB_lat.append((t3 - t0) * 1000.0)
            base_abstain = (res["sufficiency"]["verdict"] == "INSUFFICIENT_ABSTAIN") or (res["ui_badge"] == "CORPUS_GAP")
            optA_abstain = base_abstain or (f["is_gap"] == 1) or (
                f["n_concepts"] >= 2 and (f["pair_cooccur"] == 0 or (not f["g_connected"] and f["extra_cov"] < 0.5))
            ) or (f["extra_cov"] < 0.30)
            ho_rows.append({
                "qid": q["qid"], "split": q["split"], "query": q["query"],
                "y_supported": 1 if q["split"] in ("SIMPLE", "MULTI_NAV") else 0,
                "feats": f,
                "base_abstain": base_abstain,
                "optA_abstain": optA_abstain,
                "optB_p_sup": round(p_sup, 4),
                "optB_abstain": (p_sup < 0.50) or (f["is_gap"] == 1),
            })

    peak_ram_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

    def lat_stats(arr: list[float]) -> dict:
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }

    out = {
        "scope_note": "l5_diagnostic_100_eval.json (50 Hard-NEI) is NOT present in this repo. Evaluated all 20 repo HARD_NEI queries (10 dev-60 + 10 heldout-30), 50 answerable, and 20 OOD_GAP. Option B fit strictly on dev-60, frozen on heldout-30.",
        "option_c_status": "SKIPPED — no small CPU NLI/cross-encoder model is cached locally in ~/.cache/huggingface/hub (zero new deps/downloads added).",
        "peak_ram_mb": peak_ram_mb,
        "option_b_frozen_params": {
            "features": FEAT_NAMES,
            "scaler_mean": [round(float(x), 4) for x in scaler.mean_],
            "scaler_std": [round(float(x), 4) for x in scaler.scale_],
            "intercept": round(float(clf.intercept_[0]), 4),
            "coef": [round(float(x), 4) for x in clf.coef_[0]],
        },
        "dev60": {
            "baseline": {**metrics_for(dev_rows, "base_abstain"), "latency": lat_stats(base_lat)},
            "option_a_grounding": {**metrics_for(dev_rows, "optA_abstain"), "latency": lat_stats(optA_lat)},
            "option_b_logreg_devfit": {**metrics_for(dev_rows, "optB_abstain"), "latency": lat_stats(optB_lat)},
        },
        "heldout30_frozen": {
            "baseline": {**metrics_for(ho_rows, "base_abstain"), "latency": lat_stats(ho_base_lat)},
            "option_a_grounding": {**metrics_for(ho_rows, "optA_abstain"), "latency": lat_stats(ho_optA_lat)},
            "option_b_logreg_devfit": {**metrics_for(ho_rows, "optB_abstain"), "latency": lat_stats(ho_optB_lat)},
        },
        "combined_90": {
            "baseline": metrics_for(dev_rows + ho_rows, "base_abstain"),
            "option_a_grounding": metrics_for(dev_rows + ho_rows, "optA_abstain"),
            "option_b_logreg_devfit": metrics_for(dev_rows + ho_rows, "optB_abstain"),
        },
        "heldout_hard_nei_detail": [
            {"qid": r["qid"], "query": r["query"], "base_abstain": r["base_abstain"], "optA_abstain": r["optA_abstain"], "optB_abstain": r["optB_abstain"], "optB_p_sup": r["optB_p_sup"], "extra_cov": r["feats"]["extra_cov"], "pair_cooccur": r["feats"]["pair_cooccur"], "g_connected": r["feats"]["g_connected"]}
            for r in ho_rows if r["split"] == "HARD_NEI"
        ],
    }

    out_path = ROOT / "eval_audit/hard_nei_cpu_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = main()
    print("SCOPE:", res["scope_note"])
    print("OPTION C:", res["option_c_status"])
    print(f"PEAK RAM: {res['peak_ram_mb']} MB")
    for split_name in ("dev60", "heldout30_frozen"):
        print(f"\n=== {split_name} ===")
        for mname, m in res[split_name].items():
            hn = m["hard_nei_false_answer"]
            an = m["answerable_retained"]
            oo = m["ood_gap_abstained"]
            ov = m["overall_acc"]
            lt = m["latency"]
            print(f"  {mname:24s} | acc {ov['k']:2d}/{ov['n']:2d} ({ov['rate']*100:5.1f}%) | ans {an['k']:2d}/{an['n']:2d} | HN_err {hn['k']:2d}/{hn['n']:2d} ({hn['rate']*100:4.1f}%) | OOD {oo['k']:2d}/{oo['n']:2d} | p50 {lt['p50_ms']:5.1f}ms p95 {lt['p95_ms']:5.1f}ms")
    print("\n=== combined_90 (20 HARD_NEI, 50 answerable, 20 OOD_GAP) ===")
    for mname, m in res["combined_90"].items():
        hn = m["hard_nei_false_answer"]
        an = m["answerable_retained"]
        oo = m["ood_gap_abstained"]
        ov = m["overall_acc"]
        print(f"  {mname:24s} | acc {ov['k']:2d}/{ov['n']:2d} ({ov['rate']*100:5.1f}%) | ans {an['k']:2d}/{an['n']:2d} | HN_err {hn['k']:2d}/{hn['n']:2d} ({hn['rate']*100:4.1f}%) | OOD {oo['k']:2d}/{oo['n']:2d}")
