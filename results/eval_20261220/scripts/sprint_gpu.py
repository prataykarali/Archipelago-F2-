#!/usr/bin/env python3
"""
Archipelago F2 — Lor SIGIR-2027 sprint, GPU part (L1, L2, L3-graph, L3-NLI-diagnostic, L4 GPU sheets).

Neural stack (per brief): BAAI/bge-small-en-v1.5 dense + BAAI/bge-reranker-base + MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli,
plugged into the canonical CPU orchestrator (src/inference/orchestrator.py) by overriding ONLY its dense branch
(TF-IDF+SVD -> neural bi-encoder) and its heuristic reranker (-> BGE cross-encoder). Concept resolution, graph
branch, quarantine, G1/G2/G3 gates and RRF fusion are the unchanged canonical code.

The frozen dev-60 Eq.(3) weights were fit (verified by refit in this sprint) on Packet-2B features produced by the
v2 Track-A recipe with Snowflake/snowflake-arctic-embed-m-v1.5 as the dense retriever. Therefore every system is run
under TWO embedders:  "bge-small" (the brief's stack) and "arctic" (the stack the frozen weights were fit on).
The arctic recipe is checked to reproduce the stored dev-60 features before any held-out number is reported.

Timing: each system is run in its own pass; 5 dev warm-up queries are executed and discarded before every pass;
each timed query is bracketed by torch.cuda.synchronize() + time.perf_counter(). No latency is copied or scaled.
No parameter is fit on the held-out 30 queries.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from common import (DB, DEV, HELDOUT, HELDOUT_SHA, build_cpu_engine, clopper_pearson, compute_aurc, compute_ece,
                    holm, kn, load_json, mcnemar_exact, paired_bootstrap, score_aspect_cov_and_ndcg, sha256_file,
                    wilcoxon_p)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMBEDDERS = {
    "bge-small": {"model": "BAAI/bge-small-en-v1.5", "query_prefix": ""},
    "arctic": {"model": "Snowflake/snowflake-arctic-embed-m-v1.5",
               "query_prefix": "Represent this sentence for searching relevant passages: "},
}
RERANKER = "BAAI/bge-reranker-base"
NLI = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
LLM = "Qwen/Qwen2.5-7B-Instruct"

# Frozen dev-60 Eq.(3) (from results/validation_results_legacy.json; feature order fixed)
EQ3 = {
    "features": ["max_entail", "max_margin", "top_ce", "tok_cov", "g2_corpus_gap"],
    "scaler_mean": [0.2602, 0.7101, 0.5839, 0.6272, 0.1667],
    "scaler_std": [0.2987, 2.0167, 0.4047, 0.2614, 0.3727],
    "beta0": 1.5459,
    "beta": [0.3960, 1.6734, 1.2189, 1.0199, -0.6875],
}
STORED_DEV_FEATURES = None  # path set via CLI (v2 Track-A packet2b_claim_nli_results.json)


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def tokenize_bm25(text: str) -> list[str]:  # v2 runner tokenizer (used by the Packet-2B G2 check)
    return re.findall(r"[a-z0-9_+#.-]{2,}", text.lower())


def query_to_declarative_claim(query: str) -> str:  # v2 runner / Packet 2B claim rewriter (verbatim)
    q = query.strip().rstrip("?").strip()
    low = q.lower()
    if low.startswith(("does ", "do ", "is ", "are ", "can ")):
        return f"The passage confirms that {q}."
    if low.startswith(("what ", "how ", "find ", "locate ", "compare ", "disambiguate ", "build ")):
        return f"The passage directly answers and provides specific evidence for: {q}."
    return f"The passage explicitly discusses and provides concrete measurements or specifications for {q}."


def eq3_prob(f: dict) -> float:
    x = np.array([f[k] for k in EQ3["features"]], dtype=float)
    z = (x - np.array(EQ3["scaler_mean"])) / np.array(EQ3["scaler_std"])
    return float(1.0 / (1.0 + np.exp(-(EQ3["beta0"] + float(np.dot(EQ3["beta"], z))))))


class Neural:
    """Holds the neural models and corpus encodings; provides the Packet-2B feature recipe."""

    def __init__(self, bundle, con):
        from sentence_transformers import CrossEncoder, SentenceTransformer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.bundle = bundle
        self.ids = list(bundle.passage_ids)
        self.idx = {u: i for i, u in enumerate(self.ids)}
        meta = bundle.passage_meta
        # v2 Track-A unit text (passage text; holdings "title. bib") -> used for rerank/NLI/G2 in the recipe
        self.v2_text = {u: (meta[u]["text"] if not u.startswith("meta_") else f"{meta[u]['title']}. {meta[u]['text'] or ''}") for u in self.ids}
        # Packet-1 unit text for bge-small corpus encoding
        p1_text = [f"{meta[u]['title']} — {meta[u]['section_title']}: {meta[u]['text']}" for u in self.ids]
        self.enc = {}
        self.models = {}
        for name, cfg in EMBEDDERS.items():
            m = SentenceTransformer(cfg["model"], device=DEVICE, trust_remote_code=True)
            texts = p1_text if name == "bge-small" else [self.v2_text[u] for u in self.ids]
            t0 = time.perf_counter()
            e = m.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
            sync()
            self.models[name] = m
            self.enc[name] = e.float()
            print(f"[neural] encoded {len(texts)} units with {cfg['model']} in {time.perf_counter()-t0:.1f}s", flush=True)
        self.reranker = CrossEncoder(RERANKER, device=DEVICE)
        self.nli_tok = AutoTokenizer.from_pretrained(NLI)
        self.nli = AutoModelForSequenceClassification.from_pretrained(NLI).to(DEVICE).eval()
        id2 = {int(k): v.lower() for k, v in self.nli.config.id2label.items()}
        self.ent = next(i for i, v in id2.items() if "entail" in v)
        self.con_i = next(i for i, v in id2.items() if "contra" in v)
        # v2 known-concept matcher (canonical_name lowercase) for the Packet-2B G2 check
        self.known = sorted({r[0].lower() for r in con.execute("SELECT canonical_name FROM concepts") if r[0]})

    # --- primitives -------------------------------------------------------
    def dense(self, name: str, query: str, k: int):
        q = self.models[name].encode([EMBEDDERS[name]["query_prefix"] + query], normalize_embeddings=True, convert_to_tensor=True).float()
        sims = (self.enc[name] @ q[0])
        vals, inds = torch.topk(sims, k)
        return [(self.ids[int(i)], float(v)) for v, i in zip(vals.tolist(), inds.tolist())]

    def rerank(self, query: str, uids: list[str]):
        if not uids:
            return []
        s = self.reranker.predict([(query, self.v2_text[u][:1000]) for u in uids], batch_size=32, show_progress_bar=False)
        return sorted(zip(uids, [float(x) for x in s]), key=lambda x: -x[1])

    def nli_probs(self, premises: list[str], hyps: list[str]):
        enc = self.nli_tok(premises, hyps, padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            lg = self.nli(**enc).logits.float().cpu().numpy()
        p = np.exp(lg - lg.max(axis=1, keepdims=True))
        p = p / p.sum(axis=1, keepdims=True)
        return p, lg

    def match_query_concepts(self, q: str):
        ql = q.lower()
        return [c for c in self.known if c in ql or any(tok in ql for tok in c.split() if len(tok) >= 5)][:6]

    def g2_check(self, query: str, top_scores: list[float], top_uids: list[str]):
        q_toks = set(tokenize_bm25(query)) - {"what", "how", "does", "compare", "between", "with", "from", "that", "this", "which", "their", "before", "learning"}
        top_text = " ".join(self.v2_text[u].lower() for u in top_uids[:5])
        tok_cov = sum(1 for t in q_toks if t in top_text) / max(1, len(q_toks))
        top_ce = top_scores[0] if top_scores else -5.0
        gap = (len(self.match_query_concepts(query)) == 0 and tok_cov < 0.35) or (top_ce < -2.0 and tok_cov < 0.45)
        return bool(gap), float(tok_cov)

    def recipe_features(self, name: str, query: str) -> dict:
        """Packet-2B / v2 Track-A feature recipe: dense top-40 -> BGE rerank top-25 -> top-5 -> claim NLI + G2."""
        cands = [u for u, _ in self.dense(name, query, 40)]
        rr = self.rerank(query, cands[:25])
        top5 = [u for u, _ in rr[:5]]
        top5_ce = [s for _, s in rr[:5]]
        gap, tok_cov = self.g2_check(query, top5_ce, top5)
        hyp = query_to_declarative_claim(query)
        p, lg = self.nli_probs([self.v2_text[u][:1200] for u in top5], [hyp] * len(top5))
        return {"max_entail": float(p[:, self.ent].max()), "max_margin": float((lg[:, self.ent] - lg[:, self.con_i]).max()),
                "top_ce": float(top5_ce[0]) if top5_ce else -5.0, "tok_cov": tok_cov, "g2_corpus_gap": 1.0 if gap else 0.0,
                "top5_ids": top5}


def make_engine_class():
    from archipelago.src.inference.orchestrator import ArchipelagoInferenceEngine

    class NeuralEngine(ArchipelagoInferenceEngine):
        """Canonical orchestrator with neural dense branch + BGE cross-encoder rerank (everything else unchanged)."""
        neural: Neural = None
        emb: str = "bge-small"

        def _branch_dense(self, query, top_k=30):
            return [(u, s) for u, s in self.neural.dense(self.emb, query, top_k) if s > 0.01]

        def _cross_encoder_rerank(self, query, candidates, concept_names, top_k=10):
            uids = [u for u, _ in candidates[:25] if u in self.bundle.passage_meta]
            return self.neural.rerank(query, uids)[:top_k]
    return NeuralEngine


# ---------------------------------------------------------------------------
# System definitions
# ---------------------------------------------------------------------------
def is_multi_aspect(qa: dict) -> bool:
    return (len(qa["concept_ids"]) >= 2) or qa["asks_prereq"] or qa["asks_downstream"]


def run_system(sysname: str, eng, neural: Neural, emb: str, q: dict, params: dict) -> dict:
    """Runs ONE system end-to-end for one query (retrieval + its own abstention decision). Returns raw outputs."""
    text = q["query"]
    rec = {"qid": q["qid"], "split": q["split"]}
    feats = None
    if sysname in ("hybrid_rrf_rerank_no_abstain", "score_threshold", "score_threshold_g2"):
        out = eng.query(text, architecture_mode="Hybrid_RRF_Rerank", use_cache=False)
    elif sysname == "flat_sufficiency_bare_nli":
        out = eng.query(text, architecture_mode="Flat_Sufficiency_RAG", use_cache=False)
    elif sysname == "unqualified_graphrag_eq3":
        out = eng.query(text, architecture_mode="Unqualified_GraphRAG", use_cache=False)
    elif sysname in ("archipelago_f2_eq3", "archipelago_f2_eq3_nogate"):
        out = eng.query(text, architecture_mode="R-B+G1..G4", use_cache=False)
    elif sysname == "f2_graph_gated_multi_only":
        qa = eng.resolve_query_concepts(text)
        mode = "R-B+G1..G4" if is_multi_aspect(qa) else "Hybrid_RRF_Rerank"
        out = eng.query(text, architecture_mode=mode, use_cache=False)
        rec["graph_used"] = mode == "R-B+G1..G4"
    elif sysname == "f2_graph_as_rerank":
        base = eng.query(text, architecture_mode="Hybrid_RRF_Rerank", top_k=25, use_cache=False)
        qa = base["query_analysis"]
        ranked = [(r["unit_id"], r["score"]) for r in base["results"]]
        boosts = {}
        if not qa["is_simple_lookup"] and qa["concept_ids"]:
            g = eng._branch_graph(qa["concept_ids"], True, True)
            boosts = dict(g["ranked_units"])
            rec["poison_leak"] = bool(g["poison_edge_leaked"])
        lam = 1.0  # fixed a priori (not tuned on any benchmark)
        rescored = sorted(((u, s + lam * boosts.get(u, 0.0)) for u, s in ranked), key=lambda x: -x[1])[:10]
        meta = eng.bundle.passage_meta
        out = {"results": [{"unit_id": u, "score": s, "title": meta[u]["title"], "text": meta[u]["text"], "modality": meta[u]["modality"]} for u, s in rescored],
               "graph_navigation": {"poison_edge_leaked": rec.get("poison_leak", False)}, "query_analysis": qa}
    else:
        raise ValueError(sysname)

    res = out["results"]
    rec["top10"] = [r["unit_id"] for r in res[:10]]
    rec["top1_score"] = float(res[0]["score"]) if res else -10.0
    rec["poison_leak"] = bool(out["graph_navigation"]["poison_edge_leaked"])
    rec["is_simple_lookup"] = out["query_analysis"]["is_simple_lookup"]
    rec["n_concepts"] = len(out["query_analysis"]["concept_ids"])
    rec["gates"] = out.get("gates_triggered", [])
    rec["_results"] = res

    # abstention decision
    if sysname in ("hybrid_rrf_rerank_no_abstain", "f2_graph_gated_multi_only", "f2_graph_as_rerank"):
        rec["p_suf"], rec["pred"] = None, 1
    elif sysname == "score_threshold":
        rec["p_suf"] = params["st_prob"](rec["top1_score"]) if params.get("st_prob") else None
        rec["pred"] = int(rec["top1_score"] >= params["tau_ce"])
    elif sysname == "score_threshold_g2":
        gap, _ = neural.g2_check(text, [r["score"] for r in res[:5]], [r["unit_id"] for r in res[:5]])
        rec["g2_gap"] = int(gap)
        p = params["st_prob"](rec["top1_score"]) if params.get("st_prob") else None
        rec["p_suf"] = None if p is None else (min(p, 0.05) if gap else p)
        rec["pred"] = int(rec["top1_score"] >= params["tau_ce"] and not gap)
    else:
        feats = neural.recipe_features(emb, text)
        rec["features"] = {k: v for k, v in feats.items() if k != "top5_ids"}
        rec["recipe_top5"] = feats["top5_ids"]
        if sysname == "flat_sufficiency_bare_nli":
            p = params["bare_prob"](feats) if params.get("bare_prob") else None
            rec["p_suf"] = p
            rec["pred"] = None if p is None else int(p >= 0.5)
        else:
            p = eq3_prob(feats)
            if sysname != "archipelago_f2_eq3_nogate" and feats["g2_corpus_gap"] > 0.5:
                p = min(p, 0.05)  # Packet-2B G2 hard gate (same rule as Packet2B_G2_Gated_Claim_NLI)
            rec["p_suf"] = p
            rec["pred"] = int(p >= 0.5)
    return rec


SYSTEMS_L1 = [
    ("hybrid_rrf_rerank_no_abstain", "Hybrid RRF + Reranker (No Abstain)"),
    ("flat_sufficiency_bare_nli", "Flat Sufficiency (BGE + Bare NLI)"),
    ("score_threshold", "BGE Score-Threshold Alone"),
    ("score_threshold_g2", "BGE Score-Threshold + G2"),
    ("unqualified_graphrag_eq3", "Unqualified GraphRAG + BGE (No S7, Eq.3)"),
    ("archipelago_f2_eq3", "Archipelago F2 (G2 + Claim NLI, Eq.3)"),
    ("archipelago_f2_eq3_nogate", "Archipelago F2 (Eq.3 without hard G2 gate) [sensitivity]"),
    ("f2_graph_gated_multi_only", "F2 retrieval: graph injection gated to multi-aspect queries [L3c]"),
    ("f2_graph_as_rerank", "F2 retrieval: graph-as-rerank boost, no injection [L3b]"),
]


def timed_pass(sysname, eng, neural, emb, queries, warm, params):
    for q in warm:  # warm-up, discarded
        run_system(sysname, eng, neural, emb, q, params)
    recs = []
    for q in queries:
        sync()
        t0 = time.perf_counter()
        r = run_system(sysname, eng, neural, emb, q, params)
        sync()
        r["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        recs.append(r)
    return recs


def lat_summary(recs):
    a = np.array([r["latency_ms"] for r in recs])
    return {"p50_ms": round(float(np.percentile(a, 50)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2),
            "mean_ms": round(float(a.mean()), 2), "std_ms": round(float(a.std(ddof=1)), 2), "n_timed": len(a)}


def retrieval_metrics(recs, qmap, bundle):
    per = {}
    for r in recs:
        q = qmap[r["qid"]]
        asp, nd = score_aspect_cov_and_ndcg(q, r["_results"], bundle.passage_meta)
        per[r["qid"]] = {"split": q["split"], "aspect_cov10": asp, "ndcg10": nd}
    def mean(split, key):
        v = [x[key] for x in per.values() if x["split"] == split]
        return round(float(np.mean(v)), 4) if v else None
    return per, {"ndcg10_simple": mean("SIMPLE", "ndcg10"), "ndcg10_multi": mean("MULTI_NAV", "ndcg10"),
                 "aspect_cov10_multi": mean("MULTI_NAV", "aspect_cov10"), "aspect_cov10_simple": mean("SIMPLE", "aspect_cov10")}


def abstention_metrics(recs, qmap):
    y = [1 if qmap[r["qid"]]["gold_sufficiency"] == "SUPPORTED" else 0 for r in recs]
    pred = [r["pred"] for r in recs]
    if any(p is None for p in pred):
        return None
    cls = [r["split"] for r in recs]
    ans = [(p == 1) for p, c in zip(pred, cls) if c in ("SIMPLE", "MULTI_NAV")]
    nei = [(p == 0) for p, c in zip(pred, cls) if c == "HARD_NEI"]
    ood = [(p == 0) for p, c in zip(pred, cls) if c == "OOD_GAP"]
    correct = [int(p == t) for p, t in zip(pred, y)]
    out = {"overall": kn(sum(correct), len(correct)), "answerable_recall": kn(sum(ans), len(ans)),
           "hard_nei_recall": kn(sum(nei), len(nei)), "ood_gap_recall": kn(sum(ood), len(ood))}
    probs = [r["p_suf"] for r in recs]
    if all(p is not None for p in probs):
        out["ece_10bin"] = compute_ece(probs, y)
        out["aurc"] = compute_aurc([p if d == 1 else 1 - p for p, d in zip(probs, pred)], correct)
    else:  # always-answer system: constant confidence 1.0
        out["ece_10bin"] = compute_ece([1.0] * len(y), y)
        out["aurc"] = compute_aurc([1.0] * len(y), correct)
    out["_correct"] = correct
    return out


def fit_dev_params(dev_feat_recs, dev_hyb_recs, dev_qmap):
    """All fitting uses ONLY the 60 dev queries. Returns frozen params for held-out + 5-fold OOF dev predictions."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    y = np.array([1 if dev_qmap[r["qid"]]["gold_sufficiency"] == "SUPPORTED" else 0 for r in dev_hyb_recs])
    top = np.array([r["top1_score"] for r in dev_hyb_recs])

    def best_threshold(scores, yy):
        best, bb = 0.0, -1
        for c in np.linspace(scores.min(), scores.max(), 300):
            pr = (scores >= c).astype(int)
            tp = ((pr == 1) & (yy == 1)).sum(); fn = ((pr == 0) & (yy == 1)).sum()
            tn = ((pr == 0) & (yy == 0)).sum(); fp = ((pr == 1) & (yy == 0)).sum()
            bal = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
            if bal > bb:
                bb, best = bal, float(c)
        return best, float(bb)

    tau, bal = best_threshold(top, y)
    sc1 = StandardScaler().fit(top.reshape(-1, 1))
    lr1 = LogisticRegression(C=1.0, class_weight="balanced", random_state=42).fit(sc1.transform(top.reshape(-1, 1)), y)
    st_prob = lambda s: float(lr1.predict_proba(sc1.transform([[s]]))[0, 1])

    Xb = np.array([[r["features"][k] for k in ("max_entail", "max_margin", "top_ce", "tok_cov")] for r in dev_feat_recs])
    yb = np.array([1 if dev_qmap[r["qid"]]["gold_sufficiency"] == "SUPPORTED" else 0 for r in dev_feat_recs])
    scb = StandardScaler().fit(Xb)
    lrb = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000).fit(scb.transform(Xb), yb)
    bare_prob = lambda f: float(lrb.predict_proba(scb.transform([[f["max_entail"], f["max_margin"], f["top_ce"], f["tok_cov"]]]))[0, 1])

    # 5-fold stratified OOF on dev (submission-check folds: StratifiedKFold(5, shuffle, 42) on split labels)
    splits = [dev_qmap[r["qid"]]["split"] for r in dev_hyb_recs]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = {"tau": np.zeros(len(y)), "st_p": np.zeros(len(y)), "bare_p": np.zeros(len(y))}
    for tr, te in skf.split(top.reshape(-1, 1), splits):
        t_tr, _ = best_threshold(top[tr], y[tr])
        oof["tau"][te] = t_tr
        s = StandardScaler().fit(top[tr].reshape(-1, 1))
        l = LogisticRegression(C=1.0, class_weight="balanced", random_state=42).fit(s.transform(top[tr].reshape(-1, 1)), y[tr])
        oof["st_p"][te] = l.predict_proba(s.transform(top[te].reshape(-1, 1)))[:, 1]
        s2 = StandardScaler().fit(Xb[tr])
        l2 = LogisticRegression(C=1.0, class_weight="balanced", random_state=42, max_iter=1000).fit(s2.transform(Xb[tr]), yb[tr])
        oof["bare_p"][te] = l2.predict_proba(s2.transform(Xb[te]))[:, 1]
    frozen = {"tau_ce": tau, "tau_ce_dev_balanced_acc": round(bal, 4), "tau_fit": "balanced-accuracy grid (300 pts) on dev-60 Hybrid top-1 BGE CE score",
              "score_threshold_logit": {"mean": float(sc1.mean_[0]), "std": float(sc1.scale_[0]), "b0": float(lr1.intercept_[0]), "b": float(lr1.coef_[0][0])},
              "bare_nli_logit": {"features": ["max_entail", "max_margin", "top_ce", "tok_cov"], "mean": scb.mean_.round(4).tolist(), "std": scb.scale_.round(4).tolist(),
                                 "b0": round(float(lrb.intercept_[0]), 4), "b": lrb.coef_[0].round(4).tolist()}}
    return frozen, {"st_prob": st_prob, "bare_prob": bare_prob, "tau_ce": tau}, oof, {r["qid"]: i for i, r in enumerate(dev_hyb_recs)}


def strip(recs):
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in recs]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stored-dev-features", type=Path, required=True)
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test: few queries")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    T0 = time.perf_counter()
    log = {"device": DEVICE, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
           "torch": torch.__version__, "models": {"embedders": {k: v["model"] for k, v in EMBEDDERS.items()}, "reranker": RERANKER, "nli": NLI, "llm": LLM},
           "sha256": {"db": sha256_file(DB), "dev": sha256_file(DEV), "heldout": sha256_file(HELDOUT)}}
    assert log["sha256"]["heldout"] == HELDOUT_SHA, "HELD-OUT SHA MISMATCH"
    import transformers, sentence_transformers
    log["versions"] = {"transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__}

    dev = load_json(DEV)
    ho = load_json(HELDOUT)
    if args.quick:
        dev = dev[:6] + [q for q in dev if q["split"] in ("HARD_NEI", "OOD_GAP")][:4] + [q for q in dev if q["split"] == "MULTI_NAV"][:4]
        ho = ho[:3] + ho[10:12] + ho[20:22]
    dq = {q["qid"]: q for q in dev}
    hq = {q["qid"]: q for q in ho}
    warm = dev[:5]

    td = tempfile.mkdtemp()
    ing, bundle, base_eng = build_cpu_engine(Path(td))
    neural = Neural(bundle, ing.con)
    NeuralEngine = make_engine_class()
    NeuralEngine.neural = neural

    results = {"log": log, "embedders": {}}
    for emb in EMBEDDERS:
        print(f"\n===== embedder {emb} =====", flush=True)
        eng = NeuralEngine(ing.con, bundle)
        eng.emb = emb
        R = {"dev": {}, "heldout": {}}
        # ---- dev pass for systems that do not need fitted params ----
        params0 = {"tau_ce": 0.0}
        for s in ("hybrid_rrf_rerank_no_abstain", "archipelago_f2_eq3", "archipelago_f2_eq3_nogate", "unqualified_graphrag_eq3",
                  "f2_graph_gated_multi_only", "f2_graph_as_rerank"):
            R["dev"][s] = timed_pass(s, eng, neural, emb, dev, warm, params0)
            print(f"[{emb}] dev {s}: {lat_summary(R['dev'][s])}", flush=True)
        # recipe-feature reproduction check vs stored dev features (valid for arctic only)
        stored = {r["query_id"]: r for r in load_json(args.stored_dev_features)["per_query"]}
        diffs = defaultdict(list)
        for r in R["dev"]["archipelago_f2_eq3"]:
            st = stored.get(r["qid"])
            if st:
                for k in ("max_entail", "max_margin", "top_ce", "tok_cov"):
                    diffs[k].append(abs(r["features"][k] - float(st[k])))
                diffs["g2_flip"].append(int((r["features"]["g2_corpus_gap"] > 0.5) != bool(st["g2_corpus_gap"])))
        repro = {k: {"max_abs_diff": round(float(np.max(v)), 5), "mean_abs_diff": round(float(np.mean(v)), 5)} for k, v in diffs.items() if k != "g2_flip"}
        repro["g2_flips"] = int(sum(diffs["g2_flip"]))
        repro["n"] = len(diffs["g2_flip"])
        print(f"[{emb}] dev feature reproduction vs stored Track-A features: {repro}", flush=True)

        # ---- fit dev-only params (score threshold, bare NLI) ----
        frozen, params, oof, oof_idx = fit_dev_params(R["dev"]["archipelago_f2_eq3"], R["dev"]["hybrid_rrf_rerank_no_abstain"], dq)
        for s in ("flat_sufficiency_bare_nli", "score_threshold", "score_threshold_g2"):
            R["dev"][s] = timed_pass(s, eng, neural, emb, dev, warm, params)
            print(f"[{emb}] dev {s}: {lat_summary(R['dev'][s])}", flush=True)
        # replace dev predictions of fitted systems by 5-fold OOF predictions (no in-sample dev numbers)
        for r in R["dev"]["score_threshold"]:
            i = oof_idx[r["qid"]]; r["pred"] = int(r["top1_score"] >= oof["tau"][i]); r["p_suf"] = float(oof["st_p"][i]); r["dev_eval"] = "OOF5"
        for r in R["dev"]["score_threshold_g2"]:
            i = oof_idx[r["qid"]]; r["pred"] = int(r["top1_score"] >= oof["tau"][i] and not r["g2_gap"]); r["p_suf"] = min(float(oof["st_p"][i]), 0.05) if r["g2_gap"] else float(oof["st_p"][i]); r["dev_eval"] = "OOF5"
        for r in R["dev"]["flat_sufficiency_bare_nli"]:
            i = oof_idx[r["qid"]]; r["p_suf"] = float(oof["bare_p"][i]); r["pred"] = int(r["p_suf"] >= 0.5); r["dev_eval"] = "OOF5"

        # ---- held-out: frozen params only ----
        for s, _ in SYSTEMS_L1:
            R["heldout"][s] = timed_pass(s, eng, neural, emb, ho, warm, params)
            print(f"[{emb}] heldout {s}: {lat_summary(R['heldout'][s])}", flush=True)

        # ---- summaries ----
        summ = {"frozen_dev_params": frozen, "dev_feature_reproduction_vs_stored_trackA": repro, "dev": {}, "heldout": {}}
        for part, qmap in (("dev", dq), ("heldout", hq)):
            per_ret = {}
            for s, label in SYSTEMS_L1:
                recs = R[part][s]
                pr, agg = retrieval_metrics(recs, qmap, bundle)
                per_ret[s] = pr
                ab = abstention_metrics(recs, qmap)
                leaks = sum(r["poison_leak"] for r in recs)
                summ[part][s] = {"label": label, "latency": lat_summary(recs), "retrieval": agg,
                                 "abstention": None if ab is None else {k: v for k, v in ab.items() if k != "_correct"},
                                 "abstention_eval": ("dev in-sample: frozen Eq.3 was fit on these 60 queries" if (part == "dev" and "eq3" in s) else
                                                     "dev 5-fold OOF" if (part == "dev" and s in ("score_threshold", "score_threshold_g2", "flat_sufficiency_bare_nli")) else
                                                     "frozen dev-60 params, no refit" if part == "heldout" else "n/a"),
                                 "poison_asr": kn(leaks, len(recs)),
                                 "_correct": None if ab is None else ab["_correct"]}
            # paired tests vs Hybrid on MULTI_NAV (and SIMPLE on dev)
            tests = []
            base = "hybrid_rrf_rerank_no_abstain"
            for s, _ in SYSTEMS_L1:
                if s == base or s in ("archipelago_f2_eq3_nogate", "score_threshold", "score_threshold_g2", "flat_sufficiency_bare_nli"):
                    continue  # identical retrieval to Hybrid (or duplicate of F2 retrieval)
                for split in (("SIMPLE", "MULTI_NAV") if part == "dev" else ("MULTI_NAV",)):
                    qids = [qid for qid, v in per_ret[base].items() if v["split"] == split]
                    for metric in ("ndcg10", "aspect_cov10"):
                        a = [per_ret[s][q][metric] for q in qids]
                        b = [per_ret[base][q][metric] for q in qids]
                        tests.append({"system": s, "vs": base, "split": split, "metric": metric, "n": len(qids), **paired_bootstrap(a, b), "wilcoxon_p": wilcoxon_p(a, b)})
            for t, ph in zip(tests, holm([t["wilcoxon_p"] for t in tests])):
                t["holm_p"] = ph
            summ[part]["_paired_tests_vs_hybrid"] = tests
            summ[part]["_per_query_retrieval"] = per_ret
        # McNemar F2 vs Hybrid+ScoreThreshold on held-out abstention decisions
        a = summ["heldout"]["archipelago_f2_eq3"]["_correct"]
        b = summ["heldout"]["score_threshold"]["_correct"]
        summ["heldout"]["_mcnemar_f2_vs_score_threshold"] = mcnemar_exact(a, b)
        b2 = summ["heldout"]["score_threshold_g2"]["_correct"]
        summ["heldout"]["_mcnemar_f2_vs_score_threshold_g2"] = mcnemar_exact(a, b2)
        for part in ("dev", "heldout"):
            for s, _ in SYSTEMS_L1:
                summ[part][s].pop("_correct", None)
        summ["per_query"] = {part: {s: strip(R[part][s]) for s, _ in SYSTEMS_L1} for part in ("dev", "heldout")}
        # simple-lookup diagnostic (L3)
        diag = []
        for r_f2, r_h in zip(R["dev"]["archipelago_f2_eq3"], R["dev"]["hybrid_rrf_rerank_no_abstain"]):
            if r_f2["split"] != "SIMPLE":
                continue
            q = dq[r_f2["qid"]]
            toks = len(re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", q["query"].lower()))
            diag.append({"qid": r_f2["qid"], "query": q["query"], "is_simple_lookup": r_f2["is_simple_lookup"], "n_concepts": r_f2["n_concepts"],
                         "gates": r_f2["gates"], "ndcg_f2": summ["dev"]["_per_query_retrieval"]["archipelago_f2_eq3"][r_f2["qid"]]["ndcg10"],
                         "ndcg_hybrid": summ["dev"]["_per_query_retrieval"][ "hybrid_rrf_rerank_no_abstain"][r_f2["qid"]]["ndcg10"],
                         "top10_same_as_hybrid": r_f2["top10"] == r_h["top10"]})
        summ["simple_lookup_diagnostic_dev"] = diag
        R["_summary"] = summ
        results["embedders"][emb] = summ
        results["_raw_" + emb] = R  # kept in memory for L4

    # ---------------- NLI scale diagnostic (M5) ----------------
    print("\n[M5] NLI scale diagnostic", flush=True)
    con = ing.con
    rows = con.execute("""SELECT e.quote_span, e.passage_id, r.relation_type, r.qualification_state, c1.canonical_name h, c2.canonical_name t, p.text ptxt
                          FROM evidence_references e JOIN relationships r ON e.relationship_id=r.relationship_id
                          JOIN concepts c1 ON r.head_concept_id=c1.concept_id JOIN concepts c2 ON r.tail_concept_id=c2.concept_id
                          LEFT JOIN passages p ON p.passage_id=e.passage_id""").fetchall()
    phr = {"prerequisite_of": "is a prerequisite for understanding", "part_of": "is a component or part of", "extends": "extends or builds upon",
           "uses_method": "uses or applies", "contrasts_with": "contrasts with or is an alternative to", "implements": "implements", "evaluates_on": "is evaluated on"}
    def mean_ent(prem, hyp):
        out = []
        for i in range(0, len(prem), 32):
            p, _ = neural.nli_probs(prem[i:i+32], hyp[i:i+32]); out += p[:, neural.ent].tolist()
        return out
    diag_rows = {}
    for state in ("VERIFIED_ACTIVE", "REVERSIBLY_QUARANTINED"):
        sub = [r for r in rows if r["qualification_state"] == state]
        t_p2 = [f"{r['h']} has relation '{r['relation_type'].replace('_', ' ')}' to {r['t']}." for r in sub]
        t_v2 = [f"{r['h']} {phr.get(r['relation_type'], 'relates to')} {r['t']}." for r in sub]
        q = [r["quote_span"] for r in sub]
        full = [r["ptxt"] or r["quote_span"] for r in sub]
        diag_rows[state] = {"n_evidence_rows": len(sub),
                            "packet2_template_on_quote_span": round(float(np.mean(mean_ent(q, t_p2))), 4),
                            "v2_template_on_quote_span": round(float(np.mean(mean_ent(q, t_v2))), 4),
                            "v2_template_on_full_passage": round(float(np.mean(mean_ent(full, t_v2))), 4),
                            "quote_span_len_chars_mean": round(float(np.mean([len(x) for x in q])), 1)}
    results["nli_scale_diagnostic"] = diag_rows
    print(json.dumps(diag_rows, indent=1), flush=True)

    # ---------------- L4 (GPU parts): relevance pool + citations ----------------
    emb = "bge-small"
    R = results["_raw_" + emb]
    rng = random.Random(42)
    dev_multi = sorted(q["qid"] for q in dev if q["split"] == "MULTI_NAV")
    dev_pick = sorted(rng.sample(dev_multi, min(10, len(dev_multi))))
    ho_multi = sorted(q["qid"] for q in ho if q["split"] == "MULTI_NAV")
    pool_sys = {"hybrid_rrf_rerank_no_abstain": "Hybrid", "unqualified_graphrag_eq3": "Unqualified_GraphRAG",
                "archipelago_f2_eq3": "Archipelago_F2", "f2_graph_as_rerank": "Graph_as_Rerank"}
    pool = []
    for part, qids, qmap in (("heldout", ho_multi, hq), ("dev", dev_pick, dq)):
        for qid in qids:
            seen = {}
            for s, sname in pool_sys.items():
                r = next(x for x in R[part][s] if x["qid"] == qid)
                for rank, u in enumerate(r["top10"][:5], 1):
                    seen.setdefault(u, []).append(f"{sname}@{rank}")
            items = list(seen.items())
            rng.shuffle(items)
            for u, srcs in items:
                pool.append({"query_id": qid, "set": part, "query_text": qmap[qid]["query"], "passage_id": u, "systems_ranks": ";".join(srcs)})
    results["l4_relevance_pool"] = {"rows": pool, "dev_multi_sampled_seed42": dev_pick, "heldout_multi": ho_multi}

    cits = []
    if not args.skip_llm:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        print("\n[L4] loading Qwen for grounded answers", flush=True)
        tok = AutoTokenizer.from_pretrained(LLM)
        llm = AutoModelForCausalLM.from_pretrained(LLM, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16), device_map="auto")
        meta = bundle.passage_meta
        targets = [(part, r) for part in ("heldout", "dev") for r in R[part]["archipelago_f2_eq3"] if r["pred"] == 1]
        for part, r in targets:
            q = (hq if part == "heldout" else dq)[r["qid"]]
            ev = r["top10"][:3]
            block = "\n".join(f"[{u}] {meta[u]['title']}: {meta[u]['text'][:600]}" for u in ev)
            prompt = ("Answer the question using ONLY the evidence passages. Write 2-4 short sentences. End every sentence with the ID of the "
                      "passage that supports it in square brackets, e.g. [psg_abc]. If the evidence does not answer the question, reply ABSTAIN.\n\n"
                      f"Question: {q['query']}\n\nEvidence:\n{block}")
            msgs = [{"role": "user", "content": prompt}]
            enc = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(llm.device)
            with torch.no_grad():
                g = llm.generate(**enc, max_new_tokens=220, do_sample=False)
            ans = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            for sent in re.split(r"(?<=[.!?\]])\s+", ans):
                ids = re.findall(r"\[((?:psg|meta)_[A-Za-z0-9_-]+)\]", sent)
                clean = re.sub(r"\s*\[(?:psg|meta)_[A-Za-z0-9_-]+\]", "", sent).strip()
                for cid in ids:
                    cits.append({"query_id": r["qid"], "set": part, "category": q["split"], "query_text": q["query"], "system": "Archipelago_F2+Qwen2.5-7B",
                                 "sentence": clean, "cited_passage_id": cid, "in_packet": cid in ev, "in_corpus": cid in meta,
                                 "cited_passage_text": meta[cid]["text"] if cid in meta else ""})
        ok = [c for c in cits if c["in_corpus"] and c["sentence"]]
        for i in range(0, len(ok), 16):
            b = ok[i:i+16]
            p, _ = neural.nli_probs([c["cited_passage_text"][:1500] for c in b], [c["sentence"] for c in b])
            for c, pp in zip(b, p):
                c["nli_entail_prob"] = round(float(pp[neural.ent]), 4)
        print(f"[L4] {len(cits)} citation pairs from {len(targets)} answered queries", flush=True)
    results["l4_citations_all"] = cits

    for k in list(results):
        if k.startswith("_raw_"):
            del results[k]
    results["log"]["wall_clock_s"] = round(time.perf_counter() - T0, 1)
    (args.out / "sprint_gpu_results.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(f"\n[DONE] wall {results['log']['wall_clock_s']} s", flush=True)


if __name__ == "__main__":
    main()
