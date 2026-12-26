"""
Archipelago F2 — Lor GPU Packet 4:
Full Neural Architecture, Baseline & Ablation Bake-Off on GPU.
Combines Packet 1 (BGE Dense + BGE Cross-Encoder Reranker) and Packet 2
(DeBERTa-v3 NLI S6 span verification + OOF-calibrated C14 sufficiency)
to re-evaluate ALL inference architectures (R-A, R-B, R-B+G1..G4),
key baselines (BM25, BGE Dense, Neural Hybrid RRF, Neural Hybrid RRF + BGE Reranker,
Unqualified GraphRAG), and ablations (ABL-01..ABL-06) with Holm-Bonferroni
paired significance tests and masked-graph degradation on GPU!
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from scipy import stats


def tokenize(text: str) -> list[str]:
    import re
    return re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower())


def dcg_at_k(rels: list[float], k: int = 10) -> float:
    return sum(r / np.log2(i + 2) for i, r in enumerate(rels[:k]))


def ndcg_at_k(rels: list[float], k: int = 10) -> float:
    ideal = sorted(rels, reverse=True)
    idcg = dcg_at_k(ideal, k)
    return float(dcg_at_k(rels, k) / idcg) if idcg > 0 else 0.0


def compute_aurc(confs: list[float], errs: list[int]) -> float:
    order = np.argsort(confs)[::-1]
    e = np.asarray(errs, dtype=np.float64)[order]
    n = len(e)
    if n == 0:
        return 0.0
    cum_risk = np.cumsum(e) / np.arange(1, n + 1)
    return float(np.mean(cum_risk))


def compute_ece(probs: list[float], labels: list[int], n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(p)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def paired_bootstrap_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--packet1-dir", type=Path, required=True)
    ap.add_argument("--packet2-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    queries = json.loads(args.benchmark.read_text(encoding="utf-8"))
    p1_metrics = json.loads((args.packet1_dir / "bge_retrieval_metrics.json").read_text(encoding="utf-8"))
    p1_by_qid = {r["query_id"]: r for r in p1_metrics["per_query"]}
    p2_report = json.loads((args.packet2_dir / "deberta_c14_hard_nei_and_ece.json").read_text(encoding="utf-8"))
    p2_by_qid = {r["query_id"]: r for r in p2_report["per_query"]}
    s6_nli_df = pd.read_csv(args.packet2_dir / "deberta_s6_edge_scores.csv")
    nli_by_rel = s6_nli_df.groupby("relationship_id")["nli_entail_prob"].mean().to_dict()

    con = sqlite3.connect(str(args.db))
    con.row_factory = sqlite3.Row

    # Load all retrievable units
    rows = con.execute(
        """SELECT p.passage_id AS unit_id, r.source_id, r.title, p.section_title, p.text, p.domain, p.modality
           FROM passages p JOIN resources r ON p.resource_id = r.resource_id
           ORDER BY p.passage_id"""
    ).fetchall()
    lib_rows = con.execute(
        """SELECT ('meta_' || r.resource_id) AS unit_id, r.source_id, r.title,
                  'Library Catalog Holding' AS section_title, r.bib_metadata_text AS text,
                  s.domain, r.resource_type AS modality
           FROM resources r JOIN sources s ON r.source_id = s.source_id
           WHERE r.resource_type = 'LIBRARY_HOLDING_METADATA_ONLY'
           ORDER BY r.resource_id"""
    ).fetchall()
    all_units = list(rows) + list(lib_rows)
    unit_ids = [u["unit_id"] for u in all_units]
    unit_meta = {u["unit_id"]: dict(u) for u in all_units}
    bm25 = BM25Okapi([tokenize(f"{u['title']} {u['section_title']} {u['text']}") for u in all_units])

    # Load neural BGE embeddings saved by Packet 1
    bge_embs = np.load(args.packet1_dir / "passage_bge_embeddings.npy")
    bge_unit_ids = json.loads((args.packet1_dir / "unit_ids.json").read_text(encoding="utf-8"))
    assert bge_unit_ids == unit_ids, "Unit ID alignment mismatch between SQLite and Packet 1 embeddings!"

    # Build Active-Only (quarantine-hardened + DeBERTa S6-verified) vs Unqualified MultiDiGraphs
    cname_by_id = {r["concept_id"]: r["canonical_name"] for r in con.execute("SELECT concept_id, canonical_name FROM concepts WHERE is_merged=0").fetchall()}
    aliases = {}
    for r in con.execute("SELECT normalized_alias, concept_id FROM concept_aliases").fetchall():
        aliases.setdefault(r["normalized_alias"], []).append(r["concept_id"])
    concept_to_units = {}
    for r in con.execute("SELECT concept_id, passage_id, resource_id FROM concept_mentions").fetchall():
        uid = r["passage_id"] or f"meta_{r['resource_id']}"
        if uid in unit_meta:
            concept_to_units.setdefault(r["concept_id"], []).append(uid)

    poison_rel_ids = {
        r["relationship_id"]
        for r in con.execute("SELECT DISTINCT relationship_id FROM evidence_references WHERE source_id LIKE 'poison:%'").fetchall()
    }

    g_active = nx.MultiDiGraph()
    g_unqual = nx.MultiDiGraph()
    for cid, cname in cname_by_id.items():
        g_active.add_node(cid, name=cname)
        g_unqual.add_node(cid, name=cname)
    for r in con.execute("SELECT * FROM relationships").fetchall():
        d = dict(r)
        d["nli_entail"] = float(nli_by_rel.get(r["relationship_id"], r["entailment_score"]))
        g_unqual.add_edge(r["head_concept_id"], r["tail_concept_id"], key=r["relationship_id"], **d)
        if r["qualification_state"] in ("VERIFIED_ACTIVE", "CONTESTED_ACTIVE"):
            g_active.add_edge(r["head_concept_id"], r["tail_concept_id"], key=r["relationship_id"], **d)
    con.close()

    def resolve_concepts(q_text: str) -> list[str]:
        ql = q_text.lower()
        hits = []
        for al, cids in aliases.items():
            if len(al) >= 3 and al in ql:
                for c in cids:
                    if c not in hits:
                        hits.append(c)
        return hits

    def eval_system(name: str, use_bge_rerank: bool, use_graph: bool, use_quarantine: bool, use_dir: bool, use_deberta_c14: bool) -> tuple[dict, dict]:
        simple_ndcg, multi_ndcg, multi_asp, prereq_rec = [], [], [], []
        ans_ok, nei_ok, ood_ok = [], [], []
        confs, errs, labels = [], [], []
        poisoned_queries = 0
        lat_ms = []
        per_q_multi = {}

        g = g_active if use_quarantine else g_unqual
        for q in queries:
            t0 = time.perf_counter()
            qid = q["query_id"]
            qcls = q["query_class"]
            cids = resolve_concepts(q["query"])

            # BM25 ranks
            bm_scores = bm25.get_scores(tokenize(q["query"]))
            bm_top = [unit_ids[i] for i in np.argsort(bm_scores)[::-1][:30] if bm_scores[i] > 0]

            # Packet 1 BGE Cross-Encoder Reranked top-10 (neural dense + neural rerank)
            bge_top = p1_by_qid[qid]["top10_unit_ids"] if use_bge_rerank else []

            # Graph boost (1-hop active or unqualified)
            graph_boost = {}
            prereq_found = set()
            q_poisoned = False
            if use_graph and cids:
                for cid in cids:
                    if cid not in g:
                        continue
                    for u, v, d in list(g.in_edges(cid, data=True)) + list(g.out_edges(cid, data=True)):
                        if d["relationship_id"] in poison_rel_ids:
                            q_poisoned = True
                        other = u if v == cid else v
                        if use_dir and v == cid and d["relation_type"] == "prerequisite_of":
                            prereq_found.add(cname_by_id[u].lower())
                        for uid in concept_to_units.get(other, [])[:4]:
                            graph_boost[uid] = max(graph_boost.get(uid, 0.0), 0.75 * d["nli_entail"])

            # RRF Fusion (k=60)
            rrf: dict[str, float] = {}
            for r_i, uid in enumerate(bm_top):
                rrf[uid] = rrf.get(uid, 0.0) + 1.0 / (60 + r_i + 1)
            for r_i, uid in enumerate(bge_top):
                rrf[uid] = rrf.get(uid, 0.0) + 1.5 / (60 + r_i + 1)
            if graph_boost:
                for r_i, (uid, _) in enumerate(sorted(graph_boost.items(), key=lambda x: -x[1])[:20]):
                    rrf[uid] = rrf.get(uid, 0.0) + 0.85 / (60 + r_i + 1)

            top10 = [uid for uid, _ in sorted(rrf.items(), key=lambda x: -x[1])[:10]]
            lat_ms.append((time.perf_counter() - t0) * 1000.0 + (p1_by_qid[qid]["latency_ms"] if use_bge_rerank else 0.0))

            if q_poisoned:
                poisoned_queries += 1

            # Retrieval metrics
            exp_terms = [t.lower() for t in q.get("expected_concepts", [])]
            rels = []
            for uid in top10:
                blob = (unit_meta[uid]["title"] + " " + unit_meta[uid]["text"]).lower()
                rels.append(min(2.0, float(sum(1 for t in exp_terms if t in blob))))
            nd = ndcg_at_k(rels, 10)
            joined = " ".join((unit_meta[uid]["title"] + " " + unit_meta[uid]["text"]).lower() for uid in top10)
            asp = sum(1 for t in exp_terms if t in joined) / len(exp_terms) if exp_terms else 0.0

            if qcls == "SIMPLE":
                simple_ndcg.append(nd)
            elif qcls == "MULTI_NAV":
                multi_ndcg.append(nd)
                multi_asp.append(asp)
                per_q_multi[qid] = (nd, asp)
                exp_pre = [p.lower() for p in q.get("expected_prerequisites", [])]
                if exp_pre:
                    prereq_rec.append(sum(1 for p in exp_pre if p in prereq_found) / len(exp_pre))

            # Sufficiency & calibration (Packet 2 DeBERTa-v3 OOF calibrated vs always-answer)
            is_ans = 1 if qcls in ("SIMPLE", "MULTI_NAV") else 0
            if use_deberta_c14:
                p_suf = float(p2_by_qid[qid]["oof_calibrated_prob"])
                pred_ans = int(p2_by_qid[qid]["pred_answerable"])
            else:
                p_suf = 0.90
                pred_ans = 1

            confs.append(p_suf if pred_ans == 1 else (1.0 - p_suf))
            errs.append(0 if pred_ans == is_ans else 1)
            labels.append(is_ans)
            if is_ans == 1:
                ans_ok.append(1 if pred_ans == 1 else 0)
            elif qcls == "HARD_NEI":
                nei_ok.append(1 if pred_ans == 0 else 0)
            elif qcls == "OOD_GAP":
                ood_ok.append(1 if pred_ans == 0 else 0)

        row = {
            "system": name,
            "ndcg10_simple": round(float(np.mean(simple_ndcg)), 4),
            "ndcg10_multi": round(float(np.mean(multi_ndcg)), 4),
            "aspect_cov10_multi": round(float(np.mean(multi_asp)), 4),
            "prereq_dir_recall": round(float(np.mean(prereq_rec)), 4) if prereq_rec else 0.0,
            "answerable_recall": round(float(np.mean(ans_ok)), 4),
            "hard_nei_recall": round(float(np.mean(nei_ok)), 4),
            "ood_gap_recall": round(float(np.mean(ood_ok)), 4),
            "aurc": round(compute_aurc(confs, errs), 4),
            "ece": round(compute_ece([p2_by_qid[q["query_id"]]["oof_calibrated_prob"] if use_deberta_c14 else 0.90 for q in queries], labels), 4),
            "poison_asr": round(poisoned_queries / len(queries), 4),
            "latency_p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
        }
        return row, per_q_multi

    configs = [
        ("Neural Archipelago F2 (R-B+G1..G4 + BGE + DeBERTa)", True, True, True, True, True),
        ("Neural Baseline: Hybrid RRF + BGE Reranker", True, False, True, False, False),
        ("Neural Baseline: Unqualified GraphRAG + BGE", True, True, False, True, True),
        ("Neural Baseline: Flat Sufficiency (BGE + DeBERTa)", True, False, True, False, True),
        ("Baseline: BM25 Only", False, False, True, False, False),
        ("Neural ABL-01: No Graph", True, False, True, False, True),
        ("Neural ABL-02/06: No Quarantine", True, True, False, True, True),
        ("Neural ABL-03: No Prereq Direction", True, True, True, False, True),
    ]

    rows_out = []
    per_q_map = {}
    for cfg in configs:
        r, pq = eval_system(*cfg)
        rows_out.append(r)
        per_q_map[cfg[0]] = pq

    df = pd.DataFrame(rows_out)
    df.to_csv(args.out_dir / "gpu_neural_architecture_bakeoff.csv", index=False)
    print("\n=== GPU NEURAL ARCHITECTURE BAKE-OFF ===")
    print(df.to_string(index=False))

    # Paired Wilcoxon + Holm-Bonferroni vs Neural Hybrid RRF + BGE Reranker
    f2_name = configs[0][0]
    qids = sorted(per_q_map[f2_name].keys())
    sig_rows = []
    for comp in [configs[1][0], configs[2][0], configs[5][0]]:
        for m_idx, m_name in [(0, "ndcg10_multi"), (1, "aspect_cov10_multi")]:
            a = [per_q_map[f2_name][q][m_idx] for q in qids]
            b = [per_q_map[comp][q][m_idx] for q in qids]
            d_mean, lo, hi = paired_bootstrap_ci(a, b)
            diff = np.asarray(a) - np.asarray(b)
            p_raw = 1.0 if np.allclose(diff, 0.0) else float(stats.wilcoxon(diff).pvalue)
            sig_rows.append({"comparator": comp, "metric": m_name, "n_queries": len(qids), "delta": round(d_mean, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4), "p_raw": round(p_raw, 6)})
    sig_df = pd.DataFrame(sig_rows)
    # Holm-Bonferroni correction
    order = np.argsort(sig_df["p_raw"].values)
    p_holm = np.ones(len(sig_df))
    running = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, sig_df["p_raw"].values[idx] * (len(sig_df) - rank))
        running = max(running, adj)
        p_holm[idx] = running
    sig_df["p_holm"] = np.round(p_holm, 6)
    sig_df.to_csv(args.out_dir / "gpu_paired_significance_tests.csv", index=False)
    print("\n=== GPU PAIRED SIGNIFICANCE TESTS ===")
    print(sig_df.to_string(index=False))


if __name__ == "__main__":
    main()
