"""
Archipelago F2 — Lor GPU Packet 1:
Neural Dense Retrieval (BAAI/bge-small-en-v1.5) + Cross-Encoder Reranking (BAAI/bge-reranker-base).
Replaces deterministic TF-IDF+SVD dense projection on GPU while preserving frozen SQLite epoch parity.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer


def load_units(db_path: Path) -> tuple[list[str], list[str], dict[str, dict]]:
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    rows = con.execute(
        """SELECT p.passage_id AS unit_id, r.title, p.section_title, p.text, p.domain, p.modality
           FROM passages p JOIN resources r ON p.resource_id = r.resource_id
           ORDER BY p.passage_id"""
    ).fetchall()
    lib_rows = con.execute(
        """SELECT ('meta_' || r.resource_id) AS unit_id, r.title,
                  'Library Catalog Holding' AS section_title, r.bib_metadata_text AS text,
                  s.domain, r.resource_type AS modality
           FROM resources r JOIN sources s ON r.source_id = s.source_id
           WHERE r.resource_type = 'LIBRARY_HOLDING_METADATA_ONLY'
           ORDER BY r.resource_id"""
    ).fetchall()
    con.close()
    units = list(rows) + list(lib_rows)
    ids = [u["unit_id"] for u in units]
    texts = [f"{u['title']} — {u['section_title']}: {u['text']}" for u in units]
    meta = {u["unit_id"]: dict(u) for u in units}
    return ids, texts, meta


def dcg_at_k(rels: list[float], k: int = 10) -> float:
    return sum(r / np.log2(i + 2) for i, r in enumerate(rels[:k]))


def ndcg_at_k(rels: list[float], k: int = 10) -> float:
    ideal = sorted(rels, reverse=True)
    idcg = dcg_at_k(ideal, k)
    return float(dcg_at_k(rels, k) / idcg) if idcg > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bi-encoder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--reranker", default="BAAI/bge-reranker-base")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Packet 1] Device={device}, BiEncoder={args.bi_encoder}, Reranker={args.reranker}")

    unit_ids, unit_texts, unit_meta = load_units(args.db)
    queries = json.loads(args.benchmark.read_text(encoding="utf-8"))
    print(f"[Packet 1] Loaded {len(unit_ids)} retrieval units and {len(queries)} benchmark queries.")

    t0 = time.perf_counter()
    bi = SentenceTransformer(args.bi_encoder, device=device)
    embs = bi.encode(unit_texts, batch_size=args.batch_size, normalize_embeddings=True, show_progress_bar=True)
    embs = np.asarray(embs, dtype=np.float32)
    np.save(args.out_dir / "passage_bge_embeddings.npy", embs)
    (args.out_dir / "unit_ids.json").write_text(json.dumps(unit_ids), encoding="utf-8")
    enc_sec = time.perf_counter() - t0

    reranker = CrossEncoder(args.reranker, device=device)

    per_query = []
    latencies_ms = []
    for q in queries:
        tq = time.perf_counter()
        q_emb = bi.encode([q["query"]], normalize_embeddings=True)[0]
        sims = embs @ q_emb
        top30 = np.argsort(sims)[::-1][:30]
        pairs = [(q["query"], unit_texts[i][:1200]) for i in top30]
        ce_scores = reranker.predict(pairs, batch_size=32)
        order = np.argsort(ce_scores)[::-1][:10]
        ranked_ids = [unit_ids[top30[i]] for i in order]
        ranked_scores = [float(ce_scores[i]) for i in order]
        lat_ms = (time.perf_counter() - tq) * 1000.0
        latencies_ms.append(lat_ms)

        # Compute concept-aspect hit coverage on top-10
        expected_terms = [t.lower() for t in q.get("expected_concepts", [])]
        aspect_hits = 0
        rels = []
        for uid in ranked_ids:
            txt_l = unit_meta[uid]["text"].lower() + " " + unit_meta[uid]["title"].lower()
            hit_cnt = sum(1 for term in expected_terms if term in txt_l)
            rels.append(min(2.0, float(hit_cnt)))
        if expected_terms:
            joined_top10 = " ".join((unit_meta[uid]["text"] + " " + unit_meta[uid]["title"]).lower() for uid in ranked_ids)
            aspect_hits = sum(1 for term in expected_terms if term in joined_top10) / len(expected_terms)
        per_query.append({
            "query_id": q["query_id"],
            "query_class": q["query_class"],
            "top10_unit_ids": ranked_ids,
            "top10_ce_scores": ranked_scores,
            "ndcg10_proxy": round(ndcg_at_k(rels, 10), 4),
            "aspect_cov10": round(float(aspect_hits), 4),
            "latency_ms": round(lat_ms, 2),
        })

    multi = [r for r in per_query if r["query_class"] == "MULTI_NAV"]
    simple = [r for r in per_query if r["query_class"] == "SIMPLE"]
    summary = {
        "device": device,
        "bi_encoder": args.bi_encoder,
        "reranker": args.reranker,
        "corpus_encode_seconds": round(enc_sec, 2),
        "n_units": len(unit_ids),
        "n_queries": len(queries),
        "ndcg10_simple": round(float(np.mean([r["ndcg10_proxy"] for r in simple])), 4) if simple else 0.0,
        "ndcg10_multi": round(float(np.mean([r["ndcg10_proxy"] for r in multi])), 4) if multi else 0.0,
        "aspect_cov10_multi": round(float(np.mean([r["aspect_cov10"] for r in multi])), 4) if multi else 0.0,
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "per_query": per_query,
    }
    (args.out_dir / "bge_retrieval_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_query"}, indent=2))


if __name__ == "__main__":
    main()
