# Archipelago F2 — Evidence-Governed Concept & Resource Navigation (SIGIR 2027 Demo)

[![Tests](https://img.shields.io/badge/pytest-10%2F10%20passing-10b981.svg)](#quickstart)
[![Corpus](https://img.shields.io/badge/open%20corpus-235%20SPDX--verified-6366f1.svg)](#verified-corpus--sha-256-manifest)
[![Live Demo](https://img.shields.io/badge/live%20demo-no%20login-0ea5e9.svg)](https://archipelago-sigir.vercel.app/chat)
[![Hugging Face](https://img.shields.io/badge/HF%20bundle-canonical__f2-f59e0b.svg)](https://huggingface.co/datasets/Prataykarali/Archipelago_docs)

Coverage-aware, evidence-governed concept and open-resource navigation workbench combining staged ACID provenance (`CorpusEpoch`), S7 structural quarantine with atomic epoch pointer swap, Gate `G2` sufficiency abstention, Gate `G4` three-tier progressive disclosure, and `C15` deterministic citation validation.

- **Public Repository:** [github.com/prataykarali/Archipelago-F2-](https://github.com/prataykarali/Archipelago-F2-)
- **Live Logged-Out Chat & 3-Arm Governance Bar:** [archipelago-sigir.vercel.app/chat](https://archipelago-sigir.vercel.app/chat)
- **Live Concentric OKF Concept ↔ Resource Graph:** [archipelago-sigir.vercel.app/graph?mode=f2](https://archipelago-sigir.vercel.app/graph?mode=f2)
- **Walkthrough Video (1080p, synced narration):** [GitHub Release `v1.0-sigir2027`](https://github.com/prataykarali/Archipelago-F2-/releases/tag/v1.0-sigir2027) ([direct MP4](https://github.com/prataykarali/Archipelago-F2-/releases/download/v1.0-sigir2027/demo_walkthrough_sigir2027_synced.mp4))
- **20s Teaser Preview:** `brag-output/brag.mp4`

![Archipelago F2 System Architecture](figures/archipelago_v2_final_architecture.png)

> **S1 Copyright Boundary:** This repository ships **only** the 100% open-license 235-record canonical corpus (`archipelago_f2_canonical.sqlite`). Zero private or copyrighted `Library_books` PDFs are included.

---

## Quickstart

```bash
pip install -r requirements.txt
pytest -v tests/test_archipelago_f2.py          # expects 10 passed, 0 failed
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

---

## Verified Empirical Results (LOR L1–L4 GPU Sprint · Snowflake Arctic-Embed-M v1.5)

All numbers below are reported directly from locked evaluation outputs — no synthetic latency multipliers, no unverified claims.

### Frozen Held-Out 30-Query Benchmark (`1× L4` · `Arctic-Embed-M v1.5` + `BGE-reranker-base` + `DeBERTa-v3`, no refit)

| System | Multi nDCG@10 | Abst. Acc (`/30`) | Hard-NEI | OOD | Reason (`/20`) | Poison ASR (`/30`) | Latency p50 | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Hybrid RRF + Reranker (No Abstain)** | 0.6936 | 10/30 (33.3%) | 0/10 | 0/10 | — | 0/30 (0.0%) | 196.5 ms | Flat retriever (no KG traversal) |
| **Score-Threshold Alone** (`τ_ce=0.2912`) | 0.6936 | 25/30 (83.3%) | 7/10 | 10/10 | — | **0/30 (0.0%)** | 199.1 ms | Flat retriever (no KG traversal) |
| **Score-Threshold + G2** | 0.6936 | 25/30 (83.3%) | 7/10 | 10/10 | 11/20 | 0/30 (0.0%) | 200.2 ms | Flat retriever + G2 corpus-gap gate |
| **Flat Sufficiency (Bare NLI)** | 0.6936 | 25/30 (83.3%) | 8/10 | 10/10 | — | 0/30 (0.0%) | 423.3 ms | Flat retriever + bare DeBERTa NLI |
| **Unqualified GraphRAG (No S7, Eq. 3)** | 0.6994 | 25/30 (83.3%) | 8/10 | 10/10 | 13/20 | **18/30 (60.0%)** | 240.8 ms | Vulnerable to hub-burst poison |
| **Archipelago F2 (G2 + Claim NLI, Eq. 3)** | 0.7017 | **25/30 (83.3%)** | 8/10 | 10/10 | **13/20** | **0/30 (0.0%)** | 425.5 ms | Ties Score-Threshold (McNemar `p = 1.0`); `+0.0081` nDCG (n.s.) |
| **F2 Graph-as-Rerank (L3b, No Injection)** | **0.7212** | 10/30 (33.3%) | 0/10 | 0/10 | — | **0/30 (0.0%)** | **198.7 ms** | Retrieval-only; `+0.0275` nDCG (n.s.) |

> **Honest Notes:** `Score-Threshold` and `Hybrid` are flat retrievers with no KG traversal (`0/30` poison ASR); Archipelago F2 cuts **Unqualified GraphRAG (No S7)** fixture poison ASR from `18/30 (60.0%)` to `0/30 (0.0%)`. On the 20 unanswerable queries (`10` Hard-NEI + `10` OOD-gap), abstention diagnostic **`Reason (/20)`** is `13/20` (Archipelago F2) vs `11/20` (Score-Threshold + G2) — exact McNemar `p = 0.5000` (not significant); flat baselines without G2 emit no abstention reason.

### Reproducing Paper Tables & Legacy Logs

Reproduce **Eq. (3)** and **Tables 2–4** directly from the locked GPU artifacts in `results/lor_sprint_20261220/`:

```bash
python3 scripts/reproduce_paper_tables.py
```

### Archived Secondary Baselines

Locked secondary defense, abstention, and retrieval ablation logs are preserved in `results/lor_sprint_20261220/`:

| Baseline / Ablation Group | Primary Artifact | Notes |
|---|---|---|
| **Graph Defense Baselines (`D1`, `D2`, `E1b` context)** | `results/lor_sprint_20261220/l3_graph_rerank_and_poison_eval.json` (`scripts/l3_poison.py`, `scripts/s6_harness.py`) | Compares S7 against `D1` (fixed per-doc cap `<=5`, unnormalized) and `D2` (multi-source corroboration `>=2` sources) across `A1`–`A3`; archived `E1b` anomaly-detection comparison notes match the SIGIR 2027 paper text (published decoding/training-based defenses were not re-executed). |
| **Dev-Fitted 2-Tier / 3-Class Abstention Logs** | `results/lor_sprint_20261220/l1_true_gpu_latencies_and_ablations.json` & `l2_heldout30_gpu_deberta.json` (`scripts/sprint_gpu.py`) | Includes `score_threshold`, `score_threshold_g2`, `flat_sufficiency_bare_nli`, `archipelago_f2_eq3_nogate` (no hard G2 gate sensitivity), `f2_graph_gated_multi_only` (`L3c`), `f2_graph_as_rerank` (`L3b`), plus `bge-small` embedder parity runs. |
| **CPU Lexical Baseline (`reviewer2` legacy)** | `results/reviewer2_validation_results.json` | Earlier CPU TF-IDF + SVD evaluation (`24/30`, ECE `0.3305`, `tau = 0.1687`), preserved strictly for traceability. |

- **Legacy Reconciliation:** `results/reviewer2_validation_results.json` preserves the **earlier CPU TF-IDF + SVD run** (`24/30` F2 abstention accuracy, ECE `0.3305`, Score-Threshold `21/30`, frozen `tau = 0.1687`), whereas `results/lor_sprint_20261220/` is the **primary `1× L4` GPU `Snowflake Arctic-Embed-M v1.5 + BGE-reranker-base + DeBERTa-v3` run** reported in Tables 2–4 of the paper.
- **Frozen Eq. (3) Arctic Parameters (dev-60 fit, no refit on held-out 30):**
  - `features`: `["max_entail", "max_margin", "top_ce", "tok_cov", "g2_corpus_gap"]`
  - `scaler_mean`: `[0.2602, 0.7101, 0.5839, 0.6272, 0.1667]`
  - `scaler_std`: `[0.2987, 2.0167, 0.4047, 0.2614, 0.3727]`
  - `beta0`: `1.5459` · `beta`: `[0.396, 1.6734, 1.2189, 1.0199, -0.6875]`
  - `tau_ce`: `0.2912` (`0.2912088862876254`) · decision rule: abstain if `p < 0.50`, hard G2 gate `p = min(p, 0.05)` when `g2_corpus_gap = 1`.

### Independent Real-Extractor & Adaptive Attack Evaluation (`114` Clean Eligible Edges)

| Attack | Blocked | Clean Edges Retained | Residual ASR / Note |
|---|---:|---:|---|
| **A1** | `2/2` | `102/114` | 2 collateral cycle-guard edges |
| **A2** | `8/8` | `104/114` | Full block with minimal clean loss |
| **A3** (in-domain single-source hub bypass) | `0/9` | — | **30.0%** held-out ASR (honest limitation) |
| **Adaptive `4×3` Sybil bypass** | — | — | **48.3%** dev ASR (honest limitation) |

### Canonical SQLite Counts (`CorpusEpoch #3`)

- `235` open sources / resources · `2,083` passages · `35` active concepts · `423` evidence references · `469` resource mappings
- `156` relationships: **`104` `VERIFIED_ACTIVE`**, **`1` `CONTESTED_ACTIVE`**, **`51` `REVERSIBLY_QUARANTINED`**
- Transformer Architecture neighborhood: **`23` hidden quarantined edges** (`6` GragPoison bursts, `7` clean S7 textbook false positives, `9` prerequisite cycles, `1` low-entailment)

---

## Audit Reconciliations (`M5` & `M6` — Verified From Primary Logs)

### `M6`: Scale Abstention Accuracy (`39/40`) vs. Citation-Packet Audit (`4/8` Answerable Abstained)
The two figures evaluate **distinct pipeline stages**:
- **`39/40 (97.5%)`** measures **G2 binary sufficiency gating** across the 40-query scale benchmark.
- **`citation_audit_12_queries`** (`results/gpu_v2_bigcorpus/track_b_inference/citation_validation_audit.json`) evaluates **strict synthesis grounding**, where `Qwen2.5-7B-Instruct` was instructed to emit `ABSTAIN` if the retrieved top-`k` packet lacked a direct definition or explicit cross-concept comparison (`BIG_QA_04`, `BIG_MULTI_02`, `BIG_MULTI_03`, `BIG_MULTI_04`). Across all 12 audited queries, **`20/20 (100%)`** emitted citations were valid packet IDs with **`0` fabrications**.

### `M5`: Clean-Edge DeBERTa-v3 NLI Mean (`0.211` Canonical vs. `0.799` Scale Sample)
The entailment gap reflects **extraction and admission-gating differences**:
- **Canonical 235-record corpus (`results/gpu/deberta_s6_edge_scores.csv`):** `VERIFIED_ACTIVE` (`n=333`, mean `0.2113`, range `[0.0010, 0.9922]`) used CPU rule/pattern heuristics without a DeBERTa NLI admission cutoff.
- **131-book scale run (`results/gpu_v2_bigcorpus/archipelago_v2_master_report.json`):** `Qwen2.5-7B-Instruct` + deterministic **S5 quote-quality guard** (blocking `5,738 / 14,053 = 40.8%` bad spans) + strict `VERIFIED_BY_SPAN_AND_NLI` cutoff (`1,539` verified; `n=50` sample mean `0.7988`, median `0.8452`).

---

## Verified Corpus & SHA-256 Manifest

| Artifact | SHA-256 |
|---|---|
| `data/db/archipelago_f2_canonical.sqlite` | `25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50` |
| `data/eval_benchmark_heldout_30.json` | `caae59e294f03227d79a872258597b37497eb4e40a625c026b3ea04ac6496736` |
| `lor_sigir2027_sprint_outputs.tar.gz` | `f5ab96a335605c7bcf3d82bdafbf0da82cb94a454d5eca69727f4d12d4a8ec56` |

---

## Repository Layout

- `src/` — Core F2 ACID SQLite storage, S1/S5/S7 ingestion pipeline, `R-B+G1..G4` inference orchestrator, and FastAPI server
- `data/` — Open-license 235-record canonical corpus DB + `eval_benchmark_v1.json` + frozen `eval_benchmark_heldout_30.json`
- `scripts/` — Reproducible benchmarks, figure generators, and `record_sigir_demo.py` Playwright walkthrough recorder
- `tests/test_archipelago_f2.py` — 10 automated contract & security tests
- `results/` — Locked CPU/GPU evaluation logs and CSV/JSON metrics
- `video_qa/` — 6 verified 1080p keyframes captured directly from the live deployment
