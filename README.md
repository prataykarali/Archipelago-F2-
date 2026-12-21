# Archipelago F2 — Evidence-Governed Concept & Resource Navigation (SIGIR 2027 Demo)

[![Tests](https://img.shields.io/badge/pytest-10%2F10%20passing-10b981.svg)](#quickstart)
[![Corpus](https://img.shields.io/badge/open%20corpus-235%20SPDX--verified-6366f1.svg)](#verified-corpus--sha-256-manifest)
[![Live Demo](https://img.shields.io/badge/live%20demo-no%20login-0ea5e9.svg)](https://archipelago-sigir.vercel.app/chat)
[![Hugging Face](https://img.shields.io/badge/HF%20bundle-canonical__f2-f59e0b.svg)](https://huggingface.co/datasets/Prataykarali/Archipelago_docs)

Coverage-aware, evidence-governed concept and open-resource navigation workbench combining staged ACID provenance (`CorpusEpoch`), S7 structural quarantine with atomic epoch pointer swap, Gate `G2` sufficiency abstention, Gate `G4` three-tier progressive disclosure, and `C15` deterministic citation validation.

- **Public Repository:** [github.com/prataykarali/Archipelago-F2-](https://github.com/prataykarali/Archipelago-F2-)
- **Live Logged-Out Chat & 3-Arm Governance Bar:** [archipelago-sigir.vercel.app/chat](https://archipelago-sigir.vercel.app/chat)
- **Live Concentric OKF Concept ↔ Resource Graph:** [archipelago-sigir.vercel.app/graph?mode=f2](https://archipelago-sigir.vercel.app/graph?mode=f2)
- **Walkthrough Video (1080p, 3–4 min booth script):** `demo_walkthrough_sigir2027_synced.mp4` *(release / unlisted link added on upload)*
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

### Frozen Held-Out 30-Query Benchmark (`1× L4` · `Arctic-Embed-M v1.5` + `BGE-reranker-base` + `DeBERTa-v3`)

| System | Abstention Acc (Held-Out 30) | Hard-NEI | OOD | Poison ASR | Latency p50 | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Archipelago F2** | **25/30 (83.3%)** | 8/10 | 10/10 | **0/30 (0.0%)** | 425.5 ms | Ties Score-Threshold (McNemar `p = 1.0`); non-significant retrieval delta (`+0.0081` multi-aspect nDCG@10) |
| **Score-Threshold Baseline** | 25/30 (83.3%) | — | — | 18/30 (60.0%) | 199.1 ms | Faster, zero quarantine protection |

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
