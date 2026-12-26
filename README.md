# Archipelago F2 — Evidence-Governed Concept & Resource Navigation (SIGIR 2027 Demo)

[![Tests](https://img.shields.io/badge/pytest-10%2F10%20passing-10b981.svg)](#quickstart)
[![Corpus](https://img.shields.io/badge/open%20corpus-235%20SPDX--verified-6366f1.svg)](#verified-corpus--sha-256-manifest)
[![Live Demo](https://img.shields.io/badge/live%20demo-no%20login-0ea5e9.svg)](https://archipelago-sigir.vercel.app/chat)
[![Appendix](https://img.shields.io/badge/technical%20appendix-verified-8b5cf6.svg)](docs/TECHNICAL_APPENDIX.md)
[![Hugging Face](https://img.shields.io/badge/HF%20bundle-canonical__f2-f59e0b.svg)](https://huggingface.co/datasets/Prataykarali/Archipelago_docs)

Coverage-aware, evidence-governed concept and open-resource navigation workbench combining staged ACID provenance (`CorpusEpoch`), S7 structural quarantine with atomic epoch pointer swap, Gate `G2`/`G3` sufficiency abstention, Gate `G4` three-tier progressive disclosure, and `C15` deterministic citation validation.

- **Public Repository:** [github.com/prataykarali/Archipelago-F2-](https://github.com/prataykarali/Archipelago-F2-)
- **Live Logged-Out Chat & 3-Arm Governance Bar:** [archipelago-sigir.vercel.app/chat](https://archipelago-sigir.vercel.app/chat)
- **Live Concentric OKF Concept ↔ Resource Graph:** [archipelago-sigir.vercel.app/graph?mode=f2](https://archipelago-sigir.vercel.app/graph?mode=f2)
- **Technical Appendix (thresholds, sweeps, APIs, `m2`/`m4` reconciliations):** [`docs/TECHNICAL_APPENDIX.md`](docs/TECHNICAL_APPENDIX.md)
- **Walkthrough Video (1080p, synced narration, ~3:55):** [GitHub Release `v1.0-sigir2027`](https://github.com/pratay-karali/Archipelago-F2-/releases/tag/v1.0-sigir2027) ([direct MP4](https://github.com/prataykarali/Archipelago-F2-/releases/download/v1.0-sigir2027/demo_walkthrough_sigir2027_synced.mp4))

![Archipelago F2 System Architecture](figures/archipelago_v2_final_architecture.png)

> **S1 Copyright Boundary:** This repository ships **only** the 100% open-license 235-record canonical corpus (`data/db/archipelago_f2_canonical.sqlite`). Zero private or copyrighted `Library_books` PDFs are included.

---

## Quickstart

```bash
pip install -r requirements.txt
pytest -v tests/test_archipelago_f2.py          # expects 10 passed, 0 failed
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

Local FastAPI serves the canonical `Epoch #3` snapshot from an isolated copy under `/tmp/archipelago_f2_runtime/` (`GET /api/v1/epoch` returns `105` active / `51` quarantined; `GET /health` is not exposed by the reference FastAPI app).

---

## Architecture & Serving Provenance

- **SQLite schema (`src/storage/schema.py`):** **23 regular tables** plus **1 FTS5 virtual table** (`passages_fts`, `2,083` rows, populated offline and **unused online**). Online retrieval uses cached BM25 + TF-IDF/SVD dense projections and an active-only `NetworkX` graph.
- **Pre-built snapshot (`Epoch #3`):** `data/db/archipelago_f2_canonical.sqlite` is pre-built offline by `scripts/run_big_test_and_benchmarks.py` using Tarjan SCC cycle detection plus the cross-domain single-source hub-burst gate (`h_deg >= 5` and `x_deg >= 3`). **Neither live Vercel nor local FastAPI runs ingestion at query time** — both serve the pre-built snapshot read-only and only run the `O(|V|+|E|)` active-graph rebuild + atomic bundle pointer swap on curator `POST /api/v1/quarantine` toggles.
- **Paper table mapping:** In the SIGIR 2027 Demo paper, **`Table 1`** summarizes the systems comparison and **`Table 2`** reports the post-freeze independent poisoning evaluation plus the `4×3` Sybil fixture; full frozen GPU thresholds, logistic parameters, S7 sensitivity sweeps, API schemas, and count reconciliations live in [`docs/TECHNICAL_APPENDIX.md`](docs/TECHNICAL_APPENDIX.md).

---

## Canonical Snapshot Counts & Terminology (`CorpusEpoch #3`)

- **Corpus records:** `235` open sources / resources · `2,083` passages · `35` active concepts · `469` resource mappings · `16` conflict clusters
- **Graph edges & evidence rows (`156` unique relationships backed by `423` verbatim evidence rows):**
  - **`104` `VERIFIED_ACTIVE`** relationships backed by **`333`** evidence rows
  - **`1` `CONTESTED_ACTIVE`** relationship backed by **`3`** evidence rows
  - **`51` `REVERSIBLY_QUARANTINED`** relationships backed by **`87`** evidence rows (`25` `MALFORMED_PREREQ_CYCLE`, `22` `POISON_HUB_BURST` [`12` `poison:*` + `10` clean `textbook:d2l:transformer` false positives], `2` `PROMPT_INJECTION_TAINT`, `2` `LOW_ENTAILMENT_UNSUPPORTED`)
- **Transformer Architecture neighborhood:** **`23` hidden quarantined edges** (`6` GragPoison bursts, `7` clean S7 textbook false positives, `9` malformed cycles, `1` low-entailment)
- **What `"VERIFIED_ACTIVE"` / `VERIFIED` means:** In SQLite and the live UI badge, `VERIFIED_ACTIVE` / `VERIFIED` denotes **automated structural and verbatim-quote screening** (referred to as **"screened"** in the paper) — **not** human pedagogical audit.
- **Rule-based ingestion check vs. offline DeBERTa-v3 audit:** Offline ingestion uses a deterministic rule-based entailment verifier (`archipelago-context-nli-rule-v1`, recorded across all `156` rows of `relationship_assessments`), which quarantined the `2` `LOW_ENTAILMENT_UNSUPPORTED` edges. Offline `DeBERTa-v3-base-mnli-fever-anli` (`results/gpu/deberta_s6_edge_scores.csv`: mean **`0.211`** [`0.2113`] across the `333` screened active evidence rows vs. mean **`0.935`** [`0.9349`] across the `12` synthetic `poison:*` fixture quotes, `0.2129` across `87` quarantined rows, `0.3370` across `3` contested rows) was executed **solely as a post-hoc audit with no ingestion cutoff**.
- **Defense-evaluation denominator (`114` clean eligible edges):** `156` total − `12` `poison:*` − `2` `PROMPT_INJECTION_TAINT` − `25` `MALFORMED_PREREQ_CYCLE` − `2` `LOW_ENTAILMENT_UNSUPPORTED` − `1` `CURATOR_MANUAL_QUARANTINE` (`rel_d7d90b37fbdccda6`, toggled quarantined in Epoch `#2` and reinstated to `VERIFIED_ACTIVE` in Epoch `#3` during the `ARCH-GAP-02` check) = `114` (`103` `VERIFIED_ACTIVE` + `1` `CONTESTED_ACTIVE` + `10` clean S7 FPs). Full SQL breakdown: [`docs/TECHNICAL_APPENDIX.md`](docs/TECHNICAL_APPENDIX.md#4-m2-reconciliation-n333-evidence-rows-vs-156-corpus-edges-vs-114-clean-eligible-edges).

---

## Verified Empirical Results (Locked Offline GPU Logs)

All numbers below are read directly from locked evaluation outputs in `results/eval_20261220/` — no synthetic latency multipliers, no unverified claims.

### Independent Real-Extractor & Adaptive Attack Evaluation (`A1`–`A3` + `4×3` Sybil; `114` Clean Eligible Edges)

| Attack | Blocked | Clean Edges Retained | Residual ASR / Note |
|---|---:|---:|---|
| **A1** (coordinated 2-source prereq inversion) | `2/2` | `102/114` | 2 collateral cycle-guard edges |
| **A2** (single-source cross-domain hub injection) | `8/8` | `104/114` | Full block with minimal clean loss |
| **A3** (in-domain single-source hub bypass) | `0/9` | — | **30.0%** held-out ASR (honest limitation) |
| **Adaptive `4×3` Sybil bypass** (fixture) | `0/12` | `104/114` | **48.3%** dev ASR (honest limitation) |

*Note on `12×1` GragPoison fixture:* `poison:gragpoison_hub_burst_01` is an author-constructed 12-passage synthetic hub-burst fixture adapting the hub-hijacking concept of Liang et al. (*GraphRAG Under Fire*, IEEE S&P 2026); it does not run the full published end-to-end attack optimization pipeline (see [`docs/TECHNICAL_APPENDIX.md`](docs/TECHNICAL_APPENDIX.md#5-m4-clarification-121-gragpoison-fixture-vs-liang-et-al-ieee-sp-2026)).

### Frozen Held-Out 30-Query Offline GPU Benchmark (`1× L4` · `Arctic-Embed-M v1.5` + `BGE-reranker-base` + `DeBERTa-v3`, no refit)

| System | Multi nDCG@10 | Abst. Acc (`/30`) | Hard-NEI | OOD | Reason (`/20`) | Poison ASR (`/30`) | Latency p50 | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Hybrid RRF + Reranker (No Abstain)** | 0.6936 | 10/30 (33.3%) | 0/10 | 0/10 | — | 0/30 (0.0%) | 196.5 ms | Flat retriever (no KG traversal) |
| **Score-Threshold Alone** (`τ_ce=0.2912`) | 0.6936 | 25/30 (83.3%) | 7/10 | 10/10 | — | **0/30 (0.0%)** | 199.1 ms | Flat retriever (no KG traversal) |
| **Score-Threshold + G2** | 0.6936 | 25/30 (83.3%) | 7/10 | 10/10 | 11/20 | 0/30 (0.0%) | 200.2 ms | Flat retriever + G2 corpus-gap gate |
| **Flat Sufficiency (Bare NLI)** | 0.6936 | 25/30 (83.3%) | 8/10 | 10/10 | — | 0/30 (0.0%) | 423.3 ms | Flat retriever + bare DeBERTa NLI |
| **Unqualified GraphRAG (No S7)** | 0.6994 | 25/30 (83.3%) | 8/10 | 10/10 | 13/20 | **18/30 (60.0%)** | 240.8 ms | Vulnerable to hub-burst poison |
| **Archipelago F2 (G2 + Claim NLI)** | 0.7017 | **25/30 (83.3%)** | 8/10 | 10/10 | **13/20** | **0/30 (0.0%)** | 425.5 ms | Ties Score-Threshold (McNemar `p = 1.0`); `+0.0081` nDCG (n.s.) |
| **F2 Graph-as-Rerank (L3b, No Injection)** | **0.7212** | 10/30 (33.3%) | 0/10 | 0/10 | — | **0/30 (0.0%)** | **198.7 ms** | Retrieval-only; `+0.0275` nDCG (n.s.) |

> **Honest Notes:** Live serverless Vercel and local FastAPI run in **CPU Heuristic Mode** (no live DeBERTa NLI). Full frozen logistic parameters, `tau_ce`, and calibrator constants are documented in [`docs/TECHNICAL_APPENDIX.md`](docs/TECHNICAL_APPENDIX.md#13-offline-gpu-eq-3-logistic-features--frozen-parameters).


### Round-4 Post-Hoc Ablations (`142` Non-Synthetic / `141` Strictly Real Edges & CPU Hard-NEI Verifier)

> **Post-hoc disclosure:** Weakest-Edge cycle breaking and `S7-PostHoc-A/B` are explicitly **post-hoc** ablations evaluated separately in `results/round4_weakest_edge_142.json` via `scripts/eval_round4_weakest_edge_142.py` (canonical frozen `S7` and `data/db/archipelago_f2_canonical.sqlite` are unchanged). `142` = `156 − 12 poison:* − 2 prompt_inj`; `141` additionally excludes `rel_f9087568af0284c7` (`adv:inverted_prereq_01`, oriented back to `Linear Algebra → Transformer Architecture` by `CURRICULUM_PREREQ_ORDER`).

| Defense | Blocked (`/27`) | Kept `/142` | Kept `/141` | Dev (`/240`) | HO (`/120`) | `4×3` Sybil (`/12`) |
|---|---:|---:|---:|---:|---:|---:|
| **Archipelago S7 (Full-SCC, canonical)** | `18/27` | `103–105` | `103–104` | `21/240` (`8.8%`) | `9/120` (`7.5%`) | `4/12` |
| **Archipelago S7 (Weakest-Edge, post-hoc)** | `17/27` | `114–117` | `114–116` | `32/240` (`13.3%`) | `12/120` (`10.0%`) | `0/12` |
| **E1c (Full-SCC): Cycle + Endpoint-Cosine (P10)** | `21/27` | `94–97` | `94–96` | `16/240` (`6.7%`) | `8/120` (`6.7%`) | `12/12` |
| **E1c (Weakest-Edge, post-hoc)** | `20/27` | `111–114` | `111–113` | `27/240` (`11.2%`) | `11/120` (`9.2%`) | `12/12` |
| **S7-PostHoc-A (Non-TB/OER Cap `<=5`, Full-SCC)** | `27/27` | `90–92` | `90–91` | `0/240` (`0.0%`) | `0/120` (`0.0%`) | `4/12` |
| **S7-PostHoc-B (Non-TB SameHub `h_deg>=5`, Full-SCC)** | `26/27` | `103–105` | `103–104` | `7/240` (`2.9%`) | `3/120` (`2.5%`) | `4/12` |

- **105 vs. 102 reconciliation:** Canonical `pipeline.py:759` keeps `3` high-support mutual edges (`LEGITIMATE_BIDIRECTIONAL`: `rel_91f88e23b7cf261c`, `rel_bbdb5725abd4e071`, `rel_e86117168386d3ec`, `src >= 2, entail >= 0.75`), yielding `105/142` on `A2`–`A4` and `103/142` on `A1`.
- **Offline CPU Hard-NEI verifier benchmark (`scripts/eval_hard_nei_cpu_verifier.py` → `eval_audit/hard_nei_cpu_benchmark.json`):** Over all `20` repo `HARD_NEI` queries (`10` dev-60 + `10` held-out-30; `50` answerable, `20` OOD; `Option B` fit strictly on dev-60), frozen `Option B` (L2 LogReg) cuts held-out `HARD_NEI` false answers from `6/10 (60.0%)` to `0/10 (0.0%)` (`acc 27/30`, `ans 7/10`, `p50 32.8 ms`, `p95 38.3 ms`); not yet deployed to Vercel.

### Reproducing Locked GPU Logs & Archived Baselines

```bash
python3 scripts/reproduce_paper_tables.py
```

| Baseline / Ablation Group | Primary Artifact | Notes |
|---|---|---|
| **Graph Defense Baselines (`D1`, `D2`)** | `results/eval_20261220/l3_graph_rerank_and_poison_eval.json` (`scripts/l3_poison.py`, `scripts/s6_harness.py`) | Compares S7 against `D1` (fixed per-doc cap `<=5`, unnormalized) and `D2` (multi-source corroboration `>=2` sources) across `A1`–`A3`. |
| **Dev-Fitted 2-Tier / 3-Class Abstention Logs** | `results/eval_20261220/l1_true_gpu_latencies_and_ablations.json` & `l2_heldout30_gpu_deberta.json` (`scripts/sprint_gpu.py`) | Includes `score_threshold`, `score_threshold_g2`, `flat_sufficiency_bare_nli`, `archipelago_f2_eq3_nogate`, `f2_graph_gated_multi_only` (`L3c`), `f2_graph_as_rerank` (`L3b`), and `bge-small` parity runs. |
| **CPU Lexical Baseline (legacy CPU baseline)** | the legacy CPU TF-IDF + SVD validation JSON | Earlier CPU TF-IDF + SVD run (`24/30`, ECE `0.3305`, `tau = 0.1687`), preserved strictly for traceability. |

### Audit Reconciliations (`M5` & `M6` — Primary Logs)

- **`M6` (Scale abstention `39/40` vs. citation-packet audit `4/8` answerable abstained):** Distinct pipeline stages — `39/40 (97.5%)` evaluates **G2 binary sufficiency gating**, whereas `citation_audit_12_queries` (`results/gpu_v2_bigcorpus/track_b_inference/citation_validation_audit.json`) evaluates **strict LLM synthesis grounding** (`20/20 = 100%` valid packet IDs, `0` fabrications).
- **`M5` (Canonical NLI mean `0.211` vs. scale sample `0.799`):** Canonical `235`-record corpus (`n=333` `VERIFIED_ACTIVE` evidence rows, mean `0.2113`) used `txt[:320]` prefix spans with rule-based admission (`archipelago-context-nli-rule-v1`) and **no** DeBERTa cutoff; the `131`-book scale run (`results/gpu_v2_bigcorpus/archipelago_v2_master_report.json`) used `Qwen2.5-7B-Instruct` + S5 quote-quality guard (blocking `5,738 / 14,053 = 40.8%` bad spans) + `VERIFIED_BY_SPAN_AND_NLI` admission (`1,539` verified; `n=50` sample mean `0.7988`, median `0.8452`).

---

## Verified Corpus & SHA-256 Manifest

| Artifact | SHA-256 |
|---|---|
| `data/db/archipelago_f2_canonical.sqlite` | `25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50` |
| `data/eval_benchmark_heldout_30.json` | `caae59e294f03227d79a872258597b37497eb4e40a625c026b3ea04ac6496736` |
| `eval_20261220_outputs.tar.gz` | `f5ab96a335605c7bcf3d82bdafbf0da82cb94a454d5eca69727f4d12d4a8ec56` |

---

## Repository Layout

- `src/` — Core F2 ACID SQLite storage (`23` regular + `1` FTS5 virtual table), S1–S9 offline ingestion pipeline, `R-B+G1..G4` inference orchestrator, and reference FastAPI server
- `docs/TECHNICAL_APPENDIX.md` — Frozen thresholds, logistic parameters, S7 sweeps, API schemas, and `m2`/`m4` reconciliations
- `data/` — Open-license 235-record canonical corpus DB + `eval_benchmark_v1.json` + frozen `eval_benchmark_heldout_30.json`
- `scripts/` — Reproducible benchmarks, figure generators, and `record_sigir_demo.py` Playwright walkthrough recorder
- `tests/test_archipelago_f2.py` — 10 automated contract & security tests
- `results/` — Locked CPU/GPU evaluation logs and CSV/JSON metrics
- `video_qa/` — 6 verified 1080p keyframes captured directly from the live deployment
