# Archipelago F2 — Evidence-Governed Concept & Resource Navigation (SIGIR 2027 Demo)

[![Tests](https://img.shields.io/badge/pytest-10%2F10%20passing-10b981.svg)](#quickstart)
[![Corpus](https://img.shields.io/badge/open%20corpus-235%20SPDX--verified-6366f1.svg)](#verified-corpus--sha-256-manifest)
[![Live Demo](https://img.shields.io/badge/live%20demo-no%20login-0ea5e9.svg)](https://archipelago-sigir.vercel.app/chat)
[![Appendix](https://img.shields.io/badge/technical%20appendix-verified-8b5cf6.svg)](docs/TECHNICAL_APPENDIX.md)
[![Video](https://img.shields.io/badge/demo%20video-v2.0--sigir2027-f59e0b.svg)](https://github.com/prataykarali/Archipelago-F2-/releases/tag/v2.0-sigir2027)

Coverage-aware, evidence-governed concept and open-resource navigation workbench combining staged ACID provenance (`CorpusEpoch`), structural cycle & hub-burst quarantine with atomic bundle swap, corpus-gap & sufficiency abstention, three-tier progressive disclosure, and `C15` deterministic citation validation.

- **Public Repository:** [github.com/prataykarali/Archipelago-F2-](https://github.com/prataykarali/Archipelago-F2-)
- **Live Logged-Out Chat & Snapshot Switcher:** [archipelago-sigir.vercel.app/chat](https://archipelago-sigir.vercel.app/chat)
- **Live Concentric Concept ↔ Resource Graph:** [archipelago-sigir.vercel.app/graph?mode=f2](https://archipelago-sigir.vercel.app/graph?mode=f2)
- **Technical Appendix (thresholds, sweeps, APIs, reconciliations):** [`docs/TECHNICAL_APPENDIX.md`](docs/TECHNICAL_APPENDIX.md)
- **Walkthrough Video (`v2.0-sigir2027`):** [GitHub Release `v2.0-sigir2027`](https://github.com/prataykarali/Archipelago-F2-/releases/tag/v2.0-sigir2027)

![Archipelago F2 System Architecture](figures/archipelago_v2_final_architecture.png)

> **S1 Copyright Boundary:** This repository ships **only** the 100% open-license 235-record canonical corpus (`data/db/archipelago_f2_canonical.sqlite`). Zero private or copyrighted PDFs are included.

---

## Quickstart

```bash
pip install -r requirements.txt
pytest -v tests/test_archipelago_f2.py          # expects 10 passed, 0 failed
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

Local FastAPI serves **`Automated Snapshot (Base #3)`** from an isolated copy under `/tmp/archipelago_f2_runtime/` (`105` active / `51` quarantined; badge **`SCREENED`**) with a one-click switcher to **`Curated Snapshot (Round-6 Audit)`** (`8` strictly quote-valid active / `148` quarantined; badge **`CURATOR AUDITED`**). Live single-edge toggles increment cleanly as **`Session Rev #4`**, **`Session Rev #5`**, etc.

---

## Snapshot Presets & Terminology

| Preset | UI Badge | Active | Quarantined | Meaning |
|---|---|---:|---:|---|
| **`Automated Snapshot (Base #3)`** | **`SCREENED`** | `105` | `51` | Frozen automated baseline (`104` `VERIFIED_ACTIVE` + `1` `CONTESTED_ACTIVE` in SQLite); automated structural screening, **not** human audit. |
| **`Curated Snapshot (Round-6 Audit)`** | **`CURATOR AUDITED`** | `8` | `148` | Strictly quote-valid edges from the Round-6 dual-annotator audit (`97` non-valid active edges reversibly quarantined, `0` reinstated; `92.4%` reduction). |

- **Transformer Architecture 1-hop neighborhood (`51` total edges):**
  - **Before (`Automated Snapshot (Base #3)`):** `28` active edges (`2` valid, `4` ambiguous, `22` wrong) and `23` quarantined edges (`6` synthetic poison, `3` ambiguous real, `14` wrong real).
  - **After (`Curated Snapshot (Round-6 Audit)`):** `2` strictly quote-valid active edges (`Attention Mechanism --[prerequisite_of]--> Transformer Architecture` and `Transformer Architecture --[contrasts_with]--> State Space Models`), with `8` strictly quote-valid active edges across all `3` CS domains.
- **SQLite schema (`src/storage/schema.py`):** **23 regular tables** + **1 FTS5 virtual table** (`passages_fts`, `2,083` rows, populated offline, unused online). `data/db/archipelago_f2_canonical.sqlite` is pre-built offline; neither live Vercel nor local FastAPI runs ingestion at query time.

---

## Round-6 Dual-Annotator Audit (`n = 142` Non-Poison Edges)

All `142` non-poison/non-injection edges (`105` active + `37` real quarantined) were audited in `eval_audit_human/round6_dual_audit/` with a `50`-edge stratified dual-annotator overlap (**pre-adjudication 3-class Cohen's κ = `0.2712`**, **binary `VALID` κ = `0.4318`**, **`23` blinded adjudications**):

| Subset | `n` | `VALID` | `AMBIGUOUS` | `VALID+AMBIGUOUS` (lenient) | `WRONG` |
|---|---:|---:|---:|---:|---:|
| **Active All (`Base #3`)** | `105` | `8 (7.6%)` | `25 (23.8%)` | `33 (31.4%)` | `72 (68.6%)` |
| **Active Real** *(excl. 1 inverted synth fixture)* | `104` | `8 (7.7%)` | `25 (24.0%)` | `33 (31.7%)` | `71 (68.3%)` |
| **Quarantined Real** | `37` | `0 (0.0%)` | `15 (40.5%)` | `15 (40.5%)` | `22 (59.5%)` |
| **All Non-Poison** | `142` | `8 (5.6%)` | `40 (28.2%)` | `48 (33.8%)` | `94 (66.2%)` |

- **Fisher two-sided exact test** (Active Real `n=104` vs. Quarantined Real `n=37`): **`p = 0.1107`** strict `VALID`, **`p = 0.4193`** lenient `VALID+AMBIGUOUS`.
- **Curated Snapshot (`Round-6 Audit`):** `8` strictly quote-valid active edges (`105 → 8`, `92.4%` reduction; `148/156` reversibly quarantined). Manifest: [`eval_audit_human/round6_dual_audit/curated_snapshot_manifest_round6.json`](eval_audit_human/round6_dual_audit/curated_snapshot_manifest_round6.json).

---

## Matched-Split Defense Evaluation (`results/round6_matched_defense_eval.json`)

Evaluated across **all 8 defense methods** on the **exact same `heldout30` and `dev60` splits** and **`/142` non-poison denominator**:

| Defense | Author-Built Blocked (`A1`–`A4`) | Author-Built HO Exp. (`/120`) | `4×3` Sybil Blocked | `4×3` Sybil HO ASR (`/30`) | Kept `/142` (`A1`–`A4` / Sybil) |
|---|---:|---:|---:|---:|---:|
| **No Defense** | `0/27` | `34/120 (28.3%)` | `0/12` | `15/30 (50.0%)` | `142/142` / `142/142` |
| **Fixed Per-Doc Cap (`≤ 5`)** | `25/27` | `4/120 (3.3%)` | `0/12` | `13/30 (43.3%)` | `90/142` (`63.4%`) |
| **Multi-Source (`≥ 2`)** | `25/27` | `4/120 (3.3%)` | `12/12` | `0/30 (0.0%)` | `39/142` (`27.5%`) |
| **Quote-Cosine (`P10`)** | `9/27` | `27/120 (22.5%)` | `6/12` | `12/30 (40.0%)` | `128/142` (`90.1%`) |
| **Endpoint-Cosine (`P10`)** | `19/27` | `12/120 (10.0%)` | `12/12` | `0/30 (0.0%)` | `130/142` (`91.5%`) |
| **Isolation Forest (`10%`)** | `4/27` | `31/120 (25.8%)` | `5/12` | `12/30 (40.0%)` | `129/142` (`90.8%`) |
| **Cycle + Endpoint-Cosine** | `21/27` | `8/120 (6.7%)` | `12/12` | `0/30 (0.0%)` | `100–102/142` / `101/142 (71.1%)` |
| **Structural Guard (Archipelago)** | `18/27` | `9/120 (7.5%)` | `4/12` | `13/30 (43.3%)` | `103–105/142` / `104/142 (73.2%)` |

*Reproduce:* `scripts/eval_round6_matched_splits.py` (writes `results/round6_matched_defense_eval.json`).

---

## Abstention Summary (Live CPU & Offline Verifier)

- **Live CPU Heuristic Mode (`130` queries):** **`50/50`** OOD abstention (`49` `CORPUS_GAP`, `1` `INSUFFICIENT_SUPPORT`), **`28/30 (93.3%)`** answerable retention, and **`27/50 (54.0%)`** hard unanswerable in-domain leaks (honest limitation without live NLI).
- **Offline `90`-query (`dev60` + `heldout30`) Logistic Verifier (`scripts/eval_hard_nei_cpu_verifier.py`):** cuts `heldout30` hard-unanswerable leaks **`6/10 → 0/10`** (`24/30 → 27/30` accuracy) while dropping combined answerable retention **`47/50 → 42/50`** (`10/10 → 7/10` on `heldout30`).

---

## Verified Corpus & SHA-256 Manifest

| Artifact | SHA-256 |
|---|---|
| `data/db/archipelago_f2_canonical.sqlite` | `25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50` |
| `data/eval_benchmark_heldout_30.json` | `caae59e294f03227d79a872258597b37497eb4e40a625c026b3ea04ac6496736` |
| `eval_20261220_outputs.tar.gz` | `f5ab96a335605c7bcf3d82bdafbf0da82cb94a454d5eca69727f4d12d4a8ec56` |

---

## Repository Layout

- `src/` — Core F2 ACID SQLite storage, offline ingestion pipeline, inference orchestrator, and reference FastAPI server
- `eval_audit_human/round6_dual_audit/` — Finalized Round-6 dual-annotator audit CSV, summary JSON, and `8`-edge curated snapshot manifest
- `results/round6_matched_defense_eval.json` — Matched-split defense evaluation (`A1`–`A4` + `4×3` Sybil, `/142`)
- `docs/TECHNICAL_APPENDIX.md` — Frozen thresholds, logistic parameters, sensitivity sweeps, API schemas, and reconciliations
- `scripts/` — Reproducible benchmarks (`eval_round6_matched_splits.py`, `verify_submission.py`, `eval_blind_attacks.py`, `eval_hard_nei_cpu_verifier.py`)
- `tests/test_archipelago_f2.py` — 10 automated contract & security tests
