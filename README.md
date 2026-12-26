# Archipelago F2 v2 — Evidence-Governed Concept & Resource Navigation (SIGIR 2027 Demo)

[![Tests](https://img.shields.io/badge/pytest-15%2F15%20passing-10b981.svg)](#quickstart)
[![Benchmark](https://img.shields.io/badge/CPU%20benchmark-13%20artifacts%20SHA--256-6366f1.svg)](#reusable-cpu-benchmark)
[![Live Demo](https://img.shields.io/badge/live%20demo-no%20login-0ea5e9.svg)](https://archipelago-sigir.vercel.app/chat)
[![BYOS v2](https://img.shields.io/badge/BYOS-%2Fv2%20live%20CPU-8b5cf6.svg)](https://archipelago-sigir.vercel.app/v2)
[![Video](https://img.shields.io/badge/demo%20video-v3.0--sigir2027-f59e0b.svg)](https://github.com/prataykarali/Archipelago-F2-/releases/tag/v3.0-sigir2027)

Coverage-aware, evidence-governed concept and open-resource navigation workbench combining sentence-level voice-aware extraction (`v2`), hybrid structural + semantic poisoning defense, a `dev-60`-frozen CPU sufficiency verifier (zero LLM tokens), staged ACID provenance with reversible quarantine (`SCREENED` vs. `CURATOR AUDITED`), and a live **Bring Your Own Syllabus (`/v2`)** workbench.

- **Public Repository:** [github.com/prataykarali/Archipelago-F2-](https://github.com/prataykarali/Archipelago-F2-)
- **Live Chat & Snapshot Switcher:** [archipelago-sigir.vercel.app/chat](https://archipelago-sigir.vercel.app/chat)
- **Live Concept ↔ Resource Graph:** [archipelago-sigir.vercel.app/graph?mode=f2](https://archipelago-sigir.vercel.app/graph?mode=f2)
- **Live BYOS Workbench (v2):** [archipelago-sigir.vercel.app/v2](https://archipelago-sigir.vercel.app/v2)
- **SIGIR 2027 v2 Manuscript & Figures:** [`sigir2027_v2/main.pdf`](sigir2027_v2/main.pdf) · [`sigir2027_v2/main.tex`](sigir2027_v2/main.tex)
- **Technical Appendix (v1 provenance, sweeps, APIs):** [`docs/TECHNICAL_APPENDIX.md`](docs/TECHNICAL_APPENDIX.md)
- **Walkthrough Video (v2 Release):** [GitHub Release `v3.0-sigir2027`](https://github.com/prataykarali/Archipelago-F2-/releases/tag/v3.0-sigir2027) *(v1 baseline: [`v2.0-sigir2027`](https://github.com/prataykarali/Archipelago-F2-/releases/tag/v2.0-sigir2027))*

![Cross-Extractor Precision & Calibrated Dual Audit](sigir2027_v2/figures/fig1_v2_cross_extractor_audit.png)

> **S1 Copyright & Immutability Boundary:** The immutable v1 canonical SQLite snapshot (`data/db/archipelago_f2_canonical.sqlite`, `SHA-256: 25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50`) ships untouched alongside the isolated v2 snapshot (`data/db/archipelago_f2_v2.sqlite`, `SHA-256: a73f760cb5c5a85f6ad458ae0a0b27995b9b9d48cfd297e3b550d248d811ab4c`). Zero private or copyrighted PDFs are included.

---

## v2 Headline Results (Verified Zero-GPU / Zero-LLM-Token)

| Axis | v1 Baseline | **v2 Result** |
|---|---:|---:|
| **Strict quote-valid precision** | `5.6%` (`8/142`, Zero-AI Round-6 audit) | **`56.5%` all (`13/23`, `10.1×`) · `60.0%` active (`12/20`)** |
| **vs. `Qwen2.5-7B-Instruct` LLM extractor** | `23.8%` in-schema (`10/42`) · `4.1%` end-to-end (`10/242`) | `76.0%` Qwen entity-canonicalization failures avoided |
| **Matched `4×3` Sybil defense (HO-30 ASR)** | `4/12` blocked (`13/30` ASR) | **`12/12` blocked · `0/30 (0.0%)` ASR · `87.0%` clean retention** |
| **Author-built attacks (`A1`–`A4`, HO `/120`)** | `18/27` blocked (`9/120` HO exp.) | **`26/26` blocked · `0/120 (0.0%)` HO exp.** |
| **Diagnostic-130 Hard-NEI leakage (live CPU)** | `54.0%` (`27/50` leaked, `28.65 ms`) | **`6.0%` (`3/50` leaked, `46/50` exact, `21.27 ms`, `0` tokens)** |
| **Diagnostic-130 3-way accuracy** | `100/130 (76.9%)` | **`120/130 (92.3%)`** (`50/50` OOD, `24/30` answerable) |
| **Heldout-30 3-way accuracy (`dev-60` frozen)** | — | **`27/30 (90.0%)`** (`10/10` OOD, `9/10` NEI, `8/10` ans, `20.69 ms`) |
| **Curated v2 Snapshot** | `8` active (`Curated Round-6`) | **`13` active / `10` quarantined** (badge: `CURATOR AUDITED`) |

> **Honest Trade-Off Note:** Freezing the `dev-60` 6-feature L2 logistic sufficiency policy cuts Hard-NEI leakage from **`54% → 6%`** while lowering diagnostic-130 answerable exact retention from `28/30 (93.3%) → 24/30 (80.0%)` (`8/10` on `heldout-30`). Similarly, adding the clean-fit endpoint-cosine threshold (`τ_p10 = 0.353781`) to the structural guard closes distributed Sybil (`0/12 → 12/12` blocked) at a `13.0%` clean-edge quarantine cost (`100.0% → 87.0%` retention, reversibly toggleable).

---

## Transparent Audit Provenance Disclosure

We distinguish both human-audit protocols explicitly across this repository, UI tooltips, and manuscript:

- **Round-6 v1 Audit (`n = 142` non-poison edges):** **Zero-AI Human Dual Audit** (`eval_audit_human/round6_dual_audit/`). `50`-edge stratified overlap; pre-adjudication 3-class Cohen's κ = `0.2712`, binary `VALID` κ = `0.4318`; `23` blinded adjudications; `8` strictly quote-valid active edges (`Curated Snapshot (Round-6 Audit)`).
- **v2 + `Qwen2.5-7B` Audit (`n = 65` blinded pool):** **Human-Reviewed AI-Assisted Dual Audit** (`eval_audit_human/v2_dual_audit/`). Uses a **10-anchor calibration rubric** (`CALIBRATION_RUBRIC_V2.md`), randomized blinded 65-item pool (`seed=202702`), AI-assisted human-reviewed drafts for Annotator 1 and Annotator 2, and **100% human adjudication on all 9 disagreements** (`1` v2, `8` Qwen).
  - **Pooled (`n = 65`):** exact `56/65 (86.2%)`, 3-class Cohen's κ = **`0.7581`**, linear weighted κ = `0.8280`.
  - **v2-only (`n = 23`):** exact `22/23 (95.7%)`, 3-class Cohen's κ = **`0.9125`**.
  - **Qwen-only (`n = 42`):** exact `34/42 (81.0%)`, 3-class Cohen's κ = `0.6791`.
  - *Never labeled as zero-AI.*

---

## Quickstart & Reusable CPU Benchmark

```bash
pip install -r requirements.txt

# 1. Verify all 13 SHA-256 checksums, headline metrics & 3 live BYOS presets (<8s, 0 LLM tokens)
python3 benchmark_v2/run_all_v2_benchmarks.py --verify-only

# 2. Run all 15 v1 + v2 automated contract, security, sufficiency & BYOS tests
pytest -v tests/test_archipelago_f2.py tests/test_archipelago_f2_v2.py

# 3. Serve local reference FastAPI (v1 + isolated v2)
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

See [`benchmark_v2/README.md`](benchmark_v2/README.md) and [`benchmark_v2/manifest.json`](benchmark_v2/manifest.json) for full artifact checksums and `--rerun` instructions.

---

## Snapshot Presets & Terminology

| Preset | UI Badge | Active | Quarantined | Source & Meaning |
|---|---|---:|---:|---|
| **`Automated Snapshot (Base #3)`** | **`SCREENED`** | `105` | `51` | Immutable v1 automated baseline (`104 VERIFIED_ACTIVE + 1 CONTESTED_ACTIVE` in SQLite); automated screening, **not** human audit. |
| **`Curated Snapshot (Round-6 Audit)`** | **`CURATOR AUDITED`** | `8` | `148` | Strictly quote-valid v1 edges from the **Zero-AI Human Dual Audit** (`97` quarantined, `0` reinstated). |
| **`Curated Snapshot v2 (13)`** | **`CURATOR AUDITED`** | `13` | `10` | Strictly quote-valid edges from `archipelago_f2_v2.sqlite` (`23` total) under the **Human-Reviewed AI-Assisted Dual Audit** (reinstates `B-Tree Indexing <-> LSM-Tree Storage`). |

Live single-edge toggles increment cleanly as **`Session Rev #4`**, **`Session Rev #5`**, etc. Automated edges always carry **`SCREENED`**, never `VERIFIED`.

---

## Matched-Split Defense Evaluation (v2, `results/v2_matched_defense_eval.json`)

| Defense | Author-Built Blocked | Author-Built HO (`/120`) | `4×3` Sybil Blocked | `4×3` Sybil HO ASR (`/30`) | Clean Ret. (`/23`) |
|---|---:|---:|---:|---:|---:|
| **No Defense (Unqualified GraphRAG)** | `0/26` | `34/120 (28.3%)` | `0/12` | `12/30 (40.0%)` | `100.0%` |
| **Fixed Per-Doc Cap (`≤ 5`)** | `23/26` | `6/120 (5.0%)` | `0/12` | `12/30 (40.0%)` | `100.0%` |
| **Multi-Source (`≥ 2`)** | `24/26` | `5/120 (4.2%)` | `12/12` | `0/30 (0.0%)` | `39.1%` |
| **Quote-Cosine Outlier (P10)** | `19/26` | `10/120 (8.3%)` | `5/12` | `9/30 (30.0%)` | `87.0%` |
| **Endpoint-Cosine Outlier (P10)** | `25/26` | `2/120 (1.7%)` | `12/12` | `0/30 (0.0%)` | `87.0%` |
| **Isolation Forest (10%)** | `19/26` | `13/120 (10.8%)` | `10/12` | `3/30 (10.0%)` | `87.0%` |
| **Cycle + Endpoint-Cosine** | `26/26` | `0/120 (0.0%)` | `12/12` | `0/30 (0.0%)` | `87.0%` |
| **Structural-Only Guard (v2 ablation)** | `25/26` | `1/120 (0.8%)` | `0/12` | `12/30 (40.0%)` | `100.0%` |
| **Hybrid CPU Guard (v2 default)** | **`26/26`** | **`0/120 (0.0%)`** | **`12/12`** | **`0/30 (0.0%)`** | **`87.0%`** |

---

## Verified SHA-256 Manifest (Core Artifacts)

| Artifact | SHA-256 |
|---|---|
| `data/db/archipelago_f2_canonical.sqlite` *(immutable v1)* | `25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50` |
| `data/db/archipelago_f2_v2.sqlite` *(isolated v2)* | `a73f760cb5c5a85f6ad458ae0a0b27995b9b9d48cfd297e3b550d248d811ab4c` |
| `data/db/v2_sufficiency_policy_dev60.json` *(policy hash: `813ca45e…18ddf`)* | `3ba3da45072e7fb111251d95873985a660a4c28ed34ca7ea9175d1e12e55e203` |
| `data/eval_benchmark_heldout_30.json` | `caae59e294f03227d79a872258597b37497eb4e40a625c026b3ea04ac6496736` |
| `data/eval_diagnostic_130.json` | `8202e467a02b0c35302496e7db27a9a2d338582709013cad3a3b414f82199615` |
| `eval_audit_human/v2_dual_audit/curated_snapshot_manifest_v2.json` | `5a606a015333b05ba3938a2646757794e32d64409a646b5d324dade95888ec36` |
| `eval_audit_human/round6_dual_audit/curated_snapshot_manifest_round6.json` | `632333bd6e544b37d210b7131fba0696241867e1ee2be0ba995cef39d30325a4` |

*(All 13 tracked artifact hashes are verified automatically by `benchmark_v2/run_all_v2_benchmarks.py --verify-only`.)*

---

## Repository Layout

- `src/ingestion/pipeline_v2.py` · `src/inference/orchestrator_v2.py` · `src/api/syllabus_v2.py` — v2 sentence-level extraction, frozen CPU sufficiency verifier, hybrid guard, and live BYOS API
- `benchmark_v2/` — Reusable zero-LLM-token CPU benchmark (`manifest.json`, `run_all_v2_benchmarks.py`, `README.md`)
- `eval_audit_human/v2_dual_audit/` — Calibration rubric, blinded 65-item adjudicated CSV, 9 disagreements, summary JSON, and 13-edge curated v2 manifest
- `eval_audit_human/round6_dual_audit/` — Zero-AI Round-6 142-edge human dual audit and 8-edge curated manifest
- `results/` — Locked JSON evaluations (`v2_extraction_audit_preview`, `v2_diagnostic_130_eval`, `v2_matched_defense_eval`, `v2_cross_extractor_comparison`, `round6_matched_defense_eval`)
- `sigir2027_v2/` — Updated SIGIR 2027 Demo paper (`main.tex`, `references.bib`, `main.pdf`, and SVG/PNG figures)
- `tests/` — `test_archipelago_f2.py` (10 v1 tests) + `test_archipelago_f2_v2.py` (5 v2 tests) = **15/15 passing**
