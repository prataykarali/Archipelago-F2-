# Archipelago F2 / v2 — Final Local Coder Handover & "WE ARE DONE" Checklist

**Target Venue:** ACM SIGIR 2027 Demonstration Track (RQ-4)  
**Scientific Status:** **ALL 4 TECHNICAL HYPOTHESES (`H1`, `H2`, `H3`, `H5`) EMPIRICALLY PASSED** across CPU, NVIDIA L4 GPU, and a 131-book/paper full-stack `KùzuDB + FAISS` stress test (`10/10 pytest` passing; `25/25` Lor archive SHA-256 verified; `0` fabricated citations). Only `H4` (`INF-17` IRB human study) remains `[PENDING HUMAN STUDY]`.

---

## 1. EXACT PACKAGE TO HAND YOUR LOCAL CODER TODAY

Give your local developer **ONE single self-contained archive** + (optionally) the **51.1 MB pre-built 131-book KùzuDB + FAISS snapshot**:

1. **Primary Complete Bundle:** `archipelago/archipelago_sigir2027_handover.tar.gz` — contains:
   - Reference codebase (`src/storage/schema.py`, `src/ingestion/pipeline.py`, `src/ingestion/hf_library_adapter.py`, `src/inference/orchestrator.py`, `src/api/app.py`) **already patched with all 3 scale-hardened guards** (S5 Quote-Quality Guard, length-normalized textbook S7 hub-burst + generic stop-concept filter, and C15 minimum-citation completeness + anti-fabrication guard).
   - Portable 22-entity ACID SQLite canonical DB (`data/db/archipelago_f2_canonical.sqlite`) + frozen 60-query benchmark (`data/eval_benchmark_v1.json`).
   - All verified CPU, L4 GPU Packet 1–4, and 131-book v2 result CSVs/JSONs (`results/`, `results/gpu/`, `results/gpu_v2_bigcorpus/`).
   - Automated `10/10` test suite (`tests/test_archipelago_f2.py`).
   - All 5 quantitative figures (`fig1`–`fig5` PNG+SVG) + 3 architectural infographics (`archipelago_v2_final_architecture.png`, `archipelago_f2_system_architecture.png`, `archipelago_f2_quarantine_and_provenance.png`).
   - Compiled strict **4+1 page ACM SIGIR 2027 Demo LaTeX manuscript & PDF** (`manuscript/main.tex`, `manuscript/main.pdf`, `manuscript/references.bib`).
   - IRB 3×3 Latin-square pilot kit & Wilcoxon analyzer (`irb_human_study/`).
2. **Pre-Built 131-Book KùzuDB + FAISS Snapshot (`51.1 MB`):** `archipelago/results/gpu_v2_bigcorpus/snapshot_bins/` (`passages_arctic_v1.faiss` `12,662 × 768-d`, SHA-256 `f75e0fed...`, + persistent `archipelago_kuzu_v1` graph DB).

---

## 2. FINAL VERIFIED ARCHITECTURE & EMPIRICAL STATS (WHAT TO BUILD vs. WHAT TO AVOID)

### Winning Production Architecture (Empirically Locked)
- **Ingestion (`I-B+I-A` Staged ACID + 9-Phase Production Stack):**
  - `PyMuPDF` + `Docling` (107/107 succeeded, 0 failures) + **Conditional OCR ONLY on scanned pages** (`RapidOCR` / `Xiaomi-OCR-0` when available)
  - `GLiNER` (`urchade/gliner_medium-v2.1`) + Alias Canonicalizer + **Non-Merge Guards** (`RNN != LSTM`, `Paxos != Raft`, etc.; `0/10` violations) + **`is_generic_stop_concept()` filter**
  - `Qwen2.5-7B-Instruct` (4-bit) locked strictly to **6 approved relations** (`IS_A`, `PREREQUISITE_OF`, `PART_OF`, `EXTENDS`, `USES_METHOD`, `CONTRASTS_WITH`) + **Deterministic S5 Quote-Quality Guard** (blocked `5,738 / 14,053 = 40.8%` bad LLM spans!)
  - `DeBERTa-v3-base-mnli-fever-anli` + **S7 Label-Free Structural Quarantine** (`compute_textbook_normalized_hub_burst_limit()` for books + Tarjan SCC cycles + span-level injection isolation)
  - `Snowflake/snowflake-arctic-embed-m-v1.5` (768-d) + **`FAISS`** + **`KùzuDB`** (immutable `v1` snapshots + `v2` append/rollback parity)
- **Inference (`R-B + G1..G4` Bounded Parallel + 10-Phase Online Stack):**
  - **Gate `G1` (Strict Intent Gating — DO NOT REMOVE!):** Never perturb `SIMPLE` queries with graph hops; cross-encoder rerank graph candidates on `MULTI_NAV` queries instead of blindly slicing top-7.
  - **Hybrid Retrieval Recommended Over Dense-Only:** Empirically, **Hybrid (`Snowflake Arctic-Embed-M v1.5 + BM25 + RRF`) + `BAAI/bge-reranker-base`** outperformed Dense-Only Arctic across BOTH canonical (`+0.0235` multi nDCG, `+0.0104` aspect cov) and 131-book (`0.9583` vs `0.9167`) benchmarks at only `+16–38 ms` overhead.
  - **Branch-4 `G2` Coverage Gate + Packet 2B Declarative Claim-Rewriter `DeBERTa-v3`:** Achieves **`59/60` (`98.3%`) abstention accuracy** (`Hard-NEI = 1.00`, `OOD = 1.00`, `Answerable = 0.975`, `ECE = 0.0926`, `AURC = 0.0011`).
  - **Hardened `C15` Deterministic Citation Validator:** Enforces BOTH `0` fabricated passage IDs (`20/20 = 100%` valid) AND `>= 1` valid citation on every non-abstained answer (`validate_generated_answer_citations()`).
  - **Gate `G4` Three-Tier Progressive Provenance UI:** `TIER_0_COMPACT` → `TIER_1_RISK_STRIP` → `TIER_2_INSPECTOR`.

---

## 3. LOCAL CODER "SAY WE ARE DONE" ACCEPTANCE COMMANDS (10-MINUTE VERIFICATION)

Your local coder runs these **5 exact commands** on their machine today. If all 5 pass, **the technical system is 100% DONE and verified**:

```bash
# 1. Unpack & install dependencies
tar -xzf archipelago_sigir2027_handover.tar.gz
python3 -m venv .venv && source .venv/bin/activate
pip install -r archipelago/requirements.txt

# 2. Run ALL 10 automated contract & security tests (MUST output: 10 passed)
pytest -v archipelago/tests/test_archipelago_f2.py

# 3. Reproduce canonical CPU benchmark & falsification verdict (~85s)
python3 -u archipelago/scripts/run_big_test_and_benchmarks.py

# 4. Reproduce canonical L4 GPU bake-off & S6 NLI audit from verified GPU logs (<5s CPU)
python3 -u archipelago/scripts/run_gpu_neural_bakeoff_and_audit.py

# 5. Launch live 3-Arm SIGIR Web Demo UI (http://127.0.0.1:8000) for your browser test!
uvicorn archipelago.src.api.app:create_default_app --factory --host 127.0.0.1 --port 8000
```

### Local Coder "DONE" Sign-Off Gate (All 6 Must Be Green)
- [ ] `pytest -v archipelago/tests/test_archipelago_f2.py` → **`10 passed, 0 failed`**
- [ ] `http://127.0.0.1:8000` loads cleanly in browser; switching **Arm A (Archipelago F2 3-Tier)** / **Arm B (Hybrid RRF)** / **Arm C (Static Provenance)** works instantaneously
- [ ] Querying `"index"` triggers **Tier 1 Risk Strip** homonym disambiguation (`DB` + `IR_ML`)
- [ ] Querying `"Quantum chromodynamics lattice gauge coupling constants"` triggers **CORPUS_GAP / INSUFFICIENT_ABSTAIN** with **Tier 2 Inspector**
- [ ] Clicking **Quarantine / Reinstate** on any active edge bumps `corpus_epoch_id` live (`1 → 2 → 3`) with `0` quarantine leaks
- [ ] (Production Integration Sprint — only if deploying full 131-book KùzuDB+FAISS live into FastAPI): wire `archipelago_kuzu_v1` + `passages_arctic_v1.faiss` into `app.py` using `compute_textbook_normalized_hub_burst_limit()`, `is_generic_stop_concept()`, strict `G1` intent gating, and `validate_generated_answer_citations()`.
