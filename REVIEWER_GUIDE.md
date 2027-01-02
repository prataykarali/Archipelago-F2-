# Archipelago F2 (`v9.1` UI/API on Frozen `v9.0` Core, SIGIR 2027 Rev13) — Reviewer Guide

This guide provides a **fresh-clone, four-step verification path** plus a **one-line local `/v2` server launch** for the **Archipelago F2 `v9.1` (Rev13)** SIGIR 2027 Demonstrations submission. All nine core `v9.0` parser, ranker, pipeline, test, consumer, and SQLite snapshot files remain **100% byte-identical** to `docs/V9_0_FREEZE_MANIFEST.json`, while `v9.1` adds UI/API-only manual missing-edge creation (`POST /api/v2/syllabus/edge`), `/` and `/chat` $\to$ `/v2` redirects, and fresh-clone offline benchmark replay.

## Public Links (Zero Login, Zero API Keys)
- **Live Syllabus Audit Workbench (`/v2`):** https://archipelago-sigir.vercel.app/v2 (`/` and `/chat` redirect to `/v2`; zero LLMs at runtime)
- **Health Contract Endpoint:** https://archipelago-sigir.vercel.app/api/v2/health
- **GitHub Repository (Tagged `v9.1-sigir2027`):** https://github.com/prataykarali/Archipelago-F2-
- **Demo Video Release (`v9.1-sigir2027`):** https://github.com/prataykarali/Archipelago-F2-/releases/tag/v9.1-sigir2027

## Environment Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -q -r requirements.txt
```

## One-Line Local `/v2` Workbench Launch
Boot the complete `/v2` workbench locally (0 LLM tokens, read-only SQLite, `/` and `/chat` redirect `307` $\to$ `/v2`, Step 1 `+ Add Missing Edge` enabled):
```bash
PYTHONPATH=. uvicorn src.api.v2_server:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000/v2` (or inspect `http://127.0.0.1:8000/api/v2/health`).

---

## Four-Step Fresh-Clone Reproducibility Path

### Step 1 — Verify the `v9.0` Core Freeze & `v9.1` UI/API Delta
Confirms that all **9 core frozen `v9.0` files** (`syllabus_outline_v4.py`, `impact_ranker.py`, `pipeline_v2.py`, `test_v9_0_upgrades.py`, `graphrag_consumer_demo.py`, both SQLite DBs, and both guard/verifier artifacts) are byte-identical to `docs/V9_0_FREEZE_MANIFEST.json` (`canonical_db_mutated: false`) and that `src/api/syllabus_v2.py` matches `docs/V9_1_FREEZE_DELTA.json`.

```bash
python3 scripts/verify_v9_1_freeze_delta.py
```
- **Expected output:** `V9_1_FREEZE_DELTA: 9/9 core v9.0 frozen files byte-identical + v9.1 UI/API delta PASS`.

### Step 2 — Run the `v9.1` Unit, Manual-Edge, Redirect & Consumer Tests
Executes the full deterministic CPU test suite (`127` baseline + `6` `v9.0` parser/ranker + `3` `v9.1` manual-edge, redirect, and DB-immutability tests in `tests/test_v9_1_manual_edge.py`) plus the coupled NetworkX GraphRAG consumer walkthrough.

```bash
PYTHONPATH=. pytest -q
python3 examples/graphrag_consumer_demo.py
```
- **Expected output:**
  - `pytest`: **`136 passed, 0 failed`** (`0` LLM tokens; read-only SQLite snapshots unchanged).
  - `graphrag_consumer_demo.py`: Reinstating `Raft Consensus -> B-Tree Indexing` exports `4` nodes, `4` edges, `8` passages (`384` words); 1-click quarantine trims `schema v1` context to `3` nodes, `3` edges, `6` passages (`287` words, `-97` words / `-25.3%`, `~0.55 ms`) and snaps `Query Optimization` `#4 -> #3`.

### Step 3 — Reproduce All Queue Benchmarks From a Fresh Clone (Zero PDF Binaries Needed)
Because third-party syllabus PDFs are excluded from git (`*.pdf`), the repository commits a URL + SHA-256 corpus manifest (`data/v9_0_benchmark_corpus_manifest.json`, 130 pinned pre-`v9.0` syllabi), an optional raw downloader (`scripts/fetch_v9_0_corpus.py`), and a 422 KB gzipped deterministic structural replay cache (`data/v9_0_benchmark_structural_cache.json.gz`). Both benchmark scripts default to `--mode auto` (using raw files when present and falling back cleanly to `--mode cache`) and write to non-overwriting `/tmp/...` directories unless `--write-committed` is passed.

```bash
# (3a) Mixed-risk N=93 benchmark (Table 2, Fig. 2A) + dev probes + CPU algorithm timing
python3 -u scripts/eval_v9_0_impact_queue_and_regression.py --mode cache

# (3b) Committed strict equal-risk (w_risk = 2.6) tie-breaking ablation (N=57, Fig. 2B)
python3 -u scripts/eval_v9_0_equal_risk_ablation.py --mode cache

# (3c) Read-only exploratory natural-error ranking diagnostic (N=3 mixed-error unseen courses)
python3 -u scripts/eval_v9_0_natural_errors_readonly.py

# (Optional) Download public raw PDFs/HTMLs by manifest URL + SHA-256 check, then run with --mode raw
# python3 -u scripts/fetch_v9_0_corpus.py --out-dir /tmp/v9_0_raw_corpus
```
- **Expected outputs (committed under `results/v9_0_eval/`):**
  - **Table 2 — Mixed-Risk Injected-Hazard Benchmark (`N = 93`, `v9_0_impact_queue_and_regression.json`):**
    - `v9.0 Interactive`: `Hit@1 = 1.000`, `Rec@3 = 0.951`, `AUBC = 0.927`, `E_100 = 3.16 ± 0.60` (`22.1%`).
    - `Risk-Weight Only`: `Hit@1 = 1.000`, `Rec@3 = 0.943`, `AUBC = 0.920`, `E_100 = 3.26 ± 0.90` (`22.5%`), paired Wilcoxon `p = 9.04e-5` (**`23` wins / `69` ties / `1` loss** — impact-aware tie-breaking).
    - `v9.0 Static (1-shot)`: `AUBC = 0.821`, `E_100 = 10.38 ± 7.45` (`65.0%`), `59/30/4`, `p = 1.05e-11`.
    - `Flat API Order (v8.2)`: `AUBC = 0.557`, `E_100 = 10.35 ± 4.21` (`67.8%`), `93/0/0`, `p = 5.57e-17` (`-69.5%` edges).
    - Server-side CPU algorithm latency (cache replay, container CPU, excluding browser latency): `2.56 ms` median over `122` clean syllabi (`p95 = 9.29 ms`, `max = 30.50 ms`); `4.02 ms` median over `377` live recomputes (`p95 = 19.51 ms`, `max = 143.83 ms`).
  - **Strict Equal-Risk Tie-Breaking Ablation (`N = 57`, all competing prerequisite edges strictly at `w_risk = 2.6`, `v9_0_equal_risk_ablation.json`):**
    - `v9.0 Interactive & Static`: weighted AUBC **`0.788 ± 0.074`** (unweighted `0.788 ± 0.074`), `Hit@1 = 0.474`, `Rec@2 = 0.719`, `E_100 = 2.58 ± 0.53` (`35.2%`).
    - `Random (200x)` (unbiased equal-risk tie-break baseline): weighted AUBC **`0.502 ± 0.014`** (unweighted `0.502 ± 0.014`), `Hit@1 = 0.279`, `Rec@2 = 0.278`, `E_100 = 5.62 ± 0.83` (`75.5%`); **`57/0/0` wins**, paired Wilcoxon `p = 5.14e-11` (`-54.1%` inspection effort).
    - `Risk-Weight FIFO` (API-emission-order tie-break): `0.296` weighted AUBC (`E_100 = 6.25`, `84.1%`, `57/0/0` wins, `p = 2.63e-11`; sits below `Random` due to deterministic API edge ordering, so `Random (200x)` is our primary unbiased equal-risk baseline).
    - `Interactive vs. Static`: `0/57/0` (`p = 1.00`) on acyclic equal-risk ties, confirming closed-loop recomputation matters specifically when active cycles create `c_brk` spillover (as in B1).
  - **Exploratory Natural-Error Ranking Diagnostic (`N = 3`, `5` natural errors / `26` edges, `v9_0_natural_error_ranking_diagnostic.json`):**
    - Macro-mean unweighted AUBC: `0.476` (`v9.0 Interactive`, `Rec@3 = 0.167`, `E_100 = 5.33`), `0.509` (`v9.0 Static`, `Rec@3 = 0.333`, `E_100 = 4.67`) vs. `0.589` (`Risk-Weight Only`, `Rec@3 = 0.333`, `E_100 = 4.67`), `0.573` (`Flat API Order`), and `0.492` (`Random`). On Virginia Tech CS 4204 (`2/10` errors), `v9.0 Static` ranks both errors `[1, 2]` (`Rec@3 = 1.000`, `AUBC = 0.900`) vs. `[1, 4]` (`Rec@3 = 0.500`, `AUBC = 0.800`) for `Risk-Weight Only`.

### Step 4 — Reproduce the Post-Freeze 9-University Unseen Audit (Table 3)
Re-runs frozen `v9.0` extraction over the 9 institution-disjoint international syllabi and deterministically recomputes Table 3 precision, chronological validity, recall, and Wilson 95% CIs from saved edge annotations.

```bash
# (4a) Re-extract raw edges from data/heldout_syllabi_v9_0_unseen/ under verified freeze
python3 -u scripts/run_v9_0_unseen_eval.py

# (4b) Recompute Table 3 strict precision, chronological validity, and recall from saved annotations
python3 -u scripts/audit_v9_0_unseen_strict.py
```
- **Expected output:**
  - `41` total emitted edges (`39` `precedes_in_syllabus`, `2` `prerequisite_of`; closed-catalog Prose-Only: `0/9` because none of the 9 syllabi contain prose matching the 35-concept CS catalog; `3/3` clean catalog-page abstentions on Edinburgh, EPFL, IIT Bombay; `0` lab-row leaks).
  - Schedule channel: **`26/39` (`66.7%` micro / `75.4%` macro; Wilson 95% CI `[51.0%, 79.4%]`)** strict valid; **`36/39` (`92.3%` micro)** chronological (KAIST EE209 accounts for 9/13 strict failures: all `9/9` edges follow true weekly chronology, but date-stripping left empty `()` tokens, duplicated twice-weekly labels, and leaked `"Children's Day"` / `"Lecture 18"`); **`49.1%` micro / `58.2%` macro** recall.
  - Prerequisite channel: **`1/2` (`50.0%`)** strict valid (USask `AREC 315 -> AREC 440`; VT policy-prose false positive); **`1/14` (`7.1%`)** mandatory recall (now recoverable interactively in `v9.1` via `+ Add Missing Edge`).
- **Epistemic Distinction:** Step `4b` verifies extraction determinism and metric arithmetic against saved single-author annotations in `results/v9_0_eval/v9_0_unseen_9univ_strict_audit.csv`, not independent human agreement. Independent reviewers can audit all 41 verbatim-quoted edges directly against `data/heldout_syllabi_v9_0_unseen/`.

---

## Pilot User Study Instrument (Unrun / Turnkey)
See `docs/PILOT_USER_STUDY_PROTOCOL.md` (and `docs/draft_human_study_protocol/`) for our 10-minute, zero-LLM instructor/TA usability protocol covering quarantine triage, natural-error review, and manual prerequisite recovery (`+ Add Missing Edge`). No simulated or synthetic participant data is reported in the manuscript.

## Archived Historical Milestones (`v8.2` & `v9.0`)
The prior `v8.2` release (`v8.2-sigir2027-rev10`, full-census dual-peer audit `72/73 = 98.6%` `VALID`) and `v9.0` core freeze manifest (`docs/V9_0_FREEZE_MANIFEST.json`) remain archived untouched for provenance. See `docs/TECHNICAL_APPENDIX.md` for full historical tables.
