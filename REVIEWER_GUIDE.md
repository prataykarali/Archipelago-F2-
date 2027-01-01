# Archipelago F2 (`v9.0`, SIGIR 2027 Rev12) — Version-Pinned Reviewer Guide

This guide provides a **direct, four-step verification path** for the **Archipelago F2 `v9.0` (Rev12)** SIGIR 2027 Demonstrations submission. Historical `v8.2` artifacts are archived separately at the bottom of this document so reviewers have an unambiguous entry point to the `v9.0` results reported in the paper.

## Public Links (Zero Login, Zero API Keys)
- **Live Syllabus Audit Workbench (`/v2`):** https://archipelago-sigir.vercel.app/v2
- **Health Contract Endpoint:** https://archipelago-sigir.vercel.app/api/v2/health
- **GitHub Repository (`v9.0`):** https://github.com/prataykarali/Archipelago-F2-
- **Demo Video Release (`v6.0`):** https://github.com/prataykarali/Archipelago-F2-/releases/tag/v6.0-sigir2027

## Environment Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -q -r requirements.txt
```

---

## Four-Step `v9.0` Reproducibility Path

### Step 1 — Verify the 10 Cryptographically Frozen `v9.0` Files
Checks that all parser, ranker, API, test, consumer, and SQLite reference files match `docs/V9_0_FREEZE_MANIFEST.json` byte-for-byte (`canonical_db_mutated: false`).

```bash
python3 -c '
import hashlib, json
from pathlib import Path
m = json.loads(Path("docs/V9_0_FREEZE_MANIFEST.json").read_text())
for rel, info in m["files"].items():
    got = hashlib.sha256(Path(rel).read_bytes()).hexdigest()
    assert got == info["sha256"], f"MISMATCH {rel}: {got} != {info[\"sha256\"]}"
print(f"V9_0_FREEZE_MANIFEST: {len(m[\"files\"])}/{len(m[\"files\"])} SHA-256 PASS")
'
```
- **Expected output:** `V9_0_FREEZE_MANIFEST: 10/10 SHA-256 PASS` (including `src/ingestion/syllabus_outline_v4.py` = `446a9256...`, `src/ingestion/impact_ranker.py` = `0507ff43...`, `data/db/archipelago_f2_canonical.sqlite` = `25ba9607...`, `data/db/archipelago_f2_v2.sqlite` = `a73f760c...`).

### Step 2 — Run the `v9.0` Unit, Regression & Consumer Tests
Executes the full deterministic CPU test suite (`127` baseline tests + `6` `v9.0` parser/impact-queue tests in `tests/test_v9_0_upgrades.py`) and the coupled NetworkX GraphRAG consumer walkthrough.

```bash
PYTHONPATH=. pytest -q
python3 examples/graphrag_consumer_demo.py
```
- **Expected output:**
  - `pytest`: **`133 passed, 0 failed`** (`0` LLM tokens; read-only SQLite snapshots unchanged).
  - `graphrag_consumer_demo.py`: Reinstating `Raft Consensus -> B-Tree Indexing` exports `4` nodes, `4` edges, `8` passages (`384` words); 1-click quarantine trims `schema v1` context to `3` nodes, `3` edges, `6` passages (`287` words, `-97` words / `-25.3%`) and snaps `Query Optimization` `#4 -> #3`.

### Step 3 — Reproduce the Queue Ranking Benchmarks & Read-Only Natural-Error Check
Runs the mixed-risk `N = 93` benchmark (Table 2, Figure 2, and server-side CPU algorithm timings), inspects the archived `N = 22` strict equal-risk stress test (`w_risk = 2.6`), and executes the separately labeled read-only exploratory natural-error diagnostic (`N = 3` mixed-error post-freeze courses).

```bash
# (3a) Mixed-risk N=93 benchmark (Table 2) + dev regression probes + CPU algorithm timing
python3 -u scripts/eval_v9_0_impact_queue_and_regression.py

# (3b) Inspect archived N=22 strict equal-risk stress test (w_risk = 2.6)
python3 -c 'import json; from pathlib import Path; print(json.dumps(json.loads(Path("results/v9_0_eval/v9_0_equal_risk_ablation.json").read_text()), indent=2))'

# (3c) Read-only exploratory natural-error ranking diagnostic (N=3 mixed-error post-freeze courses)
python3 -u scripts/eval_v9_0_natural_errors_readonly.py
```
- **Expected outputs:**
  - **Table 2 (Mixed-Risk Injected-Hazard Benchmark, `N = 93`, `results/v9_0_eval/v9_0_impact_queue_and_regression.json`):**
    - `v9.0 Interactive`: `Hit@1 = 1.000`, `Rec@3 = 0.951`, `AUBC = 0.927`, `E_100 = 3.16 ± 0.60` (`22.1%`).
    - `Risk-Weight Only`: `Hit@1 = 1.000`, `Rec@3 = 0.943`, `AUBC = 0.920`, `E_100 = 3.26 ± 0.90` (`22.5%`), Wilcoxon `p = 9.04e-5`.
    - `v9.0 Static (1-shot)`: `AUBC = 0.821`, `E_100 = 10.38 ± 7.45` (`65.0%`), `p = 1.05e-11`.
    - `Flat API Order (v8.2)`: `AUBC = 0.557`, `E_100 = 10.35 ± 4.21` (`67.8%`), `p = 5.57e-17` (`-69.5%` edges).
    - Server-side CPU algorithm latency (not end-to-end browser latency): `1.95 ms` median over `122` clean syllabi (`p95 = 7.27 ms`, `max = 21.47 ms`); `3.19 ms` median over `377` live recomputes (`p95 = 13.60 ms`, `max = 174.38 ms`).
  - **Strict Equal-Risk Stress Test (`N = 22`, `w_risk = 2.6`, `results/v9_0_eval/v9_0_equal_risk_ablation.json`):**
    - `Risk-Weight FIFO`: `0.437` weighted AUBC (`0.443` unweighted), `Hit@1 = 0.091`, `E_100 = 5.91` (`78.1%`).
    - `v9.0 Interactive`: `0.766` weighted (`0.750` unweighted), `Hit@1 = 0.818`, `E_100 = 3.45` (`44.7%`).
    - `v9.0 Static`: `0.803` weighted (`0.790` unweighted), `Hit@1 = 0.818`, `E_100 = 2.86` (`36.7%`).
  - **Exploratory Natural-Error Ranking Diagnostic (`N = 3`, `5` natural errors / `26` edges, `results/v9_0_eval/v9_0_natural_error_ranking_diagnostic.json`):**
    - Macro-mean unweighted AUBC: `0.476` (`v9.0 Interactive`, `Rec@3 = 0.167`), `0.509` (`v9.0 Static`, `Rec@3 = 0.333`) vs. `0.589` (`Risk-Weight Only`, `Rec@3 = 0.333`) and `0.573` (`Flat API Order`). On Virginia Tech CS 4204 (`2/10` errors), `v9.0 Static` ranks both errors `[1, 2]` (`Rec@3 = 1.000`, `AUBC = 0.900`) vs. `[1, 4]` (`Rec@3 = 0.500`, `AUBC = 0.800`) for `Risk-Weight Only`.

### Step 4 — Reproduce the Post-Freeze 9-University Unseen Audit (Table 3)
Re-runs frozen `v9.0` extraction over the 9 institution-disjoint international syllabi and deterministically recomputes Table 3 precision, recall, and Wilson 95% CIs from the saved edge-level annotations.

```bash
# (4a) Re-extract raw edges from data/heldout_syllabi_v9_0_unseen/ under verified freeze
python3 -u scripts/run_v9_0_unseen_eval.py

# (4b) Recompute Table 3 strict precision, chronological validity, and recall from saved annotations
python3 -u scripts/audit_v9_0_unseen_strict.py
```
- **Expected output:**
  - `41` total emitted edges (`39` `precedes_in_syllabus`, `2` `prerequisite_of`; closed-catalog Prose-Only: `0/9`; `3/3` clean catalog-page abstentions on Edinburgh, EPFL, IIT Bombay; `0` lab-row leaks).
  - Schedule channel: **`26/39` (`66.7%` micro / `75.4%` macro; Wilson 95% CI `[51.0%, 79.4%]`)** strict valid; **`36/39` (`92.3%` micro / `93.9%` macro)** chronological; **`49.1%` micro / `58.2%` macro** recall.
  - Prerequisite channel: **`1/2` (`50.0%`)** strict valid (USask `AREC 315 -> AREC 440`; VT policy-prose false positive); **`1/14` (`7.1%`)** mandatory recall.
- **Important Epistemic Distinction (Recomputation vs. Independent Re-Annotation):** Step `4b` deterministically recomputes Table 3 summary metrics from the **saved single-author edge annotations and ground-truth denominators** embedded in `scripts/audit_v9_0_unseen_strict.py` (`results/v9_0_eval/v9_0_unseen_9univ_strict_audit.csv`). It verifies extraction determinism and metric arithmetic, **not** independent human agreement. To perform an independent re-annotation, inspect the 9 raw syllabus files in `data/heldout_syllabi_v9_0_unseen/` directly against the 41 verbatim-quoted edges in `results/v9_0_eval/v9_0_unseen_9univ_strict_audit.csv`.

---

## Archived Historical Milestone: `v8.2` (Preserved Untouched)

The prior `v8.2` release (tag `v8.2-sigir2027-rev10`, frozen parser SHA-256 `e792e011096371e5873d08e64aeaba305bf188061834176c11c55ef4c2f6c91f`) and its full-census independent dual-peer audit (`72/73 = 98.6%` `VALID`, `1/73` `AMBIGUOUS`, `0/73` `WRONG`; `68.6%` micro / `52.2%` macro recall across 6 universities in `eval_audit_human/v8_2_heldout/`) remain archived untouched for historical provenance. See `docs/TECHNICAL_APPENDIX.md` (§1a–§4) for complete `v8.2`, `v6.3`, and `v6.2` tables and verification commands (`python3 scripts/score_v82_heldout.py`).
