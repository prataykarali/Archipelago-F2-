# Archipelago F2 (`v9.1`): Counterfactual Impact-Ranked Pre-Flight Auditing of Syllabus Knowledge Graphs for Academic GraphRAG

[![SIGIR 2027 Demo](https://img.shields.io/badge/Target-ACM%20SIGIR%202027%20Demos-1e3a8a)](sigir2027_v2_rev13/main.pdf)
[![Zero LLM Tokens](https://img.shields.io/badge/Live%20CPU%20Demo-0%20LLM%20Tokens-0f766e)](https://archipelago-sigir.vercel.app/v2)
[![Demo Video](https://img.shields.io/badge/Video-v9.1%20Demo%20Release-6d28d9)](https://github.com/prataykarali/Archipelago-F2-/releases/tag/v9.1-sigir2027)
[![Tests](https://img.shields.io/badge/Pytest-136%2F136%20Passed-166534)](tests/test_v9_1_manual_edge.py)
[![Core Freeze](https://img.shields.io/badge/Core%20Freeze-9%2F9%20v9.0%20SHA--256%20Pass-1d4ed8)](docs/V9_1_FREEZE_DELTA.json)

**Archipelago F2 (`v9.1` UI/API on frozen `v9.0` core)** is a **zero-token, CPU-only pre-flight auditing workbench** (no chatbot, zero LLMs at runtime) for academic GraphRAG. Instructors and TAs paste or load a course syllabus, inspect verbatim-quoted extracted edges under honest review states, triage flagged anomalies via a **closed-loop counterfactual impact-ranked queue**, recover unextracted prerequisites directly in Step 1 via **`+ Add Missing Edge`** (`POST /api/v2/syllabus/edge`), and watch the **Proposed Study Order** DAG diff and coupled GraphRAG context pack update live without mutating the read-only SQLite snapshot.

> **Entry-Point Policy:** The sole live demo interface is `/v2`. Both `/` and `/chat` issue HTTP `307` redirects to `/v2` (`src/api/syllabus_v2.py`, `vercel.json`)—there is no runtime LLM chatbot route.

## Reviewer Quick-Start Links (Zero Login, Zero API Keys)

| Resource | Link | What to Inspect |
|---|---|---|
| **Live Workbench (`/v2`)** | <https://archipelago-sigir.vercel.app/v2> | Default `Domain-Aware Hybrid` mode, counterfactual impact queue, 1-click quarantine, `+ Add Missing Edge`, live DAG + context diff |
| **Health Contract** | <https://archipelago-sigir.vercel.app/api/v2/health> | `parser_release: "v9.0"`, `ui_api_release: "v9.1"`, `manual_edge_creation_enabled: true`, `canonical_db_mutated: false` |
| **One-Line Local Server** | `PYTHONPATH=. uvicorn src.api.v2_server:app --host 127.0.0.1 --port 8000` | Runs `/v2` locally with `/` and `/chat` $\to$ `/v2` redirects |
| **Reviewer Guide (4 Steps)** | [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md) | Fresh-clone reproducible commands for `N = 93`, `N = 57`, `N = 3`, `9`-university audit, and `136/136` tests |
| **SIGIR 2027 Paper (Rev13)** | [`sigir2027_v2_rev13/main.pdf`](sigir2027_v2_rev13/main.pdf) | 4-page body + Page 5 References |
| **EasyChair Abstract (Rev13)** | [`sigir2027_v2_rev13/easychair-abstract.pdf`](sigir2027_v2_rev13/easychair-abstract.pdf) | 1-page SIGIR 2027 Demo abstract |
| **Demo Video (`v9.1-sigir2027`)** | <https://github.com/prataykarali/Archipelago-F2-/releases/tag/v9.1-sigir2027> | Live zoomed-in `/v2` walkthrough (`Domain-Aware Hybrid`, `#4 -> #3` snap-back, Edinburgh manual edge recovery) |
| **Technical Appendix** | [`docs/TECHNICAL_APPENDIX.md`](docs/TECHNICAL_APPENDIX.md) | Eq. (1) formulas, `N = 57` equal-risk ablation, `N = 3` natural-error diagnostic, archived `v8.2` dual-peer audit |
| **Pilot User-Study Protocol** | [`docs/PILOT_USER_STUDY_PROTOCOL.md`](docs/PILOT_USER_STUDY_PROTOCOL.md) | Turnkey 10-minute TA/instructor usability study instrument (unrun; zero fabricated participants) |

---

## Fresh-Clone Verification in Four Commands

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -q -r requirements.txt
python3 scripts/verify_v9_1_freeze_delta.py                       # 9/9 frozen v9.0 core files + v9.1 delta PASS
PYTHONPATH=. pytest -q && python3 examples/graphrag_consumer_demo.py   # 136 passed; 8->6 passages (-97w, -25.3%)
python3 -u scripts/eval_v9_0_impact_queue_and_regression.py --mode cache  # Table 2 (N=93) fresh-clone replay
python3 -u scripts/eval_v9_0_equal_risk_ablation.py --mode cache          # Strict w_risk=2.6 tie-breaking (N=57)
```

For full verification details—including the read-only natural-error diagnostic (`scripts/eval_v9_0_natural_errors_readonly.py`), post-freeze 9-university unseen audit (`scripts/run_v9_0_unseen_eval.py`, `scripts/audit_v9_0_unseen_strict.py`), and optional raw-PDF download (`scripts/fetch_v9_0_corpus.py`)—see [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md).

---

## Headline Empirical Results (Deterministic CPU, 0 LLM Tokens)

1. **Impact-Aware Tie-Breaking (`N = 93` Mixed-Risk Syllabi, `scripts/eval_v9_0_impact_queue_and_regression.py`):**
   - `v9.0 Interactive` reaches **`0.927` AUBC** (`Rec@3 = 0.951`, `E_100 = 3.16 ± 0.60` edges [`22.1%`]) vs. **`0.920`** for `Risk-Weight Only` (`3.26 ± 0.90`, **`23` wins / `69` ties / `1` loss**, paired Wilcoxon `p = 9.04e-5`), **`0.821`** for `v9.0 Static` (`59/30/4`, `p = 1.05e-11`), and **`0.557`** for `Flat API Order` (`93/0/0`, `-69.5%` edges, `p = 5.57e-17`).
   - Server-side CPU queue runtime (cache replay): `2.56 ms` median per syllabus (`p95 = 9.29 ms`, `n = 122`); `4.02 ms` median per live recompute (`p95 = 19.51 ms`, `n = 377`).
2. **Strict Equal-Risk Tie-Breaking (`N = 57` Syllabi, All Competing Prerequisites at `w_risk = 2.6`, `scripts/eval_v9_0_equal_risk_ablation.py`):**
   - Counterfactual blast lifts weighted AUBC from **`0.502 ± 0.014`** (`Random (200x)`, `E_100 = 5.62 ± 0.83` [`75.5%`]) to **`0.788 ± 0.074`** (`Hit@1 = 0.474`, `Rec@2 = 0.719`, `E_100 = 2.58 ± 0.53` [`35.2%`], **`57/0/0` wins**, `p = 5.14e-11`). Interactive and Static tie (`0/57/0`) on acyclic equal-risk ties, isolating closed-loop recomputation's gain to cyclic graphs.
3. **Post-Freeze 9-University Unseen Audit (`Table 3`, 7 Countries, Zero Post-Freeze Parser Edits):**
   - **Schedule channel:** `26/39` (**`66.7%`** micro / `75.4%` macro; Wilson 95% CI `[51.0%, 79.4%]`) strict valid; `36/39` (**`92.3%`**) chronological (`9/9` KAIST EE209 edges follow true weekly chronology but fail strict formatting due to date-stripper `()` artifacts and `"Children's Day"` leakage); `49.1%` micro / `58.2%` macro recall; `0` lab leaks; `3/3` clean abstentions on schedule-free catalog pages; `0/9` for closed-catalog `Prose-Only`.
   - **Prerequisite channel:** `1/2` (`50.0%`) valid, **`1/14` (`7.1%`)** mandatory recall—motivating `v9.1`'s **`+ Add Missing Edge`** curator recovery bar (`CURATOR_ADDED` state, reversible quarantine, live DAG/context update, zero DB mutation).
4. **Exploratory Natural-Error Ranking Diagnostic (`N = 3` Mixed-Error Unseen Courses, 5 Errors / 26 Edges, Read-Only):**
   - Unweighted macro-AUBC: `0.476` (`v9.0 Interactive`) / `0.509` (`v9.0 Static`) vs. `0.589` (`Risk-Weight Only`) and `0.573` (`Flat API`). Counterfactual ranking catches Virginia Tech's policy-prose false prerequisite at Rank `#1` (and Static ranks both VT errors `[1, 2]`, `AUBC = 0.900`), while low-blast peripheral schedule stubs (UAlberta Rank `#7`) intentionally score below central valid lectures.
5. **Coupled GraphRAG Consumer (`examples/graphrag_consumer_demo.py`):**
   - Quarantining `Raft Consensus -> B-Tree Indexing` removes `2/8` off-domain passages (`384 -> 287` words, `-97` words / `-25.3%`, `0.55 ms`) and snaps `Query Optimization` `#4 -> #3` with `canonical_db_mutated: false`.

---

## Core Architecture & Honest Review States

- **No Auto-"Verified" Labels:** Automated edges enter `NEEDS_CURATOR_CHECK` (single-source or schedule), `SCREENED_ACTIVE` (corroborated explicit prose only, never schedules), `CONTESTED_ACTIVE` (contradictions/reversals), or `REVERSIBLY_QUARANTINED` (blocked anomalies).
- **Manual Recovery (`v9.1`):** Curators can add unextracted prerequisites or sequence links via Step 1's **`+ Add Missing Edge`** bar (`POST /api/v2/syllabus/edge`), stamped `CURATOR_ADDED` (`CURATOR_MANUAL`), with duplicate-edge guards (`HTTP 409`), reversible quarantine, live DAG + context recomputation, and zero SQLite mutation.
- **Frozen Core Preservation:** `docs/V9_1_FREEZE_DELTA.json` cryptographically verifies that all 9 core `v9.0` modules and SQLite snapshots remain untouched (`canonical_db_mutated: false`).
