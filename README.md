# Archipelago F2: Interactive Syllabus Graph Auditing, Counterfactual Impact Ranking & Reversible CPU Quarantine

[![SIGIR 2027 Demo](https://img.shields.io/badge/Target-ACM%20SIGIR%202027%20Demos-1e3a8a)](sigir2027_v2/Archipelago_F2_SIGIR2027_Rev11_Paper.pdf)
[![Zero LLM Tokens](https://img.shields.io/badge/Live%20CPU%20Demo-0%20LLM%20Tokens-0f766e)](https://archipelago-sigir.vercel.app/)
[![Demo Video](https://img.shields.io/badge/Video-v6.0%20(1080p)-6d28d9)](https://github.com/prataykarali/Archipelago-F2-/releases/tag/v6.0-sigir2027)
[![Tests](https://img.shields.io/badge/Pytest-133%2F133%20Passed-166534)](tests/test_v9_0_upgrades.py)
[![Frozen Parser](https://img.shields.io/badge/Parser-v9.0%20Frozen-1d4ed8)](src/ingestion/syllabus_outline_v4.py)

**Archipelago F2** (API `2.5.0-f2-v6`, frozen parser **`v9.0`**, SHA-256 `446a9256...`, `impact_ranker.py` SHA-256 `0507ff43...`) is a CPU-only upstream graph auditing, **closed-loop counterfactual impact-ranked curator queue**, reversible quarantine, one-click **Promote → Prerequisite / Demote → Sequence**, **Proposed Study Order** diff, and session-coupled sufficiency pre-flight workbench for academic GraphRAG (`0` LLM tokens, no answer generation, **`1.95 ms`** median clean / **`3.19 ms`** median interactive impact-ranking CPU latency). Visitors paste any course syllabus (outline or prose), inspect verbatim source-grounded links ranked by counterfactual blast radius, toggle screening modes, reverse any edge decision in one click, inspect how the **Proposed Study Order** and retrieved GraphRAG context update live, and export the audited graph JSON—without mutating the read-only canonical snapshot.

## Reviewer Quick-Review Links (No Login or API Keys)

| Resource | Link | What to Inspect |
|---|---|---|
| **Live Site Entry** | <https://archipelago-sigir.vercel.app/> | Main landing page → `Enter the chat →` → `/chat` (`Base #3`, `SCREENED` badges) |
| **Live Syllabus Workbench (`/v2`)** | <https://archipelago-sigir.vercel.app/v2> | Light-theme BYOS screening, **Proposed Study Order** diff + JSON export, Step 2 coupled context |
| **Live Knowledge Graph** | <https://archipelago-sigir.vercel.app/graph?mode=f2> | Interactive `Transformer Architecture` hub (active green vs. red-dashed quarantined), snapshot switcher |
| **Narrated Demo Video (`v6.0-sigir2027`, Latest)** | <https://github.com/prataykarali/Archipelago-F2-/releases/tag/v6.0-sigir2027> | 2:58 (`177.72s`, `1920×1080 @ 30fps`), Daylight `/v2`-only `v9.0` walkthrough (live Impact Queue, `#4 → #3` snap-back, `N=93` benchmark, VT/KAIST unseen failures, 9-univ cohort), Kokoro `am_michael` (`-14 LUFS`), SHA-256 `ff08b4f2...` |
| **Historical Demo Video (`v5.0-sigir2027`, Preserved)** | <https://github.com/prataykarali/Archipelago-F2-/releases/tag/v5.0-sigir2027> | 2:05 (`125.15s`, `1920×1080 @ 30fps`), preserved `v8.2` (`v5.1`, Rev9-aligned), SHA-256 `514f1e06...` |
| **Paper PDF (5 pages)** | [`sigir2027_v2/main.pdf`](sigir2027_v2/main.pdf) | Strict 4-page body + Page 5 References |
| **EasyChair Abstract (1 page)** | [`sigir2027_v2/easychair_abstract.pdf`](sigir2027_v2/easychair_abstract.pdf) | Submission abstract (`main.tex` synced) |
| **Technical Appendix** | [`docs/TECHNICAL_APPENDIX.md`](docs/TECHNICAL_APPENDIX.md) | Frozen thresholds, sensitivity sweeps, API endpoints, and provenance notes |

---

## Visual Walkthrough

### Figure 1 — CPU-Only Four-Stage Upstream Pipeline (`0` LLM Tokens)
![Archipelago F2 Four-Stage CPU Pipeline](sigir2027_v2/figures/fig1_v5_architecture.png)

### Figure 2 — Counterfactual Impact-Ranked Curator Queue (`N = 93` Real Syllabi, `v9.0`)
![Counterfactual Impact-Ranked Queue Benchmark](sigir2027_v2/figures/fig2_v9_impact_queue_benchmark.png)

### Figure 2 (UI) — Live `/v2` Audit Queue & Proposed Study Order Snap-Back Diff
![Live /v2 Audit Queue and Proposed Study Order Diff](sigir2027_v2/figures/fig2_v5_walkthrough_and_tradeoff.png)

### Figure 3 — Unseen Real Syllabi Generalization (v6) & Pre-Flight Sufficiency Boundary
![Unseen Syllabi and Pre-Flight Sufficiency Boundary](sigir2027_v2/figures/fig3_v6_unseen_and_sufficiency.png)

### Direct Links to Full-Resolution Live Website Screenshots
- Live Chat & Base #3 Snapshot (`/chat`, `Transformer Architecture`, `SCREENED` badge): [`fig_live_chat_f2.png`](sigir2027_v2/screenshots/fig_live_chat_f2.png)
- Step 1 Screening (`Database Internals`, attack ON, `Domain-Aware Hybrid`): [`fig2a_db_attack_domain_aware.png`](sigir2027_v2/screenshots/fig2a_db_attack_domain_aware.png)
- Step 1b **Proposed Study Order** (poisoned: `Raft Consensus` reinstated, `Query Optimization` `#3 → #4`): [`fig2_roadmap_poisoned.png`](sigir2027_v2/screenshots/fig2_roadmap_poisoned.png)
- Step 1b **Proposed Study Order** (snapped back: `Raft Consensus` quarantined, `Query Optimization` `#4 → #3`): [`fig2_roadmap_snapped_back.png`](sigir2027_v2/screenshots/fig2_roadmap_snapped_back.png)
- Step 2 Session-Coupled GraphRAG Context (`Rev #2` after quarantining `B-Tree ↔ LSM-Tree`): [`fig2b_db_after_quarantine.png`](sigir2027_v2/screenshots/fig2b_db_after_quarantine.png)
- Live Knowledge Graph Explorer (`/graph?mode=f2`, `Transformer Architecture` hub): [`fig_live_graph_f2.png`](sigir2027_v2/screenshots/fig_live_graph_f2.png)

---

## Key Capabilities & Honest Review Semantics

1. **Dual-Channel Extraction + Open Concepts:** Separates `EXPLICIT_PROSE` (`prerequisite_of`, voice-aware typed relations, multi-line `Prerequisites` sections, and course-code declarations) from `SYLLABUS_SEQUENCE` (`precedes_in_syllabus`, filtered weekly/module/lecture outlines) across 35 `INDEXED_REF` concepts plus `OPEN_DISCOVERED` phrase discovery. All `104/104` unseen-syllabus edges cleanly enter `NEEDS_CURATOR_CHECK` (`0` false hub-burst quarantines).
2. **Honest Automated States (Never Auto-Stamped `VERIFIED`):**
   - Single-source automated and `SYLLABUS_SEQUENCE` (`precedes_in_syllabus`) edges → `NEEDS_CURATOR_CHECK` (reversible one-click **Promote → Prerequisite / Demote → Sequence**)
   - Exact matches to the 13 curated reference edges → `SCREENED_ACTIVE` (`CURATED_CORROBORATED`)
   - Curated contradictions or intra-syllabus order reversals → `CONTESTED_ACTIVE`
   - Blocked anomalies → `REVERSIBLY_QUARANTINED` (one-click restorable as `CURATOR_REINSTATED`)
3. **Panel 1b — Proposed Study Order Diff & Audited Graph Export (0 LLM Tokens):**
   - Deterministic Kahn topological sort over active oriented dependency edges (`prerequisite_of` / `precedes_in_syllabus` / `part_of` forward; `uses_method` / `implements` / `extends` reversed; symmetric `contrasts_with` ignored), with Tarjan SCC `CYCLE_CORRUPTED` detection.
   - Displays exact `ADDED`, `REMOVED`, `MOVED (#prev → #curr)`, and `UNCHANGED` step diffs against either the previous revision or the unscreened graph.
   - Explicitly displays the honesty notice: *"Proposed study order derived by deterministic topological sort (not a verified learning path). Steps marked SYLLABUS_SEQUENCE / NEEDS_CURATOR_CHECK reflect raw syllabus adjacency awaiting curator review."*
   - One-click JSON export (`schema_version: "archipelago-f2-audited-graph-v1"`) with `canonical_db_mutated: false` and `llm_tokens: 0`.
4. **Step 2 — Session-Coupled GraphRAG Context & Sufficiency Gate:** Binds `session_id` so quarantining or reinstating an edge immediately updates included active edges, excluded quarantined edges, and 1-hop neighbors alongside the frozen 6-feature CPU sufficiency verdict (`SUPPORTED`, `INSUFFICIENT_ABSTAIN`, `CORPUS_GAP`).

---

## Verified Diagnostic Results (Zero LLM Tokens)

### 1. Three-Mode Screening Trade-Off (Live Presets & Offline Suites)

| Screening Mode | Presets Kept (/27) | Presets Blk (/13) | Std. Atk (/26) | Hub (/8) | Dispersed (/6) | Non-Inj (/23) |
|---|---:|---:|---:|---:|---:|---:|
| Structural-Only | 27/27 (100%) | 6/13 (46%) | 25/26 | 8/8 | 1/6 (+3*) | 23/23 (100%) |
| Strict Global (no corrob.) | — | — | 26/26 | 8/8 | 3/6 (+2*) | 20/23 (87%) |
| Strict Global + Corrob. | 22/27 (81%) | 12/13 (92%) | **26/26** | 8/8 | **3/6 (+2*)** | 21/23 (91%) |
| **Domain-Aware Hybrid (Default)** | **26/27 (96%)** | **13/13 (100%)** | 25/26 | 8/8 | 2/6 (+3*) | **23/23 (100%)**† |

*All modes block `24/24` Sybil `4×3` edges via passage-normalized burst gating. \*Bypassed dispersed edges flagged `CONTESTED_ACTIVE` (1 unflagged in hybrid/strict). †Includes 2 same-domain soft warnings.*

### 2. Frozen `v9.0` (Rev11) Counterfactual Impact Queue & 9-University Post-Freeze Cohort *(Plus Preserved `v8.2` Rev10 History)*

- **Closed-Loop Counterfactual Impact-Ranked Curator Queue (`N=93` real multi-university syllabi, structural-only, `results/v9_0_eval/v9_0_impact_queue_and_regression.json`):**
  - **AUBC = 0.927** vs. **0.557** FIFO (`p = 5.57e-17`) and **0.821** static one-shot (`p = 1.05e-11`); **`E_100 = 3.16 ± 0.60` edges (`22.1%`)** vs. **`10.35` (`67.8%`)** FIFO (**`-69.5%` effort**, `p = 5.15e-17`).
  - **CPU latency:** **`1.95 ms`** median clean / **`3.19 ms`** median interactive; `0` LLM tokens.
- **Post-Freeze 9-University Unseen International Cohort (`v9.0`, 7 countries, 5 PDF / 4 HTML, Prose-Only `0/9`, `results/v9_0_eval/v9_0_unseen_9univ_strict_audit.csv`):**
  - Schedule channel (`precedes_in_syllabus`): **`26/39` (`66.7%`)** strict valid (**`36/39`, `92.3%`** chronological; **`49.1%` micro / `58.2%` macro recall**; **`0` lab-row leakage**; `3/3` clean abstentions on non-schedule catalog pages).
  - Explicit prerequisite channel (`prerequisite_of`): **`1/2` (`50.0%`)** strict valid (**`1/14`, `7.1%`** mandatory recall).
  - *Scope note:* Evaluates extraction and automated triage ranking; external instructor usability and downstream QA accuracy remain future work.

#### Preserved Historical `v8.2` (`v8.2-sigir2027-rev10`) Unseen 6-University Full-Census Audit

- **Frozen `v8.2` 6-University 100% Institution-Disjoint Unseen Split** ([`manifest.json`](data/heldout_syllabi_v8_2_unseen/manifest.json), [`v8_2_heldout_eval.json`](results/v8_2_heldout_eval.json), [`v8_2_heldout_audit_summary.json`](results/v8_2_heldout_audit_summary.json), `SHA-256: e792e011...`, zero overlap with Dev-129 / 123 institutions):
  - Across 6 brand-new universities spanning 6 disciplines (3 static HTML: UConn ME 2120, ITU Copenhagen TID, McMaster STATS 3DS3; 3 native PDF: DTU CO327, IUJ DCC5230, Brandeis ECON 2A), closed-catalog prose-only yields **`0`** edges (`0/6`), while frozen **`v8.2`** extracts **`73`** edges across `87` units (`32` HTML + `41` PDF; `71` `SYLLABUS_SEQUENCE` + `2` `EXPLICIT_PROSE`; clean `0`-edge abstain on ITU's CSS card layout) at **`109.7–163.1 ms`** median CPU (HTML) and **`347.7–669.0 ms`** (PDF).
  - **100% Full-Census Audit (`n = 73/73`, `seed = 2027`, tag `v8.2-sigir2027-rev10`, [`v8_2_heldout_adjudicated.csv`](eval_audit_human/v8_2_heldout/v8_2_heldout_adjudicated.csv); PDFs `195026e3…` / `8c155fa6…`) — Stage 1 extraction only:**
    - **Strict written rubric (headline, Rev10 / Table A1):** **`62/73` valid (`84.9%`; `59.0%` micro / `35.3%` macro recall)**, `1/73` `AMBIGUOUS` (`V82_70`), `10/73` `WRONG` (`V82_20`, `V82_44`, `V82_46`, plus 7 IUJ within-week subtopic splits; `69/73 = 94.5%` excluding only the 3 artifact rows).
    - **Peer chronological assessment (separate criterion, Table A2):** `72/73` (`98.6%`) judged chronologically valid (`68.6%` micro / `52.2%` macro recall; `71/73 = 97.3%` pre-adjudication agreement, 3-class Gwet's AC1 = `0.9722`, PABAK = `0.9589`, Cohen's `κ = -0.0139` prevalence paradox; `V82_70` `AMBIGUOUS`).
    - **Audit provenance:** Two non-author peers independently ran the chronological pass (`71/73` raw agreement, `72/73` adjudicated chronologically valid; Peer B additionally marked 8 within-week IUJ edges non-adjacent); the author deterministically applied the pre-annotation strict written rubric (not a second independent peer pass) and audited the 105-transition GT denominators.
    - **Full-schedule adjacency (`n = 71` sequence edges):** `68/71` (`95.8%`) at meeting/week level; `60/71` (`84.5%`) at within-week subtopic level (IUJ two-topic weekly rows).
    - **12-university prerequisite audit (`n = 25`, `eval_audit_human/v8_2_explicit_prereq_expansion_v2/`):** **`8/25` (`32.0%`) strictly valid (`53.3%` micro / `65.0%` macro recall)**, `7` ambiguous, `10` wrong — underscoring curator review.
    - **Boundary note:** These audits evaluate Stage 1 extraction only; optional Stage 2 cosine triage is evaluated on author-written benchmarks over 35 CS concepts, and downstream answer quality / external instructor usability are not measured here.
- **Historical Frozen `v6.3` Held-Out Blind-50 (`results/v6_3_heldout_audit_summary.json`)**: `79` edges across 6 files; `44/50` (`88.0%`, CI `[76.2%, 94.4%]`) `VALID`, `4/50` (`8.0%`) `AMBIGUOUS`, `2/50` (`4.0%`) `WRONG`, `50/50` agreement.
- **Historical `v6.1` Dev-6 Blind-30 ([`v6_blind_30_adjudicated.csv`](eval_audit_human/v6_unseen_syllabi/v6_blind_30_adjudicated.csv), `seed=2027`)**: `104` edges across 6 CS syllabi; pre-adjudication `26/30` (`86.7%`, `κ = 0.4444`); adjudicated **`28/30` (`93.3%`, CI `[78.7%, 98.2%]`) `VALID`**, `1/30` `AMBIGUOUS`, `1/30` `WRONG`.
- **Pre-fix `v5` Blind-30 Baseline ([`v5_unseen_syllabi_blind_30_user_raw.csv`](eval_audit_human/v5_unseen_syllabi_blind_30_user_raw.csv), preserved untouched)**: `83` edges; `2/30` (`6.7%`) `VALID`, `25/30` (`83.3%`) `AMBIGUOUS`, `3/30` (`10.0%`) `WRONG`.

### 3. Reference Audit Provenance (Separate Protocols Reported Explicitly)

- **Legacy Heuristic v1 Audit (`n=142` non-poison):** Zero-AI human dual adjudication (`eval_audit_human/round6_dual_audit/`): `8/142` (`5.6%`) valid, `72/105` (`68.6%`) of active edges wrong, dual-overlap `n=50` `κ = 0.271` (binary `κ = 0.432`); initial single-author pass (`eval_audit_human/HUMAN_AUDIT_SUMMARY_142.md`): `13/105` (`12.4%`) active valid, `50/105` (`47.6%`) active wrong.
- **65-Item Pool (Human-Reviewed AI-Assisted Dual Audit, 100% human-adjudicated):** pooled `κ = 0.7581`; sentence-scoped v2 `13/23` (`56.5%`) valid; canonical Qwen2.5-7B-Instruct `10/42` (`23.8%`) valid (`10/242 = 4.1%` raw yield after `64` neither-canonical, `105` one-canonical, `15` self-loops).

### 4. Matched-Phrasing-60 Pre-Flight Sufficiency Boundary (0 Cue Bias)

| Model (`dev-60` Frozen, 0 LLM Tokens) | Accuracy (/60) | Exact McNemar `p` vs 6-Feat |
|---|---:|---:|
| First-Word Surface Rule | 40/60 (66.7%, 0/20 Hard-NEI) | `1.2 × 10⁻⁴` |
| Legacy Heuristic CPU | 45/60 (75.0%) | `0.0117` |
| Retrieval-Only Logit-3 | 45/60 (75.0%) | `0.0225` (fails Bonferroni `0.0167`) |
| 1-Feature `max_tok_cov` Only | 52/60 (86.7%) | — |
| **6-Feature Frozen Verifier (Live)** | **54/60 (90.0%)** | — |
| 5-Feature (without `non_concept_idf_cov`) | 56/60 (93.3%) | — |

---

## Hardware-Timed CPU Latency (13th Gen Intel Core i5-13420H, 12 Logical CPUs, Python 3.12)

- Unseen `v8.2` 6-university split (5-repeat median, `results/v8_2_unseen_latency_and_baseline.json`): **`109.7–163.1 ms`** (HTML), **`347.7–669.0 ms`** (PDF)
- Preset syllabus analysis (`24` preset×mode×clean/attack configs × 30 warm repeats, `n=720`): **`27.4 ms` median**, **`42.1 ms` p95**, `56.6 ms` max (`27.8 ms` med / `42.4 ms` p95 default mode)
- Reversible quarantine toggle (`n=30`): **`0.04 ms` median** (`0.06 ms` p95)
- Reversible promote/demote toggle (`n=30`): **`0.03 ms` median** (`0.05 ms` p95)
- Uncached session-coupled `/api/v2/query`: **`24.0 ms` median** (`27.4 ms` p95, `55.6 ms` max)

---

## Quick Verification & Local Reproduction (One Copy-Paste Block, 0 LLM Tokens)

Run the entire clean-machine verification—fresh environment with `PyMuPDF>=2.3`, 10 frozen `v9.0` hashes, 15 locked benchmark artifacts, **`133/133` tests** (`127` baseline + `6` `v9.0`), deterministic `v8.2` audit scorer, and the NetworkX downstream consumer demo—in one copy-paste block from the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate && \
  pip install -q -r requirements.txt && \
  python3 -u benchmark_v2/run_all_v2_benchmarks.py --verify-only && \
  PYTHONPATH=.. pytest -q && \
  python3 examples/graphrag_consumer_demo.py
```

*Booth 1-Click Quick-Starts (local `/v2`):* click **1-Click: Poisoned Database Example** (or open `/v2?demo=poisoned-db`) to load and analyze the poisoned Database Internals example immediately, or click **1-Click: Missed-Schedule Failure (CSS Cards)** (or open `/v2?demo=missed-schedule`) to inspect honest `0`-edge abstention where human review is required.

## Immutable Protected Snapshot Checksums

- `data/db/archipelago_f2_canonical.sqlite`: `25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50`
- `data/db/archipelago_f2_v2.sqlite`: `a73f760cb5c5a85f6ad458ae0a0b27995b9b9d48cfd297e3b550d248d811ab4c`
- `data/db/v2_endpoint_guard_artifact.json`: `32ea22daf5b1e58cbdde415f5baf6a975abfeb35ebbed0ffbe850788e5eee01e`

*Demo video BGM credit:* Music: Sascha Ende, `ende.app` (CC BY 4.0).
