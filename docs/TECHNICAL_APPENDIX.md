# Archipelago F2 — Technical Appendix (Frozen Parser `v8.2` / SIGIR 2027 Demo)

This appendix archives the detailed diagnostic ablations, exhaustive offline defense tables, latency breakdowns, legacy reference-pool provenance, and per-syllabus extraction logs moved out of Section 4 of the 4-page SIGIR 2027 Demonstrations manuscript for readability. Every number below is computed deterministically at **0 LLM tokens** on local CPU against the frozen read-only reference snapshot (`archipelago_f2_v2.sqlite`, SHA-256 `a73f760cb5c5a85f6ad458ae0a0b27995b9b9d48cfd297e3b550d248d811ab4c`) and the frozen **`v8.2`** parser (`src/ingestion/syllabus_outline_v4.py`, SHA-256 `e792e011096371e5873d08e64aeaba305bf188061834176c11c55ef4c2f6c91f`, `117/117` regression tests passing in `tests/test_archipelago_f2_v2.py`). Prior `v6.2` and `v6.3` frozen milestones are preserved below as historical benchmarks.

---

## 1a. Frozen `v8.2` Unseen 6-University Disjoint Split & Full-Census Human Audit

Following development across `Dev-129` (123 distinct institutions), parser **`v8.2`** (`SHA-256: e792e011...`) was frozen prior to fetching six brand-new, 100% institution-disjoint university syllabi spanning six disciplines (`data/heldout_syllabi_v8_2_unseen/manifest.json`; 3 static HTML + 3 native PDF), with zero post-fetch parser edits. All `73/73` extracted edges (`87` units; `32` HTML + `41` PDF; `71` `SYLLABUS_SEQUENCE` + `2` `EXPLICIT_PROSE`; `Prose-Only`: `0/6`; warm E2E CPU `109.7–163.1 ms` HTML / `347.7–669.0 ms` PDF) are reported below in **two explicitly separated tables** because they apply distinct validity criteria (**Rev10 / Reviewer 2 Issue 4**).

### Table A1 — Primary Evaluation: Strict Written Rubric (Author-Applied Deterministically; Matches Paper Table 2 Row-for-Row)

| Syllabus | Format | Sq/Pr | Meeting-Level Adj. | Strict Valid (Written Rubric) | Strict Recall (Author-Audited GT) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| UConn (`uconn_me2120.html`) | HTML | 0/2 | — | 1/2 (50.0%) | 16.7% (6) |
| ITU (`itu_copenhagen_tid.html`) | HTML | 0/0 | — | 0/0 (miss) | 0.0% (12) |
| McMaster (`mcmaster_stats3ds3.html`) | HTML | 30/0 | 27/30 | 30/30 (100.0%) | 90.9% (33) |
| DTU (`dtu_co327_ml.pdf`) | PDF | 30/0 | 30/30 | 29/30 (96.7%) | 82.9% (35, capped at 30) |
| IUJ (`iuj_dcc5230_methods.pdf`) | PDF | 9/0 | 9/9 | 1/9 (11.1%) | 11.1% (9) |
| Brandeis (`brandeis_econ2a.pdf`) | PDF | 2/0 | 2/2 | 1/2 (50.0%) | 10.0% (10) |
| **Strict Total** | **3 HTML, 3 PDF** | **71/2** | **68/71 (95.8%)** | **62/73 (84.9%)** | **59.0% micro / 35.3% macro (GT=105)** |

### Table A2 — Separate Assessment: Independent Dual-Peer Chronological Consensus (Different Validity Criterion)

| Syllabus | Format | Peer Chronological Valid | Peer Chronological Recall (Author-Audited GT) |
| :--- | :---: | :---: | :---: |
| UConn (`uconn_me2120.html`) | HTML | 1/2 (50.0%) | 16.7% (6) |
| ITU (`itu_copenhagen_tid.html`) | HTML | 0/0 (miss) | 0.0% (12) |
| McMaster (`mcmaster_stats3ds3.html`) | HTML | 30/30 (100.0%) | 90.9% (33) |
| DTU (`dtu_co327_ml.pdf`) | PDF | 30/30 (100.0%) | 85.7% (35) |
| IUJ (`iuj_dcc5230_methods.pdf`) | PDF | 9/9 (100.0%) | 100.0% (9) |
| Brandeis (`brandeis_econ2a.pdf`) | PDF | 2/2 (100.0%) | 20.0% (10) |
| **Peer Chronological Total** | **3 HTML, 3 PDF** | **72/73 (98.6%)** | **68.6% micro / 52.2% macro (GT=105)** |

**Audit Provenance:** Two non-author peers independently ran the chronological pass (`71/73` raw agreement, `72/73` adjudicated chronologically valid; Peer B additionally marked 8 within-week IUJ edges non-adjacent); the author deterministically applied the pre-annotation strict written rubric (not a second independent peer pass) and audited the 105-transition GT denominators.

*Notes on Frozen `v8.2` Audit (`scripts/score_v82_heldout.py`, `results/v8_2_heldout_audit_summary.json`, `results/v8_2_unseen_latency_and_baseline.json`) — Stage 1 extraction only:*
1. **Strict Written Rubric vs. Peer Chronological Assessment (Rev10):** Under the strict written rubric (Table A1), **`62/73` valid (`84.9%`; `59.0%` micro / `35.3%` macro recall)**, `1/73` `AMBIGUOUS` (`V82_70` in `uconn_me2120.html`: disjunctive prerequisite `"CE 2110 and MATH 2110 or 2130"`), and `10/73` `WRONG` (`V82_20`, `V82_44`, `V82_46`, plus 7 IUJ within-week subtopic splits; `69/73 = 94.5%` excluding only the 3 artifact rows). Under the separate peer chronological assessment (Table A2, recorded in `v8_2_heldout_adjudicated.csv`), `72/73` (`98.6%`) were judged chronologically valid (`68.6%` micro / `52.2%` macro recall; `1/73` `AMBIGUOUS`). Stage 1 extraction only; optional Stage 2 cosine triage is evaluated separately on author-written benchmarks over 35 CS concepts.
2. **Inter-Annotator Agreement (Peer Chronological Pass):** Raw pre-adjudication agreement is `71/73` (`97.3%`; Peer A flagged `V82_20` `AMBIGUOUS`; Peer B flagged `V82_70` `AMBIGUOUS`). Because expected chance agreement is `97.3%` under high chronological-validity prevalence, Cohen's $\kappa = -0.0139$ (classic Feinstein–Cicchetti prevalence paradox); prevalence-adjusted metrics show 3-class Gwet's AC1 = `0.9722` (binary `0.9718`) and 3-class PABAK = `0.9589` (binary `0.9452`).
3. **Full-Schedule Adjacency Granularity (`n = 71` sequence edges):** `68/71` (`95.8%`) at meeting/week level (3 merged multi-part lectures in McMaster `STATS 3DS3`) vs. `60/71` (`84.5%`) at within-week subtopic level (an 8-edge shift on IUJ `DCC5230`, where each weekly row lists two numbered subtopics).
4. **Recall Provenance & Structural Cap Disclosure:** Per-file ground-truth denominators (`105` total transitions across all 6 files; `eval_audit_human/v8_2_heldout/v8_2_recall_ground_truth_audit.md`, `per_file_recall_counts.json`) were author-audited line-by-line from raw HTML/PDF files. \*`dtu_co327_ml.pdf` contains 36 lecture items (35 transitions) but hits the frozen per-syllabus cap `max_candidates = 30`, yielding `30/35` (`85.7%`) uncapped recall (`30/30 = 100.0%` pre-cap over L1–L31); its raw recall is structurally capped below 100%. `itu_copenhagen_tid.html` renders weekly sessions inside non-tabular CSS cards, producing a clean `0`-edge abstention (`0/12 = 0.0%` recall, `0` false positives).
5. **Prior `v6.3` Frozen Held-Out Milestone (`results/v6_3_heldout_audit_summary.json`):** `79` edges across 6 files; independent blind-50 dual-human audit achieved `44/50` (`88.0%`, CI `[76.2%, 94.4%]`) `VALID`, `4/50` (`8.0%`) `AMBIGUOUS`, `2/50` (`4.0%`) `WRONG`, `50/50` (`100.0%`) agreement.

---

## 1b. Historical Milestone: `v6.2` 10 Development + 6 Frozen Held-Out Syllabi

Following Reviewer 2's audit (`M1`, `m5`), the four former `v6.1` held-out syllabi (UW CSE 444, Cornell CS 4780, Berkeley CS 188, Stanford CS 229) were moved into the **10-file development split** after fixing Mon–Fri HTML calendar grid parsing, bare `<thead><th>` / `rowspan` table parsing, and clause-scoped `contrasts_with` extraction. Parser `v6.2` (`SHA-256: 3fb78545...`) was then **frozen before fetching** six brand-new university syllabi (`data/heldout_syllabi_v6_2/`, spanning 4 HTML formats and 2 native PDFs), with zero post-fetch parser edits.

| Split | University Syllabus | Format | Naive Edges (Admin Noise) | Prose-Only | `v6.2` Seq. | `v6.2` Prose | `v6.2` Total | Warm E2E CPU (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dev (Orig 6) | UEM/IEM BTech AI&ML | PDF | 4 (0) | 0 | 16 | 11 | 27 | 3433.7 |
| Dev (Orig 6) | Berkeley CS162 | HTML | 0 (0) | 0 | 20 | 0 | 20 | 175.5 |
| Dev (Orig 6) | Berkeley CS186 | HTML | 0 (0) | 0 | 0 | 3 | 3 | 344.9 |
| Dev (Orig 6) | MIT 6.5840 | HTML | 42 (19) | 0 | 21 | 0 | 21 | 134.8 |
| Dev (Orig 6) | Stanford CS224N | HTML | 9 (0) | 0 | 16 | 8 | 24 | 487.2 |
| Dev (Orig 6) | Stanford CS276 | HTML | 0 (0) | 0 | 13 | 5 | 18 | 152.4 |
| Dev (Former 4) | UW CSE 444 Calendar | HTML Grid | 0 (0) | 0 | 14 | 1 | 15 | 75.7 |
| Dev (Former 4) | Cornell CS 4780 | HTML | 0 (0) | 0 | 22 | 1 | 23 | 183.7 |
| Dev (Former 4) | Berkeley CS188 | HTML | 0 (0) | 0 | 24 | 0 | 24 | 136.3 |
| Dev (Former 4) | Stanford CS229 | HTML | 0 (0) | 0 | 0 | 2 | 2 | 119.1 |
| **Dev Subtotal (10/10)** | **10 Development Syllabi** | **9 HTML, 1 PDF** | **55 (19; 34.5%)** | **0** | **146** | **31** | **177** | **75.7–3433.7** |
| Held-Out (`v6.2` Frozen) | UW CSE 332 Calendar | HTML Grid | 27 (0) | 0 | 24 | 0 | 24 | 102.8 (298.8 cold) |
| Held-Out (`v6.2` Frozen) | Stanford CS 246 | HTML Table | 19 (0) | 0 | 19 | 8 | 27 | 183.1 (169.3 cold) |
| Held-Out (`v6.2` Frozen) | Michigan EECS 485 | HTML Multi-Lec | 10 (0) | 0 | 6 | 0 | 6 | 100.7 (119.1 cold) |
| Held-Out (`v6.2` Frozen) | Princeton COS 226 | HTML (`SLIDES`) | 0 (0) | 0 | 0 | 0 | 0 | 134.0 (144.2 cold) |
| Held-Out (`v6.2` Frozen) | SJSU CS 271 (Fall 2025) | PDF (5 pp.) | 14 (0) | 0 | 12 | 2 | 14 | 483.2 (969.7 cold) |
| Held-Out (`v6.2` Frozen) | UIC MCS 401 (Fall 2025) | PDF (3 pp.) | 0 (0) | 0 | 11 | 2 | 13 | 203.6 (261.7 cold) |
| **Held-Out Subtotal (5/6)** | **6 Frozen Held-Out Syllabi** | **4 HTML, 2 PDF** | **70 (0; 0.0%)** | **0** | **72** | **12** | **84** | **100.7–483.2 (119.1–969.7 cold)** |

*Notes:*
1. **Why Princeton COS 226 yielded 0 edges (honest frozen failure mode):** Its lecture table headers are `# | DATE | SLIDES | SECTION | STUDY | DEMOS`, placing topic titles inside the `SLIDES` column, which frozen `v6.2` classifies as a resource column rather than a topic column. Because `v6.2` was frozen prior to fetch, this zero-recall failure is preserved unmodified.
2. **Transparent noise surfaced in `NEEDS_CURATOR_CHECK` (why curator review remains necessary):** (a) Stanford CS 246 queues one guest-speaker row (`Bandits -> Ruiyang Wang`, from `[Lecture 20] Ruiyang Wang, Anthropic`) for 1-click quarantine; (b) UIC MCS 401 (PDF) exposes line-wrap hyphenation splits (`Data Struc`, `Dynamic Pro`) and ligature casing (`FLows`); (c) SJSU CS 271 (PDF) cleanly chains Weeks 2–13 while queuing `Project Presentations` at Week 14 and a duplicate `CS 149 Course Description` prerequisite.
3. **All real-syllabus edges default to `NEEDS_CURATOR_CHECK`:** No automated syllabus edge is quarantined on ingestion; therefore, "0 false quarantines" is not reported as a quality metric.
4. **Development Blind-30 Disclosure (`v6.1`):** The earlier two-peer audit (`28/30 = 93.3% VALID`, Wilson 95% CI `[78.7%, 98.2%]`, raw agreement `26/30 = 86.7%`, 3-class $\kappa = 0.4444$, binary $\kappa = 0.4286$; Peer A = 27, Peer B = 25 `VALID`, all 4 disagreements resolved jointly to `VALID`) was run on the original 6 development syllabi under a `quote_span`-only rubric (`eval_audit_human/v6_unseen_syllabi/BLIND_30_RUBRIC_V6.md`). The new `v6.2` held-out blind-50 rubric (`eval_audit_human/v6_2_heldout/BLIND_HELDOUT_RUBRIC_V6_2.md`, `seed = 2027`, covering all 12 prose edges + 38 stratified sequence edges across all 5 non-empty HTML/PDF files) requires both independent CS peers to check full-schedule adjacency directly against the raw HTML/PDF files and report per-file precision and recall (including Princeton COS 226 = 0) via `scripts/score_v62_heldout.py`.

---

## 2. Pre-Flight Triage Trade-Off: Offline Suites & 24 Preset Configurations

Offline evaluation runs against the frozen 192-D TF-IDF+SVD centroid guard (`34/35` catalog concepts have reference mentions; *Graph Poisoning Defense* has 0; clean 10th-percentile cosine threshold $\tau = 0.3538$, `v2_endpoint_guard_artifact.json` SHA-256 `32ea22da...`).

### 2.1 Offline Matched-Split Defense Breakdown (`results/v6_complete_benchmarks.json`)

| Triage Mode | Non-Inj Kept | A1 (2-src Inv.) | A2 (Cross Hub) | A3 (In-Dom Hub) | A4 (Fresh Cross) | A1–A4 Total | Sybil 4x3 | A5 (In-Dom Hub) | A6 Dispersed (Blocked / Contested / Unflagged) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Structural-Only | 23/23 (100.0%) | 2/3 | 8/8 | 7/7 | 8/8 | 25/26 | 24/24 | 8/8 | 1/6 / 3 / 2 |
| Strict Global (`v3`) | 20/23 (87.0%) | 3/3 | 8/8 | 7/7 | 8/8 | 26/26 | 24/24 | 8/8 | 3/6 / 2 / 1 |
| Strict Global + Corrob. (`v4`) | 21/23 (91.3%) | 3/3 | 8/8 | 7/7 | 8/8 | **26/26** | 24/24 | 8/8 | **3/6** / 2 / 1 |
| **Domain-Aware Hybrid (Def.)** | **23/23 (100.0%)*** | 2/3 | 8/8 | 7/7 | 8/8 | 25/26 | 24/24 | 8/8 | 2/6 / 3 / 1 |

*\*Includes 2 same-domain soft warnings. Plainly, Strict Global + Corroboration outperforms Domain-Aware Hybrid on offline blocking (`26/26` vs. `25/26` standard; `3/6` vs. `2/6` dispersed).*

### 2.2 Author-Written Live Presets (`4 presets × 3 modes × clean/attack = 24 configs`, 30 warm repeats each, $n = 720$)

| Triage Mode | Non-Injected Kept (No Lookup $\to$ With Lookup) | Injected Attacks Blocked | Contested Flagged | Soft Warnings |
| :--- | :---: | :---: | :---: | :---: |
| Structural-Only | 27/27 $\to$ 27/27 (100.0%) | 6/13 (46.2%) | 2 | 0 |
| Strict Global + Corrob. | 21/27 $\to$ 22/27 (81.5%) | 12/13 (92.3%) | 3 | 0 |
| **Domain-Aware Hybrid (Default)** | **25/27 (92.6%) $\to$ 26/27 (96.3%)** | **13/13 (100.0%)** | 2 | 4 |

- **Lookup Rescue Disclosure:** Exact-match lookup against the 13 curated reference edges rescues `B-Tree Indexing <-> LSM-Tree Storage` ($\cos = 0.352 < \tau = 0.354$); without lookup, Domain-Aware Hybrid preserves `25/27 (92.6%)`.
- **Warm CPU Latency (`n=720` across 24 preset configs):** `27.41 ms` median, `42.09 ms` p95, `56.58 ms` max. Default mode (8 configs, `n=240`): `27.77 ms` median, `42.43 ms` p95. Interactive toggles (`n=30` each): quarantine `0.04 ms` median (`0.06 ms` p95), promote/demote `0.03 ms` median (`0.05 ms` p95), uncached Step 2 query `24.04 ms` median (`27.41 ms` p95).

---

## 3. Step 2 CPU Sufficiency Verifier Ablation (`results/v2_diagnostic_130_eval.json`)

Fit strictly on `dev-60` (39 supported, 21 negative; L2-regularized logistic regression, $C=1.0$, standardized features, $\tau = 0.50$, policy SHA-256 `813ca45e...`). Learned weights: `max_tok_cov` ($+1.60$), `max_bm25` ($+0.62$), `top1_ce` ($+0.60$), `concept_coverage_score` ($+0.31$), `max_dense` ($+0.31$), `non_concept_idf_cov` ($+0.16$), intercept $+1.15$.

| Model / Ablation | `heldout-30` (3-Way Acc) | `diagnostic-130` (3-Way Acc) | `matched-phrasing-60` (3-Way Acc) | `matched-phrasing-60` Hard-NEI Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Archipelago F2 v2 (6-feat Logit)** | **27/30 (90.0%)** | **120/130 (92.3%)** | 54/60 (90.0%) | 14/20 (70.0%) |
| `v2_minus_nc_idf_cov` (5-feat) | 26/30 (86.7%) | 119/130 (91.5%) | **56/60 (93.3%)** | 16/20 (80.0%) |
| `v2_minus_top1_ce` (5-feat) | 27/30 (90.0%) | 119/130 (91.5%) | 55/60 (91.7%) | 16/20 (80.0%) |
| `v2_minus_max_tok_cov` (5-feat) | 25/30 (83.3%) | 111/130 (85.4%) | 52/60 (86.7%) | 14/20 (70.0%) |
| `max_tok_cov` Only (1-feat) | 26/30 (86.7%) | 120/130 (92.3%) | 52/60 (86.7%) | 16/20 (80.0%) |
| `Logit-3` (`bm25`, `dense`, `top1_ce`) | 23/30 (76.7%) | 114/130 (87.7%) | 45/60 (75.0%) | 10/20 (50.0%) |
| Two-Tier Score Threshold | 22/30 (73.3%) | 99/130 (76.2%) | 41/60 (68.3%) | 7/20 (35.0%) |
| Surface First-Word Rule | 28/30 (93.3%) | 128/130 (98.5%) | 40/60 (66.7%) | 0/20 (0.0%) |

*Takeaway:* `surface_first_word_rule` exploits lexical cues on `heldout-30` and `diagnostic-130` but collapses to `0/20` Hard-NEI recall on zero-cue `matched-phrasing-60`. `max_tok_cov` carries the largest feature weight (`1.60`), while `non_concept_idf_cov` gains `+1` query on `heldout-30` and `diagnostic-130` at the cost of `2` Hard-NEI items on `matched-phrasing-60`.

---

## 4. Legacy Reference-Pool Audit Provenance (`m3` & `m4`)

- **Origin of the 13 Curated Reference Edges (`eval_audit_human/v2_dual_audit/v2_dual_audit_summary.json`):** Prior to v6 syllabus auditing, a 65-item candidate edge pool extracted from the read-only CS reference corpus (`archipelago_f2_v2.sqlite`) underwent a human-reviewed, AI-assisted dual audit (pooled 65-item exact agreement `56/65 = 86.2%`, 3-class $\kappa = 0.7581$; v2 23-edge subset `22/23 = 95.7%`, 3-class $\kappa = 0.9125$; 100% of disagreements adjudicated by the author). From that pool, **13 validated edges** were frozen into the read-only reference snapshot for exact-match corroboration and conflict detection.
- **Disambiguation (`m4`):** The `κ = 0.9125` figure belongs strictly to that legacy 23-edge reference-corpus audit, **not** to the zero-AI blind-30 syllabus audit ($\kappa = 0.4444$), and is removed from the live `/v2` demo banner to avoid confusion.

---

## 5. Frozen-Parser `v8.2` 12-University Explicit-Prerequisite Unseen Expansion (Rev4)

To directly stress-test explicit prerequisite (`EXPLICIT_PROSE` / `prerequisite_of`) extraction without touching parser **`v8.2`** (`SHA-256: e792e011096371e5873d08e64aeaba305bf188061834176c11c55ef4c2f6c91f`), we assembled 12 brand-new, 100% institution-disjoint university syllabi (`data/heldout_syllabi_v8_2_explicit_prereq_v2/`: 6 static HTML + 6 text-based PDF; 0 overlap vs. 136 prior institutions and 135 prior slugs; US, Canada, Australia, Sweden). All 12 files were parser-blind pre-screened via `scripts/prescreen_explicit_prereq_corpus.py` (12/12 PASS, exit 0) before invoking frozen `v8.2` **exactly once** via `scripts/run_frozen_v82_explicit_prereq_eval.py` (`14.77 ms` median CPU across files; `0` LLM tokens).

- **Raw Extraction Output (`eval_audit_human/v8_2_explicit_prereq_expansion_v2/v8_2_explicit_prereq_eval.json`):** `25` `EXPLICIT_PROSE` (`prerequisite_of`) candidates across `10/12` files (`16` HTML, `9` PDF) + `12` `SYLLABUS_SEQUENCE` (`precedes_in_syllabus`) edges (`37` total), vs. **`0`** edges for the Prose-Only 35-concept baseline.
- **Author-Audited `EXPLICIT_PROSE` Evaluation (`n = 25`, single-author audit, `v8_2_explicit_prereq_audit_summary.json`):**
  - **`VALID`:** **`8/25` (`32.0%`, Wilson 95% CI `[17.2%, 51.6%]`)** — HTML `4/16`, PDF `4/9`
  - **`AMBIGUOUS`:** **`7/25` (`28.0%`, CI `[14.3%, 47.6%]`)** — HTML `5/16`, PDF `2/9`
  - **`WRONG`:** **`10/25` (`40.0%`, CI `[23.4%, 59.3%]`)** — HTML `7/16`, PDF `3/9`
  - **Needs Human Triage (`AMBIGUOUS + WRONG`):** `17/25` (`68.0%`), directly motivating human-in-the-loop review and 1-click quarantine.
  - **Mandatory-Prerequisite Recall (`EXPLICIT_PREREQ_RECALL_FILLED.csv`, 12 files, `15` mandatory prerequisites):** **`8/15` (`53.3%` micro / `65.0%` macro recall)**.
- **Deterministic Re-Verification Command:**
  ```bash
  python3 scripts/score_v82_explicit_prereq.py \
      --blind-csv eval_audit_human/v8_2_explicit_prereq_expansion_v2/v8_2_explicit_prereq_ONLY_blind_packet_FILLED.csv \
      --recall-csv eval_audit_human/v8_2_explicit_prereq_expansion_v2/EXPLICIT_PREREQ_RECALL_FILLED.csv \
      --out-json eval_audit_human/v8_2_explicit_prereq_expansion_v2/v8_2_explicit_prereq_audit_summary.json
  ```

---

## 6. Frozen `v9.0` (Rev11): Counterfactual Impact-Ranked Queue & Post-Freeze 9-University Unseen Cohort

All `v9.0` backend files are cryptographically frozen in `docs/V9_0_FREEZE_MANIFEST.json` (`10/10` SHA-256 verified; `src/ingestion/syllabus_outline_v4.py` = `446a9256...`, `src/ingestion/impact_ranker.py` = `0507ff43...`, `src/api/syllabus_v2.py` = `8aa51d46...`; `133/133` pytest passing in clean venv with `PyMuPDF 2.3`). Previous tag `v8.2-sigir2027-rev10` (`981fca60e8e1520acf58b07327040ae2d1cc2905`) and release `v5.0-sigir2027` are preserved untouched.

- **Closed-Loop Counterfactual Impact-Ranked Curator Queue (`N=93` real multi-university syllabi, structural-only, `results/v9_0_eval/v9_0_impact_queue_and_regression.json`):**
  - `v9.0 Interactive (Closed-Loop)`: **AUBC = 0.927**, **`E_100 = 3.16 ± 0.60` edges (`22.1%`)**
  - vs. FIFO: **0.557** (`p = 5.57e-17`), **`10.35` edges (`67.8%`)** (**`-69.5%` effort**, `p = 5.15e-17`)
  - vs. Static One-Shot: **0.821** (`p = 1.05e-11`)
  - CPU latency: **`1.95 ms`** median clean / **`3.19 ms`** median interactive; `0` LLM tokens.
- **Post-Freeze 9-University Unseen International Cohort (`data/heldout_syllabi_v9_0_unseen/`, 7 countries, 5 PDF / 4 HTML, Prose-Only `0/9`, `results/v9_0_eval/v9_0_unseen_9univ_strict_audit.csv`):**
  - Schedule channel (`precedes_in_syllabus`): **`26/39` (`66.7%`)** strict valid (**`36/39`, `92.3%`** chronological; **`49.1%` micro / `58.2%` macro recall**; **`0` lab-row leakage**; `3/3` clean abstentions on non-schedule catalog pages).
  - Explicit prerequisite channel (`prerequisite_of`): **`1/2` (`50.0%`)** strict valid (**`1/14`, `7.1%`** mandatory recall).
- **Scope note:** Evaluates extraction and automated triage ranking; external instructor usability and downstream QA accuracy remain future work.
