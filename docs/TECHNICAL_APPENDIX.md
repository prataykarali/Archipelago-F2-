# Archipelago F2 — Technical Appendix (`v9.1` Rev13 on Frozen `v9.0` Core + Archived `v8.2` / SIGIR 2027 Demo)

This appendix supplements the 4-page ACM SIGIR 2027 Demonstrations manuscript (`sigir2027_v2_rev13/main.pdf`) with implementation micro-details for the frozen **`v9.0`** Closed-Loop Counterfactual Impact-Ranked Queue (Section 0.1), the separately labeled read-only exploratory ranking diagnostic on naturally occurring emitted errors (Section 0.2), the **`v9.1`** UI/API manual-edge upgrade, fresh-clone `N = 93` replay cache, and committed `N = 57` strict equal-risk tie-breaking ablation (Section 0.3), plus archived historical `v8.2`, `v6.3`, and `v6.2` evaluations, offline defense ablations, sufficiency verifier tables, and legacy reference-pool provenance (Sections 1–4). Every number below is computed deterministically at **0 LLM tokens** on local CPU against the frozen read-only reference snapshot (`data/db/archipelago_f2_v2.sqlite`, SHA-256 `a73f760cb5c5a85f6ad458ae0a0b27995b9b9d48cfd297e3b550d248d811ab4c`) without mutating any of the 9 core frozen `v9.0` files in `docs/V9_1_FREEZE_DELTA.json` (`9/9` SHA-256 verified).

---

## 0. Frozen `v9.0` Core & `v9.1` (Rev13) Counterfactual Impact Queue, Equal-Risk Ablation & Manual Recovery

### 0.1 Eq. (1) Implementation Details (`src/ingestion/impact_ranker.py`)

In Section 2.2 of the manuscript, every active edge $e \in E_{\text{act}}$ is scored via exact leave-one-out ablation:
$$R(e) = w_{\text{risk}}(e)\Bigl(1 + 0.45\,\hat{\Delta}_{\text{ord}}(e) + 0.45\,\hat{\Delta}_{\text{ctx}}(e) + 2.5\,\mathbb{I}[c_{\text{brk}}(e) > 0]\Bigr).$$

The exact implementation specifications moved from the main text for readability are:

1. **Target Set Construction ($T$):** Collect all capstone sinks in the active graph with $\text{out-deg} = 0$ and $\text{in-deg} > 0$. If a pure cycle leaves no sinks, fall back deterministically to up to `12` connected nodes in the active graph. Take the union with the primary target $t^*$ (curator-selected target concept, or the last alphabetical sink when unspecified) and cap $|T| \le 16$ so per-edge ablation stays bounded in milliseconds on CPU.
2. **Epistemic Risk Tiers ($w_{\text{risk}}(e)$):**
   - `CONTESTED_ACTIVE`: `4.0`
   - High-risk `NEEDS_CURATOR_CHECK` (same-domain low-cosine warning, cross-domain indexed CS pair, or injection-taint flag): `3.2`
   - Uncorroborated `prerequisite_of`: `2.6`
   - Other unchecked explicit-prose relations (`part_of`, `uses_method`, `extends`, `implements`, `contrasts_with`): `1.8`
   - Schedule sequence links (`precedes_in_syllabus`): `1.0`
   - `SCREENED_ACTIVE`, `CURATOR_REINSTATED`, or `CURATOR_ADDED`: `0.4`
3. **Raw Order Blast ($\Delta_{\text{ord}}^{\text{raw}}(e)$):**
   $$\Delta_{\text{ord}}^{\text{raw}}(e) = 2\Delta V(t^*) + \sum_{t \in T} \Delta V(t) + 0.25 \sum_{t \in T} \Delta\text{rank}_{L_1}(t),$$
   where $\Delta V(t)$ is the change in reachable ancestor count for target $t$ upon removing $e$, and $\Delta\text{rank}_{L_1}(t)$ is the $L_1$ displacement in `order_effective`. When active cycles block Kahn's topological sort, `order_effective` falls back deterministically to lexicographical ancestor ordering, matching `examples/graphrag_consumer_demo.py`.
4. **Raw Context Blast ($\Delta_{\text{ctx}}^{\text{raw}}(e)$):**
   $$\Delta_{\text{ctx}}^{\text{raw}}(e) = 2\bigl(\Delta P_{\text{db}}(t^*) + \Delta P_{\text{q}}(t^*)\bigr) + \sum_{t \in T} \Delta P_{\text{all}}(t) + 0.02 \sum_{t \in T} \Delta W(t),$$
   combining read-only SQLite CS snapshot passages ($P_{\text{db}}$, which equals `0` on non-CS courses), verbatim syllabus quote passages ($P_{\text{q}}$), total coupled passages ($P_{\text{all}} = P_{\text{db}} + P_{\text{q}}$), and exported context word counts ($W$). Including $P_{\text{q}}$ and $0.02\,\Delta W(t)$ keeps context blast active for open-domain syllabi where $P_{\text{db}} = 0$.
5. **Normalization, Cycle Breaking & Bounded Calibration:** Both $\Delta_{\text{ord}}^{\text{raw}}$ and $\Delta_{\text{ctx}}^{\text{raw}}$ are max-normalized across $E_{\text{act}}$ to $[0, 1]$ (`0` if the maximum is `0`). Cycle breaking $c_{\text{brk}}(e) = \max\bigl(0,\, c_{\text{SCC}}(G) - c_{\text{SCC}}(G \setminus \{e\})\bigr)$ counts eliminated non-trivial Tarjan strongly connected components ($|C| > 1$ or self-loop). Weighting the two non-cycle terms at `0.45` caps acyclic schedule links at $1.0 \times (1 + 0.45 + 0.45) = 1.90 < 2.60$, keeping benign lecture cut-edges strictly below uncorroborated prerequisites while breaking equal-risk ties by structural and retrieval blast.

---

### 0.2 Separately Labeled Exploratory Natural-Error Ranking Diagnostic (`N = 3` Post-Freeze Mixed-Error Courses, Read-Only)

To test queue behavior on **naturally occurring emitted extraction errors** without modifying or retuning frozen `v9.0` core code (`docs/V9_1_FREEZE_DELTA.json`, `9/9` core SHA-256 PASS), `scripts/eval_v9_0_natural_errors_readonly.py` evaluates unweighted early-retrieval performance over the already-annotated post-freeze 9-university unseen cohort (`results/v9_0_eval/v9_0_unseen_9univ_strict_audit.csv`; output saved in `results/v9_0_eval/v9_0_natural_error_ranking_diagnostic.json`).

**Cohort Filtering (`N = 3` Qualified Mixed-Error Courses; 26 Edges, 5 Natural Errors):**
- **Included (`3/9`):** `unsw_tele3118_networks` (`2/9` errors), `vt_cs4204_graphics` (`2/10` errors: 1 policy-prose false prerequisite + 1 schedule duplication), `ualberta_renr690_ml` (`1/7` error: low-blast schedule stub).
- **Excluded (`6/9`, no valid-vs.-error ranking contrast):** `edinburgh_infr11277`, `epfl_cs233_ml`, `iitb_ds303_ml` (`0` emitted edges; clean abstentions); `yukonu_math105_stats` (`0/2` errors), `usask_arec440_econ` (`0/4` errors); `kaist_ee209_prog` (`9/9` all errors).

**Macro-Mean Unweighted Metrics (`N = 3` Mixed-Error Courses; Random = 200 trials, `seed = 2027`):**

| Queue Policy | Hit@1 | Rec@3 | MRR | Unweighted AUBC | $E_{100}$ (edges) | $E_{100}$ (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v9.0 Interactive` | 0.333 | 0.167 | 0.464 | 0.476 | 5.33 | 65.2% |
| `v9.0 Static (1-shot)` | 0.333 | 0.333 | 0.464 | 0.509 | 4.67 | 58.5% |
| `Risk-Weight Only` | 0.333 | 0.333 | **0.511** | **0.589** | **4.67** | **55.7%** |
| `Flat API Order (v8.2)` | 0.000 | 0.333 | 0.344 | 0.573 | 4.67 | 55.7% |
| `Random (200 trials)` | 0.152 | 0.348 | 0.397 | 0.492 | 6.05 | 68.8% |

**Per-Course Error Ranks & Diagnostic Interpretation:**

| Course (`N` errors / `M` edges) | `v9.0 Interactive` Ranks (Unwt. AUBC) | `v9.0 Static` Ranks (Unwt. AUBC) | `Risk-Weight Only` Ranks (Unwt. AUBC) | `Flat API Order` Ranks (Unwt. AUBC) |
| :--- | :---: | :---: | :---: | :---: |
| `vt_cs4204_graphics` (2 / 10) | `[1, 4]` (0.800) | **`[1, 2]` (0.900)** | `[1, 4]` (0.800) | `[2, 4]` (0.750) |
| `unsw_tele3118_networks` (2 / 9) | `[4, 5]` (0.556) | `[4, 5]` (0.556) | **`[3, 5]` (0.611)** | `[3, 5]` (0.611) |
| `ualberta_renr690_ml` (1 / 7) | `[7]` (0.071) | `[7]` (0.071) | **`[5]` (0.357)** | `[5]` (0.357) |

*Key Diagnostic Takeaway:* On this small exploratory set (`N = 3`), counterfactual blast ranking does **not** outperform `Risk-Weight Only` in macro-mean unweighted AUBC (`0.476` interactive / `0.509` static vs. `0.589`). The per-course ranks clarify why: Eq. (1) is explicitly designed to prioritize **high-blast structural/prerequisite hazards** (catching Virginia Tech's policy-prose false prerequisite at Rank #1, and in static mode catching VT's second schedule error at Rank #2 for `Rec@3 = 1.000` vs. `0.500` for `Risk-Weight Only`), whereas **low-blast schedule-stub errors** (such as UAlberta RENR 690's peripheral link at Rank #7) affect fewer downstream ancestors than central valid lectures and therefore intentionally receive lower blast scores. A larger multi-annotator natural-error benchmark remains future work.

---

### 0.3 Fresh-Clone Reproducibility (`N = 93`), Committed Equal-Risk Ablation (`N = 57`), and `v9.1` Manual Edge Creation

1. **Fresh-Clone `N = 93` Replay (`data/v9_0_benchmark_corpus_manifest.json` + `v9_0_benchmark_structural_cache.json.gz`):** Because third-party syllabus PDFs are excluded from git (`*.pdf`), the repository commits a 130-file URL + SHA-256 manifest, an optional downloader (`scripts/fetch_v9_0_corpus.py`), and a 422.4 KB gzipped structural text replay cache. Running `scripts/eval_v9_0_impact_queue_and_regression.py --mode cache` reproduces all `N = 93` courses (`v9.0 Interactive = 0.927` vs. `Risk-Weight Only = 0.920`, `23` wins / `69` ties / `1` loss, `p = 9.04e-5`) from a fresh clone without dirtying git status.
2. **Committed Strict Equal-Risk Tie-Breaking Ablation (`N = 57`, `scripts/eval_v9_0_equal_risk_ablation.py`):** Injects 5 peripheral benign open-domain prerequisite pairs (`Art History -> Museum Curation`, `Fluid Mechanics -> Aerodynamic Drag`, `Organic Chemistry -> Polymer Synthesis`, `Plate Tectonics -> Seismic Stratigraphy`, `Urban Geography -> Regional Planning`) alongside 2 high-blast open-domain hazards targeting capstone sinks $t^*, u^*$, asserting **`w_risk == 2.6`** on every competing prerequisite edge. Across `N = 57` qualifying courses (`results/v9_0_eval/v9_0_equal_risk_ablation.json`):
   - `v9.0 Interactive & Static`: weighted AUBC **`0.7884 ± 0.0743`** (unweighted `0.7878 ± 0.0735`), `Hit@1 = 0.4737`, `Rec@2 = 0.7193`, `E_100 = 2.58 ± 0.53` (`35.2%`).
   - `Random (200x)` (unbiased equal-risk tie-break): weighted AUBC **`0.5024 ± 0.0139`** (unweighted `0.5023 ± 0.0139`), `Hit@1 = 0.2789`, `Rec@2 = 0.2776`, `E_100 = 5.62 ± 0.83` (`75.5%`); **`57/0/0` wins**, paired Wilcoxon `p = 5.14e-11`.
   - `Risk-Weight FIFO` (API-order tie-break): weighted AUBC `0.2955 ± 0.0457` (`E_100 = 6.25 ± 0.93`, `84.1%`, `57/0/0` wins, `p = 2.63e-11`).
   - `Interactive vs. Static`: `0/57/0` (`p = 1.00`), confirming closed-loop recomputation is specifically needed when cycles create `c_brk` spillover (`B1`).
3. **`v9.1` UI/API Manual Edge Creation & Redirects (`src/api/syllabus_v2.py`, `src/api/v2_server.py`, `vercel.json`):** Adds `POST /api/v2/syllabus/edge` (`CURATOR_ADDED` state, `CURATOR_MANUAL` channel, `HTTP 409` duplicate guard, reversible quarantine, live DAG/context/queue recompute, zero SQLite mutation), Step 1's `+ Add Missing Edge` bar, `/` and `/chat` $\to$ `/v2` `307` redirects, and one-line local launch (`PYTHONPATH=. uvicorn src.api.v2_server:app --host 127.0.0.1 --port 8000`). Verified by `tests/test_v9_1_manual_edge.py` (`136/136` passing) and `docs/V9_1_FREEZE_DELTA.json` (`9/9` core frozen `v9.0` files byte-identical).

---

## 1a. Archived Historical Milestone: Frozen `v8.2` Unseen 6-University Disjoint Split & Full-Census Human Audit

Following development across `Dev-129` (123 distinct institutions), parser **`v8.2`** (`SHA-256: e792e011...`) was frozen prior to fetching six brand-new, 100% institution-disjoint university syllabi spanning six disciplines (`data/heldout_syllabi_v8_2_unseen/manifest.json`; 3 static HTML + 3 native PDF), with zero post-fetch parser edits. All `73/73` extracted edges (`87` units; `32` HTML + `41` PDF; `71` `SYLLABUS_SEQUENCE` + `2` `EXPLICIT_PROSE`) underwent a **100% full-census independent dual-annotator human audit** (`seed = 2027`, `eval_audit_human/v8_2_heldout/`, `results/v8_2_heldout_audit_summary.json`), with the two disagreements (`V82_20`, `V82_70`) adjudicated strictly by the independent peers (author excluded).

| File (`data/heldout_syllabi_v8_2_unseen/`) | Institution & Course (Discipline) | Format | Units | Prose-Only | `v8.2` Seq. | `v8.2` Prose | `v8.2` Total | Consensus `VALID` | Author-Audited Recall (`TP/GT`) | Warm E2E CPU (ms, 5-rep med.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uconn_me2120.html` | Univ. of Connecticut — ME 2120 (Mech. Eng.) | HTML | 4 | 0 | 0 | 2 | 2 | 1/2 (50.0%) | 1/6 (16.7%) | 146.9 |
| `itu_copenhagen_tid.html` | IT Univ. of Copenhagen — TID (HCI / Design) | HTML | 1 | 0 | 0 | 0 | 0 | — (clean abstain) | 0/12 (0.0%) | 109.7 |
| `mcmaster_stats3ds3.html` | McMaster Univ. — STATS 3DS3 (Stats / DS) | HTML | 32 | 0 | 30 | 0 | 30 | 30/30 (100.0%) | 30/33 (90.9%) | 163.1 |
| `dtu_co327_ml.pdf` | Delhi Tech. Univ. — CO327 (CS / ML) | PDF | 36 | 0 | 30 | 0 | 30 | 30/30 (100.0%) | 30/35 (85.7%)* | 390.2 |
| `iuj_dcc5230_methods.pdf` | Intl. Univ. of Japan — DCC5230 (Soc. Sci.) | PDF | 10 | 0 | 9 | 0 | 9 | 9/9 (100.0%) | 9/9 (100.0%) | 347.7 |
| `brandeis_econ2a.pdf` | Brandeis Univ. — ECON 2A (Economics) | PDF | 4 | 0 | 2 | 0 | 2 | 2/2 (100.0%) | 2/10 (20.0%) | 669.0 |
| **Total / Aggregate (`v8.2` Frozen)** | **6 Brand-New Institutions (6 Disciplines)** | **3 HTML, 3 PDF** | **87** | **0** | **71** | **2** | **73** | **72/73 (98.6%, CI [92.6%, 99.8%])** | **72/105 (68.6% micro; 52.2% macro)** | **109.7–163.1 (HTML) / 347.7–669.0 (PDF)** |

*Notes on Frozen `v8.2` Audit (`scripts/score_v82_heldout.py`, `results/v8_2_heldout_audit_summary.json`, `results/v8_2_unseen_latency_and_baseline.json`):*
1. **Consensus Precision & Error Profile:** `72/73` (`98.6%`, Wilson 95% CI `[92.6%, 99.8%]`) `VALID`, `1/73` (`1.4%`) `AMBIGUOUS` (`V82_70` in `uconn_me2120.html`: disjunctive prerequisite `"CE 2110 and MATH 2110 or 2130"`), and **`0/73` (`0.0%`, CI `[0.0%, 5.0%]`) `WRONG`**. By format: HTML `31/32` (`96.9%`, CI `[84.3%, 99.4%]`), PDF `41/41` (`100.0%`, CI `[91.4%, 100.0%]`). By channel: `SYLLABUS_SEQUENCE` `71/71` (`100.0%`, CI `[94.9%, 100.0%]`), `EXPLICIT_PROSE` `1/2` (`50.0%`, CI `[9.5%, 90.5%]`).
2. **Inter-Annotator Agreement & High-Prevalence Paradox:** Raw pre-adjudication agreement is `71/73` (`97.3%`; Peer A = `72/73` `VALID` with `V82_20` `AMBIGUOUS`; Peer B = `72/73` `VALID` with `V82_70` `AMBIGUOUS`). Because expected chance agreement is `97.3%` at `98.6%` `VALID` prevalence, Cohen's $\kappa = -0.0139$ (classic Feinstein–Cicchetti prevalence paradox); prevalence-adjusted metrics confirm near-ceiling agreement: 3-class Gwet's AC1 = `0.9722` (binary `0.9718`) and 3-class PABAK = `0.9589` (binary `0.9452`).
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
