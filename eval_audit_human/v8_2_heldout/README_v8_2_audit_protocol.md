# Frozen-Parser Blind Dual-Annotator Full-Census Audit Protocol — Archipelago F2 v8.2

- **Status:** FROZEN SINGLE-SHOT `v8.2` EXTRACTION (parser frozen & SHA-256 verified before locking unseen manifest; zero parser edits after fetch; zero parser invocations during candidate discovery).
- **Frozen Parser:** `archipelago/src/ingestion/syllabus_outline_v4.py` (`SHA-256`: `e792e011096371e5873d08e64aeaba305bf188061834176c11c55ef4c2f6c91f`)
- **Disjointness Guarantee:** All 6 unseen universities are **100% disjoint** from all **123 institutions across the 129-syllabus development corpus (Dev-129)** (programmatically verified across all 15 prior manifests).
- **Unseen Evaluation Corpus (`archipelago/data/heldout_syllabi_v8_2_unseen/`):** 6 *a priori* unseen syllabi across 6 new universities in 5 countries and 6 disciplines (3 rendered static HTML + 3 PDF):
  1. `uconn_me2120.html` — **University of Connecticut** (USA), *ME 2120: Applied Mechanics II: Engineering Dynamics* [Mechanical Engineering; HTML; 2 edges extracted: 0 sequence, 2 prose; URL: `https://raw.githubusercontent.com/cooperrc/engineering-dynamics/gh-pages/syllabus.html`]
  2. `itu_copenhagen_tid.html` — **IT University of Copenhagen** (Denmark), *TID: Technical Interaction Design (Autumn 2026)* [Human-Computer Interaction / Interaction Design; HTML; 0 edges extracted: 0 sequence, 0 prose; URL: `https://raw.githubusercontent.com/itu-tid/lecture-notes/main/syllabus.html`]
  3. `mcmaster_stats3ds3.html` — **McMaster University** (Canada), *STATS 3DS3: Data Science (Winter 2021)* [Statistics / Data Science; HTML; 30 edges extracted: 30 sequence, 0 prose; URL: `https://raw.githubusercontent.com/pratheepaj/pratheepaj.github.io/master/teaching/stats3ds3/index.html`]
  4. `dtu_co327_ml.pdf` — **Delhi Technological University** (India), *CO327: Machine Learning (Winter 2023-24)* [Computer Science / Machine Learning; PDF; 30 edges extracted: 30 sequence, 0 prose; URL: `https://raw.githubusercontent.com/garimachhikara128/garimachhikara128.github.io/master/teaching/material/ml/ML_Syllabus.pdf`]
  5. `iuj_dcc5230_methods.pdf` — **International University of Japan** (Japan), *DCC5230: Research Methodology (Spring 2017)* [Social Science / Research Methodology; PDF; 9 edges extracted: 9 sequence, 0 prose; URL: `https://raw.githubusercontent.com/yukiyanai/yukiyanai.github.io/master/teaching/methodology/docs/syllabus-methods-2017spring.pdf`]
  6. `brandeis_econ2a.pdf` — **Brandeis University** (USA), *ECON 2A: A Survey of Economics (Summer 2023)* [Economics; PDF; 2 edges extracted: 2 sequence, 0 prose; URL: `https://raw.githubusercontent.com/omontti/orianamontti/gh-pages/Econ2A_Syllabus.pdf`]
- **100% Full-Census Blind Audit (`n = 73/73`, `seed = 2027`):** Rather than subsampling, **every single extracted edge (73/73: 32 HTML + 41 PDF; 71 `precedes_in_syllabus`, 2 `prerequisite_of`)** is included in randomized blind order (`V82_01`–`V82_73`), eliminating sampling variance completely.

---

## Independent Dual-Peer Protocol (Non-Author Peers)

1. **Annotator A** fills `v8_2_heldout_annotator_A.csv` independently using this rubric while checking the raw HTML/PDF files in `archipelago/data/heldout_syllabi_v8_2_unseen/`.
2. **Annotator B** fills `v8_2_heldout_annotator_B.csv` independently without seeing Annotator A's labels or notes.
3. **Per-File Recall Counts:** Fill `v8_2_heldout_recall_sheet.csv` (column `ground_truth_valid_edges_INTEGER`) or `per_file_recall_counts_template.json` with the ground-truth integer count of valid adjacent instructional topic transitions + explicit mandatory prerequisites observed in each of the **6 raw files** (including `itu_copenhagen_tid.html` where `v8.2` abstained with 0 edges and `dtu_co327_ml.pdf` where `max_candidates=30` capped the 36-lecture plan).
4. **Score & Compute Agreement:**
   ```bash
   python3 archipelago/scripts/score_v82_heldout.py \
     --annotator-a archipelago/eval_audit_human/v8_2_heldout/v8_2_heldout_annotator_A.csv \
     --annotator-b archipelago/eval_audit_human/v8_2_heldout/v8_2_heldout_annotator_B.csv \
     --recall-csv archipelago/eval_audit_human/v8_2_heldout/v8_2_heldout_recall_sheet.csv
   ```
5. **Consensus Adjudication (Author Excluded):** Resolve any disagreements exported to `v8_2_disagreements_to_adjudicate.csv` into `v8_2_heldout_adjudicated.csv` against the raw HTML/PDF schedules, then re-run `score_v82_heldout.py --adjudicated ...` to generate `archipelago/results/v8_2_heldout_audit_summary.json`.

---

## Columns to Fill in `v8_2_heldout_annotator_{A,B}.csv`

1. **`label_VALID_AMBIGUOUS_WRONG`**: Exactly one of `VALID`, `AMBIGUOUS`, or `WRONG` (`V`, `A`, `W` shortcuts accepted).
2. **`full_schedule_adjacent_YES_NO_NA`**:
   - For `precedes_in_syllabus`: `YES` if `head` and `tail` correspond to genuinely consecutive instructional topics/sessions in the full raw HTML/PDF schedule (skipping official holidays, recesses, exam days, or merging consecutive multi-part lectures of the *same* topic such as `Clustering I` + `Clustering II` or `Data visualization II` + `Data visualization III` still counts as `YES` if no distinct intermediate topic was skipped); `NO` if a distinct substantive topic row was skipped or order is reversed.
   - For `prerequisite_of`: `NA`.
3. **`error_category_if_not_valid`**: Leave blank for `VALID`. Otherwise choose one concise tag: `SKIPPED_LECTURE`, `ADMIN_OR_ROOM_LEAK`, `SPEAKER_OR_PERSON_NAME`, `PDF_HYPHEN_OR_LIGATURE`, `BAD_CONCEPT_ALIAS`, `TRUNCATED_OR_MERGED_LABEL`, `BRACKET_OR_LINK_ARTIFACT`, `DUPLICATE_OR_REDUNDANT`, `WRONG_DIRECTION`, `UNSUPPORTED_PREREQ`, or `OTHER`.
4. **`notes`**: Concise 1-sentence rationale referencing the raw HTML/PDF schedule row/section (mandatory whenever label is `AMBIGUOUS` or `WRONG`, or whenever `full_schedule_adjacent_YES_NO_NA == NO`).

---

## Channel-Specific Adjudication Criteria (Identical to v6.3 Rubric)

### 1. `relation_type == precedes_in_syllabus`
- **`VALID`**: Both `head` and `tail` cleanly represent actual instructional lecture/week/lab topics in the raw HTML/PDF file, in exact chronological order, with no skipped distinct substantive topic between them, and no room/HW/exam/presentation/speaker/link-tag leakage. *(Literal source typos like `tress` or `Supervise`, shortened multi-topic row titles, and merged consecutive `Part I / Part II` lectures of the same topic remain `VALID`.)*
- **`AMBIGUOUS`**: Chronological order holds and both refer to real topics in the syllabus, **but** one label retains a minor formatting/truncation artifact, overly generic wording, or skips a single borderline/review session.
- **`WRONG`**: Skips one or more distinct substantive lectures in the raw schedule, leaks an administrative/logistics/makeup/exam-only row as an endpoint (e.g., `Announcement of Methods of Internal/class Assessment`, `Makeup`), truncates a label into a broken non-concept fragment (e.g., `Foundations -> Analyzing`), reverses chronological order, or maps to the wrong concept.

### 2. `relation_type == prerequisite_of`
- **`VALID`**: The raw HTML/PDF file explicitly states that `head` (concept or course code) is a **mandatory prerequisite** for `tail`, in the exact `head -> tail` direction, without misleading boilerplate.
- **`AMBIGUOUS`**: Legitimate prerequisite context in the file, but phrasing is hedged, optional, disjunctive (`A or B`), or attaches minor boilerplate.
- **`WRONG`**: Negated prerequisite, reversed direction, wrong entity mapping, textbook/software instruction misparsed as prerequisite, or non-technical administrative text.

---

## Integrity & Anti-Leakage Rules

1. **Zero Parser Edits:** Do not modify `syllabus_outline_v4.py` after inspecting these 6 unseen files.
2. **Never Edit Blind Keys:** Keep `v8_2_heldout_master.csv`, `v8_2_heldout_all_edges.csv`, and `v8_2_heldout_key.json` untouched.
3. **Honest Recall Reporting:** Always include all 6 unseen files (including `itu_copenhagen_tid.html` and `dtu_co327_ml.pdf`) in the denominator of per-file, micro, and macro recall.

---

## Chronology Disclosure & Strict-Rubric Sensitivity Addendum (Rev5)

- **Protocol Timing:** Parser `v8.2` (`e792e011096371e5873d08e64aeaba305bf188061834176c11c55ef4c2f6c91f`) was frozen *before* fetching the 6 unseen syllabi and executed in a single shot with zero post-fetch parser edits. This protocol document was assembled **post-extraction and pre-annotation** (listing the 6 fetched filenames, edge counts, and concrete extracted examples for the two independent peers before they labeled `v8_2_heldout_annotator_{A,B}.csv`).
- **Rubric-vs.-Label Audit:** Auditing the recorded peer consensus (`72/73 [98.6%] VALID`, `1/73 AMBIGUOUS` on `V82_70`, `0/73 WRONG`) against the `WRONG` clause above revealed three edges that peers marked chronologically `VALID` despite noting rubric-flagged artifacts in their CSV notes (`V82_20` Brandeis `Foundations -> Analyzing` truncated titles; `V82_46` DTU `Announcement of Methods...` administrative item; `V82_44` IUJ `Makeup` row), plus 7 additional IUJ weekly rows (`V82_02`, `V82_29`, `V82_35`, `V82_41`, `V82_49`, `V82_65`, `V82_66`) that Annotator B flagged `full_schedule_adjacent_YES_NO_NA=NO` due to two-topic weekly rows.
- **Strict-Rubric Sensitivity (Computed Deterministically from Recorded Peer CSVs):**
  - Recorded peer consensus: **72/73 (98.6%)** `VALID` (`68.6%` micro / `52.2%` macro recall vs. 105 GT).
  - Strict rubric (reclassifying `V82_20`, `V82_44`, `V82_46` to `WRONG`): **69/73 (94.5%)** `VALID`, `1/73` `AMBIGUOUS`, `3/73` `WRONG` (`65.7%` micro / `48.2%` macro recall).
  - Strict rubric + IUJ within-week subtopic granularity (all 10 rows): **62/73 (84.9%)** `VALID`, `1/73` `AMBIGUOUS`, `10/73` `WRONG` (`59.0%` micro / `35.3%` macro recall; `63/73 [86.3%]` if excluding only `V82_20` + 8 IUJ rows).
- **2-Minute Peer Re-Adjudication Packet:** All 10 affected edges are staged in `v8_2_strict_rubric_readjudication_10edges.csv` for formal non-author peer confirmation without author intervention; run `python3 scripts/reconcile_v82_strict_rubric.py` once peers fill `peer_strict_label_VALID_AMBIGUOUS_WRONG`.
