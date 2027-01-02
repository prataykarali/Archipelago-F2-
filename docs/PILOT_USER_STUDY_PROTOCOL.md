# Archipelago F2 (`v9.1`) — Turnkey 10-Minute Pilot User-Study Protocol (Instructors & TAs)

> **Status:** Ready-to-run instrument (**unrun** as of `v9.1` / Rev13; **zero** synthetic or simulated participant data is included in the SIGIR 2027 manuscript). Running `n = 5–8` instructors or teaching assistants using this exact script before the Feb 11, 2027 paper deadline provides real empirical usability evidence without modifying frozen `v9.0` code.

## 1. Study Objective & Design
Evaluate whether instructors and TAs using **Archipelago F2 (`/v2`, `v9.1`)** can:
1. Identify and quarantine a cross-domain injected prerequisite faster and more accurately with the **Impact-Ranked Queue** than with flat extraction order;
2. Inspect and quarantine a naturally occurring extraction error from an unseen university syllabus using verbatim source quotes; and
3. Recover an unextracted mandatory prerequisite using **`v9.1` `+ Add Missing Edge`** and verify the resulting update in the **Proposed Study Order** DAG.

- **Target sample:** `n = 5–8` CS/Engineering instructors, PhD TAs, or graduate graders (within-subjects counterbalanced AB/BA for Task 1 if comparing Impact Queue vs. Flat order, or single-arm timed formative usability pilot across all 3 tasks).
- **Duration:** `~10 minutes` per participant (zero login, zero API keys, runs on `https://archipelago-sigir.vercel.app/v2` or local `uvicorn src.api.v2_server:app`).
- **Ethics / Consent:** Voluntary formative tool evaluation; record only anonymized participant ID (`P01..P08`), role (Instructor / TA), task timings, binary completion, and 5-point Likert responses (no PII).

---

## 2. Step-by-Step Participant Script (~10 Minutes)

### Warm-Up (1 min)
Open `/v2` in `Domain-Aware Hybrid` (default) mode. Explain briefly: *"This tool parses course syllabi into dependency links on CPU with zero LLMs. Nothing is auto-labeled verified. Your job is to audit links before exporting the graph to a course assistant."*

### Task 1 — High-Blast Cross-Domain Triage (`Database Internals`, ~3 min)
- **Setup:** Load the `Database Internals` preset with injected poison active (reinstate `Raft Consensus -> B-Tree Indexing` if initially quarantined so it appears at Rank #1 with impact chip `-2 DB psg (97w)`).
- **Prompt to participant:** *"Inspect the top-ranked link and its verbatim quote, verify whether it belongs in a Databases course, quarantine it if erroneous, and tell me what changed in the Proposed Study Order and retrieved context."*
- **Objective pass criteria:**
  1. Quarantines `Raft Consensus -> B-Tree Indexing`;
  2. Correctly identifies `Query Optimization` snapping `#4 -> #3` (and off-domain Raft passages removed).
- **Measures:** Time to quarantine (`t1_sec`), correct diff identification (`0/1`), false quarantines (`count`).

### Task 2 — Naturally Occurring Unseen-Syllabus Error (`Virginia Tech CS 4204` or `KAIST EE209`, ~3 min)
- **Setup:** Paste `data/heldout_syllabi_v9_0_unseen/vt_cs4204_graphics.html` (or `kaist_ee209_prog.html`) into Step 1 and click Analyze.
- **Prompt to participant:** *"Find at least one false extraction produced by the parser on this real university syllabus using the verbatim quotes, and quarantine it."*
- **Objective pass criteria:** Quarantines `Previous Project -> Each Project Is Designed` (VT Rank #1 policy-prose false positive) or `3D Viewing 3D Viewing` (VT duplication) / `Children's Day` (KAIST holiday leak).
- **Measures:** Time to first valid quarantine (`t2_sec`), quote-grounded justification (`0/1`), false quarantines (`count`).

### Task 3 — Missing-Prerequisite Recovery (`Edinburgh INFR11277`, `v9.1`, ~2 min)
- **Setup:** Paste `data/heldout_syllabi_v9_0_unseen/edinburgh_infr11277.html` (which cleanly abstains with `0` extracted links despite listing 4 mandatory math prerequisites: `Calculus`, `Graph Theory`, `Probability`, `Linear Algebra`).
- **Prompt to participant:** *"The parser missed the course's mandatory math prerequisites. Use `+ Add Missing Edge` in Step 1 to add `Linear Algebra -> Foundations of Data Science` (`prerequisite_of`) with a short curator note, and confirm it appears in the Proposed Study Order."*
- **Objective pass criteria:** Submits manual edge (`CURATOR_ADDED`), verifies it appears in the active table and Proposed Study Order DAG, and optionally tests 1-click quarantine/reinstatement.
- **Measures:** Time to add & verify (`t3_sec`), completion (`0/1`).

### Post-Task Questionnaire (~1 min, 1 = Strongly Disagree to 5 = Strongly Agree)
- **Q1 (Trust / Honesty):** *"Seeing verbatim quotes and honest review states (never auto-labeled verified) made me confident in deciding which links to keep or quarantine."*
- **Q2 (Queue Utility):** *"Ranking links by structural/context impact helped me focus on the most disruptive errors first."*
- **Q3 (Diff Clarity):** *"The before/after Proposed Study Order diff made the downstream effect of quarantining an edge immediately clear."*
- **Q4 (Manual Recovery):** *"Adding a missing prerequisite manually in Step 1 was straightforward when the parser missed an edge."*
- **Q5 (Adoption):** *"I would use a pre-flight auditing tool like this before deploying a course syllabus into an AI teaching assistant."*
- **Open prompt:** *"What was the single most confusing element or missing feature?"*

---

## 3. Data Logging & Analysis Schema
Log each session as one row in `docs/draft_human_study_protocol/pilot_results.csv` (never commit synthetic rows):
```csv
participant_id,role,t1_sec,t1_pass,t1_fp,t2_sec,t2_pass,t2_fp,t3_sec,t3_pass,q1_trust,q2_queue,q3_diff,q4_manual,q5_adopt,notes
```
Report median (IQR) completion times, exact task success counts (`k/n`), total false quarantines, and per-item median Likert ratings.
