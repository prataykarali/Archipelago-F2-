# Archipelago F2 (SIGIR 2027 Rev13) — *The Paper Map* Cross-Section Door Audit & Reviewer 2 Traceability

## 1. *The Paper Map* Audit (Zero Orphan Tables or Figures)
Per *The Paper Map* (`uploads/abc.pdf`), every table and figure must be connected to at least one **other section** via a **door sentence** that passes the **Hand Test**: (1) names the artifact, (2) states what it shows, and (3) states what that means for the research question (not merely a bare pointer).

| Artifact | Home Section | Cross-Section Room(s) Using It | Verbatim Door Sentence (Passes Hand Test) | Door Type |
| :--- | :--- | :--- | :--- | :--- |
| **Table 1** (`tab:positioning`) | Sec. 1 (Introduction) | **Sec. 4.2** (Limitations & Future Work) | *"As Table 1 establishes, zero-token CPU execution trades automated prerequisite recall against learned/LLM extractors—explaining both Table 3's 7.1% recall and v9.1's manual edge bar."* | Explains a result & shows a limit |
| **Figure 1** (`fig:arch`) | Sec. 2 (Architecture) | **Sec. 3** (Walkthrough & Booth Plan) | *"Figure 1 demonstrates that one-click quarantine reverses study-order distortion immediately on CPU without mutating the reference database, proving that curators can audit downstream GraphRAG impact before export."* | Answers the question |
| **Table 2** (`tab:impact_bench`) | Sec. 4.1 (Impact Queue Benchmarks) | **Sec. 6** (Conclusion) | *"Table 2 confirms bounded impact-aware tie-breaking on mixed-risk syllabi (23W/69T/1L vs. Risk-Only; −69.5% effort vs. Flat API)..."* | Answers the question & scopes claim |
| **Figure 2** (`fig:benchmark`) | Sec. 4.1 (Impact Queue Benchmarks) | **Sec. 2.2** (Calibration) & **Sec. 6** (Conclusion) | *"Figure 2B proves +0.286 AUBC gain over Random when risk ties strictly at w_risk = 2.6 (N = 57)..."* (and Sec. 2.2 links calibration directly to Fig. 2B) | Rules out alternative explanation (risk-only sufficiency) |
| **Table 3** (`tab:unseen_v9`) | Sec. 4.2 (Unseen Audit) | **Sec. 3** (Walkthrough) & **Sec. 6** (Conclusion) | *"As Table 3 shows, unseen international syllabi expose two complementary error modes: emitted formatting/policy errors... and missed prerequisites..."* and *"Table 3 clarifies real-world boundaries (66.7% strict / 92.3% chronological schedule validity, 7.1% automated prerequisite recall)..."* | Shows a limit & motivates v9.1 UI |

**Audit Result:** `5/5` artifacts have active cross-section doors passing all three Hand Test criteria (`0` orphan tables/figures).

---

## 2. Reviewer 2 Checklist Traceability (Rev12 $\to$ Rev13)

| Reviewer 2 Critique | Rev13 Resolution & Verification |
| :--- | :--- |
| **1. Table 2 fails on fresh clone (`N = 14` vs. `N = 93`)** | Committed `data/v9_0_benchmark_corpus_manifest.json` (130 syllabi), `data/v9_0_benchmark_structural_cache.json.gz` (422.4 KB), `scripts/fetch_v9_0_corpus.py`, and `--mode auto|raw|cache` in `scripts/eval_v9_0_impact_queue_and_regression.py`; verified `N = 93` exact match from cache with non-overwriting `/tmp/` default output. |
| **2. No generator script for equal-risk stress test (`N = 22` orphaned)** | Committed deterministic `scripts/eval_v9_0_equal_risk_ablation.py` (`--mode cache`, strictly asserting `w_risk == 2.6`), reproducing **`N = 57`** qualifying courses (`0.788` vs. `0.502` Random, `57/0/0` wins, `p = 5.14e-11`, `-54.1%` effort). Updated Fig. 2B, Table/text, and docs to `N = 57`. |
| **3. Thin mixed-risk ranking gain (`0.927` vs. `0.920`, 69 ties)** | Reframed throughout paper & abstract as **impact-aware tie-breaking**, reporting explicit **`23 wins / 69 ties / 1 loss`** in Abstract, Table 2, Fig. 2A, Sec. 4.1, and Conclusion. |
| **4. Natural-error negative result & user study** | Highlighted `N = 3` read-only natural-error diagnostic (`0.476` inter / `0.509` static vs. `0.589` Risk-Only, `0.573` Flat API) prominently in Abstract, Sec. 4.2, and EasyChair Abstract; kept zero fabricated user-study data and provided turnkey `docs/PILOT_USER_STUDY_PROTOCOL.md`. |
| **5. `7.1%` prereq recall & no manual edge creation** | Added `v9.1` `POST /api/v2/syllabus/edge` + Step 1 `+ Add Missing Edge` bar (`CURATOR_ADDED`, reversible, HTTP 409 guard, zero DB mutation, 3 new tests in `tests/test_v9_1_manual_edge.py`, `136/136` passing) while stating **`7.1% (1/14)`** automated recall plainly everywhere. |
| **6. `/chat` LLM contradiction & stale `"Paper PDF"` / video links** | Added `/` and `/chat` $\to$ `/v2` `307` redirects in `src/api/syllabus_v2.py` + `vercel.json`, added one-line local server `src/api/v2_server.py`, modernized `README.md` & `REVIEWER_GUIDE.md`, updated header/paper/abstract links to `v9.1-sigir2027`, and prepared the Antigravity Vercel deploy prompt + zoomed-in `v9.1` video shot list. |
| **7. Define AUBC & $E_{100}$; explain KAIST (`0/9` vs. `9/9`) & `"Prose-Only: 0/9"`** | Defined AUBC and $E_{100}$ explicitly at the start of Sec. 4.1; explained KAIST EE209's HTML date-stripper `()`, duplicate twice-weekly labels, and `"Children's Day"`/`"Lecture 18"` artifacts plus closed-catalog `"Prose-Only: 0/9"` in Sec. 4.2. |
| **8. Verify all 20 references & Table 1 `"No"` cells** | Audited 20/20 references against retrieved literature: replaced unverified `noughabi2026defense` with verified `guo2025filtergraphrag` (EMNLP 2025) + `edemacu2025` (IEEE IRI 2025), fixed `he2025transparency` (CHIIR 2025) and `ain2025coursemapper` (EMOOCs 2025); verified all Table 1 cells. |
| **9. Abstract opens with user/problem/booth & trims p-values/decimals** | Rewrote `easychair-abstract.tex` opening directly with instructors/TAs, the pre-flight graph error problem, and the live SIGIR booth interaction, trimming scientific-notation p-values and rounding cleanly. |
