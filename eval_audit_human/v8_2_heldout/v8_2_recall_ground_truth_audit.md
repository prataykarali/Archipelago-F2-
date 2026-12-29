# Exhaustive Line-by-Line Recall Ground-Truth Audit — Frozen v8.2 Unseen Split

- **Provenance:** Author-audited exhaustive counts directly from the six locked raw HTML/PDF files in `archipelago/data/heldout_syllabi_v8_2_unseen/` (disjoint from all 123 Dev-129 institutions).
- **Total Ground-Truth Valid Edges:** `105` across 6 files (`6 + 12 + 33 + 35 + 9 + 10`).
- **Structural Cap Footnote (`dtu_co327_ml.pdf`):** `v8.2` applies `max_candidates=30`, structurally capping recall on this 36-lecture syllabus at `30/35 (85.7%)` despite `30/30 (100%)` pre-cap recovery across Lectures 1–31.

| File | Format | Extracted | Consensus VALID | Ground-Truth Valid | Recall (%) | Line-by-Line Basis |
|---|---|---:|---:|---:|---:|---|
| `uconn_me2120.html` | HTML | 2 | 1 | 6 | 16.7% | 5 adjacent module transitions (Module_0..Module_5 in body overview; schedule hosted externally on HuskyCT) + 1 strictly mandatory conjunct prerequisite (CE 2110 -> ME2120; MATH 2110 or 2130 is disjunctive). |
| `itu_copenhagen_tid.html` | HTML | 0 | 0 | 12 | 0.0% | 11 adjacent substantive weekly transitions across 12 topic weeks (Weeks 1-9, 11-13 in CSS div.row cards; excludes Autumn break, Week 10 'No new material' Q&A, Week 14 exam prep) + 1 mandatory pre-week-1 prerequisite (JavaScript, the Language). v8.2 cleanly abstained (0 edges) on non-table CSS card divs. |
| `mcmaster_stats3ds3.html` | HTML | 30 | 30 | 33 | 90.9% | 33 adjacent transitions across 34 substantive instructional table rows (TR04 Data visualization I through TR41 Week 13 computing in R; excludes TR02 setup, TR03 intro, TR17-19 Midterm recess, TR37 Good Friday, TR42 Wrap-up; prerequisites are 4-way disjunctive). 3 unextracted transitions are merged multi-part pairs (Data viz II->III, Clustering I->II, Penalized reg I->II). |
| `dtu_co327_ml.pdf` | PDF | 30 | 30 | 35 | 85.7% | 35 adjacent lecture transitions across Lectures 1-36 (0 prerequisites). Note structural parser cap: v8.2 capped output at max_candidates=30 (30/30 = 100% pre-cap over L1-L31; 30/35 = 85.7% uncapped). |
| `iuj_dcc5230_methods.pdf` | PDF | 9 | 9 | 9 | 100.0% | 9 adjacent meeting-level weekly transitions across 10 active scheduled weeks (Weeks 1, 3-11; Week 2 Apr. 11 'No Class: Instructor is out of town'; Prerequisites: None). At within-week subtopic granularity (topics 1-20), 19 subtopic transitions exist. |
| `brandeis_econ2a.pdf` | PDF | 2 | 2 | 10 | 20.0% | 10 adjacent daily-row transitions across 11 substantive dated topic rows (11-Jul Intro & Demand through 8-Aug Inflation & Money; excludes Midterm Exam, Review Sessions, Final Exam; 0 course-code prerequisites). At week-header granularity (Weeks 1-5), 4 weekly transitions exist. |
