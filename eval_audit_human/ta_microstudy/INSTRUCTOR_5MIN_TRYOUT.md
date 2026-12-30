# Archipelago F2 — 5-Minute Live Instructor / TA Tryout (n = 3–5)

**Live URL (Zero Login / Zero API Keys):** `https://archipelago-sigir.vercel.app/v2`  
**Time Required:** ~5 minutes per non-author instructor, TA, or CS graduate researcher.  
**Metrics Logged:** Completion time (`time_seconds`), errors caught (`errors_caught`), errors missed (`errors_missed`), clarity (1–5), usefulness (1–5), and one-sentence feedback.

## Step-by-Step Tryout (Start a Timer Before Step 1)
1. **Open the live workbench:** Visit `https://archipelago-sigir.vercel.app/v2`.
2. **Task 1 — Live Audit & Quarantine (~2.5 min):**
   - Click the 1-click quick-start for **Database Internals (Under Attack)**.
   - Inspect the Step 1 Audit Queue (`4/4` clean kept, `4/4` blocked).
   - Click **Reinstate** on `Raft Consensus -> B-Tree Indexing` and watch the Step 1b *Proposed Study Sequence* shift (`Query Optimization #3 -> #4`).
   - Click **Quarantine** to verify the snap-back (`#4 -> #3`), then run the default Step 2 query and confirm the off-domain neighbor disappears without mutating the snapshot.
   - Check the remaining active links in *Needs Curator Check* and note how many erroneous links you caught vs. missed (target count: 1 reinstated off-domain link + 0 false quarantines on clean links).
3. **Task 2 — Failure Boundary Check (~1 min):**
   - Click **Missed-Schedule Failure (CSS Cards)** to confirm clean abstention where human review is needed.
4. **Stop Timer & Answer 4 Quick Items (~1.5 min):**
   - **Time (`time_seconds`):** Total seconds for Tasks 1–2.
   - **Errors caught / missed (`errors_caught`, `errors_missed`):** Did you catch and quarantine `Raft -> B-Tree` (1/1) without wrongly quarantining clean database links (0 missed / 0 false drops)?
   - **Ratings (1–5):** `clarity_1to5` (workflow clarity) and `usefulness_1to5` (value before indexing a course syllabus into GraphRAG).
   - **Feedback (1 sentence):** What worked best, and one thing to improve?

Record real responses in `eval_audit_human/ta_microstudy/instructor_5min_feedback.csv` and score deterministically via:
```bash
python3 scripts/score_instructor_feedback.py
```
