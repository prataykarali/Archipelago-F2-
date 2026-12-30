# Archipelago F2 — 5-Minute Live Demo Feedback Protocol (n = 3–5 Instructors / TAs)

**Live URL (Zero Login / Zero API Keys):** `https://archipelago-sigir.vercel.app/v2`
**Time Required:** ~5 minutes per instructor, TA, or CS graduate researcher (non-author).

## Step-by-Step Tryout (Send This Directly to Participants)
1. **Open the live workbench:** Visit `https://archipelago-sigir.vercel.app/v2`.
2. **Task 1 — 1-Click Poisoned Database Walkthrough (~2 min):**
   - Click the quick-start button for **Database Internals (Under Attack)**.
   - Inspect the Step 1 Audit Queue (`4/4` clean kept, `4/4` blocked).
   - Click **Reinstate** on `Raft Consensus -> B-Tree Indexing`, observe Step 1b *Proposed Study Order* shift (`Query Optimization #3 -> #4`), then click **Quarantine** to watch it snap back (`#4 -> #3`).
   - Run the default Step 2 query and confirm the off-domain neighbor disappears without mutating the snapshot.
3. **Task 2 — Failure Boundary Check (~1 min):**
   - Click the quick-start button for **Missed-Schedule Failure (CSS Cards)** to see clean abstention where human review is needed.
4. **Answer 4 Quick Questions (~2 min):**
   - `Q1 (1–5)`: How clear was the 1-click Quarantine → Study-Order / Retrieval diff workflow?
   - `Q2 (1–5)`: How useful would this pre-flight audit step be before indexing a course syllabus into a student GraphRAG assistant?
   - `Q3 (YES/NO)`: Did you successfully spot and quarantine the off-domain link and verify the snap-back?
   - `Q4 (1 sentence)`: What worked best, and what one thing would you improve?

Record real responses in `eval_audit_human/ta_microstudy/instructor_5min_feedback.csv` and score deterministically via:
```bash
python3 scripts/score_instructor_feedback.py
```
