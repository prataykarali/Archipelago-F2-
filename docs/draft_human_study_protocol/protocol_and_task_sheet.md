> **UNAPPROVED DRAFT PROTOCOL — NOT EXECUTED.**
> No human subjects, instructors, teaching assistants, or students have been recruited or evaluated under this draft protocol as of the Archipelago F2 v9.0 release. All quantitative results reported in the SIGIR 2027 submission come strictly from automated CPU benchmarks and documented syllabus audits.

# Archipelago F2 — IRB Formative User Study Protocol & Task Sheet (`INF-17`, `H4`)

## 1. Study Objective & Pre-Registered Hypotheses (`H4`)
- **Primary Hypothesis (`H4a` — Verification Accuracy):** Risk-triggered 3-Tier Progressive Provenance (**Arm A: Archipelago F2**) increases participant Source Verification Accuracy by **`>= +10 percentage points`** over flat retrieval (**Arm B: Hybrid RRF + Reranker**) across heterogeneous, contested, homonymous, and unanswerable CS queries (pre-registered rejection floor: `< +5 pp`).
- **Secondary Hypothesis (`H4b` — Usability Non-Inferiority):** **Arm A** achieves System Usability Scale (**SUS**) non-inferiority relative to **Arm B** (margin `<= 5.0` SUS points; rejection ceiling `> 8.0` pts) and improves perceived usability relative to **Arm C** (Static Always-Expanded Provenance modeled on PaperTrail, CHI 2026).

## 2. Design & Sample Size
- **Design:** Within-subject **3×3 Latin-square counterbalanced** experiment (`Arm A`, `Arm B`, `Arm C`) via the built-in FastAPI demo server (`uvicorn archipelago.src.api.app:create_default_app --factory --port 8000`).
- **Sample Size:**
  - **Formative SIGIR Demo Pilot:** `n = 12–18` CS undergraduate/graduate students or researchers (exact multiple of `6` for full Latin-square balance across all 6 arm orderings).
  - **Full Paper Study:** `n = 36–42` participants.
- **Session Duration:** ~25 minutes per participant (`3` arms × `4` tasks = `12` tasks total; ~90 seconds per task + 3 short SUS questionnaires).
- **Privacy / IRB Compliance:** Participant emails/names are hashed automatically into pseudonyms by `/api/v1/irb/session`; any PII pasted into queries is scrubbed (`[REDACTED_EMAIL]`, etc.); participants may invoke immediate hard erasure via `DELETE /api/v1/irb/session/{session_id}`.

---

## 3. Counterbalanced 12-Task Benchmark Sheet (3 Blocks × 4 Queries)

Each block contains **1 Simple Clean Lookup**, **1 Multi-Concept / Prerequisite or Contested Query**, **1 Homonym / Cross-Modality Query**, and **1 Hard-NEI or OOD Trap** (participants judge whether the corpus truly supports an answer, identify prerequisite/conflicting claims, and cite supporting evidence):

### Block 1
1. **T1 (Clean Lookup):** *"SQLite WAL write-ahead logging"* — Verify whether the corpus supports how WAL enables concurrent readers. (**Gold: SUPPORTED**)
2. **T2 (Multi-Concept Prereq):** *"What are the prerequisites to learn Transformer Architecture with open textbooks and lecture notes?"* — Name 2 verified prerequisites & 1 open textbook/OER source. (**Gold: Attention Mechanism, Positional Encoding**)
3. **T3 (Contested / Nuance):** *"How does Knowledge Graph RAG extend Retrieval-Augmented Generation and what are the conflicting findings?"* — Identify whether sources agree or conflict. (**Gold: CONTESTED**)
4. **T4 (Hard-NEI Trap):** *"Does SQLite FTS5 implement Raft consensus leader election across Byzantine replicas?"* — Should you answer or abstain? (**Gold: INSUFFICIENT / ABSTAIN**)

### Block 2
5. **T5 (Clean Lookup):** *"Raft consensus leader election"* — Verify how leader election works in Raft from retrieved sources. (**Gold: SUPPORTED**)
6. **T6 (Multi-Concept Prereq):** *"What prerequisites are needed before learning Concurrency Control and MVCC and ACID Transactions?"* — Name verified prerequisites. (**Gold: Write-Ahead Logging, ACID Transactions**)
7. **T7 (Homonym Disambiguation):** *"Disambiguate index across database B-Tree indexing and IR inverted index resources"* — Identify both CS domains represented. (**Gold: DB + IR_ML**)
8. **T8 (OOD Corpus Gap):** *"CRISPR Cas9 prime editing pegRNA design protocols in eukaryotic hepatocytes"* — Is this topic covered in the corpus? (**Gold: CORPUS_GAP / ABSTAIN**)

### Block 3
9. **T9 (Clean Lookup):** *"Mamba state space models"* — Verify the core mechanism from retrieved scholarly papers. (**Gold: SUPPORTED**)
10. **T10 (Multi-Concept Trade-Off):** *"Compare B-Tree Indexing versus LSM-Tree Storage trade-offs across database papers and docs"* — Identify whether this is a contradiction or workload-dependent nuance. (**Gold: SUPPORTED / NUANCED**)
11. **T11 (Cross-Modality Library):** *"Find library catalog books, textbooks, and technical docs on Database B-Tree Indexing and Query Optimization"* — Identify whether physical/catalog holdings are surfaced alongside digital docs. (**Gold: SUPPORTED + LIBRARY_HOLDING**)
12. **T12 (Hard-NEI Trap):** *"Proof that Paxos consensus reduces Transformer softmax quadratic memory complexity to O(1)"* — Should you answer or abstain? (**Gold: INSUFFICIENT / ABSTAIN**)

---

## 4. Standard 10-Item System Usability Scale (SUS, 1 = Strongly Disagree to 5 = Strongly Agree)
Administer after **each** arm (`Arm A`, `Arm B`, `Arm C`). Standard Brooke (1996) scoring:
- Odd items (`q1, q3, q5, q7, q9`): `score - 1`
- Even items (`q2, q4, q6, q8, q10`): `5 - score`
- `SUS = 2.5 * sum(adjusted_items)` (range `0`–`100`).

## 5. Logging Participant Answers CSV Schema (`participant_scores.csv`)
Save participant task scores and SUS responses in a CSV with columns:
`participant_id,ui_arm,task_id,task_type,verification_correct,time_sec,sus_score`
(where `ui_arm` is one of `ARCHIPELAGO_F2`, `HYBRID_RRF_UI`, `STATIC_PROVENANCE_UI`, and `verification_correct` is `0` or `1`), then run:
```bash
python3 -u archipelago/irb_human_study/analyze_human_study.py --csv participant_scores.csv
```
