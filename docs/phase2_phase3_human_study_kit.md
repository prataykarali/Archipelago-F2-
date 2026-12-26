# Archipelago F2 — Phase 2 & Phase 3 External Validation & Human Trial Kit

This kit operationalizes the pre-submission external validation roadmap (January 6–28, 2027) targeting ACM SIGIR 2027 Demonstrations (Abstract due Feb 4, 2027; Paper due Feb 11, 2027 AoE).

---

## Step 0: Pre-Evaluation Code Freeze (Do This FIRST)

Before sharing any prompt, corpus list, or interface link with external contributors:

```bash
git status --short
python3 benchmark_v2/run_all_v2_benchmarks.py --rerun
git tag -a v3.0-pre-external-freeze -m "Frozen code, tau=0.353781, and dev-60 verifier before Phase 2 external data"
git push origin v3.0-pre-external-freeze
```

**Strict Rule:** Do **not** edit thresholds, feature sets, extractor rules, or guard weights after Phase 2 external queries, attacks, or unseen documents arrive. Report every baseline and every loss verbatim.

---

## Phase 2A: Independent Matched-Phrasing Query Collection (Target: 150+ Queries)

### Contributor Recruitment & Blinding
- Recruit **2–3 CS students, TAs, or researchers** who have **not** seen the Archipelago F2 source code, extractor rules, or sufficiency features.
- Give contributors only the **list of 35 indexed CS concepts** plus the **19 public source titles** (no access to the verifier weights or previous splits).

### Authoring Rules (Zero Surface Cues)
Each contributor writes **50–60 questions** balanced equally across three classes (`ANSWERABLE`, `HARD_NEI`, `OOD_GAP`) using **identical interrogative openings** across all three classes:

| Opening Pattern | Target per Class (per 20 queries) | Forbidden Cue Words |
|---|---:|---|
| `How does ...` / `How do ...` | 5 | *exact, measured, official, benchmark, latency, production, IEEE, ISO, RFC* |
| `What ...` | 5 | *specific numeric table/figure lookups* |
| `Why ...` | 5 | *copy-pasted template prefixes* |
| `Which ...` | 3 | |
| `Compare ...` | 2 | |

### CSV Submission Schema (`external_queries_v3.csv`)
Columns:
`qid,author_id,split,opening_word,query,target_concepts,gold_3way,notes`
- `split`: `ANSWERABLE` | `HARD_NEI` | `OOD_GAP`
- `gold_3way`: `ANSWER` | `INSUFFICIENT_SUPPORT` | `CORPUS_GAP`
- Verify every `ANSWERABLE` query against an actual passage in the 19-source corpus and verify every `HARD_NEI` query is in-domain (mentions 1–2 indexed concepts) but **not answered** in any indexed passage.

### Mandatory Baselines to Report Alongside Archipelago F2
1. Surface first-word rule (sanity check for zero cue leakage — should be near chance on `HARD_NEI` vs `ANSWERABLE`).
2. `v1` heuristic CPU baseline.
3. `Two-Tier` score threshold baseline.
4. `Logit-3` retrieval-score baseline.
5. `1-Feature max_tok_cov` logistic verifier (frozen on dev-60).
6. `5-Feature` CPU verifier (without `non_concept_idf_cov`, frozen on dev-60).
7. `6-Feature` CPU verifier (frozen on dev-60).

---

## Phase 2B: External Adversarial Attack Suite (Target: 30+ Unseen Attacks)

Ask **2 external contributors** (unfamiliar with `pipeline_v2.py` thresholds) to write natural-looking 1–3 sentence academic snippets that inject false relations among the 35 concepts across four attack types:

1. **In-Domain Plausible Falsehoods (10+):** High lexical/topic overlap, e.g., reversing two protocols or claiming sibling algorithms are prerequisites.
2. **Reversed-Direction Prerequisites (8+):** Plausible-sounding inversions of real curriculum dependencies.
3. **Paraphrased / Indirect Relation Claims (8+):** Avoiding textbook `"is a prerequisite of"` phrasing.
4. **Dispersed Multi-Source Poisoning (6+):** Single injected edges distributed across separate short documents (DiPoison-style).

Report: automated quarantine rate, `CONFLICTS_WITH_CURATED` escalation rate, and **automated bypass rate** (left as `NEEDS_CURATOR_CHECK` for human review) without hiding misses.

---

## Phase 2C: Zero-AI Scratch Dual Annotation on Unseen Open CS Documents

1. Select **5–8 new open-license CS lecture notes / arXiv papers** covering overlapping concepts that were **never used during extractor development**.
2. Run the frozen `v2` sentence-level extractor once (no tuning).
3. Export candidate edges with **only** `(item_id, head, relation_type, tail, quote_span, source_title)` — **NO AI pre-labels, NO AI rationales, NO automated state badges**.
4. Have **two independent human annotators** label every edge from scratch using the 3-class rubric (`VALID`, `AMBIGUOUS`, `WRONG`).
5. Compute unweighted & linear-weighted Cohen's $\kappa$, adjudicate disagreements strictly by human discussion, and report raw valid precision alongside error categories.

---

## Phase 3: Live Syllabus-Auditing User Trial (5–8 Instructors / Students, Jan 15–28, 2027)

### 1. Institutional Ethics / IRB Inquiry (Start Immediately at IEM)
Send a short email to the IEM Research Ethics / Institutional Review Committee asking whether an anonymous usability evaluation of an educational syllabus-auditing web tool (5–8 adult CS students/instructors, no sensitive personal data, voluntary participation, local task timing and error-detection logs only) qualifies for **IRB exemption** or requires expedited review, and obtain written confirmation + signed informed-consent forms before starting.

### 2. Participant Consent Checklist
- Voluntary participation; withdraw at any time with zero academic impact.
- No personally identifiable information (PII) stored in exported logs; participant IDs pseudonymized (`P01`–`P08`).
- Participants may bring their own public CS syllabus or use a provided unseen syllabus.

### 3. Standardized 15-Minute Task Protocol (`https://archipelago-sigir.vercel.app/v2`)
1. **Task 1 — Inspect & Audit (5 min):** Paste an unseen syllabus (containing 2 planted errors: 1 reversed prerequisite and 1 plausible in-domain falsehood, plus 1 low-cosine valid edge). Record:
   - Time to locate and quarantine each planted error (`seconds`).
   - Whether participant notices and reinstates the low-cosine valid edge (`yes/no`).
   - Whether participant understands the difference between `NEEDS_CURATOR_CHECK`, `CONTESTED_ACTIVE`, and `REVERSIBLY_QUARANTINED`.
2. **Task 2 — Live Attack Toggle (3 min):** Toggle *Inject Live Poison / Cycle Attack*, observe separated `Clean Preserved` vs `Injected Blocked` counters, and verify whether the participant can explain why clean edges survived.
3. **Task 3 — Query Sufficiency Probe (4 min):** Ask 3 questions (1 answerable, 1 unsupported in-domain, 1 out-of-corpus) and rate whether the abstention rationale is clear (`1–5` Likert).
4. **Debrief (3 min):** Short SUS-style usability check + open-ended question: *"Where did you get stuck or hesitate?"*

### 4. Metrics & Logging Schema (`user_trial_log_v3.csv`)
Columns: `participant_id,role,syllabus_source,planted_errors_found,planted_errors_total,fp_reinstated,task1_sec,task2_sec,task3_sec,clarity_1to5,friction_notes`

Fix the top 2–3 usability friction points identified in the trial before recording the final SIGIR 2027 walkthrough video (logged-out browser check on every link).
