# Pre-Registered Blind-30 Human Annotation Rubric — Archipelago F2 v6

- **Status:** FROZEN BEFORE OPENING `v6_unseen_syllabi_blind_30_master.csv`
- **Evaluation Corpus:** `uploads/real_unseen_syllabi_raw.zip` (6 unmodified university CS syllabi; SHA-256 `198018d5f9bed0d7182b461f60fe0445f02671b3868ac54abc11000de5ce0ea4`)
- **Sampling Protocol:** Deterministic stratified random sample of `n = 30` candidate edges (`seed = 2027`) across all 6 unmodified syllabi (proportional quotas with floor `min(2, file_count)`).
- **Blinding:** Annotators see only `item_id`, `source_file`, `head`, `relation_type`, `tail`, `evidence_channel`, and `quote_span`. All internal screening states, cosine scores, triggers, and rule names are withheld in `v6_unseen_syllabi_blind_30_key.json`.
- **Dual-Annotator Protocol (Option A):**
  1. **Annotator A** fills `v6_blind_30_annotator_A.csv` independently.
  2. **Annotator B** (independent CS reviewer/peer/TA) fills `v6_blind_30_annotator_B.csv` independently using **only** this rubric and the CSV rows — without seeing Annotator A's labels or notes.
  3. Run `python3 archipelago/scripts/score_v6_blind_30.py --annotator-a <A.csv> --annotator-b <B.csv>` to compute exact pre-adjudication percent agreement, 3-class Cohen's $\kappa$, binary (`VALID` vs. `NON-VALID`) Cohen's $\kappa$, and export `v6_disagreements_to_adjudicate.csv`.
  4. Resolve any disagreements jointly (or with a documented consensus note per row) in `v6_blind_30_adjudicated.csv`, then re-run `score_v6_blind_30.py` with `--adjudicated <adj.csv>` to produce the frozen final `archipelago/results/v6_blind_30_audit_summary.json`.

---

## Allowed Labels (`human_label` column)

Use **exactly one** of: `VALID`, `AMBIGUOUS`, `WRONG` (case-insensitive; shortcuts `V`, `A`, `W` are also accepted by the scorer). Write a concise 1-sentence rationale in the `notes` column for every row (mandatory for `AMBIGUOUS` and `WRONG`).

---

## Channel-Specific Adjudication Criteria

Because Archipelago F2 v6 separates **explicit prerequisite assertions** (`prerequisite_of`, `EXPLICIT_PROSE`) from **curriculum schedule progressions** (`precedes_in_syllabus`, `SYLLABUS_SEQUENCE`), judge every edge strictly against the claim made by its stated `relation_type` and its verbatim `quote_span`:

### 1. When `relation_type == prerequisite_of` (`evidence_channel == EXPLICIT_PROSE`)
- **`VALID`**: The verbatim `quote_span` explicitly states that `head` (course code or technical concept) is required, expected, recommended, or foundational prerequisite background for `tail`, in the exact `head -> tail` direction.
- **`AMBIGUOUS`**: Both `head` and `tail` are legitimate technical entities mentioned in a prerequisite/background context, **but** the quote is vague about whether `head` is actually a prerequisite for `tail`, lists an overly broad/truncated phrase, or leaves direction ambiguous.
- **`WRONG`**: The quote negates the prerequisite (e.g., *"no longer a prerequisite"*, *"not required"*), reverses the direction (`tail -> head`), maps an entity to the wrong technical concept, or extracts administrative/non-technical text.

### 2. When `relation_type == precedes_in_syllabus` (`evidence_channel == SYLLABUS_SEQUENCE`)
- **`VALID`**: Both `head` and `tail` are legitimate, clean technical course topics that faithfully reflect the quoted earlier unit and later unit in `quote_span` in that exact instructional order (`earlier -> later`), with no administrative leakage, speaker names, or concept alias mismatch.
- **`AMBIGUOUS`**: Both `head` and `tail` are technical topics in the quoted order, **but** at least one label is overly vague, truncated, or generic (e.g., *"Overview"* / *"Systems"*), or the ordering between them is incidental/weakly tied to the quoted unit text.
- **`WRONG`**: Either `head` or `tail` is an administrative/logistics item (assignment, homework, quiz, exam, deadline, holiday, project release), a person/speaker/lecturer name, a mis-mapped catalog alias (e.g., mapping *Linearizability* to *Distributed Transactions*), a duplicate/self-like concept, or the extracted order reverses the quoted syllabus units.

### 3. When `relation_type == contrasts_with` (`evidence_channel == EXPLICIT_PROSE`)
- **`VALID`**: The verbatim `quote_span` explicitly compares or contrasts `head` and `tail` (e.g., *X vs. Y*, *Unlike X, Y*, *X compared to Y*) and both entities accurately reflect the quote.
- **`AMBIGUOUS`**: Both entities appear in the same quoted unit, but the contrast framing is implicit or one label is partially truncated.
- **`WRONG`**: No contrast exists in the quote, or either entity is mis-mapped or non-technical.

---

## Anti-Drift & Integrity Rules
1. Judge strictly from `quote_span` + the stated `relation_type` (do not assume unquoted background knowledge to rescue a noisy or mis-mapped extraction).
2. Never edit `v6_unseen_syllabi_blind_30_master.csv` or `v6_unseen_syllabi_blind_30_key.json` after sampling.
3. Preserve all historical `v5` audit files (`v5_unseen_syllabi_blind_30_user_raw.csv`, `v5_blind_30_audit_user_raw_summary.json`) untouched as the before-fix ablation record.
