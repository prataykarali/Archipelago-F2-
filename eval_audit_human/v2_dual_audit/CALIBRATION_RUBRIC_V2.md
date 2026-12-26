# Archipelago F2 v2 — Calibrated Dual-Annotator Verification Rubric (65 Items)

## 1. Purpose & Strict Blinding Rules
This audit evaluates **65 blinded candidate edges** (`V01`–`V65`, randomized with `seed=202702`) drawn from two automated extractors operating on the exact same 230-source CS corpus. **Extractor identity and automated qualification states are completely hidden** from both annotators.

1. **Two Independent Human Annotators:**
   - **Annotator 1 (Pratay Karali):** fill `annotator1_pratay_blind_65.xlsx` (or `.csv`), then save as `annotator1_pratay_completed_65.csv`.
   - **Annotator 2 (Independent CS/IR/ML Annotator):** fill `annotator2_independent_blind_65.xlsx` (or `.csv`), then save as `annotator2_independent_completed_65.csv`.
2. **Mandatory 5-Minute Calibration Pre-Pass:** Before labeling `V01`, **both annotators read Section 2 & all 10 Calibration Anchors in Section 4**. This resolves the exact `AMBIGUOUS` vs. `WRONG` boundary ambiguities that lowered Round-6 $\kappa$, targeting $\kappa \ge 0.70$.
3. **Strict Blinding & Zero AI Drafting:** Do **not** open `annotator_key_hidden_65.csv` or use any LLM/script to suggest or pre-fill labels or notes. Judge strictly from `exact_claim_to_verify`, `extracted_quotes`, and `full_linked_passages`.
4. **Mandatory Non-Empty Rationale (`65/65`):** Every row must include `label` (`VALID`, `AMBIGUOUS`, or `WRONG`) and a concise human `rationale_note` (≥ 5 words citing `Q1`/`Q2`).

---

## 2. Directional Definitions (Identical to Round-6 Rubric for 100% Comparability)

Always test the **exact direction** in `exact_claim_to_verify` (`head --[relation_type]--> tail`). **Reversed direction = `WRONG`**, even if the reverse is true in computer science.

| `relation_type` | Exact Directional Meaning (`head -> tail`) | Fast Rejection Check |
|---|---|---|
| `prerequisite_of` | **`head` comes BEFORE `tail`** in learning/conceptual dependency order. | Quote says `tail` precedes `head` -> **`WRONG`**. |
| `uses_method` | **`head` employs/applies `tail`** as a method, mechanism, or technique. | Quote says `tail` uses `head`, or field moved *away* from `head` -> **`WRONG`**. |
| `part_of` | **`head` is a component/sub-part INSIDE `tail`**. | Quote says `tail` is inside `head` (or `head` is an instance of `tail`) -> **`WRONG`**. |
| `extends` | **`head` extends, builds upon, generalizes, or improves `tail`**. | Mere side-by-side combination (`A + B`) without `head` building on `tail` -> **`WRONG`**. |
| `implements` | **`head` implements, realizes, or instantiates `tail`**. | Reversed (`protocol implements algorithm`) -> **`WRONG`**. |
| `contrasts_with` | **`head` and `tail` are explicitly compared/contrasted as alternatives or trade-offs** *(symmetric)*. | Co-mentioned in a list with no comparison/alternative cue -> **`WRONG`**. |

---

## 3. Sharp Decision Boundary: `VALID` vs. `AMBIGUOUS` vs. `WRONG`

- **`VALID` (All 4 Required):**
  1. Both `head` and `tail` are explicitly present in at least one `extracted_quote` (or unmistakably resolved via standard acronym/pronoun in that quote + immediately adjacent sentence in `full_linked_passages`).
  2. The **exact** `relation_type` is explicitly stated by the text (not merely inferred from background CS knowledge).
  3. The **exact** direction holds.
  4. The text affirms (rather than denies, refutes, or asks an unanswered homework question about) the relation.
- **`AMBIGUOUS` (Use ONLY for Genuine Borderline Evidence — NOT Missing Concepts or Reversals!):**
  - Use `AMBIGUOUS` **only** when:
    - **(A1) True semantic overlap between two neighboring relation types:** e.g., the quote clearly says `A` is built on `B`, where `uses_method` vs. `extends` vs. `implements` is genuinely defensible either way in the right direction; **OR**
    - **(A2) Sub-sentence quote fragment omission:** the `extracted_quotes` cell is a short fragment that omits one endpoint or verb, *even though* the surrounding sentence in `full_linked_passages` actually supports the claim (if the full passage STILL does not support it -> **`WRONG`**!).
- **`WRONG` (Clear Failure — Do NOT soften clear failures into `AMBIGUOUS`!):**
  - Reversed direction (`tail -> head`) -> **`WRONG`**.
  - Either concept absent from BOTH the quote and full passage -> **`WRONG`**.
  - Mere co-mention / bibliography / unrelated clause without the claimed relation -> **`WRONG`**.
  - Wrong relation family (e.g., `contrasts_with` claimed as `uses_method`, or `part_of` claimed as `contrasts_with`) -> **`WRONG`**.
  - Exercise/homework prompt or unanswered question that asserts no fact -> **`WRONG`**.

---

## 4. Ten Calibration Anchors (Review Together Before Opening `V01`–`V65`)

| # | Claim (`head -> tail`) | Example Quote & Context | Anchor Label | Why (Boundary Rule) |
|---|---|---|---|---|
| **C01** | `Attention Mechanism -> part_of -> Transformer Architecture` | *"The Transformer architecture relies on stacked multi-head self-attention layers as its core building block."* | **`VALID`** | Both concepts explicit; "core building block" explicitly states `part_of` in the exact direction. |
| **C02** | `Transformer Architecture -> uses_method -> Attention Mechanism` | *"Transformers dispense with recurrence and use self-attention to compute sequence representations."* | **`VALID`** | Exact direction (`Transformer` uses `self-attention`) and explicit method verb. |
| **C03** | `Attention Mechanism -> uses_method -> Transformer Architecture` | *"Transformers use self-attention to compute sequence representations."* | **`WRONG`** | **Reversed direction** (`tail` uses `head`); never mark reversed direction `AMBIGUOUS`. |
| **C04** | `Raft Consensus -> implements -> Distributed Consensus` | *"Raft is a consensus algorithm designed to be easier to understand than Paxos for managing a replicated log."* | **`VALID`** | Explicitly defines Raft as an instantiation/algorithm for distributed consensus. |
| **C05** | `Distributed Consensus -> implements -> Raft Consensus` | *"Raft is a consensus algorithm for managing a replicated log."* | **`WRONG`** | **Reversed direction**: Raft implements consensus, not vice versa. |
| **C06** | `B-Tree Indexing -> contrasts_with -> LSM-Tree Storage` | *"Unlike B-Trees, LSM-Trees buffer writes sequentially in memory to trade read amplification for write throughput."* | **`VALID`** | Explicit contrast/trade-off cue ("Unlike ... trade ..."). |
| **C07** | `BM25 Retrieval -> extends -> Dense Retrieval` | *"Hybrid search combines BM25 lexical scores and dense vector similarity using reciprocal rank fusion."* | **`WRONG`** | Parallel combination (`A + B`) is **not** `extends`; do not mark `AMBIGUOUS`. |
| **C08** | `Knowledge Graph RAG -> extends -> Retrieval-Augmented Generation` | Extracted quote: `"graph-based extension"` (fragment), while `full_linked_passages` reads: *"Knowledge Graph RAG is a graph-based extension of standard Retrieval-Augmented Generation."* | **`AMBIGUOUS`** | **Rule A2**: Full passage supports the claim, but the extracted quote itself is a truncated fragment missing both entities. |
| **C09** | `State Space Models -> extends -> Recurrent Neural Networks` | *"Modern structured state space models draw inspiration from classical recurrent formulations while introducing parallelizable convolutional views."* | **`AMBIGUOUS`** | **Rule A1**: Direction is right and connection is real, but "draw inspiration from" sits genuinely between `extends` and `contrasts_with`. |
| **C10** | `Linear Algebra -> prerequisite_of -> Transformer Architecture` | *"Exercise 4: How does matrix multiplication affect attention scaling in Transformers?"* | **`WRONG`** | Homework/exercise question asserting no prerequisite relation. |

---

## 5. After Both Annotators Finish
Run the scoring script (which reads `annotator_key_hidden_65.csv` automatically to produce both overall and per-extractor precision + Cohen's $\kappa$):

```bash
python3 archipelago/eval_audit_human/v2_dual_audit/score_v2_dual_audit.py \
  --a1 archipelago/eval_audit_human/v2_dual_audit/annotator1_pratay_completed_65.csv \
  --a2 archipelago/eval_audit_human/v2_dual_audit/annotator2_independent_completed_65.csv \
  --key archipelago/eval_audit_human/v2_dual_audit/annotator_key_hidden_65.csv
```
