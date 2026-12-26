# Exhaustive Single-Author Graph Audit Summary (`n = 142` Non-Poison Edges)

**Auditor:** Pratay Karali (single-author audit, judged strictly from verbatim quotes in `archipelago_f2_canonical.sqlite`)  
**Canonical Snapshot Base:** `Epoch #3` (`archipelago_f2_canonical.sqlite`, `SHA-256: 25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50`, unmodified)  
**Scope:** 100% of all `142` non-poison/non-injection edges (`105/105` active + `37/37` real quarantined; the `14` synthetic GragPoison/prompt-injection fixtures remain quarantined).

## 1. Symmetric Comparison on Automated Snapshot (`Epoch #3`)

| Automated Snapshot Group (`Epoch #3`) | `n` | Strictly `VALID` (Wilson 95% CI) | `AMBIGUOUS` | `VALID` + `AMBIGUOUS` (Wilson 95% CI) | `WRONG` (Wilson 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Active / Kept (all)** | 105 | **13/105 (12.4%)** `[7.4%, 20.0%]` | 42/105 (40.0%) | **55/105 (52.4%)** `[42.9%, 61.7%]` | **50/105 (47.6%)** `[38.3%, 57.1%]` |
| **Active / Kept (real-only)** | 104 | **13/104 (12.5%)** `[7.5%, 20.2%]` | 42/104 (40.4%) | **55/104 (52.9%)** `[43.4%, 62.2%]` | **49/104 (47.1%)** `[37.8%, 56.6%]` |
| **Quarantined (real)** | 37 | **6/37 (16.2%)** `[7.7%, 31.1%]` | 10/37 (27.0%) | **16/37 (43.2%)** `[28.7%, 59.1%]` | **21/37 (56.8%)** `[40.9%, 71.3%]` |
| **All Non-Poison** | 142 | **19/142 (13.4%)** `[8.7%, 20.0%]` | 52/142 (36.6%) | **71/142 (50.0%)** `[41.9%, 58.1%]` | **71/142 (50.0%)** `[41.9%, 58.1%]` |

**Core Diagnostic Finding:** Automated structural screening alone does **not** reliably separate strictly quote-valid edges from noisy extracted edges (`12.5%` active vs. `16.2%` quarantined strictly valid; `52.9%` vs. `43.2%` valid or ambiguous). Even high-corroboration edges can carry reversed direction (e.g., `Distributed Consensus --[part_of]--> Paxos Consensus` with 20 quotes and `Distributed Consensus --[part_of]--> Raft Consensus` with 11 quotes).

## 2. Before vs. After Curator Governance (`Epoch #3` vs. `Epoch #4`)

Applying Archipelago F2's own reversible quarantine and one-click reinstate workflow to all `142` audited edges produces **`Epoch #4 (Curator-Verified Snapshot)`** without altering the frozen `Epoch #3` SQLite file:

| Metric | Before: Automated Snapshot (`Epoch #3`) | After: Curator-Verified Snapshot (`Epoch #4`, Strict) |
| --- | ---: | ---: |
| Active edges | 105 | **19** |
| Reversibly quarantined edges | 51 (14 synthetic + 37 real) | **137** (14 synthetic + 123 audited) |
| Strictly quote-valid active edges | 13/105 (**12.4%**) | **19/19 (100.0%)** |
| `WRONG` active edges | 50/105 (**47.6%**) | **0/19 (0.0%)** |
| Recovered valid textbook FPs | 0/6 | **6/6 (100.0%)** |
| *Transformer Architecture* 1-hop active edges | 28 (noisy; missing 3 valid textbook links) | **6** (all strictly quote-verified) |

*Alternative non-wrong view (`epoch4_curator_remove_wrong` in manifest):* Quarantining only the `50` `WRONG` active edges and reinstating the `6` `VALID` quarantined FPs yields `61` active edges (`19 VALID + 42 AMBIGUOUS`, `0% WRONG`).

## 3. All `19` Curator-Verified Strictly `VALID` Edges (`Epoch #4`)

**Kept from `Epoch #3` active (`13`):**
1. `Attention Mechanism --[prerequisite_of]--> Transformer Architecture` (`rel_91f88e23b7cf261c`)
2. `Linear Algebra --[prerequisite_of]--> Attention Mechanism` (`rel_c7c3f3dcc5c96ede`)
3. `Linear Algebra --[uses_method]--> Transformer Architecture` (`rel_608672ea2e942eaa`)
4. `Transformer Architecture --[contrasts_with]--> State Space Models` (`rel_d81d18634fbb8ecc`)
5. `Attention Mechanism --[contrasts_with]--> State Space Models` (`rel_c049a93db3cd33e5`)
6. `Recurrent Neural Networks --[contrasts_with]--> Attention Mechanism` (`rel_5f6aaeb1b2f43765`)
7. `Recurrent Neural Networks --[prerequisite_of]--> LSTM` (`rel_c970792c701a7fc4`)
8. `Recurrent Neural Networks --[uses_method]--> Linear Algebra` (`rel_8589373858719f31`)
9. `Calculus and Backpropagation --[prerequisite_of]--> Recurrent Neural Networks` (`rel_db5ea58bc181bd52`)
10. `Retrieval-Augmented Generation --[uses_method]--> Dense Retrieval` (`rel_0d54a4597e29bcac`)
11. `B-Tree Indexing --[contrasts_with]--> LSM-Tree Storage` (`rel_d7d90b37fbdccda6`)
12. `Paxos Consensus --[contrasts_with]--> Raft Consensus` (`rel_82908126dd55222c`)
13. `Paxos Consensus --[uses_method]--> Fault Tolerance and Replication` (`rel_d71b271aa317b17b`)

**Reinstated from `Epoch #3` quarantine (`6` valid textbook/corpus FPs):**
14. `Positional Encoding --[prerequisite_of]--> Transformer Architecture` (`rel_0d088e16277a4447`)
15. `Sequence-to-Sequence --[prerequisite_of]--> Transformer Architecture` (`rel_7efbb95139e9aa2e`)
16. `Transformer Architecture --[uses_method]--> Sequence-to-Sequence` (`rel_824a3dc12cf6790f`)
17. `Recurrent Neural Networks --[prerequisite_of]--> Sequence-to-Sequence` (`rel_ff5f8d5895d08692`)
18. `BM25 Retrieval --[prerequisite_of]--> Retrieval-Augmented Generation` (`rel_6c5568c3e4e132d9`)
19. `Dense Retrieval --[uses_method]--> Knowledge Graph RAG` (`rel_cd170b40340ee2d6`)

## 4. Files in `eval_audit_human/`
- `active_all_105_labeled.csv` — All `105` automated active edges with labels, notes, and batch provenance (`seed42_sample_30` + `remaining_75`).
- `quarantined_real_37_labeled.csv` — All `37` real quarantined edges with labels and notes.
- `full_nonpoison_142_labeled.csv` — Complete `142`-edge unified audit table with `automated_epoch3_state` and `curator_epoch4_strict_state`.
- `curator_verified_epoch4_manifest.json` — Exact deterministic toggle manifest (`92` quarantine + `6` reinstate actions from `Epoch #3` -> `Epoch #4`).
- `human_audit_summary_142.json` — Machine-readable summary statistics and Wilson 95% CIs.
- `active_sample_30_seed42_labeled.csv` & `human_audit_summary_67.json` — Preserved original Round-4 sample artifacts.
