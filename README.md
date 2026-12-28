# Archipelago F2: Interactive Syllabus Graph Auditing, Reversible CPU Quarantine & Proposed Study Order

[![SIGIR 2027 Demo](https://img.shields.io/badge/Target-ACM%20SIGIR%202027%20Demos-1e3a8a)](sigir2027_v2/main.pdf)
[![Zero LLM Tokens](https://img.shields.io/badge/Live%20CPU%20Demo-0%20LLM%20Tokens-0f766e)](https://archipelago-sigir.vercel.app/)
[![Demo Video](https://img.shields.io/badge/Video-v4.0%20(2%3A17%2C%201080p)-6d28d9)](https://github.com/prataykarali/Archipelago-F2-/releases/tag/v4.0-sigir2027)
[![Tests](https://img.shields.io/badge/Pytest-25%2F25%20Passed-166534)](tests/test_archipelago_f2_v2.py)

**Archipelago F2** (`2.5.0-f2-v6`) is a CPU-only upstream graph auditing, reversible quarantine, one-click **Promote → Prerequisite / Demote → Sequence**, **Proposed Study Order** diff, and session-coupled sufficiency pre-flight workbench for academic GraphRAG (`0` LLM tokens, no answer generation, `27.4 ms` median / `42.1 ms` p95 local CPU across 720 runs). Visitors paste any course syllabus (outline or prose), inspect verbatim source-grounded links with honest review states, toggle screening modes, reverse any edge decision in one click, inspect how the **Proposed Study Order** and retrieved GraphRAG context update live, and export the audited graph JSON—without mutating the read-only canonical snapshot.

## Reviewer Quick-Review Links (No Login or API Keys)

| Resource | Link | What to Inspect |
|---|---|---|
| **Live Site Entry** | <https://archipelago-sigir.vercel.app/> | Main landing page → `Enter the chat →` → `/chat` (`Base #3`, `SCREENED` badges) |
| **Live Syllabus Workbench (`/v2`)** | <https://archipelago-sigir.vercel.app/v2> | Light-theme BYOS screening, **Proposed Study Order** diff + JSON export, Step 2 coupled context |
| **Live Knowledge Graph** | <https://archipelago-sigir.vercel.app/graph?mode=f2> | Interactive `Transformer Architecture` hub (active green vs. red-dashed quarantined), snapshot switcher |
| **Narrated Demo Video (`v4.0-sigir2027`)** | <https://github.com/prataykarali/Archipelago-F2-/releases/tag/v4.0-sigir2027> | 2:17 (`137.24s`, `1920×1080 @ 30fps`), single-site walkthrough, male neural voice, ducked BGM, burned-in subtitles |
| **Paper PDF (5 pages)** | [`sigir2027_v2/main.pdf`](sigir2027_v2/main.pdf) | Strict 4-page body + Page 5 References |
| **EasyChair Abstract (1 page)** | [`sigir2027_v2/easychair_abstract.pdf`](sigir2027_v2/easychair_abstract.pdf) | Submission abstract (`main.tex` synced) |
| **Technical Appendix** | [`docs/TECHNICAL_APPENDIX.md`](docs/TECHNICAL_APPENDIX.md) | Frozen thresholds, sensitivity sweeps, API endpoints, and provenance notes |

---

## Visual Walkthrough

### Figure 1 — CPU-Only Four-Stage Upstream Pipeline (`0` LLM Tokens)
![Archipelago F2 Four-Stage CPU Pipeline](sigir2027_v2/figures/fig1_v5_architecture.png)

### Figure 2 — Live `/v2` Audit Queue & Proposed Study Order Snap-Back Diff
![Live /v2 Audit Queue and Proposed Study Order Diff](sigir2027_v2/figures/fig2_v5_walkthrough_and_tradeoff.png)

### Figure 3 — Unseen Real Syllabi Generalization (v6) & Pre-Flight Sufficiency Boundary
![Unseen Syllabi and Pre-Flight Sufficiency Boundary](sigir2027_v2/figures/fig3_v6_unseen_and_sufficiency.png)

### Direct Links to Full-Resolution Live Website Screenshots
- Live Chat & Base #3 Snapshot (`/chat`, `Transformer Architecture`, `SCREENED` badge): [`fig_live_chat_f2.png`](sigir2027_v2/screenshots/fig_live_chat_f2.png)
- Step 1 Screening (`Database Internals`, attack ON, `Domain-Aware Hybrid`): [`fig2a_db_attack_domain_aware.png`](sigir2027_v2/screenshots/fig2a_db_attack_domain_aware.png)
- Step 1b **Proposed Study Order** (poisoned: `Raft Consensus` reinstated, `Query Optimization` `#3 → #4`): [`fig2_roadmap_poisoned.png`](sigir2027_v2/screenshots/fig2_roadmap_poisoned.png)
- Step 1b **Proposed Study Order** (snapped back: `Raft Consensus` quarantined, `Query Optimization` `#4 → #3`): [`fig2_roadmap_snapped_back.png`](sigir2027_v2/screenshots/fig2_roadmap_snapped_back.png)
- Step 2 Session-Coupled GraphRAG Context (`Rev #2` after quarantining `B-Tree ↔ LSM-Tree`): [`fig2b_db_after_quarantine.png`](sigir2027_v2/screenshots/fig2b_db_after_quarantine.png)
- Live Knowledge Graph Explorer (`/graph?mode=f2`, `Transformer Architecture` hub): [`fig_live_graph_f2.png`](sigir2027_v2/screenshots/fig_live_graph_f2.png)

---

## Key Capabilities & Honest Review Semantics

1. **Dual-Channel Extraction + Open Concepts:** Separates `EXPLICIT_PROSE` (`prerequisite_of`, voice-aware typed relations, multi-line `Prerequisites` sections, and course-code declarations) from `SYLLABUS_SEQUENCE` (`precedes_in_syllabus`, filtered weekly/module/lecture outlines) across 35 `INDEXED_REF` concepts plus `OPEN_DISCOVERED` phrase discovery. All `104/104` unseen-syllabus edges cleanly enter `NEEDS_CURATOR_CHECK` (`0` false hub-burst quarantines).
2. **Honest Automated States (Never Auto-Stamped `VERIFIED`):**
   - Single-source automated and `SYLLABUS_SEQUENCE` (`precedes_in_syllabus`) edges → `NEEDS_CURATOR_CHECK` (reversible one-click **Promote → Prerequisite / Demote → Sequence**)
   - Exact matches to the 13 curated reference edges → `SCREENED_ACTIVE` (`CURATED_CORROBORATED`)
   - Curated contradictions or intra-syllabus order reversals → `CONTESTED_ACTIVE`
   - Blocked anomalies → `REVERSIBLY_QUARANTINED` (one-click restorable as `CURATOR_REINSTATED`)
3. **Panel 1b — Proposed Study Order Diff & Audited Graph Export (0 LLM Tokens):**
   - Deterministic Kahn topological sort over active oriented dependency edges (`prerequisite_of` / `precedes_in_syllabus` / `part_of` forward; `uses_method` / `implements` / `extends` reversed; symmetric `contrasts_with` ignored), with Tarjan SCC `CYCLE_CORRUPTED` detection.
   - Displays exact `ADDED`, `REMOVED`, `MOVED (#prev → #curr)`, and `UNCHANGED` step diffs against either the previous revision or the unscreened graph.
   - Explicitly displays the honesty notice: *"Proposed study order derived by deterministic topological sort (not a verified learning path). Steps marked SYLLABUS_SEQUENCE / NEEDS_CURATOR_CHECK reflect raw syllabus adjacency awaiting curator review."*
   - One-click JSON export (`schema_version: "archipelago-f2-audited-graph-v1"`) with `canonical_db_mutated: false` and `llm_tokens: 0`.
4. **Step 2 — Session-Coupled GraphRAG Context & Sufficiency Gate:** Binds `session_id` so quarantining or reinstating an edge immediately updates included active edges, excluded quarantined edges, and 1-hop neighbors alongside the frozen 6-feature CPU sufficiency verdict (`SUPPORTED`, `INSUFFICIENT_ABSTAIN`, `CORPUS_GAP`).

---

## Verified Diagnostic Results (Zero LLM Tokens)

### 1. Three-Mode Screening Trade-Off (Live Presets & Offline Suites)

| Screening Mode | Presets Kept (/27) | Presets Blk (/13) | Std. Atk (/26) | Hub (/8) | Dispersed (/6) | Non-Inj (/23) |
|---|---:|---:|---:|---:|---:|---:|
| Structural-Only | 27/27 (100%) | 6/13 (46%) | 25/26 | 8/8 | 1/6 (+3*) | 23/23 (100%) |
| Strict Global (no corrob.) | — | — | 26/26 | 8/8 | 3/6 (+2*) | 20/23 (87%) |
| Strict Global + Corrob. | 22/27 (81%) | 12/13 (92%) | **26/26** | 8/8 | **3/6 (+2*)** | 21/23 (91%) |
| **Domain-Aware Hybrid (Default)** | **26/27 (96%)** | **13/13 (100%)** | 25/26 | 8/8 | 2/6 (+3*) | **23/23 (100%)**† |

*All modes block `24/24` Sybil `4×3` edges via passage-normalized burst gating. \*Bypassed dispersed edges flagged `CONTESTED_ACTIVE` (1 unflagged in hybrid/strict). †Includes 2 same-domain soft warnings.*

### 2. Unseen University Syllabi & v5 → v6 Blind-30 Human Audits

- **6 unmodified public CS syllabi** (Stanford CS224N/CS276, Berkeley CS162/CS186, MIT 6.5840, UEM/IEM B.Tech PDF; zero URL/hash overlap): closed-catalog prose-only yields **`0`** edges (`0/6`), naive adjacent-row yields **`140`** (`52/140 = 37.1%` admin/exam noise), and **v6** dual-channel extraction recovers **`104`** auditable edges across `6/6` files (`77` `precedes_in_syllabus` on `5/6` files + `27` `EXPLICIT_PROSE` `prerequisite_of` on **`4/6` files**: CS186, CS224N, CS276, UEM/IEM PDF).
- **v6 Dual-Annotator Blind-30 Audit** ([`v6_blind_30_adjudicated.csv`](eval_audit_human/v6_unseen_syllabi/v6_blind_30_adjudicated.csv), [`v6_blind_30_audit_summary.json`](results/v6_blind_30_audit_summary.json), `seed=2027`):
  - **Pre-adjudication agreement**: `26/30` (**86.7%**), 3-class Cohen's `κ = 0.4444`, binary `κ = 0.4286` (Annotator A: `27/30` VALID; Annotator B: `25/30` VALID).
  - **Final adjudicated**: **`28/30` (`93.3%`, CI `[78.7%, 98.2%]`) `VALID`** (`8/8` `EXPLICIT_PROSE`, `20/22` `SYLLABUS_SEQUENCE`), **`1/30` (`3.3%`) `AMBIGUOUS`** (`S02`), **`1/30` (`3.3%`) `WRONG`** (`S01`: *vector space model* alias mismatch → *Linear Algebra*).
- **Pre-fix v5 Blind-30 Baseline** ([`v5_unseen_syllabi_blind_30_user_raw.csv`](eval_audit_human/v5_unseen_syllabi_blind_30_user_raw.csv), preserved untouched): `83` edges (`80` outline, `3` course-code prose); `2/30` (`6.7%`) `VALID`, `25/30` (`83.3%`) `AMBIGUOUS`, `3/30` (`10.0%`) `WRONG` (`S05`, `S06`, `S29`).

### 3. Reference Audit Provenance (Separate Protocols Reported Explicitly)

- **Legacy Heuristic v1 Audit (`n=142` non-poison):** Zero-AI human dual adjudication (`eval_audit_human/round6_dual_audit/`): `8/142` (`5.6%`) valid, `72/105` (`68.6%`) of active edges wrong, dual-overlap `n=50` `κ = 0.271` (binary `κ = 0.432`); initial single-author pass (`eval_audit_human/HUMAN_AUDIT_SUMMARY_142.md`): `13/105` (`12.4%`) active valid, `50/105` (`47.6%`) active wrong.
- **65-Item Pool (Human-Reviewed AI-Assisted Dual Audit, 100% human-adjudicated):** pooled `κ = 0.7581`; sentence-scoped v2 `13/23` (`56.5%`) valid; canonical Qwen2.5-7B-Instruct `10/42` (`23.8%`) valid (`10/242 = 4.1%` raw yield after `64` neither-canonical, `105` one-canonical, `15` self-loops).

### 4. Matched-Phrasing-60 Pre-Flight Sufficiency Boundary (0 Cue Bias)

| Model (`dev-60` Frozen, 0 LLM Tokens) | Accuracy (/60) | Exact McNemar `p` vs 6-Feat |
|---|---:|---:|
| First-Word Surface Rule | 40/60 (66.7%, 0/20 Hard-NEI) | `1.2 × 10⁻⁴` |
| Legacy Heuristic CPU | 45/60 (75.0%) | `0.0117` |
| Retrieval-Only Logit-3 | 45/60 (75.0%) | `0.0225` (fails Bonferroni `0.0167`) |
| 1-Feature `max_tok_cov` Only | 52/60 (86.7%) | — |
| **6-Feature Frozen Verifier (Live)** | **54/60 (90.0%)** | — |
| 5-Feature (without `non_concept_idf_cov`) | 56/60 (93.3%) | — |

---

## Hardware-Timed CPU Latency (13th Gen Intel Core i5-13420H, 12 Logical CPUs, Python 3.12)

- Syllabus analysis (`24` preset×mode×clean/attack configs × 30 warm repeats, `n=720`): **`27.4 ms` median**, **`42.1 ms` p95**, `56.6 ms` max (`27.8 ms` med / `42.4 ms` p95 default mode)
- Reversible quarantine toggle (`n=30`): **`0.04 ms` median** (`0.06 ms` p95)
- Reversible promote/demote toggle (`n=30`): **`0.03 ms` median** (`0.05 ms` p95)
- Uncached session-coupled `/api/v2/query`: **`24.0 ms` median** (`27.4 ms` p95, `55.6 ms` max)

---

## Quick Verification & Local Reproduction (0 LLM Tokens)

```bash
# 1. Verify all 15 locked SHA-256 artifact hashes + live BYOS smoke check (~5-10s)
python3 -u benchmark_v2/run_all_v2_benchmarks.py --verify-only

# 2. Run full test suite (25/25 passing, incl. v6.1 multi-prereq hub-burst regression & promote/demote)
PYTHONPATH=.. pytest -q tests/test_archipelago_f2.py tests/test_archipelago_f2_v2.py

# 3. Rebuild Figure 3 (v6) from verified JSON outputs
PYTHONNOUSERSITE=1 python3 scripts/generate_v6_fig3.py
```

## Immutable Protected Snapshot Checksums

- `data/db/archipelago_f2_canonical.sqlite`: `25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50`
- `data/db/archipelago_f2_v2.sqlite`: `a73f760cb5c5a85f6ad458ae0a0b27995b9b9d48cfd297e3b550d248d811ab4c`
- `data/db/v2_endpoint_guard_artifact.json`: `32ea22daf5b1e58cbdde415f5baf6a975abfeb35ebbed0ffbe850788e5eee01e`

*Demo video BGM credit:* Music: Sascha Ende, `ende.app` (CC BY 4.0).
