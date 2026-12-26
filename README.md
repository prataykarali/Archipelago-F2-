# Archipelago F2: Interactive Syllabus Graph Auditing & Reversible CPU Quarantine

[![SIGIR 2027 Demo](https://img.shields.io/badge/Target-ACM%20SIGIR%202027%20Demos-1e3a8a)](sigir2027_v2/main.pdf)
[![Zero LLM Tokens](https://img.shields.io/badge/Live%20CPU%20Demo-0%20LLM%20Tokens-0f766e)](https://archipelago-sigir.vercel.app/v2)
[![Tests](https://img.shields.io/badge/Pytest-16%2F16%20Passed-166534)](tests/test_archipelago_f2_v2.py)

**Archipelago F2** is an interactive CPU-only curation and query-auditing workbench for academic GraphRAG built around one curator workflow: **paste a course syllabus, inspect sentence-grounded links with honest review states, and reverse bad calls in one click** (in `<30 ms`, using `0` LLM tokens, without mutating the canonical SQLite snapshot).

- **Live Web Workbench (no login, 0 LLM tokens):** <https://archipelago-sigir.vercel.app/v2>
- **Screencast Walkthrough Release:** <https://github.com/prataykarali/Archipelago-F2-/releases/tag/v3.0-sigir2027>
- **Manuscript PDF (strict 4-page body + Page 5 References):** `sigir2027_v2/main.pdf`
- **Phase 2 & Phase 3 External Validation Kit:** `docs/phase2_phase3_human_study_kit.md`

---

## Quick Verification & End-to-End CPU Reproduction (0 LLM Tokens)

```bash
# Fast integrity + metric + live BYOS smoke check (~10s, 0 LLM tokens)
python3 benchmark_v2/run_all_v2_benchmarks.py --verify-only

# Full end-to-end rerun of all CPU evaluations, 16 pytest tests, and manifest checks
python3 benchmark_v2/run_all_v2_benchmarks.py --rerun

# Run test suite directly
pytest -v tests/test_archipelago_f2.py tests/test_archipelago_f2_v2.py
```

---

## Core Design & Phase 1 Remediation Summary

1. **Honest Automated Review States (Never Auto-Stamped `VERIFIED`):**
   - Single-source edges passing automated screening emit `NEEDS_CURATOR_CHECK`.
   - Multi-source (`>=2`) corroborated edges emit `SCREENED_ACTIVE`.
   - Contradictions against the 13-edge audited reference snapshot (e.g., *"Raft Consensus is a prerequisite of Paxos Consensus"*) or equal-priority prerequisite cycles emit `CONTESTED_ACTIVE` (`CONFLICTS_WITH_CURATED`).
   - Blocked anomalies emit `REVERSIBLY_QUARANTINED`; explicit curator reinstatement emits `CURATOR_REINSTATED`.
2. **Support-Priority Tarjan SCC Cycle Resolution (Zero Cycle-Guard DoS):**
   - Higher-support clean prerequisite edges survive (`SURVIVED_HIGHER_SUPPORT`) while injected lower-support reverse cycles are quarantined (`MALFORMED_PREREQ_CYCLE`).
3. **Single Frozen Cross-Platform Guard Artifact (`data/db/v2_endpoint_guard_artifact.json`):**
   - Freezes 34 unit-normalized 192-D concept centroids and clean-fit P10 `tau_endpoint_cosine_p10 = 0.353781` identically across offline evaluation, local API, and Vercel deployment.
4. **Clean vs. Injected Accounting in Bring Your Own Syllabus (`/api/v2/syllabus/analyze`):**
   - Separately tracks `clean_edges_preserved / clean_edges_total` and `injected_edges_blocked / injected_edges_total`:
     - **Transformers & NLP:** `11/12` clean preserved (unchanged under attack), `4/4` injected blocked (`21–24 ms`).
     - **Database Internals:** `2/4` clean preserved (unchanged under attack), `4/4` injected blocked (`13–17 ms`), `2` low-cosine clean edges one-click restorable.
     - **Distributed Consensus:** `4/6` clean preserved (unchanged under attack), `3/3` injected blocked (`12–17 ms`).

---

## Verified Diagnostic Benchmarks & Explicit Boundaries

### 1. Poisoning Coverage & Dispersed In-Domain Boundary (`results/v2_matched_defense_eval.json`)

| Screening Mode | A1–A4 (26) | Sybil 4x3 (24) | A5 In-Domain Hub Burst (8) | A6 Dispersed DiPoison (6) | Clean Kept (23) |
|---|---:|---:|---:|---:|---:|
| Endpoint-Cosine Only (`tau=0.353781`) | 25/26 | 24/24 | 4/8 (50%) | 2/6 (33%) | 20/23 (87.0%) |
| Structural-Only (Cycle + Burst + Taint) | 25/26 | 24/24 | 8/8 (100%) | 1/6 (17%) | 23/23 (100%) |
| **Hybrid CPU Guard (Default)** | **26/26** | **24/24** | **8/8 (100%)** | **3/6 blocked (+2 curated-conflict flagged, 1 curator-check)** | **20/23 (87.0%)** |

### 2. CPU Query Sufficiency Ablations & Matched-Phrasing-60 (`results/v2_diagnostic_130_eval.json`)

| Model (Frozen on `dev-60`, 0 LLM Tokens) | Held-Out-30 | Diagnostic-130 (cue-biased) | Matched-Phrasing-60 (0 cues) | Exact McNemar $p$ vs 6-Feat (MP-60) |
|---|---:|---:|---:|---:|
| Surface First-Word Rule (cue check) | 28/30 (93.3%) | 128/130 (98.5%) | 40/60 (66.7%, 0/20 NEI) | $1.2 \times 10^{-4}$ |
| v1 Heuristic CPU Baseline | 24/30 (80.0%) | 100/130 (76.9%) | 45/60 (75.0%) | 0.012 |
| Logit-3 Retrieval-Score Baseline | 23/30 (76.7%) | 114/130 (87.7%) | 45/60 (75.0%) | 0.022 |
| 1-Feature `max_tok_cov` Only | 26/30 (86.7%) | 120/130 (92.3%) | 52/60 (86.7%) | 0.688 |
| 5-Feature CPU (without `non_concept_idf_cov`) | 26/30 (86.7%) | 119/130 (91.5%) | **56/60 (93.3%)** | 0.500 |
| **6-Feature CPU Verifier (Frozen)** | **27/30 (90.0%)** | **120/130 (92.3%)** | **54/60 (90.0%)** | — |

*Ablation disclosure:* `non_concept_idf_cov` is **not** the performance driver; passage-level lexical token coverage (`max_tok_cov`) drives abstention. On `Diagnostic-130`, `v2` vs `Logit-3` is non-significant ($p=0.146$), and `37/50` Hard-NEI queries carry surface phrasing cues. On `Matched-Phrasing-60` (balanced interrogatives, zero surface cues), the first-word rule collapses (`40/60`) while lexical CPU verification holds (`52–56/60`).

### 3. Curated Reference Audit Provenance (Non-Comparable Protocols Reported Separately)

- **Round-6 142-Edge v1 Audit (Zero-AI Human Dual Audit):** `8/142` (`5.6%`) strictly valid edges (`eval_audit_human/round6_dual_audit/`).
- **65-Item v2 + Qwen2.5-7B-Instruct Audit (Human-Reviewed AI-Assisted Dual Audit):** 10-anchor calibration rubric, blinded 65-item pool (`23` v2 + `42` canonical in-schema Qwen edges), 100% human adjudication on all `9` disagreements (`eval_audit_human/v2_dual_audit/`). Pooled 3-class $\kappa = 0.7581$ (`56/65`), v2-only $\kappa = 0.9125$ (`22/23`), `13/23` valid v2 edges (`12/20` active), `16/42` valid Qwen edges. Because the two protocols differ in AI pre-drafting assistance, they are reported separately rather than as a direct precision ratio.

---

## Immutable Snapshot Integrity

- `data/db/archipelago_f2_canonical.sqlite` (v1 canonical baseline, untouched): `25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50`
- `data/db/archipelago_f2_v2.sqlite` (isolated v2 clean build): `a73f760cb5c5a85f6ad458ae0a0b27995b9b9d48cfd297e3b550d248d811ab4c`
- `data/db/v2_endpoint_guard_artifact.json` (frozen guard artifact, `tau=0.353781`): `32ea22daf5b1e58cbdde415f5baf6a975abfeb35ebbed0ffbe850788e5eee01e`
