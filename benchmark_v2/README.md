# Archipelago F2 v2 — Reusable CPU GraphRAG Governance Benchmark

A zero-GPU, zero-LLM-token reproducible benchmark package for evaluating:
1. **Cross-Extractor Evidence & Precision Auditing** (`v1` heuristic co-occurrence vs. `v2` sentence-level voice-aware CPU extraction vs. `Qwen2.5-7B-Instruct` structured LLM extraction).
2. **Live CPU Retrieval Sufficiency & Two-Way Abstention** (`CORPUS_GAP` vs. `INSUFFICIENT_SUPPORT` vs. `ANSWERABLE`) on untouched `heldout-30` and `diagnostic-130` splits using a `dev-60`-frozen 6-feature L2 logistic verifier.
3. **Matched-Split 9-Defense Poisoning & Distributed Sybil Resilience** across author-built attacks (`A1`–`A4`, 26 edges), `4×3` distributed Sybil attacks (12 edges), and `GragPoison` single-source attacks (12 edges) scored on identical `heldout-30` and `dev-60` query splits.
4. **Live Bring Your Own Syllabus (BYOS) Endpoint** (`/api/v2/syllabus/analyze`, `/api/v2/syllabus/quarantine`, `/api/v2/query`) over three precomputed open CS syllabi (*Transformers & Neural IR*, *Database Internals*, *Distributed Consensus*).

## Quickstart (CPU-Only, Zero API Keys)

Verify all SHA-256 checksums, headline table parity, and live BYOS presets in under 5 seconds:

```bash
python3 archipelago/benchmark_v2/run_all_v2_benchmarks.py --verify-only
```

Re-run all v2 CPU evaluation scripts and the 15-test v1+v2 regression suite from scratch:

```bash
python3 archipelago/benchmark_v2/run_all_v2_benchmarks.py --rerun
```

## Immutable Integrity & Zero-Leakage Protocol

- **Immutable v1 Canonical Snapshot:** `archipelago/data/db/archipelago_f2_canonical.sqlite` (`SHA-256: 25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50`) is never modified by v2 ingestion, evaluation, or BYOS routes.
- **Isolated v2 Snapshot:** `archipelago/data/db/archipelago_f2_v2.sqlite` (`SHA-256: a73f760cb5c5a85f6ad458ae0a0b27995b9b9d48cfd297e3b550d248d811ab4c`).
- **Frozen `dev-60` Sufficiency Policy:** `archipelago/data/db/v2_sufficiency_policy_dev60.json` (`policy_sha256: 813ca45e442a5e15b3545d76307f9757e1f87e5b1f9d80805921e7877ae18ddf`) — unweighted L2 logistic regression fit strictly on `dev-60`, evaluated untouched on `heldout-30` and `diagnostic-130`.
- **Clean-Fit Endpoint-Cosine Threshold:** `tau_endpoint_cosine_p10 = 0.353781` computed strictly on clean non-poison v2 edges with zero attack leakage.

## Transparent Audit Provenance Disclosure

- **Round-6 v1 Audit (142 edges):** Zero-AI human dual audit (`eval_audit_human/round6_dual_audit/`).
- **v2 + Qwen2.5-7B Audit (65 edges):** Human-Reviewed AI-Assisted Dual Audit (`eval_audit_human/v2_dual_audit/`) using a 10-anchor calibration rubric (`CALIBRATION_RUBRIC_V2.md`), randomized blinded 65-item pool (`seed=202702`), and 100% human adjudication on all 9 disagreements (pooled 3-class $\kappa = 0.7581$; v2-only $\kappa = 0.9125$; 13 strictly valid curated v2 edges).
