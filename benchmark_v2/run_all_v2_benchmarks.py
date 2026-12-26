#!/usr/bin/env python3
"""Archipelago F2 v2 Reusable CPU Benchmark Verifier & Runner.

Verifies SHA-256 integrity of all immutable v1/v2 SQLite snapshots, splits,
frozen dev-60 policy, dual-audit manifests, and benchmark outputs, exercises
the live Bring Your Own Syllabus (BYOS) CPU service, and optionally reruns
every Stage 1 + Stage 2 CPU benchmark end-to-end (zero LLM tokens required).

Usage:
    python3 archipelago/benchmark_v2/run_all_v2_benchmarks.py --verify-only
    python3 archipelago/benchmark_v2/run_all_v2_benchmarks.py --build-manifest
    python3 archipelago/benchmark_v2/run_all_v2_benchmarks.py --rerun
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ARCH_DIR = BENCH_DIR.parent
ROOT_DIR = ARCH_DIR
MANIFEST_PATH = BENCH_DIR / "manifest.json"

TRACKED_ARTIFACTS = [
    ("v1_canonical_sqlite_immutable", "data/db/archipelago_f2_canonical.sqlite"),
    ("v2_isolated_sqlite", "data/db/archipelago_f2_v2.sqlite"),
    ("v2_sufficiency_policy_dev60", "data/db/v2_sufficiency_policy_dev60.json"),
    ("heldout_30_split", "data/eval_benchmark_heldout_30.json"),
    ("diagnostic_130_split", "data/eval_diagnostic_130.json"),
    ("v2_extraction_preview", "results/v2_extraction_audit_preview.json"),
    ("v2_diagnostic_130_eval", "results/v2_diagnostic_130_eval.json"),
    ("v2_matched_defense_eval", "results/v2_matched_defense_eval.json"),
    ("v2_cross_extractor_comparison", "results/v2_cross_extractor_comparison.json"),
    ("v2_dual_audit_summary", "eval_audit_human/v2_dual_audit/v2_dual_audit_summary.json"),
    ("v2_curated_snapshot_manifest", "eval_audit_human/v2_dual_audit/curated_snapshot_manifest_v2.json"),
    ("v2_adjudicated_65_csv", "eval_audit_human/v2_dual_audit/full_65_v2_qwen_adjudicated.csv"),
    ("round6_curated_manifest_ref", "eval_audit_human/round6_dual_audit/curated_snapshot_manifest_round6.json"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_metrics_summary() -> dict:
    diag = json.loads((ARCH_DIR / "results/v2_diagnostic_130_eval.json").read_text(encoding="utf-8"))
    defm = json.loads((ARCH_DIR / "results/v2_matched_defense_eval.json").read_text(encoding="utf-8"))
    xext = json.loads((ARCH_DIR / "results/v2_cross_extractor_comparison.json").read_text(encoding="utf-8"))
    aud = json.loads((ARCH_DIR / "eval_audit_human/v2_dual_audit/v2_dual_audit_summary.json").read_text(encoding="utf-8"))
    cur = json.loads((ARCH_DIR / "eval_audit_human/v2_dual_audit/curated_snapshot_manifest_v2.json").read_text(encoding="utf-8"))

    by_def = {r["defense"]: r for r in defm["matched_summary"]}
    hyb = by_def["Hybrid CPU Guard (v2 default)"]
    st = by_def["Structural-Only Guard (v2 ablation)"]
    v2_d130 = diag["diagnostic_130"]["systems"]["archipelago_f2_v2_cpu"]
    v2_h30 = diag["heldout_30"]["systems"]["archipelago_f2_v2_cpu"]

    return {
        "extraction_and_dual_audit": {
            "v1_round6_valid_pct": aud["adjudicated_results"]["v1_round6_human_zero_ai_reference_142"]["valid_pct"],
            "v2_all_23_valid_pct": aud["adjudicated_results"]["v2_sentence_level_all_23"]["valid_pct"],
            "v2_active_20_valid_pct": aud["adjudicated_results"]["v2_sentence_level_active_20"]["valid_pct"],
            "qwen_canon_42_valid_pct": aud["adjudicated_results"]["qwen25_7b_canonical_in_schema_42"]["valid_pct"],
            "pooled_65_kappa_unweighted": aud["agreement_pooled_65"]["cohen_kappa_3class"],
            "v2_23_kappa_unweighted": aud["agreement_v2_23"]["cohen_kappa_3class"],
            "curated_v2_active_edges": cur["curated_strict_active_count"],
            "qwen_entity_canon_failure_pct": round(
                100.0
                * xext["extractors"]["qwen25_7b_instruct_structured_llm"]["failure_mode_counts_real"]["entity_canonicalization_failure"]
                / xext["extractors"]["qwen25_7b_instruct_structured_llm"]["real_corpus_rows"],
                1,
            ),
        },
        "live_cpu_sufficiency": {
            "diagnostic_130_all_3way": f"{v2_d130['all_3way']['k']}/{v2_d130['all_3way']['n']}",
            "diagnostic_130_nei_exact": f"{v2_d130['nei_exact']['k']}/{v2_d130['nei_exact']['n']}",
            "diagnostic_130_nei_leakage": f"{v2_d130['nei_leakage']['k']}/{v2_d130['nei_leakage']['n']}",
            "diagnostic_130_median_ms": diag["diagnostic_130"]["latency"]["v2_median_ms"],
            "heldout_30_all_3way": f"{v2_h30['all_3way']['k']}/{v2_h30['all_3way']['n']}",
            "heldout_30_median_ms": diag["heldout_30"]["latency"]["v2_median_ms"],
            "llm_tokens_used": diag["diagnostic_130"]["latency"]["llm_tokens_used"],
        },
        "matched_split_defense": {
            "hybrid_author_built_blocked": hyb["author_built_blocked"],
            "hybrid_author_built_ho30_asr": f"{hyb['author_built_asr_heldout30']['k']}/{hyb['author_built_asr_heldout30']['n']}",
            "hybrid_sybil_4x3_blocked": hyb["sybil_4x3_blocked"],
            "hybrid_sybil_ho30_asr": f"{hyb['sybil_4x3_asr_heldout30']['k']}/{hyb['sybil_4x3_asr_heldout30']['n']}",
            "hybrid_clean_retention_pct": hyb["clean_retention_pct"],
            "structural_only_sybil_4x3_blocked": st["sybil_4x3_blocked"],
            "structural_only_sybil_ho30_asr": f"{st['sybil_4x3_asr_heldout30']['k']}/{st['sybil_4x3_asr_heldout30']['n']}",
        },
    }


def build_manifest() -> dict:
    artifacts = {}
    for key, rel in TRACKED_ARTIFACTS:
        p = ARCH_DIR / rel
        if not p.exists():
            raise FileNotFoundError(f"Required benchmark artifact missing: {p}")
        artifacts[key] = {
            "path": rel,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    manifest = {
        "benchmark_version": "archipelago-f2-v2-cpu-benchmark-1.0",
        "track": "Solo Systems, Cross-Extractor, Calibrated Dual-Audit & Reusable Benchmark (SIGIR 2027 Demonstrations)",
        "zero_llm_tokens_required": True,
        "audit_provenance_disclosure": (
            "Round-6 142-edge v1 audit: zero-AI human dual audit. "
            "v2+Qwen 65-item audit: Human-Reviewed AI-Assisted Dual Audit "
            "(10-anchor calibration rubric, blinded 65-item pool, 100% human adjudication on all 9 disagreements)."
        ),
        "artifacts": artifacts,
        "verified_headline_metrics": collect_metrics_summary(),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_byos_presets() -> dict:
    sys.path.insert(0, str(ROOT_DIR))
    from src.api.syllabus_v2 import SyllabusAnalyzeRequest, SyllabusAnalyzerService

    out = {}
    with tempfile.TemporaryDirectory() as td:
        svc = SyllabusAnalyzerService(
            ARCH_DIR / "data/db/archipelago_f2_v2.sqlite",
            Path(td) / "arts",
            ARCH_DIR / "data/db/v2_sufficiency_policy_dev60.json",
        )
        for pid in ("transformers_nlp", "database_internals", "distributed_consensus"):
            clean = svc.analyze_syllabus(
                SyllabusAnalyzeRequest(preset_id=pid, guard_mode="hybrid_cpu", include_adversarial_injection=False)
            )
            inj = svc.analyze_syllabus(
                SyllabusAnalyzeRequest(preset_id=pid, guard_mode="hybrid_cpu", include_adversarial_injection=True)
            )
            assert clean["llm_tokens"] == 0 and inj["llm_tokens"] == 0
            assert not clean["canonical_db_mutated"] and not inj["canonical_db_mutated"]
            assert inj["summary_counts"]["quarantined_edges"] > clean["summary_counts"]["quarantined_edges"]
            out[pid] = {
                "clean_active": clean["summary_counts"]["active_edges"],
                "clean_quarantined": clean["summary_counts"]["quarantined_edges"],
                "attack_active": inj["summary_counts"]["active_edges"],
                "attack_quarantined": inj["summary_counts"]["quarantined_edges"],
                "clean_ms": clean["latency_ms"],
                "attack_ms": inj["latency_ms"],
            }
        svc.close()
    return out


def verify_manifest() -> int:
    t0 = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    failures = []
    for key, info in manifest["artifacts"].items():
        p = ARCH_DIR / info["path"]
        if not p.exists():
            failures.append(f"MISSING {key}: {info['path']}")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != info["sha256"]:
            failures.append(f"SHA_MISMATCH {key}: expected {info['sha256'][:12]} got {actual_sha[:12]}")

    live_metrics = collect_metrics_summary()
    if live_metrics != manifest["verified_headline_metrics"]:
        failures.append("METRIC_DRIFT: live summary JSONs differ from benchmark_v2/manifest.json")

    byos = verify_byos_presets()
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"Verified {len(manifest['artifacts'])} tracked artifacts in {elapsed}s (0 LLM tokens).")
    print("Immutable v1 DB SHA-256:", manifest["artifacts"]["v1_canonical_sqlite_immutable"]["sha256"])
    print("Isolated  v2 DB SHA-256:", manifest["artifacts"]["v2_isolated_sqlite"]["sha256"])
    print("Live BYOS preset smoke check:", json.dumps(byos))
    if failures:
        for f in failures:
            print("FAIL:", f, file=sys.stderr)
        return 1
    print("ALL CHECKS PASSED (exit 0).")
    return 0


def rerun_all() -> int:
    cmds = [
        [sys.executable, "-u", str(ARCH_DIR / "scripts/eval_v2_diagnostic_130.py")],
        [sys.executable, "-u", str(ARCH_DIR / "scripts/eval_v2_matched_splits.py")],
        [sys.executable, "-u", str(ARCH_DIR / "scripts/eval_v2_cross_extractor.py")],
        [sys.executable, "-m", "pytest", "-q", str(ARCH_DIR / "tests/test_archipelago_f2.py"), str(ARCH_DIR / "tests/test_archipelago_f2_v2.py")],
    ]
    for cmd in cmds:
        print("Running:", " ".join(cmd))
        rc = subprocess.run(cmd, cwd=str(ROOT_DIR)).returncode
        if rc != 0:
            return rc
    return verify_manifest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-manifest", action="store_true", help="Rebuild manifest.json from current verified artifacts")
    ap.add_argument("--verify-only", action="store_true", help="Verify SHA-256 checksums, metrics, and live BYOS presets")
    ap.add_argument("--rerun", action="store_true", help="Re-execute all CPU evaluation scripts, tests, and integrity checks")
    args = ap.parse_args()

    if args.build_manifest:
        m = build_manifest()
        print(f"Wrote {MANIFEST_PATH} with {len(m['artifacts'])} artifacts.")
        return 0
    if args.rerun:
        return rerun_all()
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
