# Archipelago F2 v3 — Zero-Token CPU Reproduction Benchmark

This folder contains the self-contained verification and rerun harness (`run_all_v2_benchmarks.py`) plus the SHA-256 artifact manifest (`manifest.json`, 15 tracked artifacts).

## Commands

```bash
# Verify SHA-256 hashes, locked metrics, and live BYOS preset invariants (~10s, 0 LLM tokens)
python3 benchmark_v2/run_all_v2_benchmarks.py --verify-only

# Re-execute all CPU evaluation scripts, pytest suite (16 tests), and integrity checks end-to-end
python3 benchmark_v2/run_all_v2_benchmarks.py --rerun

# Rebuild manifest.json after authorized benchmark updates
python3 benchmark_v2/run_all_v2_benchmarks.py --build-manifest
```

## Notes
- All evaluation scripts (`scripts/eval_v2_diagnostic_130.py`, `scripts/eval_v2_matched_splits.py`, `scripts/eval_v2_cross_extractor.py`) are 100% self-contained and portable across standalone clones.
- Every run verifies that `data/db/archipelago_f2_canonical.sqlite` remains byte-identical (`SHA-256: 25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50`).
- Zero LLM tokens or external API keys are required.
