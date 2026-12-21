# Lor (`lor.mirendil.dev`) GPU Handoff Packet — Archipelago F2 (SIGIR 2027 Demo)

## Why GPU Execution Is Needed (Empirical Justification)
Our CPU-only canonical benchmark (`archipelago/results/big_test_verdict.json`) established:
- **PASS on H1** (Multi-Concept Aspect Coverage@10 `+0.0687`, Holm-adjusted `p = 0.0146`, zero clean-query degradation),
- **PASS on H3** (`100.0%` relative GragPoison ASR reduction from `71.67%` to `0.00%`, `12/12` label-free quarantine recall, `8.18%` long-tail over-suppression),
- **PASS on H5** (`p95 = 23.39 ms`, `101.18%` / `100.53%` Hybrid RRF retention under 50%–75% graph masking).
- **MIXED / CPU-HEURISTIC SHORTFALL on H2 (`INF-11` / `INF-12`):** Lexical-SVD entailment achieved `100%` OOD gap recall and reduced Risk-Coverage `AURC` by `88.4%` (`0.5318 -> 0.0619`), **but** reached only **`50.0%` Hard-NEI recall** (target `>= 80%`) and **`ECE = 0.1797`** (target `<= 0.10`).

The four self-contained GPU jobs below upgrade Archipelago F2's CPU heuristics to neural cross-encoder NLI, dense retrieval, and 7B structured relation extraction, and then re-run the full neural inference architecture, baseline, and ablation bake-off on GPU without altering the verified SQLite ACID schema or deterministic gate architecture. (Ingestion architectures `I-A`, `I-B+I-A`, and `I-C-sim` differ strictly in SQLite ACID transaction/deduplication guarantees and are already settled on CPU.)

---

## Copy-Paste Prompt for Mirendil / Lor (`lor.mirendil.dev`)

```text
You are running GPU-accelerated neural upgrades and the full neural inference architecture bake-off for Archipelago F2 (SIGIR 2027 Demo Track).
Hardware target: 1x NVIDIA L4 / A10G / A100 (>= 16 GB VRAM), Python 3.10+, PyTorch with CUDA.

Inputs to upload alongside the scripts:
1. archipelago/data/db/archipelago_f2_canonical.sqlite
2. archipelago/data/eval_benchmark_v1.json
3. archipelago/lor_gpu_packets/gpu_packet_1_neural_embeddings_and_rerank.py
4. archipelago/lor_gpu_packets/gpu_packet_2_deberta_nli_c14_and_s6.py
5. archipelago/lor_gpu_packets/gpu_packet_3_qwen_s5_relation_extractor.py
6. archipelago/lor_gpu_packets/gpu_packet_4_full_neural_architecture_bakeoff.py

Step 0 — Environment setup:
pip install -q torch transformers sentence-transformers accelerate bitsandbytes scikit-learn scipy pandas numpy rank-bm25 networkx

Step 1 — Run Packet 1 (BGE Dense Retrieval + BGE Cross-Encoder Reranking, ~2–4 min on L4/A10G):
python3 -u gpu_packet_1_neural_embeddings_and_rerank.py \
  --db archipelago_f2_canonical.sqlite \
  --benchmark eval_benchmark_v1.json \
  --out-dir gpu_outputs/packet1_bge

Step 2 — Run Packet 2 (DeBERTa-v3 NLI Cross-Encoder for S6 Span Entailment + C14 Hard-NEI Verification + Held-Out Temperature Calibration, ~3–5 min on L4/A10G):
python3 -u gpu_packet_2_deberta_nli_c14_and_s6.py \
  --db archipelago_f2_canonical.sqlite \
  --benchmark eval_benchmark_v1.json \
  --out-dir gpu_outputs/packet2_deberta_nli

Step 3 — Run Packet 4 (Full Neural Inference Architecture, Baseline & Ablation Bake-Off + Holm-Bonferroni Significance Tests, ~1–2 min, depends on Steps 1 & 2):
python3 -u gpu_packet_4_full_neural_architecture_bakeoff.py \
  --db archipelago_f2_canonical.sqlite \
  --benchmark eval_benchmark_v1.json \
  --packet1-dir gpu_outputs/packet1_bge \
  --packet2-dir gpu_outputs/packet2_deberta_nli \
  --out-dir gpu_outputs/packet4_bakeoff

Step 4 — (Optional Full-Scale Extraction) Run Packet 3 (Qwen2.5-7B-Instruct 4-bit Structured S5 Relation Extraction with Exact Character-Span Verification, ~10–15 min on A10G/A100):
python3 -u gpu_packet_3_qwen_s5_relation_extractor.py \
  --db archipelago_f2_canonical.sqlite \
  --out-dir gpu_outputs/packet3_qwen_s5 \
  --max-passages 400

Return the following exact output files back to the workspace under archipelago/results/gpu/:
- gpu_outputs/packet1_bge/bge_retrieval_metrics.json
- gpu_outputs/packet1_bge/passage_bge_embeddings.npy
- gpu_outputs/packet2_deberta_nli/deberta_c14_hard_nei_and_ece.json
- gpu_outputs/packet2_deberta_nli/deberta_s6_edge_scores.csv
- gpu_outputs/packet4_bakeoff/gpu_neural_architecture_bakeoff.csv
- gpu_outputs/packet4_bakeoff/gpu_paired_significance_tests.csv
- gpu_outputs/packet3_qwen_s5/qwen_s5_candidate_edges.jsonl (if Step 4 run)
```

---

## Expected Scientific Deliverables from GPU Run
1. **Packet 1 (`BAAI/bge-small-en-v1.5` + `BAAI/bge-reranker-base`):** Tests whether replacing deterministic TF-IDF+SVD with neural bi-encoder + cross-encoder reranking preserves the statistically significant Aspect Coverage@10 advantage of Archipelago F2 over neural Hybrid RRF + Reranker.
2. **Packet 2 (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`):** Directly targets the CPU-heuristic shortfall (`hard_nei_recall = 0.50`, `ECE = 0.1797`) via context-only premise-hypothesis NLI scoring (`C14`) and 5-fold out-of-fold Platt scaling (strictly preventing post-hoc threshold leakage).
3. **Packet 4 (Full Neural Architecture & Ablation Bake-Off):** Combines Packets 1 + 2 to re-evaluate all 8 neural inference systems/baselines/ablations head-to-head (`Neural Archipelago F2 (R-B+G1..G4 + BGE + DeBERTa)`, `Neural Hybrid RRF + BGE Reranker`, `Neural Unqualified GraphRAG + BGE`, `Neural Flat Sufficiency`, `BM25 Only`, `Neural ABL-01`, `Neural ABL-02/06`, `Neural ABL-03`) with paired bootstrap 95% CIs and Holm-Bonferroni Wilcoxon tests.
4. **Packet 3 (`Qwen/Qwen2.5-7B-Instruct`):** Replaces regex/curriculum S5 candidate extraction with structured JSON extraction while enforcing deterministic span-offset verification against raw SQLite `passages.text` (discarding any hallucinated quote not found verbatim in the passage).
