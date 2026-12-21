# Lor (`lor.mirendil.dev`) Full-Scale GPU Handoff Prompt — Archipelago v2 (100–150+ Books/Papers + Canonical SIGIR 2027 Validation)

## Security Note Before Running
- **NEVER paste or hardcode `HF_TOKEN` inside any script, log, or returned archive.**
- Pass `HF_TOKEN` strictly via the Lor GPU environment (`export HF_TOKEN="<your_token>"`) or Lor's encrypted secrets panel, and **rotate/revoke any token that was pasted in chat**.

## Files to Attach / Upload to Lor
1. `archipelago/lor_gpu_packets/lor_bigcorpus_archipelago_v2_runner.py` *(single self-contained runner — handles BOTH Track A canonical validation AND Track B 100–150+ book/paper full Archipelago v2 ingestion + inference)*
2. `archipelago/data/db/archipelago_f2_canonical.sqlite` *(for Track A apples-to-apples canonical 60-query comparison)*
3. `archipelago/data/eval_benchmark_v1.json` *(unchanged — the runner natively supports `qid`/`split`/`target_concepts`/`target_terms`, zero adapter script needed!)*

## Hardware & Cost Estimate
- **Recommended GPU:** `1× NVIDIA L4 (24 GB VRAM)` or `1× NVIDIA A10G (24 GB)` or `1× NVIDIA A100 (40/80 GB)`
- **Disk:** `>= 60 GB` free (to cache `Prataykarali/Library_books` PDFs ephemerally + Hugging Face weights + KùzuDB/FAISS snapshots)
- **Estimated Wall Time:** `~35–65 min` on 1× L4 (`~$0.65–$1.20`) depending on total PDF size and `--docling-max-docs` / `--max-llm-passages`

---

## Copy-Paste Full Prompt for Lor (`lor.mirendil.dev`)

```text
You are executing the full-scale Archipelago v2 GPU validation and 100–150+ book/paper corpus ingestion + inference benchmark on 1× NVIDIA L4 / A10G / A100 (>= 24 GB VRAM, >= 60 GB disk, Python 3.10+, CUDA).

Attached inputs:
1. lor_bigcorpus_archipelago_v2_runner.py
2. archipelago_f2_canonical.sqlite
3. eval_benchmark_v1.json

CRITICAL RULES (ZERO FABRICATION, STRICT SECURITY & HONEST REPORTING):
1. Do NOT hardcode, echo, or save HF_TOKEN into any script, log, JSON, or tar archive. Read it strictly from the environment variable `HF_TOKEN` (`export HF_TOKEN=...` set by the user in the shell/secrets before launching).
2. Do NOT modify queries, labels, thresholds, or evaluation metrics, and do NOT fabricate open licenses for books in `Prataykarali/Library_books`. Report the exact rights/license status and parsing failures honestly.
3. Do NOT export raw copyrighted book PDFs or full-text dumps in the returned archive — return only the structured metrics, QA gate reports, graph/concept/relationship summaries, FAISS/KùzuDB manifests, logs, and SHA-256 checksums.
4. Note on locked architecture components:
   - Document parsing: PyMuPDF (`pymupdf`) + Docling (`docling`) + conditional OCR (`rapidocr-onnxruntime` or `Xiaomi-OCR-0` / `PP-DocLayoutV3` if publicly installable; log exact installed version and fallback honestly; trigger OCR ONLY on detected scanned pages, never universally).
   - Concept extraction: GLiNER (`urchade/gliner_medium-v2.1`) + canonicalizer with non-merge safeguards (`RNN != LSTM`, `Paxos != Raft`, `BM25 != TF-IDF`, etc.).
   - Relationship extraction: Qwen2.5-7B-Instruct (4-bit NF4) restricted strictly to the approved 6 relation types (`IS_A`, `PREREQUISITE_OF`, `PART_OF`, `EXTENDS`, `USES_METHOD`, `CONTRASTS_WITH`) + deterministic S5 Quote-Quality Guard (`>= 12 chars`, `>= 4 words`, not entity-only, exact verbatim passage substring).
   - Evidence adjudication: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` + S7 label-free structural GragPoison/cycle quarantine + cloned-snapshot poison stress test.
   - Embeddings & vector index: LOCKED `Snowflake/snowflake-arctic-embed-m-v1.5` (768-d) + `FAISS` (`faiss-cpu` or `faiss-gpu`).
   - Graph DB: LOCKED `KùzuDB` (`kuzu`) with persistent typed node/rel tables, versioned snapshot v1, incremental append test v2, and rollback verification back to v1.
   - Reranker: `BAAI/bge-reranker-base`.
   - Inference: 10-phase pipeline (Query Planner -> Arctic Embed M v1.5 -> FAISS -> BGE Reranker -> Bounded KùzuDB Traversal with G2 Suppression -> Evidence Packet + DeBERTa-v3 Claim Qualification -> Qwen2.5-7B Grounded Generation -> Deterministic Python Citation Validator -> Contradiction Preservation -> Informative Abstention).

STEP 0 — Environment Setup (keep the container's CUDA PyTorch; log full install output):
mkdir -p logs
nvidia-smi > logs/nvidia_smi.txt
pip install -q --upgrade \
  transformers sentence-transformers accelerate bitsandbytes \
  huggingface_hub pymupdf docling rapidocr-onnxruntime \
  gliner kuzu faiss-cpu rank-bm25 networkx scikit-learn scipy pandas numpy pyarrow \
  2>&1 | tee logs/step0_pip_install.log

# Optional check for Xiaomi-OCR-0 / PP-DocLayoutV3 availability (non-fatal; record honestly):
python3 -c "
for pkg in ['docling', 'fitz', 'gliner', 'kuzu', 'faiss', 'rapidocr_onnxruntime', 'paddleocr']:
    try:
        __import__(pkg)
        print(f'INSTALLED: {pkg}')
    except Exception as e:
        print(f'MISSING: {pkg} ({e})')
" | tee logs/step0_stack_audit.log

STEP 1 — Verify HF_TOKEN is present in environment (NEVER print the token value!):
python3 -c "import os, sys; assert os.environ.get('HF_TOKEN'), 'HF_TOKEN env var missing!'; print('HF_TOKEN detected (length=' + str(len(os.environ['HF_TOKEN'])) + ')')"

STEP 2 — Run Track A (Canonical 60-Query Benchmark: Packet 2B Declarative Claim-Rewriter NLI + Locked Arctic-Embed-M-v1.5/FAISS/KùzuDB vs Dense-Only Flat vs Hybrid BM25+RRF Ablation) + Track B (Full-Scale Prataykarali/Library_books 100–150+ Books/Papers 9-Phase Ingestion + 10 Mandatory QA Gates + 10-Phase Inference Bake-Off):

python3 -u lor_bigcorpus_archipelago_v2_runner.py \
  --repo-id Prataykarali/Library_books \
  --canonical-db archipelago_f2_canonical.sqlite \
  --canonical-benchmark eval_benchmark_v1.json \
  --out-dir archipelago_v2_lor_outputs \
  --max-docs 160 \
  --docling-max-docs 30 \
  --max-pages-per-pdf 120 \
  --max-passages-per-doc 60 \
  --max-gliner-passages 1500 \
  --max-llm-passages 500 \
  --allow-private-research-corpus \
  2>&1 | tee logs/step2_archipelago_v2_full_run.log

# NOTE: If Track B hits any OOM or needs higher scale (e.g. --max-docs 200 --docling-max-docs 50 --max-llm-passages 800 on an A100), you may adjust those CLI flags and record the exact flags used, WITHOUT changing evaluation logic or thresholds. If a single model download fails or times out, retry once and log exact stderr.

STEP 3 — Pack all structured outputs, manifests, CSVs, JSONs, and logs (excluding raw downloaded PDFs and excluding KùzuDB/FAISS multi-GB binaries if > 80 MB, though keep all JSON manifests & CSVs!) and generate SHA-256 checksums:
mkdir -p return_bundle
cp -r archipelago_v2_lor_outputs/track_a_canonical return_bundle/
cp -r archipelago_v2_lor_outputs/track_b_inference return_bundle/
cp archipelago_v2_lor_outputs/archipelago_v2_master_report.json return_bundle/
cp archipelago_v2_lor_outputs/ten_mandatory_qa_gates.json return_bundle/
cp archipelago_v2_lor_outputs/source_registry_v1.json return_bundle/
cp archipelago_v2_lor_outputs/bigcorpus_concepts_summary.json return_bundle/
cp archipelago_v2_lor_outputs/bigcorpus_relationships_qualified.json return_bundle/
cp archipelago_v2_lor_outputs/snapshot_v1/snapshot_manifest_v1.json return_bundle/
cp -r logs return_bundle/

# Exclude large .npy/.faiss binary blobs from the lightweight chat-upload bundle if total > 50 MB, keeping them separately if needed:
rm -f return_bundle/track_a_canonical/canonical_arctic_embeddings.npy return_bundle/track_a_canonical/canonical_arctic_faiss.index

(cd return_bundle && find . -type f | sort | xargs sha256sum) > return_bundle/SHA256SUMS.txt
tar -czf archipelago_v2_bigcorpus_lor_outputs.tar.gz -C return_bundle .
sha256sum archipelago_v2_bigcorpus_lor_outputs.tar.gz

RETURN THESE EXACT DELIVERABLES + SUMMARY REPORT TO CHAT:
1. `archipelago_v2_bigcorpus_lor_outputs.tar.gz` (plus its SHA-256)
2. Individual key files for instant inspection:
   - `return_bundle/archipelago_v2_master_report.json`
   - `return_bundle/ten_mandatory_qa_gates.json`
   - `return_bundle/track_a_canonical/packet2b_claim_nli_results.json`
   - `return_bundle/track_a_canonical/canonical_arctic_vs_hybrid_bakeoff.csv`
   - `return_bundle/track_b_inference/bigcorpus_inference_bakeoff.csv`
   - `return_bundle/track_b_inference/citation_validation_audit.json`
3. In your summary message, report HONESTLY:
   - Exact count of files/books/papers in `Prataykarali/Library_books`, license/rights breakdown, parsed vs. failed docs, Docling vs. PyMuPDF counts, scanned pages detected & conditional OCR triggered, equations preserved.
   - Concepts extracted vs. verified vs. non-merge violations; candidate vs. verified vs. quarantined relationships; synthetic GragPoison stress-test recall & NLI entailment comparison.
   - KùzuDB parity & snapshot v1->v2 rollback result + FAISS vector alignment + exact PASS/FAIL table for all 10 mandatory QA gates.
   - Track A Canonical 60-Query results: Packet 2B `Hard-NEI` / `OOD_GAP` / `ECE` / `AURC` AND `Locked Dense-Only Arctic+FAISS+BGE+KùzuDB` vs. `Hybrid BM25+RRF` vs. `Dense-Only Flat` vs. `Unqualified GraphRAG`.
   - Track B Big-Corpus Inference bake-off, G2 vs. Bare DeBERTa abstention, Deterministic Python Citation Validation (`citation_validity_rate` & `fabricated` count), GPU used, wall time, and cost.
```
