#!/bin/bash
cd /root/v2
export HF_TOKEN="$(tr -d "\n\r " < /root/.hf_token)"
python3 -c "import os; assert os.environ.get(\"HF_TOKEN\"); print(\"HF_TOKEN detected (length=\" + str(len(os.environ[\"HF_TOKEN\"])) + \")\")" 2>&1 | tee logs_full/step1_hf_token_check.log
date -u +"FULL_START %Y-%m-%dT%H:%M:%SZ" > logs_full/timing.log
python3 -u lor_bigcorpus_archipelago_v2_1_dedup_runner.py \
  --repo-id Prataykarali/Library_books \
  --canonical-db archipelago_f2_canonical.sqlite \
  --canonical-benchmark eval_benchmark_v1.json \
  --out-dir archipelago_v2_full_outputs \
  --max-docs 200 \
  --docling-max-docs 200 \
  --max-pages-per-pdf 1100 \
  --max-passages-per-doc 1100 \
  --max-gliner-passages 12000 \
  --max-llm-passages 12000 \
  --allow-private-research-corpus \
  2>&1 | tee logs_full/full_run.log
echo "FULL_EXIT=${PIPESTATUS[0]}" >> logs_full/timing.log
date -u +"FULL_END %Y-%m-%dT%H:%M:%SZ" >> logs_full/timing.log
