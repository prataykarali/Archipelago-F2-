# Archipelago F2 (Frozen `v9.0` / Rev11 / API `2.5.0-f2-v6`) — SIGIR 2027 Complete Review Pack

All compiled submission PDFs, benchmarks, frozen `v9.0` extraction outputs, and the counterfactual impact-ranked queue reflect the verified **Archipelago F2 `v9.0` (`Rev11`)** release (`docs/V9_0_FREEZE_MANIFEST.json`, `10/10` SHA-256 verified; `src/ingestion/syllabus_outline_v4.py`, SHA-256 `446a925647ddb5199bfa2518688f8e6db3cd4f3bf578c0fe849c5c6cd962f24b`; `src/ingestion/impact_ranker.py`, SHA-256 `0507ff431c84a1160c058f463068cdc3712717bc1647a2e85c243698a29e23ad`; FastAPI contract `version: "2.5.0-f2-v6"`, `parser_release: "v9.0"`, `impact_ranker_enabled: true`). Previous tag `v8.2-sigir2027-rev10` (`981fca60e8e1520acf58b07327040ae2d1cc2905`) and release `v5.0-sigir2027` are preserved untouched.
- Live Landing: https://archipelago-sigir.vercel.app/
- Live AI Librarian Chat & Snapshots: https://archipelago-sigir.vercel.app/chat
- Live Knowledge Graph Explorer: https://archipelago-sigir.vercel.app/graph?mode=f2
- Live Syllabus Audit Workbench (`/v2`): https://archipelago-sigir.vercel.app/v2
- Health Endpoint (`version: "2.5.0-f2-v6"`): https://archipelago-sigir.vercel.app/api/v2/health
- GitHub Repository: https://github.com/prataykarali/Archipelago-F2-
- GitHub Release (`v6.0-sigir2027`, latest video `2:58` / `177.72s`, SHA-256 `ff08b4f2...`; `v5.0-sigir2027` preserved): https://github.com/prataykarali/Archipelago-F2-/releases/tag/v6.0-sigir2027

## Key Artifact Specs (`v9.0` / Rev11)
- **Manuscript (`sigir2027_v2/Archipelago_F2_SIGIR2027_Rev11_Paper.pdf` & `sigir2027_v2/main.pdf`, tag `v9.0-sigir2027`)**: strictly 5 pages (`4`-page body + Page 5 References), `1,527,144` bytes; SHA-256 `cf20535eff75299467ccbe99475a81a56945a7d76430aba21e0c6130a9d7bc64`.
- **EasyChair Abstract (`sigir2027_v2/Archipelago_F2_SIGIR2027_Rev11_EasyChair_Abstract.pdf` & `sigir2027_v2/easychair_abstract.pdf`, tag `v9.0-sigir2027`)**: 1 page, `190,175` bytes; SHA-256 `a87ed273010372282b2715fa8a2e91660aff58b3e2805fef0e4b830019763340`.
- **Frozen `v9.0` Parser (`src/ingestion/syllabus_outline_v4.py`)**: `234,180` bytes; SHA-256 `446a925647ddb5199bfa2518688f8e6db3cd4f3bf578c0fe849c5c6cd962f24b`.
- **Frozen `v9.0` Impact Ranker (`src/ingestion/impact_ranker.py`)**: `21,916` bytes; SHA-256 `0507ff431c84a1160c058f463068cdc3712717bc1647a2e85c243698a29e23ad`.
- **Tests (`pytest -q`, `PyMuPDF 2.3`)**: **`133 passed, 0 failed`** (`127` baseline + `6` `v9.0`).

## Frozen `v9.0` Headline Results (Rev11)
- **Impact-Ranked Queue (`N=93` real multi-university syllabi, structural-only, `results/v9_0_eval/v9_0_impact_queue_and_regression.json`):** **AUBC = 0.927** vs. **0.557** FIFO (`p = 5.57e-17`) and **0.821** static one-shot (`p = 1.05e-11`); **`E_100 = 3.16 ± 0.60` edges (`22.1%`)** vs. **`10.35` (`67.8%`)** FIFO (**`-69.5%` effort**, `p = 5.15e-17`); **`1.95 ms`** median clean / **`3.19 ms`** median interactive CPU latency; `0` LLM tokens.
- **Post-Freeze 9-University Unseen International Cohort (`v9.0`, 7 countries, 5 PDF / 4 HTML, Prose-Only `0/9`, `results/v9_0_eval/v9_0_unseen_9univ_strict_audit.csv`):**
  - Schedule channel (`precedes_in_syllabus`): **`26/39` (`66.7%`)** strict valid (**`36/39`, `92.3%`** chronological; **`49.1%` micro / `58.2%` macro recall**; **`0` lab-row leakage**; `3/3` clean abstentions on non-schedule catalog pages).
  - Explicit prerequisite channel (`prerequisite_of`): **`1/2` (`50.0%`)** strict valid (**`1/14`, `7.1%`** mandatory recall).
- **Scope note:** Evaluates extraction and automated triage ranking; external instructor usability and downstream QA accuracy remain future work.

## Historical `v8.2` (`v8.2-sigir2027-rev10`) Unseen 6-University Full-Census Audit (`eval_audit_human/v8_2_heldout/`)
- **100% Institution-Disjoint Unseen Split (`data/heldout_syllabi_v8_2_unseen/manifest.json`)**: 6 brand-new universities spanning 6 disciplines (zero overlap with Dev-129 / 123 institutions): 3 static HTML (`uconn_me2120.html`, `itu_copenhagen_tid.html`, `mcmaster_stats3ds3.html`) and 3 native PDF (`dtu_co327_ml.pdf`, `iuj_dcc5230_methods.pdf`, `brandeis_econ2a.pdf`).
- **Single-Shot Extraction (`results/v8_2_heldout_eval.json`)**: `73` edges across `87` units (`32` HTML + `41` PDF; `71` `SYLLABUS_SEQUENCE` + `2` `EXPLICIT_PROSE`; `itu_copenhagen_tid.html` missed CSS schedule card layout at `0/12`). Prose-Only baseline (`extract_sentence_relations_v2`) = `0` edges on `6/6` files.
- **Full-Census Independent Dual-Peer Audit (`n = 73/73`, `seed = 2027`, `results/v8_2_heldout_audit_summary.json`, `v8.2-sigir2027-rev10`) — Stage 1 extraction only:**
  - **Strict written rubric (Table A1, Rev10 headline):** **`62/73` valid (`84.9%`; `59.0%` micro / `35.3%` macro recall)**, `1/73` `AMBIGUOUS` (`V82_70`), `10/73` `WRONG` (`V82_20`, `V82_44`, `V82_46`, plus 7 IUJ within-week subtopic splits; `69/73 = 94.5%` excluding only the 3 artifact rows).
  - **Peer chronological assessment (Table A2, separate criterion):** `72/73` (`98.6%`) judged chronologically valid (`68.6%` micro / `52.2%` macro recall; raw pre-adjudication agreement `71/73 = 97.3%`, 3-class Gwet's AC1 = `0.9722`, PABAK = `0.9589`, Cohen's $\kappa = -0.0139$; `V82_70` `AMBIGUOUS`; Peer A flagged `V82_20`, Peer B flagged `V82_70`).
  - **Audit provenance:** Two non-author peers independently ran the chronological pass (`71/73` raw agreement, `72/73` adjudicated chronologically valid; Peer B additionally marked 8 within-week IUJ edges non-adjacent); the author deterministically applied the pre-annotation strict written rubric (not a second independent peer pass) and audited the 105-transition GT denominators.
  - **Full-schedule adjacency (`n = 71` sequence edges)**: `68/71` (`95.8%`) at meeting/week level (3 merged multi-part lectures in McMaster); `60/71` (`84.5%`) at within-week subtopic level (8-edge shift on IUJ's two-topic weekly rows).
  - **Boundary note:** These audits evaluate Stage 1 extraction only; optional Stage 2 cosine triage is evaluated on author-written benchmarks over 35 CS concepts, and downstream answer quality / external instructor usability are not measured here.
- **Warm CPU Latencies**:
  - Unseen `v8.2` 6-file split (5-repeat median, `results/v8_2_unseen_latency_and_baseline.json`): HTML `109.7–163.1 ms`, PDF `347.7–669.0 ms`.
  - Preset 24-config suite (`n = 720`, `results/v6_complete_benchmarks.json`, Intel i5-13420H, 12 logical CPUs, Python 3.12): `27.4 ms` med, `42.1 ms` p95, `56.6 ms` max; quarantine toggle `0.04 ms` med; promote/demote `0.03 ms` med; uncached Step 2 query `24.0 ms` med.
- **TA / Instructor Micro-Study Kit (`eval_audit_human/ta_microstudy/`)**: Ready-to-run 15-minute counterbalanced within-subject protocol (`PROTOCOL_TA_MICROSTUDY.md`), blind participant handout (`PARTICIPANT_HANDOUT_BLIND.md`), logging template (`ta_microstudy_log_template.csv`), and deterministic scorer (`scripts/score_ta_microstudy.py`).
- **Frozen-First Explicit-Prerequisite Boundary Check (`eval_audit_human/v8_2_explicit_prereq_expansion/`)**: Zero-leakage run of untouched `v8.2` (`scripts/run_frozen_v82_explicit_prereq_eval.py`) across 8 brand-new institution-disjoint public syllabi (5 HTML, 3 PDF; Edinburgh, Cambridge, Glasgow, Rice, Sydney, Calgary, Alberta, SFU). Honest negative finding: `0` `SYLLABUS_SEQUENCE` edges, `1` noisy `EXPLICIT_PROSE` edge (`sydney_comp5318.html`: `? | None -> COMP 5318 Course`, tooltip pipe bypasses negation guard), and `1` PDF extraction error (`sfu_cmpt_dsa.pdf`), exposing clear boundaries for future parser work without modifying frozen `v8.2` or `main.tex` metrics.
- **Frozen-Parser `v8.2` 12-University Explicit-Prerequisite Unseen Expansion (`eval_audit_human/v8_2_explicit_prereq_expansion_v2/`, Rev4 Final)**: 12 brand-new institution-disjoint public syllabi (`data/heldout_syllabi_v8_2_explicit_prereq_v2/`, 6 static HTML + 6 text-based PDF, 0 overlap vs. 136 prior institutions), parser-blind pre-screened (`scripts/prescreen_explicit_prereq_corpus.py`: 12/12 PASS) and run once under untouched `v8.2` (`scripts/run_frozen_v82_explicit_prereq_eval.py`, `14.77 ms` median CPU): `25` `EXPLICIT_PROSE` candidates (`0` for Prose-Only 35-concept baseline) + `12` `SYLLABUS_SEQUENCE`. Author-audited result (`v8_2_explicit_prereq_audit_summary.json`): **`8/25` (`32.0%`, Wilson 95% CI `[17.2%, 51.6%]`) `VALID`**, **`7/25` (`28.0%`) `AMBIGUOUS`**, **`10/25` (`40.0%`) `WRONG`** (`17/25 = 68.0%` requiring human triage); mandatory-prerequisite recall **`8/15` (`53.3%` micro / `65.0%` macro)**. Re-verify deterministically:
  ```bash
  python3 scripts/score_v82_explicit_prereq.py \
      --blind-csv eval_audit_human/v8_2_explicit_prereq_expansion_v2/v8_2_explicit_prereq_ONLY_blind_packet_FILLED.csv \
      --recall-csv eval_audit_human/v8_2_explicit_prereq_expansion_v2/EXPLICIT_PREREQ_RECALL_FILLED.csv \
      --out-json eval_audit_human/v8_2_explicit_prereq_expansion_v2/v8_2_explicit_prereq_audit_summary.json
  ```

## Historical Frozen Milestones (Preserved Untouched)
- **`v6.3` Frozen Held-Out Blind-50 (`results/v6_3_heldout_audit_summary.json`)**: `79` edges across 6 files; dual-human audit `44/50` (`88.0%`, CI `[76.2%, 94.4%]`) `VALID`, `4/50` (`8.0%`) `AMBIGUOUS`, `2/50` (`4.0%`) `WRONG`, `50/50` agreement.
- **`v6.1` Dev-6 Blind-30 (`results/v6_blind_30_audit_summary.json`)**: `104` edges across 6 CS syllabi; `28/30` (`93.3%`, CI `[78.7%, 98.2%]`) `VALID`, `1/30` `AMBIGUOUS`, `1/30` `WRONG` (`26/30` pre-adjudication, $\kappa = 0.4444$).
- **`v5` Pre-Fix Ablation (`eval_audit_human/v5_unseen_syllabi_blind_30_user_raw.csv`)**: `83` edges; `2/30` `VALID`, `25/30` `AMBIGUOUS`, `3/30` `WRONG`.

## Immutable Protected Snapshot Checksums & One-Block Verification
- `data/db/archipelago_f2_canonical.sqlite`: `25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50`
- `data/db/archipelago_f2_v2.sqlite`: `a73f760cb5c5a85f6ad458ae0a0b27995b9b9d48cfd297e3b550d248d811ab4c`
- `data/db/v2_endpoint_guard_artifact.json`: `32ea22daf5b1e58cbdde415f5baf6a975abfeb35ebbed0ffbe850788e5eee01e`

```bash
python3 -m venv .venv && source .venv/bin/activate && \
  pip install -q -r requirements.txt && \
  python3 -u benchmark_v2/run_all_v2_benchmarks.py --verify-only && \
  PYTHONPATH=.. pytest -q tests/test_archipelago_f2_v2.py && \
  python3 scripts/score_v82_heldout.py && \
  python3 examples/graphrag_consumer_demo.py
```
