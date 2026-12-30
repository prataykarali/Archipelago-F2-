# Archipelago F2 (Frozen Parser `v8.2` / API `2.5.0-f2-v6`) — SIGIR 2027 Complete Review Pack

All compiled submission PDFs, benchmarks, frozen `v8.2` extraction outputs, and the 100% full-census dual-annotator human audit reflect the verified **Archipelago F2 `v8.2`** release (`src/ingestion/syllabus_outline_v4.py`, SHA-256 `e792e011096371e5873d08e64aeaba305bf188061834176c11c55ef4c2f6c91f`; FastAPI contract `version: "2.5.0-f2-v6"`):
- Live Landing: https://archipelago-sigir.vercel.app/
- Live AI Librarian Chat & Snapshots: https://archipelago-sigir.vercel.app/chat
- Live Knowledge Graph Explorer: https://archipelago-sigir.vercel.app/graph?mode=f2
- Live Syllabus Audit Workbench (`/v2`): https://archipelago-sigir.vercel.app/v2
- Health Endpoint (`version: "2.5.0-f2-v6"`): https://archipelago-sigir.vercel.app/api/v2/health
- GitHub Repository: https://github.com/prataykarali/Archipelago-F2-
- GitHub Release (Demo Video): https://github.com/prataykarali/Archipelago-F2-/releases/tag/v5.0-sigir2027

## Key Artifact Specs
- **Manuscript (`sigir2027_v2/main.pdf` & `sigir2027_v2/Archipelago_F2_v2_SIGIR2027_Demo.pdf`)**: strictly 5 pages (4-page body + Page 5 References, balanced columns, 0 overfull warnings), `2,829,685` bytes; SHA-256 `22fcd899dab43bcbec4a944510ff36eb3f696d8465cba2c20dbffabe4429ee45`.
- **EasyChair Abstract (`sigir2027_v2/easychair_abstract.pdf`)**: 1 page, `97,178` bytes; SHA-256 `f9188c5a6293537d21f54859922d25e8eee42dc6e90a39fe8f5de379d4d722a2` (synced identically in meaning with `sigir2027_v2/easychair_abstract.txt` & `sigir2027_v2/main.tex`).
- **Frozen `v8.2` Parser (`src/ingestion/syllabus_outline_v4.py`)**: `212,023` bytes; SHA-256 `e792e011096371e5873d08e64aeaba305bf188061834176c11c55ef4c2f6c91f`.
- **Demo Video (`v5.0-sigir2027` release; `v4.0-sigir2027` preserved untouched)**: 1:59.36 (`119.36s`), `1920x1080@30fps`, Daylight `/v2`-only 5-beat walkthrough, Kokoro `am_michael` narration (`-14 LUFS`, `9,812,930` bytes, `SHA-256: 4feb14d67a1b7fdf55dee883f8f136fd26c8e8ed9de09fcc76695a9ebe43372c`).

## Frozen `v8.2` Unseen 6-University Full-Census Human Audit (`eval_audit_human/v8_2_heldout/`)
- **100% Institution-Disjoint Unseen Split (`data/heldout_syllabi_v8_2_unseen/manifest.json`)**: 6 brand-new universities spanning 6 disciplines (zero overlap with Dev-129 / 123 institutions): 3 static HTML (`uconn_me2120.html`, `itu_copenhagen_tid.html`, `mcmaster_stats3ds3.html`) and 3 native PDF (`dtu_co327_ml.pdf`, `iuj_dcc5230_methods.pdf`, `brandeis_econ2a.pdf`).
- **Single-Shot Extraction (`results/v8_2_heldout_eval.json`)**: `73` edges across `87` units (`32` HTML + `41` PDF; `71` `SYLLABUS_SEQUENCE` + `2` `EXPLICIT_PROSE`; `itu_copenhagen_tid.html` missed CSS schedule card layout at `0/12`). Prose-Only baseline (`extract_sentence_relations_v2`) = `0` edges on `6/6` files.
- **Full-Census Independent Dual-Peer Audit (`n = 73/73`, `seed = 2027`, `results/v8_2_heldout_audit_summary.json`)**:
  - **Annotator A**: `72/73` (`98.6%`, unclustered edge-level Wilson 95% CI `[92.6%, 99.8%]`) `VALID`, `1/73` `AMBIGUOUS` (`V82_20`), `0/73` `WRONG`.
  - **Annotator B**: `72/73` (`98.6%`, unclustered edge-level Wilson 95% CI `[92.6%, 99.8%]`) `VALID`, `1/73` `AMBIGUOUS` (`V82_70`), `0/73` `WRONG`.
  - **Inter-Annotator Agreement**: raw agreement `71/73` (**97.3%**), 3-class Gwet's AC1 = `0.9722` (binary `0.9718`), 3-class PABAK = `0.9589` (binary `0.9452`), Cohen's $\kappa = -0.0139$ (high-prevalence Feinstein–Cicchetti paradox at 98.6% `VALID`).
  - **Adjudicated Consensus (peer-resolved, author excluded, `v8_2_heldout_adjudicated.csv`)**: **`72/73` (`98.6%`, unclustered edge-level Wilson 95% CI `[92.6%, 99.8%]`) `VALID`**, `1/73` (`1.4%`) `AMBIGUOUS` (`V82_70`, disjunctive prerequisite `"CE 2110 and MATH 2110 or 2130"`), **`0/73` (`0.0%`, CI `[0.0%, 5.0%]`) `WRONG`** (HTML `31/32 = 96.9%`, PDF `41/41 = 100.0%`; `SYLLABUS_SEQUENCE` `71/71 = 100.0%`, `EXPLICIT_PROSE` `1/2 = 50.0%`).
  - **Full-Schedule Adjacency (`n = 71` sequence edges)**: `68/71` (`95.8%`) at meeting/week level (3 merged multi-part lectures in McMaster); `60/71` (`84.5%`) at within-week subtopic level (8-edge shift on IUJ's two-topic weekly rows).
  - **Author-Audited Exhaustive Recall (`v8_2_recall_ground_truth_audit.md`, post-extraction meeting/week GT denominators across all 6 files, `105` GT transitions)**: **micro recall `68.6%` (`72/105`)**, **macro recall `52.2%`** (`uconn_me2120.html` `1/6 = 16.7%`, `itu_copenhagen_tid.html` `0/12 = 0.0%` missed CSS schedule cards, `mcmaster_stats3ds3.html` `30/33 = 90.9%` uncapped, `dtu_co327_ml.pdf` `30/35 = 85.7%` hit default `max_edges_per_block=30` with `30/30 = 100.0%` over L1–L31, `iuj_dcc5230_methods.pdf` `9/9 = 100.0%`, `brandeis_econ2a.pdf` `2/10 = 20.0%`).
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
