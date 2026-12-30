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
- **Manuscript (`sigir2027_v2/main.pdf` & `sigir2027_v2/Archipelago_F2_v2_SIGIR2027_Demo.pdf`, tag `v8.2-sigir2027-rev10`)**: strictly 5 pages (4-page body + Page 5 References, balanced columns, 0 overfull warnings), `1,929,140` bytes; SHA-256 `195026e385898b0411fb64c9b208718939d3a58e8d3056a5a374f32f86e82903`.
- **EasyChair Abstract (`sigir2027_v2/easychair_abstract.pdf`, tag `v8.2-sigir2027-rev10`)**: 1 page, `133,256` bytes; SHA-256 `8c155fa6b7596f9cc768a2482a727bfd2a73773587bbd190ac775238b28b20bb` (synced identically in meaning with `sigir2027_v2/easychair_abstract.txt` & `sigir2027_v2/main.tex`).
- **Frozen `v8.2` Parser (`src/ingestion/syllabus_outline_v4.py`)**: `212,023` bytes; SHA-256 `e792e011096371e5873d08e64aeaba305bf188061834176c11c55ef4c2f6c91f`.
- **Demo Video (`v5.0-sigir2027` release; `v5.1` Rev9-aligned MP4; `v4.0-sigir2027` preserved untouched)**: 2:05.15 (`125.15s`), `1920x1080@30fps`, Daylight `/v2`-only 5-beat walkthrough, Kokoro `am_michael` narration (`-14 LUFS`, `archipelago_sigir2027_demo_v5_1.mp4`, `SHA-256: 514f1e069b2ba84dffd28bb59627c6c041067ff704adc5cdde79b0239b8f68de`).

## Frozen `v8.2` Unseen 6-University Full-Census Human Audit (`eval_audit_human/v8_2_heldout/`)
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
