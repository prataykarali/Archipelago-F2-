# Antigravity Handoff Guide — Archipelago F2 `v9.0` / SIGIR 2027 `Rev11`

This bundle upgrades **Archipelago F2** from `v8.2` (`v8.2-sigir2027-rev10`, **preserve untouched!**) to **`v9.0` (`Rev11`)**, addressing all five major and seven minor findings from the code-executing SIGIR 2027 demo review.

---

## 1. What Is Already Complete, Frozen & Verified in This Bundle

1. **Upgraded & Cryptographically Frozen `v9.0` Backend (`docs/V9_0_FREEZE_MANIFEST.json`, 10/10 SHA-256 verified):**
   - `src/ingestion/syllabus_outline_v4.py`: Fixed `M1a` (standalone open-domain prose prerequisites), `M1b` (`"A and B"` prerequisite conjunction splitting), `M2` (recurring `"Week N computing in R"` lab-row suppression — McMaster `30 -> 15` clean topical edges, `23 -> 0` lab links), and `M4` (multi-topic `"Module N: a, b, c"` preservation — 4-module OS retains `11/11` topics).
   - `src/ingestion/impact_ranker.py`: New zero-token CPU **Closed-Loop Counterfactual Impact-Ranked Curator Queue** (`R(e) = w_risk(e) * (1 + 0.45*norm_order + 0.45*norm_ctx + 2.5*I[cycles_broken > 0])`), calibrated on dev syllabi prior to unseen collection and recomputed live on every quarantine click (`1.95 ms` median clean / `3.19 ms` median interactive).
   - `src/api/syllabus_v2.py`: Wired `impact_review_queue` into `/api/v2/syllabus/analyze` and `/api/v2/syllabus/quarantine`; `/api/v2/health` preserves `"version": "2.5.0-f2-v6"` and exposes `"parser_release": "v9.0"` and `"impact_ranker_enabled": true`.
   - `tests/test_v9_0_upgrades.py`: 6 new unit & live API tests -> **`133/133` pytest passing** (`canonical_db_mutated: false`).
   - `docs/draft_human_study_protocol/protocol_and_task_sheet.md`: Relocated unexecuted draft formative protocol with explicit `UNAPPROVED DRAFT PROTOCOL — NOT EXECUTED` banner (`m5`).

2. **Empirical Benchmarks & Post-Freeze 9-University Unseen Audit (0 Code Edits After Freeze):**
   - **Impact-Ranked Queue IR Benchmark (`results/v9_0_eval/v9_0_impact_queue_and_regression.json`, `N=93` real multi-university syllabi, structural-only):**
     - `v9.0 Interactive (Closed-Loop)`: **AUBC = 0.927**, **Rec@3 = 0.951**, **$E_{100}$ = 3.16 ± 0.60 edges (22.1%)**
     - vs. FIFO (`0.557`, `10.35 edges`, `67.8%`, `p = 5.57e-17`, **-69.5% effort**), Static One-Shot (`0.821`, `10.38 edges`, `p = 1.05e-11`), Risk-Only (`0.920`, `p = 9.04e-5`), Blast-Only (`0.504`, `p = 5.56e-17`), Random (`0.500`, `12.52 edges`, `p = 5.57e-17`).
   - **Post-Freeze 9-University Unseen Cohort (`data/heldout_syllabi_v9_0_unseen/`, 7 countries, 5 PDF / 4 HTML, 0 overlap with 127 prior universities; `results/v9_0_eval/v9_0_unseen_9univ_strict_audit.csv`):**
     - Schedule channel (`precedes_in_syllabus`): **26/39 (66.7%)** strict valid (**36/39, 92.3%** chronological; **49.1%** micro / **58.2%** macro recall; **0** lab-row leakage; `3/3` clean no-schedule abstentions).
     - Prerequisite channel (`prerequisite_of`): **1/2 (50.0%)** strict valid (USask `AREC 315 -> AREC 440` valid; VT policy-prose false positive), **1/14 (7.1%)** mandatory recall; Prose-Only baseline: **0/9**.

3. **Submission-Ready `Rev11` Manuscript & EasyChair Abstract (`sigir2027_v2_rev11/`):**
   - `Archipelago_F2_SIGIR2027_Rev11_Paper.pdf` (`main.pdf`): **5 pages exact** (4 body pages + Page 5 References), **0 Overfull `\hbox`**, **0 undefined citations**, **20/20 verified references** (`park2026divide` and erroneous `capozzi2026agentic` removed), dedicated **Section 5: Generative AI Disclosure** (`m4`), publication-grade **Figure 2** (`fig2_v9_impact_queue_benchmark.pdf`), visually verified on all 5 pages.
   - `Archipelago_F2_SIGIR2027_Rev11_EasyChair_Abstract.pdf` (`easychair_abstract.pdf`): **1 page exact**, no `"Abstract."` prefix, single `Keywords:` label, unbroken single-line URLs, 3 crisp headline numbers (`m6`).

---

## 2. Exact Steps for Antigravity to Finish Deployment, Video & Release

### Step A — Unpack Bundle & Verify Integrity (Local Repo `Archipelago-F2-`)
```bash
unzip -o archipelago_v9_0_rev11_bundle.zip -d /path/to/Archipelago-F2-
cd /path/to/Archipelago-F2-
python3 -c '
import hashlib, json
from pathlib import Path
m = json.loads(Path("REV11_MANIFEST_SHA256.json").read_text())
for rel, info in m["files"].items():
    got = hashlib.sha256(Path(rel).read_bytes()).hexdigest()
    assert got == info["sha256"], f"MISMATCH {rel}"
print(f"REV11_MANIFEST_SHA256.json: {len(m[\"files\"])}/{len(m[\"files\"])} OK")
'
pytest -q
```
Expected: **`133 passed, 0 failed`**, `docs/V9_0_FREEZE_MANIFEST.json` 10/10 unchanged.

### Step B — Update Live Vercel Frontend (`Archipelago` repo: `/` and `/v2`)
1. **Remove the `"Zero Hallucinations"` badge** (`m2`) anywhere on `/` or `/v2` (replace with `"Zero LLM Tokens · CPU-Only"`).
2. **Surface `impact_review_queue` in `/v2` Step 1:** Render edges ordered by `data.impact_review_queue.queue` (with a toggle `"Sort: Counterfactual Impact (v9.0) | Document Order"`), showing each edge's `impact_chip` (e.g., `-2 DB psg (97w)`, `breaks 1 cycle`) and `impact_priority_score` badge, and refreshing the queue from `/api/v2/syllabus/quarantine` response on every 1-click quarantine/reinstate!
3. **Sync live `/v2` stats banner** to match `Rev11` verbatim:
   - `AUBC 0.927 vs. 0.557 FIFO (-69.5% curator effort, N=93 real syllabi, 1.95 ms CPU, 0 LLM tokens)`
   - `Post-freeze unseen 9-university cohort (v9.0): 26/39 (66.7%) strict / 36/39 (92.3%) chronological schedule links (0 lab leakage); 1/2 (50.0%) explicit prereqs (1/14 recall)`
4. **Deploy backend & frontend** (`vercel --prod --yes`) and smoke-test `/api/v2/health` (`"parser_release": "v9.0"`, `"impact_ranker_enabled": true`) plus Reviewer 2's live probes (`"Linear Algebra is a prerequisite for Machine Learning."` -> 1 link; 4-module OS -> 10 links / 11 topics).

### Step C — Record `v6.0` Narrated Demo Video (`M5` + `m2`) & Optional Real `/v2` Screenshot (`m1`)
1. **Remove `"Zero Hallucinations"` badge** from every slide/overlay in the video (`m2`).
2. **Showcase the live `v9.0` Counterfactual Impact-Ranked Queue** (`Raft -> B-Tree` ranked #1 with `-2 DB psg (97w)`, 1-click quarantine cutting `8 -> 6` passages / `384 -> 287` words and snapping `Query Optimization` `#4 -> #3`).
3. **Replace the trivial zero-topic failure case (`M5`)** with a **real non-trivial failure case** from the post-freeze unseen cohort: paste **KAIST EE209** (`() Data Types () Data Types` / `Children's Day` holiday leak) or **Virginia Tech CS 4204** (`Previous Project -> Each Project Is Designed` policy-prose false positive) and demonstrate 1-click quarantine in `Needs Curator Check`.
4. Upload the new video as GitHub Release **`v6.0-sigir2027`** (keep `v5.0-sigir2027` untouched for historical provenance; note `Rev11` links `/releases` so it never 404s, or update to `/releases/tag/v6.0-sigir2027` once published).
5. *(Optional `m1`)* Capture a real high-DPI screenshot of live `/v2` showing the Counterfactual Impact Queue + Proposed Study Order diff for the README / release notes.

### Step D — Commit, Push & Tag `v9.0-sigir2027` (Preserve `v8.2-sigir2027-rev10`!)
```bash
git add -A
git commit -m "v9.0 (Rev11): counterfactual impact-ranked queue, parser upgrades, 9-univ post-freeze audit, and SIGIR 2027 Rev11 paper"
git push origin main
git tag -a v9.0-sigir2027 -m "Archipelago F2 v9.0 (Rev11) for ACM SIGIR 2027 Demo Track (v8.2-sigir2027-rev10 preserved untouched)"
git push origin v9.0-sigir2027
```
Verify `git tag -l` still lists `v8.2-sigir2027-rev10` at commit `981fca60e8e1520acf58b07327040ae2d1cc2905` untouched!
