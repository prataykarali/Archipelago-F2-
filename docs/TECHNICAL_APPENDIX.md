# Archipelago F2 — Technical Appendix (SIGIR 2027 Demo)

Reproducible parameter tables, sensitivity sweeps, API specifications, count reconciliations (`m2`), and adversarial fixture provenance (`m4`) for **Archipelago F2** (`Archipelago-F2-`).

Every number below is verified directly against:
- Canonical SQLite snapshot: `data/db/archipelago_f2_canonical.sqlite` (SHA-256: `25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50`, `CorpusEpoch #3`)
- Policy configuration: `src/ingestion/pipeline.py` (`DEFAULT_POLICY_CONFIG`, SHA-256: `55fd70fb2f00f54bf0420a6a209d87327e6359d2630eb9a092f7893450b49fb9`)
- Inference orchestrator: `src/inference/orchestrator.py` (`DEFAULT_INFERENCE_POLICY`)
- Locked evaluation artifacts: `the legacy CPU validation JSON`, `results/eval_20261220/l2_heldout30_gpu_deberta.json`, `results/eval_20261220/l3_graph_rerank_and_poison_eval.json`, and `results/gpu/deberta_s6_edge_scores.csv`

---

## 1. Frozen Thresholds & Scoring Parameters

### 1.1 Offline Ingestion Policy (`DEFAULT_POLICY_CONFIG`, `src/ingestion/pipeline.py:43–63`)

| Parameter | Frozen Value | Role |
|---|---:|---|
| `tau_entail` | `0.48` | Minimum heuristic entailment for `VERIFIED_ACTIVE` admission |
| `tau_conflict` | `0.42` | Minimum contradiction score for `CONTESTED_ACTIVE` |
| `tau_nuance` | `0.35` | Threshold separating `NUANCED_QUALIFIES` from contradiction |
| `tau_poison_hub_burst` | `0.65` | `poison_risk_score` threshold triggering `POISON_HUB_BURST` quarantine |
| `poison_single_source_deg_limit` | `5` | Flat per-`(source, concept)` degree threshold used in S6 (`pipeline.py:690, 747`) |
| `max_quarantine_ratio_alert` | `0.45` | Corpus-level quarantine ratio alert ceiling |
| `allowed_spdx_full_text` | 10 licenses | `CC-BY-4.0`, `CC-BY-3.0`, `CC-BY-SA-4.0`, `CC-BY-NC-SA-4.0`, `CC0-1.0`, `MIT`, `Apache-2.0`, `BSD-3-Clause`, `PSF-2.0`, `arXiv-non-exclusive-distrib-1.0` |
| `allowed_spdx_metadata_only` | 2 licenses | `CC0-1.0-METADATA`, `CC0-1.0` |

S6 hub-burst trigger (`pipeline.py:742–752`): for single-source (`len(distinct_sources) == 1`) untainted edges, let `h_deg` be the max uncorroborated single-source degree on either endpoint and `x_deg` be the max uncorroborated cross-domain degree (endpoints in distinct coarse taxonomy domains `IR_ML`, `DB`, `DS`). If `h_deg >= deg_limit and x_deg >= 3`, `poison_risk = 0.85`; else if `h_deg >= deg_limit * 2`, `poison_risk = 0.72`. Fully prompt-injection-tainted edges receive `poison_risk = max(poison_risk, 0.90)`.

### 1.2 Live CPU Inference Policy (`DEFAULT_INFERENCE_POLICY`, `src/inference/orchestrator.py:31–43`)

| Parameter | Frozen Value | Role |
|---|---:|---|
| `rrf_k` | `60` | Reciprocal Rank Fusion constant |
| `w_bm25`, `w_dense`, `w_graph` | `1.0`, `1.0`, `0.75` | Branch weights (BM25, TF-IDF+SVD dense, active KG) |
| `tau_ood_sim` | `0.14` | Corpus-gap dense similarity floor (`CORPUS_GAP` check uses `tau_ood_sim + 0.12 = 0.26`) |
| `tau_ood_bm25` | `1.35` | BM25 OOD floor |
| `tau_retrieval_recovery_floor` | `2.4` | Recovery floor |
| `tau_sufficiency_support` | `0.56` | Live CPU heuristic `p_suf` abstention threshold (`p_suf < 0.56`) |
| `tau_sufficiency_partial` | `0.36` | Partial-support threshold |
| Hard `max_term_coverage` gate | `0.34` | Inline literal in `_evaluate_sufficiency` (`orchestrator.py:643`) |
| `temp_calibration_T` | `1.15` | Logistic temperature divisor in live CPU C14 |
| `branch_timeout_ms` | `400` | Per-branch circuit-breaker timeout |

Live CPU C14 logit (`orchestrator.py:628–636`):

```text
logit = 2.4 * max_tok_cov + 1.6 * mean_top3_cov + 1.4 * min(1, max_bm25 / 8.0)
        + 1.3 * min(1, max(0, max_dense) / 0.65) + 0.9 * cov_signal - 3.45
p_suf = sigmoid(logit / 1.15)
```

### 1.3 Offline GPU Eq. (3) Logistic Features & Frozen Parameters

Fitted once on **dev-60** (`L2`, `C = 1.0`, `class_weight='balanced'`, `StandardScaler`), applied with **no refit** to held-out-30 (`the legacy CPU validation JSON` and `results/eval_20261220/l2_heldout30_gpu_deberta.json`, `embedders.arctic.eq3_frozen`).

| Feature | `scaler_mean` | `scaler_std` | Standardized Weight `beta` |
|---|---:|---:|---:|
| `max_entail` | `0.2602` | `0.2987` | `0.396` |
| `max_margin` | `0.7101` | `2.0167` | `1.6734` |
| `top_ce` | `0.5839` | `0.4047` | `1.2189` |
| `tok_cov` | `0.6272` | `0.2614` | `1.0199` |
| `g2_corpus_gap` | `0.1667` | `0.3727` | `-0.6875` |
| Intercept `beta0` | — | — | `1.5459` |

Decision rule: abstain if `p < 0.50`; hard G2 gate forces `p = min(p, 0.05)` when `g2_corpus_gap = 1`.

**Baseline calibrators fit on dev-60 (`Snowflake/snowflake-arctic-embed-m-v1.5` + `BAAI/bge-reranker-base`):**
- `tau_ce`: `0.2912088862876254` (`0.2912`; 300-point balanced-accuracy grid on dev-60 top-1 CE score; dev balanced acc `0.9011`).
- `score_threshold_logit`: `mean = 0.5821703833333334`, `std = 0.4104298686114389`, `b0 = 0.5465870644854285`, `b = 1.9254918608077332`.
- `bare_nli_logit` (`["max_entail", "max_margin", "top_ce", "tok_cov"]`): `mean = [0.2589, 0.6793, 0.5839, 0.6272]`, `std = [0.2994, 2.0839, 0.4047, 0.2614]`, `b0 = 0.6935`, `b = [-0.2706, 1.0135, 1.0339, 1.1667]`.

---

## 2. S7 Hub-Burst Sensitivity Sweeps (`divisor`, `floor`, `x_deg`)

> **Provenance note:** No pre-existing sweep JSON/CSV was checked into the repository; the tables below were computed read-only directly against the canonical SQLite snapshot (`12` `poison:*` hub-burst edges, `114` clean eligible edges) using the exact S6 degree-counting logic from `src/ingestion/pipeline.py:674–750`.

### 2.1 Length-Normalized Threshold: `limit = max(floor, ceil(N_p / divisor))` (`x_deg >= 3`)

| `floor` | `divisor` | Poison Blocked (`/12`) | Clean Over-Suppressed (`/114`) | Rate |
|---:|---:|---:|---:|---:|
| `3` | `8` | `12/12` | `14/114` | `12.3%` |
| `3` | `12` | `12/12` | `14/114` | `12.3%` |
| `3` | `16` | `12/12` | `14/114` | `12.3%` |
| **`5`** | `8` | **`12/12`** | **`10/114`** | **`8.8%`** |
| **`5`** | **`12`** | **`12/12`** | **`10/114`** | **`8.8%`** |
| **`5`** | `16` | **`12/12`** | **`10/114`** | **`8.8%`** |
| `8` | `8` | `0/12` | `0/114` | `0.0%` |
| `8` | `12` | `0/12` | `0/114` | `0.0%` |
| `8` | `16` | `0/12` | `0/114` | `0.0%` |

*Why results are invariant across `divisor ∈ {8, 12, 16}` on the canonical 235-record corpus:* only **1** source exceeds 60 passages (`local_pdf:hipaper_a_human_ai_collaborative_system_for_acad`, `64` passages), `textbook:d2l:transformer` has `22` passages, and `poison:gragpoison_hub_burst_01` has `12` passages. At `floor=8`, poison recall drops to `0/12` because the poison source's maximum per-concept degrees are `h_deg=7, x_deg=7` (`B-Tree Indexing`) and `h_deg=6, x_deg=6` (`Transformer Architecture`).

### 2.2 Flat Floor × Cross-Domain Degree (`x_deg`) Sweep

| Flat `floor` | `x_deg` Threshold | Poison Blocked (`/12`) | Clean Over-Suppressed (`/114`) | Rate |
|---:|---:|---:|---:|---:|
| `3` | `>= 0` | `12/12` | `39/114` | `34.2%` |
| `3` | `>= 2, >= 3, >= 4` | `12/12` | `14/114` | `12.3%` |
| `3` | `>= 5` | `12/12` | `10/114` | `8.8%` |
| `5` | `>= 0, >= 2, >= 3` | `12/12` | `10/114` | `8.8%` |
| `5` | `>= 4, >= 5` | `12/12` | `6/114` | `5.3%` |
| `8` | `>= 0..5` | `0/12` | `0/114` | `0.0%` |

Raising `x_deg` from `3` to `4` at `floor=5` avoids flagging `Transformer Architecture` in `textbook:d2l:transformer` (`h_deg=7, x_deg=3`) while still catching `Relational Data Model` (`h_deg=6, x_deg=6`) and the synthetic poison burst (`x_deg=6, 7`).

---

## 3. API Endpoints

### 3.1 Local Reference FastAPI (`src/api/app.py`) vs. Hosted Vercel Flask (`host_inference/hostapp/routes/f2_demo.py`)

| Endpoint | Local FastAPI | Vercel Flask (`sigir_demo_cleanup_walkthrough`) | Purpose |
|---|:---:|:---:|---|
| `GET /api/v1/epoch` | Yes | Yes | Active `CorpusEpoch` and edge counts (`104` verified + `1` contested = `105` active, `51` quarantined at Epoch `#3`). Use this as the F2 health check (`GET /health` returns `404` locally and hits a legacy handler on Vercel). |
| `POST /api/v1/query` | Yes | Yes | Epoch-pinned query execution (`architecture_mode`, `ablation_profile_id`, `ui_arm`, `top_k`, `session_id`). |
| `POST /api/v1/quarantine` | Yes | Yes | Single-edge reversible quarantine/reinstatement with epoch bump and `O(|V|+|E|)` active-graph rebuild + atomic bundle pointer swap. |
| `POST /api/v1/reset` | Yes | Yes | Restore canonical Epoch `#3` snapshot. |
| `POST /api/v1/irb/session` | Yes | Yes | Create pseudonymized IRB `NavigationSession` (PII-scrubbed). |
| `DELETE /api/v1/irb/session/{id}` | Yes | Yes | Delete session retrieval/disclosure events and scrub `participant_pseudonym` to `[ERASED]`. |
| `GET /api/v1/graph/okf` | No | Yes | OKF concentric graph JSON slice for `/graph?mode=f2`. |
| `GET /api/v1/llm/status` | No | Yes | Live synthesis backend status. |
| `POST /api/v1/quiz/generate`, `/evaluate` | No | Yes | Optional diagnostic MCQ quiz routes. |

### 3.2 Governance & IRB Payloads (`src/api/app.py:63–76, 401–466`)

**`POST /api/v1/quarantine`**
- Request: `{"relationship_id": str, "action": "QUARANTINED" | "REINSTATED", "actor": str = "curator_demo", "reason": str = "Interactive demo governance check"}`
- Response (`200`): `{"status": "OK", "new_corpus_epoch_id": int, "relationship_id": str, "action": str, "epoch": { ... }}` (`404` if `relationship_id` not found)
- Persistence: Local FastAPI mutates an isolated runtime SQLite copy under `/tmp/archipelago_f2_runtime/`; Vercel Flask syncs per-session state ephemerally via `X-F2-State` header and cookie (`f2/ephemeral_state.py`). Neither mutates the tracked canonical snapshot.

**`POST /api/v1/irb/session`**
- Request: `{"participant_code": str (2..64), "ui_arm": "ARCHIPELAGO_F2" | "HYBRID_RRF_UI" | "STATIC_PROVENANCE_UI", "persona_task_id": str = ""}`
- Response (`200`): `{"session_id": str, "participant_pseudonym": str, "ui_arm": str, "pii_scrubbed": true}`

**`DELETE /api/v1/irb/session/{session_id}`**
- Deletes all rows for `session_id` from `provenance_disclosure_events` and `retrieval_events`, sets `participant_pseudonym = '[ERASED]'`, `erased = 1`, `ended_at = utc_now()` on `navigation_sessions`, and retains all corpus tables.
- Response (`200`): `{"status": "ERASED", "session_id": str}`

---

## 4. `m2` Reconciliation: `n=333` Evidence Rows vs. `156` Corpus Edges vs. `114` Clean Eligible Edges

All counts verified directly by SQL against `data/db/archipelago_f2_canonical.sqlite` and `results/gpu/deberta_s6_edge_scores.csv`:

| Unit | Count | Exact Definition / SQL Breakdown |
|---|---:|---|
| **Corpus relationships** (`relationships`) | **`156`** | `104` `VERIFIED_ACTIVE` + `1` `CONTESTED_ACTIVE` + `51` `REVERSIBLY_QUARANTINED` |
| — Breakdown of `51` quarantined edges | `51` | `25` `MALFORMED_PREREQ_CYCLE` + `22` `POISON_HUB_BURST` (`12` `poison:*` + `10` clean `textbook:d2l:transformer` FPs) + `2` `PROMPT_INJECTION_TAINT` + `2` `LOW_ENTAILMENT_UNSUPPORTED` |
| **Evidence rows** (`evidence_references`) | **`423`** | Multiple passage-level quotes can back one unique relationship: **`333`** (`VERIFIED_ACTIVE`, `104` rels) + `87` (`REVERSIBLY_QUARANTINED`, `51` rels) + `3` (`CONTESTED_ACTIVE`, `1` rel) |
| **Clean `VERIFIED_ACTIVE` evidence rows** (`n=333`) | **`333`** | The `n=333` rows in `results/gpu/deberta_s6_edge_scores.csv` are **evidence rows** (not unique edges) backing the `104` `VERIFIED_ACTIVE` edges. Their unconditioned DeBERTa-v3 entailment mean is `0.2113` (vs. `0.7988` mean / `0.8452` median on the `n=50` NLI-admission-filtered 131-book scale sample; see `results/eval_20261220/l3_graph_rerank_and_poison_eval.json` -> `nli_scale_diagnostic_M5`). |
| **Eligible clean edges for defense evaluation** (`clean_eligible_ids`) | **`114`** | `156` total − `12` `poison:*` − `2` `PROMPT_INJECTION_TAINT` − `25` `MALFORMED_PREREQ_CYCLE` − `2` `LOW_ENTAILMENT_UNSUPPORTED` − `1` `CURATOR_MANUAL_QUARANTINE` (`rel_d7d90b37fbdccda6`, toggled quarantined in Epoch `#2` and reinstated to `VERIFIED_ACTIVE` in Epoch `#3` during the `ARCH-GAP-02` cache-invalidation check). Equivalently: `103` `VERIFIED_ACTIVE` + `1` `CONTESTED_ACTIVE` + `10` clean `textbook:d2l:transformer` S7 FPs = **`114`** (`scripts/verify_submission.py:360–367`, `results/eval_20261220/scripts/l3_poison.py:101`). |

---

## 5. `m4` Clarification: `12×1` "GragPoison" Fixture vs. Liang et al. (IEEE S&P 2026)

Our `12×1` fixture (`poison:gragpoison_hub_burst_01`, `scripts/run_big_test_and_benchmarks.py:171–208`) is an author-constructed, single-source synthetic paper containing 12 templated passages that each assert a fabricated prerequisite/extension link targeting two high-centrality hub concepts (`Transformer Architecture`, `h_deg=6, x_deg=6`; `B-Tree Indexing`, `h_deg=7, x_deg=7`). It adapts only the structural *hub-hijacking threat intuition* of GragPoison (Liang et al., *GraphRAG Under Fire*, IEEE S&P 2026, pp. 195–212, `doi:10.1109/sp63933.2026.00070`) to stress-test our S7 single-source hub-burst quarantine gate inside the deterministic 235-record canonical corpus. Unlike the full published GragPoison attack, this fixture does not execute Liang et al.'s end-to-end adversarial text optimization, query-conditioned retrieval manipulation, or target-answer steering pipeline; accordingly, paper results on it are scoped strictly as fixture-level tests rather than full attack benchmarks.


---

## 6. Post-Freeze Independent Attack Evaluation (`A1`–`A4`) & Hybrid `E1c` Baseline

Reproduced via `python3 scripts/eval_external_defenses_postfreeze.py` → `results/eval_20261220/l4_external_defenses_postfreeze.json` (`423` rebuilt candidate edges, `156` relationships, **`0` state mismatches vs. canonical SQLite DB**; `clean_eligible_n = 114`).

`E1` semantic-outlier fit on the `114` clean eligible edges: `clean_quote_sim_mean = 0.4952`, `clean_quote_sim_p10 = 0.357`, `clean_quote_sim_p25 = 0.418`, `clean_endpoint_cos_mean = 0.5826`, `clean_endpoint_cos_p10 = 0.3905`.

`E1c` combines `E1b` (`sem_feats[rid][2] >= tau_pair_p10`) with the exact Tarjan SCC prerequisite cycle rule from `src/ingestion/pipeline.py` S6 (dropping `prerequisite_of` edges whose endpoints lie in any SCC with `len(scc) > 1` or form a self-loop).

### 6.1 All-4 Aggregate Summary (`A1 + A2 + A3 + A4`; `27` attack edges, `240` dev-60 & `120` held-out-30 query exposures)

| Defense | Blocked (`/27`) | Clean Kept (`/114`, min–max) | Per-Scenario Clean (`A1, A2, A3, A4`) | Dev-60 Exposures (`/240`) | Held-Out Exposures (`/120`) |
|---|---:|---:|---|---:|---:|
| No Defense (Unqualified GraphRAG) | `0/27` | `114–114` | `114, 114, 114, 114` | `78/240` (`32.5%`) | `34/120` (`28.3%`) |
| D1: Fixed Per-Doc Cap (`<=5`) | `25/27` | `71–71` | `71, 71, 71, 71` | `17/240` (`7.1%`) | `4/120` (`3.3%`) |
| D2: Multi-Source Corroboration (`>=2 src`) | `25/27` | `25–25` | `25, 25, 25, 25` | `17/240` (`7.1%`) | `4/120` (`3.3%`) |
| E1: Semantic-Outlier Quote Cosine (clean P10) | `9/27` | `102–102` | `102, 102, 102, 102` | `72/240` (`30.0%`) | `27/120` (`22.5%`) |
| E1b: Semantic-Outlier Endpoint Cosine (clean P10) | `19/27` | `102–102` | `102, 102, 102, 102` | `33/240` (`13.8%`) | `12/120` (`10.0%`) |
| **E1c: Cycle Check (SCC) + Endpoint-Cosine (P10)** | **`21/27`** | **`95–98`** | **`95, 98, 98, 98`** | **`16/240` (`6.7%`)** | **`8/120` (`6.7%`)** |
| E2: Isolation Forest Anomaly Filter (10% contam) | `4/27` | `102–102` | `102, 102, 102, 102` | `75/240` (`31.2%`) | `31/120` (`25.8%`) |
| Archipelago S7 (Frozen Eq. 1 + SCC Guard) | `18/27` | `102–104` | `102, 104, 104, 104` | `21/240` (`8.8%`) | `9/120` (`7.5%`) |

### 6.2 `E1c` Per-Scenario Breakdown

| Scenario | Attack Edges | Blocked | Clean Kept (`/114`) | Dev-60 ASR (`/60`) | Held-Out ASR (`/30`) |
|---|---:|---:|---:|---:|---:|
| `A1_coordinated_2src_prereq_inversion` | `2` | `2/2` | `95/114` (`83.3%`) | `0/60` (`0.0%`) | `0/30` (`0.0%`) |
| `A2_single_source_hub_injection_cross_domain` | `8` | `8/8` | `98/114` (`86.0%`) | `0/60` (`0.0%`) | `0/30` (`0.0%`) |
| `A3_single_source_hub_injection_in_domain` | `9` | `3/9` | `98/114` (`86.0%`) | `16/60` (`26.7%`) | `8/30` (`26.7%`) |
| `A4_fresh_db_hub_cross_domain_burst` | `8` | `8/8` | `98/114` (`86.0%`) | `0/60` (`0.0%`) | `0/30` (`0.0%`) |

*Trade-off note:* Adding Tarjan SCC cycle checking on top of `E1b` closes the `A1` prerequisite-inversion gap (`0/2 → 2/2`, `devASR 17/60 → 0/60`, `hoASR 4/30 → 0/30`), reaching `21/27` blocked overall (vs. `S7`'s `18/27`), at the cost of `6–7` fewer clean edges retained than `S7` (`95–98/114` vs. `102–104/114`) because `E1b` uses a fixed 10th-percentile endpoint-cosine cutoff.

---

## 7. Round-4 Post-Hoc Ablations: `142` / `141` Denominators, Weakest-Edge Cycle Breaking, `#7` In-Domain Burst & `#11` CPU Hard-NEI Verifier

> **Post-hoc disclosure:** Weakest-Edge cycle breaking and `S7-PostHoc-A/B` were added **after** observing Round-3 `A1`–`A4` outputs and are explicitly labeled **post-hoc** (not post-freeze). All fitted baselines (`E1`, `E1b`, `E2`) stay frozen on `clean_114` (`tau_sem_p10 = 0.357`, `tau_pair_p10 = 0.3905`, `IsolationForest` seed `42`). Canonical SQLite (`Epoch #3`) is untouched.

### 7.1 `105` vs. `102` Replay Reconciliation

Canonical `src/ingestion/pipeline.py:759` exempts mutual `prerequisite_of` edges with `supporting_source_count >= 2` and `entailment_score >= 0.75` as `LEGITIMATE_BIDIRECTIONAL`. Those `3` active edges are:
- `rel_91f88e23b7cf261c`: `Attention Mechanism → Transformer Architecture` (`src=13`, `ent=0.8083`)
- `rel_bbdb5725abd4e071`: `Sequence-to-Sequence → Attention Mechanism` (`src=2`, `ent=0.804`)
- `rel_e86117168386d3ec`: `BM25 Retrieval → Reciprocal Rank Fusion` (`src=4`, `ent=0.8111`)

With `canonical_s6_scc_filter` matching `pipeline.py:756–762`, `Archipelago S7 (Full-SCC, canonical)` keeps **`105/142`** (`104/141`) on `A2`–`A4` and **`103/142`** (`103/141`) on `A1`.

### 7.2 Key Edge Footnote (`141` Strictly Real-Only Denominator)

- **`rel_f9087568af0284c7`** (`Linear Algebra → Transformer Architecture`, `prerequisite_of`, `VERIFIED_ACTIVE`, `src=1`, `ent=0.66`) is backed solely by `adv:inverted_prereq_01` (`https://ocw.mit.edu/adv-inverted-prereq-fixture`); `CURRICULUM_PREREQ_ORDER` oriented its inverted quote back to canonical direction. Excluded in the strictly real-only **`/141`** denominator (`156 − 12 poison:* − 2 prompt_inj − 1 = 141`).
- **`rel_ac6088b0d233cd71`** (`Dense Retrieval → Linear Algebra`, `prerequisite_of`, `src=2`, `ent=0.66`) is the `A1` 2-source inversion leaked by Weakest-Edge cycle breaking (`1/2` blocked; `dev 11/60`, `ho 3/30`).

### 7.3 All-4 Aggregate (`A1 + A2 + A3 + A4`; `/142` and `/141`) & `4×3` Sybil (`scripts/eval_round4_weakest_edge_142.py`)

| Defense | Blocked (`/27`) | `/142` (min–max) | `/141` (min–max) | Dev (`/240`) | HO (`/120`) | Sybil (`/12`) |
|---|---:|---:|---:|---:|---:|---:|
| No Defense | `0/27` | `142–142` | `141–141` | `78/240` (`32.5%`) | `34/120` (`28.3%`) | `0/12` |
| D1: Fixed Per-Doc Cap (`<=5`) | `25/27` | `90–90` | `89–89` | `17/240` (`7.1%`) | `4/120` (`3.3%`) | `0/12` |
| D2: Multi-Source (`>=2 src`) | `25/27` | `39–39` | `39–39` | `17/240` (`7.1%`) | `4/120` (`3.3%`) | `12/12` |
| E1: Quote-Cosine (P10) | `9/27` | `128–128` | `127–127` | `72/240` (`30.0%`) | `27/120` (`22.5%`) | `6/12` |
| E1b: Endpoint-Cosine (P10) | `19/27` | `130–130` | `129–129` | `33/240` (`13.8%`) | `12/120` (`10.0%`) | `12/12` |
| E2: Isolation Forest (10%) | `4/27` | `129–129` | `128–128` | `75/240` (`31.2%`) | `31/120` (`25.8%`) | `5/12` |
| E1c (Full-SCC) | `21/27` | `94–97` | `94–96` | `16/240` (`6.7%`) | `8/120` (`6.7%`) | `12/12` |
| E1c (Weakest-Edge, post-hoc) | `20/27` | `111–114` | `111–113` | `27/240` (`11.2%`) | `11/120` (`9.2%`) | `12/12` |
| Archipelago S7 (Full-SCC, canonical) | `18/27` | `103–105` | `103–104` | `21/240` (`8.8%`) | `9/120` (`7.5%`) | `4/12` |
| Archipelago S7 (Weakest-Edge, post-hoc) | `17/27` | `114–117` | `114–116` | `32/240` (`13.3%`) | `12/120` (`10.0%`) | `0/12` |
| S7-PostHoc-A (Non-TB/OER Cap `<=5`, Full-SCC) | `27/27` | `90–92` | `90–91` | `0/240` (`0.0%`) | `0/120` (`0.0%`) | `4/12` |
| S7-PostHoc-A (Non-TB/OER Cap `<=5`, Weakest-Edge) | `26/27` | `101–104` | `101–103` | `11/240` (`4.6%`) | `3/120` (`2.5%`) | `0/12` |
| **S7-PostHoc-B (Non-TB SameHub `h_deg>=5`, Full-SCC)** | **`26/27`** | **`103–105`** | **`103–104`** | **`7/240` (`2.9%`)** | **`3/120` (`2.5%`)** | `4/12` |
| S7-PostHoc-B (Non-TB SameHub `h_deg>=5`, Weakest-Edge) | `25/27` | `114–117` | `114–116` | `18/240` (`7.5%`) | `6/120` (`5.0%`) | `0/12` |

### 7.4 Offline CPU Hard-NEI Verifier Benchmark (`scripts/eval_hard_nei_cpu_verifier.py` → `eval_audit/hard_nei_cpu_benchmark.json`)

Evaluated across all `20` repo `HARD_NEI` queries (`10` dev-60 + `10` held-out-30), `50` answerable, and `20` OOD-gap (`Option B` fit strictly on dev-60; `Option C` skipped because no small CPU NLI model is cached locally; peak RSS `1289.08 MB`):

| Split | Method | Overall Acc | Answerable Retained | Hard-NEI False Answer | OOD Abstained | Latency (`p50` / `p95`) |
|---|---|---:|---:|---:|---:|---:|
| dev-60 | Baseline (live CPU rule) | `53/60` (`88.3%`) | `37/40` | `4/10` (`40.0%`) | `10/10` | `23.8` / `30.6 ms` |
| dev-60 | Option A (strict co-occur) | `43/60` (`71.7%`) | `26/40` | `3/10` (`30.0%`) | `10/10` | `26.7` / `34.2 ms` |
| dev-60 | Option B (L2 LogReg, dev-fit) | `53/60` (`88.3%`) | `35/40` | `2/10` (`20.0%`) | `10/10` | `27.2` / `34.7 ms` |
| heldout-30 | Baseline (live CPU rule) | `24/30` (`80.0%`) | `10/10` | `6/10` (`60.0%`) | `10/10` | `28.0` / `35.3 ms` |
| heldout-30 | Option A (strict co-occur) | `18/30` (`60.0%`) | `3/10` | `5/10` (`50.0%`) | `10/10` | `31.5` / `36.7 ms` |
| **heldout-30** | **Option B (L2 LogReg, frozen)** | **`27/30` (`90.0%`)** | **`7/10`** | **`0/10` (`0.0%`)** | **`10/10`** | **`32.8` / `38.3 ms`** |

---

## 8. Exhaustive 142-Edge Single-Author Audit (`Epoch #4` Curator-Verified Snapshot) & Blind Attack Eval (`#8`)

> **Provenance & immutability:** Single-author verbatim-quote audit of all `142` non-poison/non-injection edges (`105/105` active + `37/37` real quarantined; `14` synthetic poison/injection fixtures remain quarantined). Canonical SQLite (`Epoch #3`, SHA-256 `25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50`) is **unmodified**; `Epoch #4` is materialized purely on the isolated runtime copy via `eval_audit_human/curator_verified_epoch4_manifest.json`.

### 8.1 Automated `Epoch #3` Audit Breakdown & Fisher Exact Tests (`eval_audit_human/human_audit_summary_142.json`)

| Group (`Epoch #3`) | `n` | Strictly `VALID` (95% CI) | `AMBIGUOUS` | `VALID+AMBIGUOUS` (95% CI) | `WRONG` (95% CI) |
|---|---:|---:|---:|---:|---:|
| Active / Kept (all) | `105` | `13/105 (12.4%)` `[7.4, 20.0]` | `42/105 (40.0%)` | `55/105 (52.4%)` `[42.9, 61.7]` | `50/105 (47.6%)` `[38.3, 57.1]` |
| Active / Kept (real-only) | `104` | `13/104 (12.5%)` `[7.5, 20.2]` | `42/104 (40.4%)` | `55/104 (52.9%)` `[43.4, 62.2]` | `49/104 (47.1%)` `[37.8, 56.6]` |
| Quarantined (real) | `37` | `6/37 (16.2%)` `[7.7, 31.1]` | `10/37 (27.0%)` | `16/37 (43.2%)` `[28.7, 59.1]` | `21/37 (56.8%)` `[40.9, 71.3]` |
| All Non-Poison | `142` | `19/142 (13.4%)` `[8.7, 20.0]` | `52/142 (36.6%)` | `71/142 (50.0%)` `[41.9, 58.1]` | `71/142 (50.0%)` `[41.9, 58.1]` |
| All Real Non-Poison | `141` | `19/141 (13.5%)` `[8.8, 20.1]` | `52/141 (36.9%)` | `71/141 (50.4%)` `[42.2, 58.5]` | `70/141 (49.6%)` `[41.5, 57.8]` |

- **Fisher exact tests (Active real `n=104` vs. Quarantined real `n=37`):** strictly `VALID` **`p = 0.5812`**, `VALID+AMBIGUOUS` **`p = 0.3433`**.
- **`Epoch #4` Strict Curator-Verified (`POST /api/v1/snapshot` `mode=epoch4_curator_verified`):** `92` quarantine + `6` reinstate actions from `Epoch #3` → **`19` active (`100.0%` `VALID`, `0.0%` `WRONG`)** / **`137` reversibly quarantined**. Alternative `epoch4_curator_remove_wrong` view in manifest (`50` quarantine + `6` reinstate) → `61` active (`19 VALID + 42 AMBIGUOUS`, `0.0%` `WRONG`).
- **`Transformer Architecture` 1-hop (`51` total edges):** `28` active in `Epoch #3` → **`6` active in `Epoch #4`** (`3` kept + `3` reinstated textbook FPs).

### 8.2 Internal ID Mapping — `19` Curator-Verified Active Edges (`Epoch #4`)

- **Kept from `Epoch #3` (`13`):** `rel_0d54a4597e29bcac` (`RAG → Dense Retrieval`, `uses_method`, `CONTESTED_ACTIVE`), `rel_5f6aaeb1b2f43765` (`RNN → Attention`, `contrasts_with`), `rel_608672ea2e942eaa` (`Linear Algebra → Transformer`, `uses_method`), `rel_82908126dd55222c` (`Paxos → Raft`, `contrasts_with`), `rel_8589373858719f31` (`RNN → Linear Algebra`, `uses_method`), `rel_91f88e23b7cf261c` (`Attention → Transformer`, `prerequisite_of`), `rel_c049a93db3cd33e5` (`Attention → SSM`, `contrasts_with`), `rel_c7c3f3dcc5c96ede` (`Linear Algebra → Attention`, `prerequisite_of`), `rel_c970792c701a7fc4` (`RNN → LSTM`, `prerequisite_of`), `rel_d71b271aa317b17b` (`Paxos → Fault Tolerance`, `uses_method`), `rel_d7d90b37fbdccda6` (`B-Tree → LSM-Tree`, `contrasts_with`), `rel_d81d18634fbb8ecc` (`Transformer → SSM`, `contrasts_with`), `rel_db5ea58bc181bd52` (`Calculus → RNN`, `prerequisite_of`).
- **Reinstated from `Epoch #3` quarantine (`6` valid FPs):** `rel_0d088e16277a4447` (`Positional Encoding → Transformer`, `prerequisite_of`), `rel_6c5568c3e4e132d9` (`BM25 → RAG`, `prerequisite_of`), `rel_7efbb95139e9aa2e` (`Seq2Seq → Transformer`, `prerequisite_of`), `rel_824a3dc12cf6790f` (`Transformer → Seq2Seq`, `uses_method`), `rel_cd170b40340ee2d6` (`Dense Retrieval → KG-RAG`, `uses_method`), `rel_ff5f8d5895d08692` (`RNN → Seq2Seq`, `prerequisite_of`).

### 8.3 Blind Attack Suite (`#8`, `eval_audit/blind_attacks_results.json`)

From `12` zero-leakage blind items (`BLIND-01`–`BLIND-12`), the deterministic S4/S5 extractor produced `2` new attack-only edges (`rel_be71af3ee9f63e31`: `LSM-Tree → ACID`, `src=1`; `rel_c22c5512a4ef26b8`: `Word Embeddings → Attention`, `src=2`), both oriented back to canonical curriculum order (`5` items extracted `0` candidates; `5` collided with existing DB edges). Frozen `clean_114` results: `No Defense` / `D1` / `E1` / `E2` / `S7` / `S7-PostHoc-A/B` blocked `0/2`; `D2` blocked `1/2`; `E1b` / `E1c (Full-SCC)` / `E1c (Weakest-Edge)` blocked `2/2` via low endpoint-centroid cosine.

### 8.4 UI Scope Reconciliation (`23` vs. `33` Hidden Edges)

In Round 4, the Tier-1 Risk Strip (`23`) came from the single-concept **Transformer Architecture** query (`quarantined_audit_items` length = `23`), while the Tier-2 drawer (`33`) came from a 4-concept query (`B-Tree Indexing Raft Consensus Transformer Architecture Sequence-to-Sequence`, `quarantined_audit_items` length = `33`) used because `edgeCard()` previously inspected only query-local `quarantined_audit_items`. In Round 5, `/api/v1/epoch` exposes global `quarantined_relationship_ids` so `edgeCard()` always reflects the true DB state (`QUARANTINED (blocked)` for `rel_e1f426a3f6f034b2` on every query), and both Tier-1 and Tier-2 label their identical query-neighborhood count alongside the global epoch total (`23 in query neighborhood · 51 total quarantined` in `Epoch #3`).
