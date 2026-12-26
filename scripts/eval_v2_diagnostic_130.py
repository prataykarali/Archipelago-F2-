#!/usr/bin/env python3
"""
Archipelago F2 v2 — Live CPU Sufficiency Evaluation (dev-60 fit -> untouched heldout-30 & diagnostic-130).

Zero-leakage control:
  - Fits StandardScaler + L2-regularized LogisticRegression strictly on dev-60 (eval_benchmark_v1.json)
    using the 6 CPU-only features (max_bm25, max_dense, top1_ce, max_tok_cov, non_concept_idf_cov, concept_coverage_score).
  - Freezes weights + policy SHA-256 to data/db/v2_sufficiency_policy_dev60.json.
  - Evaluates untouched on heldout-30 and diagnostic-130 (50 OOD_GAP + 50 HARD_NEI + 30 ANSWERABLE),
    measuring 3-way accuracy, Hard-NEI recall/leakage, OOD-Gap recall, Answerable accuracy,
    exact McNemar's tests vs. v1 CPU and dev-60-fitted baselines, and median/P95 CPU latency (0 LLM tokens).
  - Saves output to results/v2_diagnostic_130_eval.json.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/eval_20261220/scripts"))
sys.path.insert(0, str(ROOT / "scripts"))

from common import build_cpu_engine, clopper_pearson, kn, load_json, mcnemar_exact, sha256_file  # noqa: E402
from eval_diagnostic_100 import cpu_3way_predict, fit_two_threshold_score  # noqa: E402
from src.inference.orchestrator_v2 import ArchipelagoInferenceEngineV2  # noqa: E402
from src.ingestion.pipeline_v2 import ArchipelagoIngestionEngineV2  # noqa: E402
from src.storage.schema import get_active_epoch_id  # noqa: E402

ARCH = ROOT
V1_DB = ARCH / "data/db/archipelago_f2_canonical.sqlite"
V2_DB = ARCH / "data/db/archipelago_f2_v2.sqlite"
DEV_PATH = ARCH / "data/eval_benchmark_v1.json"
HELDOUT_PATH = ARCH / "data/eval_benchmark_heldout_30.json"
DIAG_PATH = ARCH / "data/eval_diagnostic_130.json"
POLICY_OUT = ARCH / "data/db/v2_sufficiency_policy_dev60.json"
OUT_JSON = ARCH / "results/v2_diagnostic_130_eval.json"


def gold_3way_for(q: dict[str, Any]) -> str:
    if "gold_3way" in q:
        return q["gold_3way"]
    if q["split"] == "OOD_GAP":
        return "CORPUS_GAP"
    if q["split"] == "HARD_NEI":
        return "INSUFFICIENT_SUPPORT"
    return "ANSWER"


def summarize_split(rows: list[dict[str, Any]], pred_key: str) -> dict[str, Any]:
    all_ok = [int(r[pred_key] == r["gold_3way"]) for r in rows]
    unans = [r for r in rows if r["split"] in ("OOD_GAP", "HARD_NEI")]
    ood = [r for r in rows if r["split"] == "OOD_GAP"]
    nei = [r for r in rows if r["split"] == "HARD_NEI"]
    ans = [r for r in rows if r["split"] not in ("OOD_GAP", "HARD_NEI")]

    unans_3way = [int(r[pred_key] == r["gold_3way"]) for r in unans]
    unans_bin = [int(r[pred_key] != "ANSWER") for r in unans]
    ood_exact = [int(r[pred_key] == "CORPUS_GAP") for r in ood]
    nei_exact = [int(r[pred_key] == "INSUFFICIENT_SUPPORT") for r in nei]
    nei_leak = [int(r[pred_key] == "ANSWER") for r in nei]
    ans_exact = [int(r[pred_key] == "ANSWER") for r in ans]

    return {
        "all_3way": kn(sum(all_ok), len(all_ok)),
        "unans_reason": kn(sum(unans_3way), len(unans_3way)),
        "unans_binary_abstain": kn(sum(unans_bin), len(unans_bin)),
        "ood_exact": kn(sum(ood_exact), len(ood_exact)),
        "nei_exact": kn(sum(nei_exact), len(nei_exact)),
        "nei_leakage": kn(sum(nei_leak), len(nei_leak)),
        "ans_exact": kn(sum(ans_exact), len(ans_exact)),
        "_all_ok": all_ok,
        "_unans_3way": unans_3way,
        "_nei_exact": nei_exact,
    }


def main() -> None:
    v1_sha = sha256_file(V1_DB)
    v2_sha = sha256_file(V2_DB)
    ho_sha = sha256_file(HELDOUT_PATH)
    diag_sha = sha256_file(DIAG_PATH)
    assert v1_sha == "25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50"
    assert ho_sha == "caae59e294f03227d79a872258597b37497eb4e40a625c026b3ea04ac6496736"
    assert diag_sha == "8202e467a02b0c35302496e7db27a9a2d338582709013cad3a3b414f82199615"

    dev = load_json(DEV_PATH)
    ho = load_json(HELDOUT_PATH)
    diag = load_json(DIAG_PATH)

    import common as common_mod
    common_mod.DB = V1_DB

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / "v1").mkdir(parents=True, exist_ok=True)
        # 1. Build v1 live CPU engine on immutable v1 DB copy
        v1_ing, _v1_bundle, eng_v1 = build_cpu_engine(td_path / "v1")

        # 2. Build v2 live CPU engine on v2 DB copy
        v2_copy = td_path / "archipelago_f2_v2.sqlite"
        shutil.copy2(V2_DB, v2_copy)
        v2_ing = ArchipelagoIngestionEngineV2(v2_copy, td_path / "art_v2", guard_mode="hybrid_cpu")
        eid_v2 = get_active_epoch_id(v2_ing.con)
        assert eid_v2 is not None
        bundle_v2, leak_v2 = v2_ing.build_projection_bundle(eid_v2)
        assert leak_v2 == 0
        eng_v2 = ArchipelagoInferenceEngineV2(v2_ing.con, bundle_v2)

        # 3. Fit v2 L2-regularized logistic verifier STRICTLY on dev-60
        policy_v2 = eng_v2.fit_sufficiency_verifier_on_dev(dev, C=1.0, tau_p_support=0.50)
        POLICY_OUT.write_text(json.dumps(policy_v2, indent=2), encoding="utf-8")

        # 4. Also fit Fair Baselines B1 (2-Tier Score-Thresh) & B2 (3-Class Score Logit) strictly on dev-60 on v2 index
        def extract_b_feats(qtext: str) -> tuple[float, list[float]]:
            out_h = eng_v2.query(qtext, architecture_mode="Hybrid_RRF_Rerank", use_cache=False)
            top1 = float(out_h["results"][0]["score"]) if out_h["results"] else 0.0
            bm = eng_v2._branch_bm25(qtext, top_k=5)
            dn = eng_v2._branch_dense(qtext, top_k=5)
            max_bm = float(bm[0][1]) if bm else 0.0
            max_dn = float(dn[0][1]) if dn else 0.0
            q_toks = set(qtext.lower().split())
            top5_cov = max(
                (len(q_toks & set((r["title"] + " " + r["text"]).lower().split())) / max(1, len(q_toks)) for r in out_h["results"][:5]),
                default=0.0,
            )
            return top1, [top1, max_bm, max_dn, top5_cov]

        dev_scores, dev_X, dev_y3 = [], [], []
        for q in dev:
            t1, fv = extract_b_feats(q["query"])
            dev_scores.append(t1)
            dev_X.append(fv)
            dev_y3.append(gold_3way_for(q))

        tau_gap, tau_abs, dev_bal = fit_two_threshold_score(np.array(dev_scores, dtype=float), dev_y3)
        b_scaler = StandardScaler().fit(np.array(dev_X, dtype=float))
        b_logit3 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(
            b_scaler.transform(np.array(dev_X, dtype=float)), dev_y3
        )

        def eval_dataset(queries: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float]]:
            rows = []
            lat_v2_ms = []
            lat_v1_ms = []
            for q in queries:
                t0 = time.perf_counter()
                out_v2 = eng_v2.query(q["query"], architecture_mode="R-B+G1..G4", use_cache=False)
                lat_v2_ms.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                out_v1 = eng_v1.query(q["query"], architecture_mode="R-B+G1..G4", use_cache=False)
                lat_v1_ms.append((time.perf_counter() - t0) * 1000.0)

                t1, fv = extract_b_feats(q["query"])
                p2t = "CORPUS_GAP" if t1 < tau_gap else ("INSUFFICIENT_SUPPORT" if t1 < tau_abs else "ANSWER")
                plg = str(b_logit3.predict(b_scaler.transform([fv]))[0])

                rows.append({
                    "qid": q["qid"],
                    "split": q["split"],
                    "gold_3way": gold_3way_for(q),
                    "v2_pred": cpu_3way_predict(out_v2),
                    "v1_pred": cpu_3way_predict(out_v1),
                    "two_tier_pred": p2t,
                    "logit3_pred": plg,
                    "v2_p_suff": out_v2["sufficiency"]["p_sufficient"],
                    "v2_nc_idf_cov": out_v2["sufficiency"].get("non_concept_idf_cov"),
                    "v2_tok_cov": out_v2["sufficiency"].get("max_term_coverage"),
                    "v2_cov_class": out_v2["coverage"]["coverage_class"],
                    "v2_concepts": out_v2["query_analysis"]["concept_names"],
                })
            lat = {
                "v2_median_ms": round(float(np.median(lat_v2_ms)), 2),
                "v2_p95_ms": round(float(np.percentile(lat_v2_ms, 95)), 2),
                "v2_mean_ms": round(float(np.mean(lat_v2_ms)), 2),
                "v1_median_ms": round(float(np.median(lat_v1_ms)), 2),
                "v1_p95_ms": round(float(np.percentile(lat_v1_ms, 95)), 2),
                "llm_tokens_used": 0,
            }
            return rows, lat

        ho_rows, ho_lat = eval_dataset(ho)
        diag_rows, diag_lat = eval_dataset(diag)
        v2_ing.close()
        v1_ing.close()

    def build_report(rows: list[dict[str, Any]], lat: dict[str, float]) -> dict[str, Any]:
        sv2 = summarize_split(rows, "v2_pred")
        sv1 = summarize_split(rows, "v1_pred")
        s2t = summarize_split(rows, "two_tier_pred")
        slg = summarize_split(rows, "logit3_pred")
        return {
            "latency": lat,
            "systems": {
                "archipelago_f2_v2_cpu": {k: v for k, v in sv2.items() if not k.startswith("_")},
                "archipelago_f2_v1_cpu": {k: v for k, v in sv1.items() if not k.startswith("_")},
                "two_tier_score_thresh": {k: v for k, v in s2t.items() if not k.startswith("_")},
                "logit3_score_features": {k: v for k, v in slg.items() if not k.startswith("_")},
            },
            "mcnemar_exact": {
                "v2_vs_v1_all_3way": mcnemar_exact(sv2["_all_ok"], sv1["_all_ok"]),
                "v2_vs_v1_unans_reason": mcnemar_exact(sv2["_unans_3way"], sv1["_unans_3way"]),
                "v2_vs_v1_hard_nei_exact": mcnemar_exact(sv2["_nei_exact"], sv1["_nei_exact"]),
                "v2_vs_two_tier_all_3way": mcnemar_exact(sv2["_all_ok"], s2t["_all_ok"]),
                "v2_vs_logit3_all_3way": mcnemar_exact(sv2["_all_ok"], slg["_all_ok"]),
            },
            "per_query": rows,
        }

    out = {
        "v2_db_sha256": v2_sha,
        "v1_db_sha256": v1_sha,
        "heldout_30_sha256": ho_sha,
        "diagnostic_130_sha256": diag_sha,
        "dev60_frozen_policy": policy_v2,
        "dev60_baselines": {"two_tier": {"tau_gap": round(tau_gap, 4), "tau_abs": round(tau_abs, 4), "dev_bal": dev_bal}},
        "heldout_30": build_report(ho_rows, ho_lat),
        "diagnostic_130": build_report(diag_rows, diag_lat),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== DEV-60 FROZEN LOGISTIC VERIFIER POLICY ===")
    print(json.dumps(policy_v2, indent=2))
    for label, rep in [("HELDOUT-30 (UNTOUCHED)", out["heldout_30"]), ("DIAGNOSTIC-130 (UNTOUCHED)", out["diagnostic_130"])]:
        print(f"\n=== {label} | v2 median={rep['latency']['v2_median_ms']} ms, p95={rep['latency']['v2_p95_ms']} ms, llm_tokens=0 ===")
        for sname, s in rep["systems"].items():
            print(
                f"  {sname:24s} | all_3way={s['all_3way']['k']:3d}/{s['all_3way']['n']:3d} ({100*s['all_3way']['rate']:5.1f}%) | "
                f"unans={s['unans_reason']['k']:3d}/{s['unans_reason']['n']:3d} ({100*s['unans_reason']['rate']:5.1f}%) | "
                f"OOD={s['ood_exact']['k']:2d}/{s['ood_exact']['n']:2d} | "
                f"NEI={s['nei_exact']['k']:2d}/{s['nei_exact']['n']:2d} (leak={s['nei_leakage']['k']:2d}) | "
                f"ANS={s['ans_exact']['k']:2d}/{s['ans_exact']['n']:2d}"
            )
        print("  McNemar v2 vs v1 (all_3way):", rep["mcnemar_exact"]["v2_vs_v1_all_3way"])
        print("  McNemar v2 vs v1 (hard_nei):", rep["mcnemar_exact"]["v2_vs_v1_hard_nei_exact"])
        print("  McNemar v2 vs logit3 (all_3way):", rep["mcnemar_exact"]["v2_vs_logit3_all_3way"])


if __name__ == "__main__":
    main()
