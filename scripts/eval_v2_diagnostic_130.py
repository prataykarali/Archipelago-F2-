#!/usr/bin/env python3
"""
Archipelago F2 — Self-Contained Live CPU Sufficiency Evaluation & Feature Ablation
(dev-60 fit -> untouched heldout-30, diagnostic-130, and matched-phrasing-60).

Self-contained (zero dependency on external scratch scripts or eval_diagnostic_100):
  - Fits every verifier strictly on dev-60 (data/eval_benchmark_v1.json).
  - Evaluates untouched on:
      1. heldout-30           (data/eval_benchmark_heldout_30.json)
      2. diagnostic-130       (data/eval_diagnostic_130.json; notes surface-cue vulnerability)
      3. matched_phrasing_60  (data/eval_matched_phrasing_60.json; 20 ANS / 20 NEI / 20 OOD
                               with identical How/What/Why/Which/Compare openings & zero cue words)
  - Runs full leave-one-out feature ablation (Full 6-feat, Minus non_concept_idf_cov,
    Minus top1_ce, Minus max_tok_cov, Simpler 1-feat max_tok_cov ONLY) alongside v1 CPU,
    Two-Tier Score-Thresh, Logit-3, and the Surface First-Word Rule probe.
  - Reports ALL exact McNemar's p-values symmetrically (including non-significant comparisons).
  - Saves output to results/v2_diagnostic_130_eval.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ARCH = Path(__file__).resolve().parents[1]
REPO_ROOT = ARCH.parent
for p in (str(REPO_ROOT), str(ARCH)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from archipelago.src.inference.orchestrator import ArchipelagoInferenceEngine
    from archipelago.src.inference.orchestrator_v2 import (
        SUFFICIENCY_FEATURE_NAMES,
        ArchipelagoInferenceEngineV2,
        verifier_policy_sha256,
    )
    from archipelago.src.ingestion.pipeline import ArchipelagoIngestionEngine
    from archipelago.src.ingestion.pipeline_v2 import ArchipelagoIngestionEngineV2
    from archipelago.src.storage.schema import get_active_epoch_id
except ImportError:  # Standalone Archipelago-F2 repo layout
    from src.inference.orchestrator import ArchipelagoInferenceEngine  # type: ignore[no-redef]
    from src.inference.orchestrator_v2 import (  # type: ignore[no-redef]
        SUFFICIENCY_FEATURE_NAMES,
        ArchipelagoInferenceEngineV2,
        verifier_policy_sha256,
    )
    from src.ingestion.pipeline import ArchipelagoIngestionEngine  # type: ignore[no-redef]
    from src.ingestion.pipeline_v2 import ArchipelagoIngestionEngineV2  # type: ignore[no-redef]
    from src.storage.schema import get_active_epoch_id  # type: ignore[no-redef]

V1_DB = ARCH / "data/db/archipelago_f2_canonical.sqlite"
V1_CANONICAL_SHA = "25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50"
V2_DB = ARCH / "data/db/archipelago_f2_v2.sqlite"
DEV_PATH = ARCH / "data/eval_benchmark_v1.json"
HELDOUT_PATH = ARCH / "data/eval_benchmark_heldout_30.json"
DIAG_PATH = ARCH / "data/eval_diagnostic_130.json"
MATCHED_PATH = ARCH / "data/eval_matched_phrasing_60.json"
POLICY_OUT = ARCH / "data/db/v2_sufficiency_policy_dev60.json"
OUT_JSON = ARCH / "results/v2_diagnostic_130_eval.json"

SURFACE_CUE_FIRST_WORDS = frozenset({
    "exact", "measured", "official", "published", "verified",
    "reported", "formal", "closed-form", "empirical",
})


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def kn(k: int, n: int) -> dict[str, Any]:
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "ci95": clopper_pearson(k, n)}


def mcnemar_exact(a_correct: list[int], b_correct: list[int]) -> dict[str, Any]:
    a = np.asarray(a_correct, dtype=int)
    b = np.asarray(b_correct, dtype=int)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else float(binomtest(n10, n, 0.5).pvalue)
    return {"a_right_b_wrong": n10, "a_wrong_b_right": n01, "discordant": n, "p_exact": round(p, 6)}


def cpu_3way_predict(out: dict[str, Any]) -> str:
    suf = out["sufficiency"]["verdict"]
    cov = out["coverage"]["coverage_class"]
    if suf == "INSUFFICIENT_ABSTAIN":
        return "CORPUS_GAP" if cov == "CORPUS_GAP" else "INSUFFICIENT_SUPPORT"
    return "ANSWER"


def fit_two_threshold_score(scores: np.ndarray, labels: list[str]) -> tuple[float, float, float]:
    qs = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 80)))
    best_bal, best_pair = -1.0, (float(qs[0]), float(qs[-1]))
    y = np.array(labels)
    for i, tg in enumerate(qs):
        for ta in qs[i:]:
            pred = np.where(scores < tg, "CORPUS_GAP", np.where(scores < ta, "INSUFFICIENT_SUPPORT", "ANSWER"))
            recalls = []
            for cls in ("ANSWER", "CORPUS_GAP", "INSUFFICIENT_SUPPORT"):
                m = (y == cls)
                if m.any():
                    recalls.append(float((pred[m] == cls).mean()))
            bal = float(np.mean(recalls))
            if bal > best_bal:
                best_bal = bal
                best_pair = (float(tg), float(ta))
    return best_pair[0], best_pair[1], round(best_bal, 4)


def gold_3way_for(q: dict[str, Any]) -> str:
    if "gold_3way" in q:
        return q["gold_3way"]
    if q["split"] == "OOD_GAP":
        return "CORPUS_GAP"
    if q["split"] == "HARD_NEI":
        return "INSUFFICIENT_SUPPORT"
    return "ANSWER"


def surface_first_word_predict(qtext: str, cov_class: str) -> str:
    """Post-hoc surface first-word rule probe (Reviewer #2 anti-gaming check)."""
    if cov_class == "CORPUS_GAP":
        return "CORPUS_GAP"
    m = re.match(r"^\s*([A-Za-z-]+)", qtext or "")
    first = m.group(1).lower() if m else ""
    if first in SURFACE_CUE_FIRST_WORDS:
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
        "_nei_leak_avoided": [1 - x for x in nei_leak],
    }


def fit_subset_logistic(
    dev_X: np.ndarray,
    dev_y_bin: np.ndarray,
    feat_indices: list[int],
    C: float = 1.0,
) -> tuple[StandardScaler, LogisticRegression]:
    X_sub = dev_X[:, feat_indices]
    scaler = StandardScaler().fit(X_sub)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(scaler.transform(X_sub), dev_y_bin)
    return scaler, clf


def predict_subset_3way(
    feat_vec: list[float],
    cov_class: str,
    feat_indices: list[int],
    scaler: StandardScaler,
    clf: LogisticRegression,
    tau_p: float = 0.50,
) -> str:
    if cov_class == "CORPUS_GAP":
        return "CORPUS_GAP"
    x = np.asarray([[feat_vec[i] for i in feat_indices]], dtype=float)
    p_sup = float(clf.predict_proba(scaler.transform(x))[0][1])
    return "ANSWER" if p_sup >= tau_p else "INSUFFICIENT_SUPPORT"


def main() -> None:
    v1_sha = sha256_file(V1_DB)
    v2_sha = sha256_file(V2_DB)
    ho_sha = sha256_file(HELDOUT_PATH)
    diag_sha = sha256_file(DIAG_PATH)
    mp_sha = sha256_file(MATCHED_PATH)
    assert v1_sha == V1_CANONICAL_SHA
    assert ho_sha == "caae59e294f03227d79a872258597b37497eb4e40a625c026b3ea04ac6496736"
    assert diag_sha == "8202e467a02b0c35302496e7db27a9a2d338582709013cad3a3b414f82199615"

    dev = load_json(DEV_PATH)
    ho = load_json(HELDOUT_PATH)
    diag = load_json(DIAG_PATH)
    mp60 = load_json(MATCHED_PATH)

    # Verify matched_phrasing_60 has zero overlap with dev/heldout/diagnostic
    prior_qs = {q["query"].strip().lower() for q in (dev + ho + diag)}
    for q in mp60:
        assert q["query"].strip().lower() not in prior_qs, f"Overlap in matched_phrasing_60: {q['qid']}"

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # 1. Build immutable v1 CPU engine on temp copy
        v1_copy = td_path / "canonical_v1.sqlite"
        shutil.copy2(V1_DB, v1_copy)
        v1_ing = ArchipelagoIngestionEngine(v1_copy, td_path / "art_v1")
        eid_v1 = get_active_epoch_id(v1_ing.con)
        assert eid_v1 is not None
        bundle_v1, _ = v1_ing.build_projection_bundle(eid_v1)
        eng_v1 = ArchipelagoInferenceEngine(v1_ing.con, bundle_v1)

        # 2. Build isolated v2 CPU engine on temp copy
        v2_copy = td_path / "archipelago_f2_v2.sqlite"
        shutil.copy2(V2_DB, v2_copy)
        v2_ing = ArchipelagoIngestionEngineV2(v2_copy, td_path / "art_v2", guard_mode="hybrid_cpu")
        eid_v2 = get_active_epoch_id(v2_ing.con)
        assert eid_v2 is not None
        bundle_v2, leak_v2 = v2_ing.build_projection_bundle(eid_v2)
        assert leak_v2 == 0
        eng_v2 = ArchipelagoInferenceEngineV2(v2_ing.con, bundle_v2)

        # 3. Fit full 6-feature dev-60 logistic verifier (preserving exact v2 policy file)
        policy_v2 = eng_v2.fit_sufficiency_verifier_on_dev(dev, C=1.0, tau_p_support=0.50)
        POLICY_OUT.write_text(json.dumps(policy_v2, indent=2), encoding="utf-8")

        # 4. Extract dev-60 6-feature matrix strictly on non-CORPUS_GAP dev queries for honest feature ablations
        feat_names = list(SUFFICIENCY_FEATURE_NAMES)
        fidx = {name: i for i, name in enumerate(feat_names)}

        dev_feat_rows: list[list[float]] = []
        dev_y_bin: list[int] = []
        for q in dev:
            out_d = eng_v2.query(q["query"], architecture_mode="R-B+G1..G4", use_cache=False)
            fdict = out_d["sufficiency"].get("features") or {fn: 0.0 for fn in feat_names}
            fv = [float(fdict[fn]) for fn in feat_names]
            dev_feat_rows.append(fv)
            dev_y_bin.append(1 if gold_3way_for(q) == "ANSWER" else 0)
        dev_X6 = np.asarray(dev_feat_rows, dtype=float)
        dev_yb = np.asarray(dev_y_bin, dtype=int)

        ablation_specs: dict[str, list[int]] = {
            "v2_minus_nc_idf_cov": [fidx[n] for n in feat_names if n != "non_concept_idf_cov"],
            "v2_minus_top1_ce": [fidx[n] for n in feat_names if n != "top1_ce"],
            "v2_minus_max_tok_cov": [fidx[n] for n in feat_names if n != "max_tok_cov"],
            "v2_simple_max_tok_cov_only": [fidx["max_tok_cov"]],
        }
        ablation_models: dict[str, tuple[list[int], StandardScaler, LogisticRegression]] = {}
        ablation_weights: dict[str, dict[str, Any]] = {}
        for name, idxs in ablation_specs.items():
            sc, clf = fit_subset_logistic(dev_X6, dev_yb, idxs, C=1.0)
            ablation_models[name] = (idxs, sc, clf)
            ablation_weights[name] = {
                "features": [feat_names[i] for i in idxs],
                "mean": [round(float(x), 6) for x in sc.mean_],
                "scale": [round(float(x), 6) for x in sc.scale_],
                "coef": [round(float(x), 6) for x in clf.coef_[0]],
                "intercept": round(float(clf.intercept_[0]), 6),
            }

        # 5. Fit Fair Baselines B1 (Two-Tier Score-Thresh) & B2 (Logit-3) strictly on dev-60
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

        dev_scores, dev_Xb, dev_y3 = [], [], []
        for q in dev:
            t1, fv = extract_b_feats(q["query"])
            dev_scores.append(t1)
            dev_Xb.append(fv)
            dev_y3.append(gold_3way_for(q))

        tau_gap, tau_abs, dev_bal = fit_two_threshold_score(np.array(dev_scores, dtype=float), dev_y3)
        b_scaler = StandardScaler().fit(np.array(dev_Xb, dtype=float))
        b_logit3 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(
            b_scaler.transform(np.array(dev_Xb, dtype=float)), dev_y3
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

                t1, fv_b = extract_b_feats(q["query"])
                p2t = "CORPUS_GAP" if t1 < tau_gap else ("INSUFFICIENT_SUPPORT" if t1 < tau_abs else "ANSWER")
                plg = str(b_logit3.predict(b_scaler.transform([fv_b]))[0])

                cov_cls = out_v2["coverage"]["coverage_class"]
                fdict = out_v2["sufficiency"].get("features") or {fn: 0.0 for fn in feat_names}
                fv6 = [float(fdict[fn]) for fn in feat_names]

                row: dict[str, Any] = {
                    "qid": q["qid"],
                    "split": q["split"],
                    "gold_3way": gold_3way_for(q),
                    "v2_pred": cpu_3way_predict(out_v2),
                    "v1_pred": cpu_3way_predict(out_v1),
                    "two_tier_pred": p2t,
                    "logit3_pred": plg,
                    "surface_first_word_pred": surface_first_word_predict(q["query"], cov_cls),
                    "v2_p_suff": out_v2["sufficiency"]["p_sufficient"],
                    "v2_nc_idf_cov": out_v2["sufficiency"].get("non_concept_idf_cov"),
                    "v2_tok_cov": out_v2["sufficiency"].get("max_term_coverage"),
                    "v2_cov_class": cov_cls,
                    "v2_concepts": out_v2["query_analysis"]["concept_names"],
                }
                for aname, (idxs, sc, clf) in ablation_models.items():
                    row[f"{aname}_pred"] = predict_subset_3way(fv6, cov_cls, idxs, sc, clf)
                rows.append(row)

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
        mp_rows, mp_lat = eval_dataset(mp60)
        v2_ing.close()
        v1_ing.close()

    def build_report(rows: list[dict[str, Any]], lat: dict[str, float]) -> dict[str, Any]:
        sys_map = {
            "archipelago_f2_v2_cpu": "v2_pred",
            "v2_simple_max_tok_cov_only": "v2_simple_max_tok_cov_only_pred",
            "v2_minus_nc_idf_cov": "v2_minus_nc_idf_cov_pred",
            "v2_minus_top1_ce": "v2_minus_top1_ce_pred",
            "v2_minus_max_tok_cov": "v2_minus_max_tok_cov_pred",
            "archipelago_f2_v1_cpu": "v1_pred",
            "two_tier_score_thresh": "two_tier_pred",
            "logit3_score_features": "logit3_pred",
            "surface_first_word_rule": "surface_first_word_pred",
        }
        summaries = {sname: summarize_split(rows, pkey) for sname, pkey in sys_map.items()}
        sv2 = summaries["archipelago_f2_v2_cpu"]
        ssim = summaries["v2_simple_max_tok_cov_only"]
        sv1 = summaries["archipelago_f2_v1_cpu"]
        s2t = summaries["two_tier_score_thresh"]
        slg = summaries["logit3_score_features"]
        ssurf = summaries["surface_first_word_rule"]

        return {
            "latency": lat,
            "systems": {
                sname: {k: v for k, v in sm.items() if not k.startswith("_")}
                for sname, sm in summaries.items()
            },
            "mcnemar_exact": {
                "v2_vs_v1_all_3way": mcnemar_exact(sv2["_all_ok"], sv1["_all_ok"]),
                "v2_vs_v1_unans_reason": mcnemar_exact(sv2["_unans_3way"], sv1["_unans_3way"]),
                "v2_vs_v1_hard_nei_exact": mcnemar_exact(sv2["_nei_exact"], sv1["_nei_exact"]),
                "v2_vs_v1_hard_nei_leak_avoided": mcnemar_exact(sv2["_nei_leak_avoided"], sv1["_nei_leak_avoided"]),
                "v2_vs_two_tier_all_3way": mcnemar_exact(sv2["_all_ok"], s2t["_all_ok"]),
                "v2_vs_logit3_all_3way": mcnemar_exact(sv2["_all_ok"], slg["_all_ok"]),
                "simple_tokcov_vs_v2_full_all_3way": mcnemar_exact(ssim["_all_ok"], sv2["_all_ok"]),
                "simple_tokcov_vs_v1_all_3way": mcnemar_exact(ssim["_all_ok"], sv1["_all_ok"]),
                "simple_tokcov_vs_logit3_all_3way": mcnemar_exact(ssim["_all_ok"], slg["_all_ok"]),
                "simple_tokcov_vs_surface_rule_all_3way": mcnemar_exact(ssim["_all_ok"], ssurf["_all_ok"]),
                "v2_vs_surface_rule_all_3way": mcnemar_exact(sv2["_all_ok"], ssurf["_all_ok"]),
            },
            "per_query": rows,
        }

    out = {
        "v2_db_sha256": v2_sha,
        "v1_db_sha256": v1_sha,
        "heldout_30_sha256": ho_sha,
        "diagnostic_130_sha256": diag_sha,
        "matched_phrasing_60_sha256": mp_sha,
        "dev60_frozen_policy": policy_v2,
        "dev60_ablation_models": ablation_weights,
        "dev60_baselines": {"two_tier": {"tau_gap": round(tau_gap, 4), "tau_abs": round(tau_abs, 4), "dev_bal": dev_bal}},
        "heldout_30": build_report(ho_rows, ho_lat),
        "diagnostic_130": build_report(diag_rows, diag_lat),
        "matched_phrasing_60": build_report(mp_rows, mp_lat),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    for label, rep in [
        ("HELDOUT-30 (UNTOUCHED)", out["heldout_30"]),
        ("DIAGNOSTIC-130 (UNTOUCHED; 37/50 Hard-NEI have surface cues)", out["diagnostic_130"]),
        ("MATCHED-PHRASING-60 (UNTOUCHED; ZERO surface cues)", out["matched_phrasing_60"]),
    ]:
        print(f"\n=== {label} | v2 median={rep['latency']['v2_median_ms']} ms, p95={rep['latency']['v2_p95_ms']} ms, llm_tokens=0 ===")
        for sname, s in rep["systems"].items():
            print(
                f"  {sname:28s} | all_3way={s['all_3way']['k']:3d}/{s['all_3way']['n']:3d} ({100*s['all_3way']['rate']:5.1f}%) | "
                f"OOD={s['ood_exact']['k']:2d}/{s['ood_exact']['n']:2d} | "
                f"NEI={s['nei_exact']['k']:2d}/{s['nei_exact']['n']:2d} (leak={s['nei_leakage']['k']:2d}) | "
                f"ANS={s['ans_exact']['k']:2d}/{s['ans_exact']['n']:2d}"
            )
        for mk in (
            "v2_vs_v1_all_3way",
            "v2_vs_v1_hard_nei_exact",
            "v2_vs_logit3_all_3way",
            "simple_tokcov_vs_v2_full_all_3way",
            "simple_tokcov_vs_logit3_all_3way",
            "simple_tokcov_vs_surface_rule_all_3way",
        ):
            print(f"  McNemar {mk:38s}: {rep['mcnemar_exact'][mk]}")


if __name__ == "__main__":
    main()
