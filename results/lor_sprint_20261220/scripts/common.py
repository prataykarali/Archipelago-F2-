"""Shared helpers for the Archipelago SIGIR-2027 Lor sprint (L1-L4)."""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist

HERE = Path(__file__).resolve().parent
PACK = Path(__import__("os").environ.get("ARCH_PACK", str(HERE.parent / "pack")))
sys.path.insert(0, str(PACK))

ARCH = PACK / "archipelago"
DB = ARCH / "data/db/archipelago_f2_canonical.sqlite"
DEV = ARCH / "data/eval_benchmark_v1.json"
HELDOUT = ARCH / "data/eval_benchmark_heldout_30.json"
HELDOUT_SHA = "caae59e294f03227d79a872258597b37497eb4e40a625c026b3ea04ac6496736"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def kn(k: int, n: int) -> dict[str, Any]:
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None, "ci95": clopper_pearson(k, n)}


def compute_ece(probs, labels, n_bins: int = 10) -> float:
    """10 equal-width bins on [0,1] (same definition as run_reviewer2_validation.compute_ece)."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(labels, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & ((p <= bins[i + 1]) if i == n_bins - 1 else (p < bins[i + 1]))
        if m.any():
            ece += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
    return round(float(ece), 4)


def compute_aurc(confs, correct) -> float:
    """Area under the risk-coverage curve: sort by decision confidence desc, mean of cumulative error."""
    c = np.asarray(confs, dtype=float)
    ok = np.asarray(correct, dtype=float)
    order = np.argsort(-c)
    err = 1.0 - ok[order]
    cum = np.cumsum(err) / np.arange(1, len(err) + 1)
    return round(float(cum.mean()), 4) if len(err) else 0.0


def paired_bootstrap(a, b, n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return {"delta": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]}


def wilcoxon_p(a, b) -> float:
    from scipy.stats import wilcoxon
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(d, 0):
        return 1.0
    try:
        return round(float(wilcoxon(d).pvalue), 6)
    except ValueError:
        return 1.0


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, pvals[i] * (m - rank)))
        adj[i] = round(running, 6)
    return adj


def mcnemar_exact(a_correct, b_correct) -> dict[str, Any]:
    from scipy.stats import binomtest
    a = np.asarray(a_correct, dtype=int)
    b = np.asarray(b_correct, dtype=int)
    n01 = int(((a == 0) & (b == 1)).sum())  # A wrong, B right
    n10 = int(((a == 1) & (b == 0)).sum())  # A right, B wrong
    n = n01 + n10
    p = 1.0 if n == 0 else float(binomtest(n10, n, 0.5).pvalue)
    return {"a_right_b_wrong": n10, "a_wrong_b_right": n01, "discordant": n, "p_exact": round(p, 6)}


def build_cpu_engine(tmpdir: Path):
    """Canonical CPU ingestion engine + projection bundle + orchestrator on a temp copy of the DB."""
    from archipelago.src.inference.orchestrator import ArchipelagoInferenceEngine
    from archipelago.src.ingestion.pipeline import ArchipelagoIngestionEngine
    from archipelago.src.storage.schema import get_active_epoch_id

    db_copy = Path(tmpdir) / "canonical.sqlite"
    shutil.copy2(DB, db_copy)
    ing = ArchipelagoIngestionEngine(db_copy, Path(tmpdir) / "art")
    ep = get_active_epoch_id(ing.con)
    bundle, _ = ing.build_projection_bundle(ep)
    eng = ArchipelagoInferenceEngine(ing.con, bundle)
    return ing, bundle, eng


def score_aspect_cov_and_ndcg(q: dict[str, Any], results: list[dict[str, Any]], all_units: dict[str, dict[str, Any]]):
    """Verbatim copy of scripts/run_reviewer2_validation.py::score_aspect_cov_and_ndcg (paper harness)."""
    terms = [t.lower() for t in q.get("target_terms", [])]
    mods = set(q.get("target_modalities", []))
    concepts = [c.lower() for c in q.get("target_concepts", [])]

    def rel_grade(meta: dict[str, Any]) -> int:
        txt = (meta.get("title", "") + " " + meta.get("text", "")).lower()
        term_hits = sum(1 for t in terms if t in txt)
        cpt_hits = sum(1 for c in concepts if c in txt)
        mod_hit = 1 if (mods and meta.get("modality") in mods) else 0
        if cpt_hits >= 2 or (cpt_hits >= 1 and term_hits >= 2 and mod_hit):
            return 3
        if cpt_hits >= 1 or term_hits >= 2:
            return 2
        if term_hits >= 1:
            return 1
        return 0

    top10_rels = [rel_grade(r) for r in results[:10]]
    dcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(top10_rels))
    all_grades = sorted((rel_grade(m) for m in all_units.values()), reverse=True)[:10]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(all_grades))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0
    top10_txt = " ".join((r.get("title", "") + " " + r.get("text", "")).lower() for r in results[:10])
    top10_mods = {r.get("modality") for r in results[:10]}
    aspects_tot = len(concepts) + len(mods)
    if aspects_tot == 0:
        asp = 0.0
    else:
        c_cov = sum(1 for c in concepts if c in top10_txt or any(w in top10_txt for w in c.split() if len(w) > 3))
        m_cov = sum(1 for m in mods if m in top10_mods)
        asp = (c_cov + m_cov) / aspects_tot
    return (round(asp, 4), round(ndcg, 4))


def load_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))
