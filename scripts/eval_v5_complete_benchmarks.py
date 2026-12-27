#!/usr/bin/env python3
"""
Archipelago F2 v5 — Complete Benchmarks, Hardware Latency Profile, Baseline Comparison,
Session-Coupled Retrieval Proof, and Deterministic 30-Edge Blind Audit Sampler (0 LLM Tokens).

Writes:
  - archipelago/results/v5_complete_benchmarks.json
  - archipelago/eval_audit_human/v5_unseen_syllabi_blind_30.csv
  - archipelago/eval_audit_human/v5_unseen_syllabi_blind_30_key.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import re
import shutil
import sqlite3
import statistics
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ARCH = Path(__file__).resolve().parents[1]
ROOT = ARCH.parent
for p in (str(ROOT), str(ARCH)):
    if p not in sys.path:
        sys.path.insert(0, p)

from archipelago.src.api.syllabus_v2 import (
    SyllabusAnalyzeRequest,
    SyllabusAnalyzerService,
    SyllabusQuarantineRequest,
    V2QueryRequest,
)
from archipelago.src.ingestion.pipeline_v2 import (
    CONCEPT_DOMAIN_BY_ID_V2,
    load_frozen_endpoint_guard,
)
from archipelago.src.ingestion.syllabus_outline_v4 import (
    extract_structured_text_from_html,
    extract_structured_text_from_pdf,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_hardware_spec() -> dict[str, Any]:
    cpu_model = platform.processor() or "unknown"
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        for ln in cpuinfo.splitlines():
            if ln.lower().startswith("model name"):
                cpu_model = ln.split(":", 1)[1].strip()
                break
        if cpu_model == "unknown":
            for ln in cpuinfo.splitlines():
                if ln.lower().startswith("vendor_id"):
                    cpu_model = f"x86_64 ({ln.split(':', 1)[1].strip()})"
                    break
    except Exception:
        pass
    return {
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "machine": platform.machine(),
        "system": platform.system(),
        "python_version": platform.python_version(),
    }


def audit_centroid_coverage() -> dict[str, Any]:
    """Identify the exact 34/35 concept centroid coverage in v2_endpoint_guard_artifact.json."""
    centroids, tau, meta = load_frozen_endpoint_guard(ARCH / "data/db/v2_endpoint_guard_artifact.json")
    with tempfile.TemporaryDirectory() as td:
        db_copy = Path(td) / "v2.sqlite"
        shutil.copy2(ARCH / "data/db/archipelago_f2_v2.sqlite", db_copy)
        con = sqlite3.connect(str(db_copy))
        concepts = con.execute(
            "SELECT concept_id, canonical_name FROM concepts ORDER BY concept_id"
        ).fetchall()
        missing = []
        for cid, cname in concepts:
            if cid not in centroids:
                m_cnt = con.execute(
                    "SELECT COUNT(*) FROM concept_mentions WHERE concept_id = ?", (cid,)
                ).fetchone()[0]
                r_cnt = con.execute(
                    "SELECT COUNT(*) FROM relationships WHERE head_concept_id = ? OR tail_concept_id = ?",
                    (cid, cid),
                ).fetchone()[0]
                missing.append({
                    "concept_id": cid,
                    "canonical_name": cname,
                    "domain": CONCEPT_DOMAIN_BY_ID_V2.get(cid, "unknown"),
                    "v2_db_mentions": int(m_cnt),
                    "v2_db_relationships": int(r_cnt),
                })
        con.close()
    return {
        "total_catalog_concepts": len(concepts),
        "concepts_with_frozen_centroid": len(centroids),
        "tau_endpoint_cosine_p10": tau,
        "guard_artifact_sha256": meta["sha256"],
        "missing_centroid_concepts": missing,
    }


def benchmark_warm_cpu_latencies(service: SyllabusAnalyzerService, n_repeats: int = 30) -> dict[str, Any]:
    """Run 30-repeat warm CPU latency benchmark across all 4 presets x 3 modes x clean/attack + mutations + queries."""
    presets = ("transformers_nlp", "database_internals", "distributed_consensus", "db_6week_outline")
    modes = ("domain_aware_hybrid", "hybrid_cpu", "structural_only")

    # Warm up 3 passes
    for _ in range(3):
        service.analyze_syllabus(
            SyllabusAnalyzeRequest(
                preset_id="database_internals",
                guard_mode="domain_aware_hybrid",
                include_adversarial_injection=True,
            )
        )

    per_config: dict[str, Any] = {}
    all_analyze_ms: list[float] = []
    default_mode_ms: list[float] = []

    for pid in presets:
        per_config[pid] = {}
        for gm in modes:
            per_config[pid][gm] = {}
            for atk in (False, True):
                samples: list[float] = []
                last_resp = None
                for _ in range(n_repeats):
                    t0 = time.perf_counter()
                    last_resp = service.analyze_syllabus(
                        SyllabusAnalyzeRequest(
                            preset_id=pid,
                            guard_mode=gm,
                            include_adversarial_injection=atk,
                        )
                    )
                    samples.append((time.perf_counter() - t0) * 1000.0)
                arr = np.array(samples, dtype=np.float64)
                key = "attack" if atk else "clean"
                sc = last_resp["summary_counts"]
                per_config[pid][gm][key] = {
                    "n_repeats": n_repeats,
                    "median_ms": round(float(np.median(arr)), 2),
                    "p95_ms": round(float(np.percentile(arr, 95)), 2),
                    "max_ms": round(float(np.max(arr)), 2),
                    "mean_ms": round(float(np.mean(arr)), 2),
                    "non_injected_preserved": f"{sc['non_injected_edges_preserved']}/{sc['non_injected_edges_total']}",
                    "injected_blocked": f"{sc['injected_edges_blocked']}/{sc['injected_edges_total']}",
                    "contested_edges": sc["contested_edges"],
                    "soft_warn_edges": sc["same_domain_soft_warn_edges"],
                }
                all_analyze_ms.extend(samples)
                if gm == "domain_aware_hybrid":
                    default_mode_ms.extend(samples)

    # Mutation latency (30 toggles)
    sess = service.analyze_syllabus(
        SyllabusAnalyzeRequest(
            preset_id="database_internals",
            guard_mode="domain_aware_hybrid",
            include_adversarial_injection=True,
        )
    )
    rid = sess["edges"][0]["relationship_id"]
    sid = sess["session_id"]
    mut_samples: list[float] = []
    for i in range(n_repeats):
        act = "QUARANTINED" if i % 2 == 0 else "REINSTATED"
        t0 = time.perf_counter()
        service.mutate_session_quarantine(
            SyllabusQuarantineRequest(session_id=sid, relationship_id=rid, action=act)
        )
        mut_samples.append((time.perf_counter() - t0) * 1000.0)

    # Session-coupled query latency (30 repeats across 3 representative queries)
    q_texts = [
        "How does B-Tree Indexing organize storage pages?",
        "Compare Raft Consensus with Apache ZooKeeper Zab atomic broadcast latency",
        "CRISPR Cas9 prime editing protocols in hepatocytes",
    ]
    q_samples: list[float] = []
    for i in range(n_repeats):
        t0 = time.perf_counter()
        service.query_with_session(
            V2QueryRequest(query=q_texts[i % len(q_texts)], session_id=sid),
            use_cache=False,
        )
        q_samples.append((time.perf_counter() - t0) * 1000.0)

    all_arr = np.array(all_analyze_ms, dtype=np.float64)
    def_arr = np.array(default_mode_ms, dtype=np.float64)
    mut_arr = np.array(mut_samples, dtype=np.float64)
    q_arr = np.array(q_samples, dtype=np.float64)

    return {
        "n_repeats_per_config": n_repeats,
        "overall_all_24_configs": {
            "n_runs": len(all_analyze_ms),
            "median_ms": round(float(np.median(all_arr)), 2),
            "p95_ms": round(float(np.percentile(all_arr, 95)), 2),
            "max_ms": round(float(np.max(all_arr)), 2),
        },
        "default_domain_aware_hybrid_8_configs": {
            "n_runs": len(default_mode_ms),
            "median_ms": round(float(np.median(def_arr)), 2),
            "p95_ms": round(float(np.percentile(def_arr, 95)), 2),
            "max_ms": round(float(np.max(def_arr)), 2),
        },
        "quarantine_toggle_mutation": {
            "n_runs": len(mut_samples),
            "median_ms": round(float(np.median(mut_arr)), 2),
            "p95_ms": round(float(np.percentile(mut_arr, 95)), 2),
            "max_ms": round(float(np.max(mut_arr)), 2),
        },
        "session_coupled_query_uncached": {
            "n_runs": len(q_samples),
            "median_ms": round(float(np.median(q_arr)), 2),
            "p95_ms": round(float(np.percentile(q_arr, 95)), 2),
            "max_ms": round(float(np.max(q_arr)), 2),
        },
        "per_config": per_config,
    }


def run_session_coupled_retrieval_demo(service: SyllabusAnalyzerService) -> dict[str, Any]:
    """Capture exact before/after quarantine/reinstatement GraphRAG retrieval context proof."""
    sess = service.analyze_syllabus(
        SyllabusAnalyzeRequest(
            preset_id="database_internals",
            guard_mode="domain_aware_hybrid",
            include_adversarial_injection=True,
        )
    )
    sid = sess["session_id"]
    query = "How does B-Tree Indexing organize storage pages?"
    target = next(
        e for e in sess["edges"]
        if {e["head"], e["tail"]} == {"B-Tree Indexing", "LSM-Tree Storage"}
        and e["relation_type"] == "contrasts_with"
    )
    rid = target["relationship_id"]

    r1 = service.query_with_session(V2QueryRequest(query=query, session_id=sid), use_cache=False)
    service.mutate_session_quarantine(
        SyllabusQuarantineRequest(session_id=sid, relationship_id=rid, action="QUARANTINED")
    )
    r2 = service.query_with_session(V2QueryRequest(query=query, session_id=sid), use_cache=False)
    service.mutate_session_quarantine(
        SyllabusQuarantineRequest(session_id=sid, relationship_id=rid, action="REINSTATED")
    )
    r3 = service.query_with_session(V2QueryRequest(query=query, session_id=sid), use_cache=False)

    def slim(r: dict[str, Any]) -> dict[str, Any]:
        c = r["session_graph_context"]
        return {
            "sufficiency_verdict": r["sufficiency"]["verdict"],
            "p_sufficient": r["sufficiency"]["p_sufficient"],
            "session_rev": c["session_rev"],
            "active_edges_count": c["active_edges_count"],
            "excluded_quarantined_count": c["excluded_quarantined_count"],
            "active_neighbor_concepts": c["active_neighbor_concepts"],
            "active_edges": [
                f"{e['head']} --{e['relation_type']}--> {e['tail']} [{e['qualification_state']}]"
                for e in c["active_edges_used"]
            ],
            "excluded_quarantined_edges": [
                f"{e['head']} --{e['relation_type']}--> {e['tail']} [{e['qualification_state']}]"
                for e in c["excluded_quarantined_edges"]
            ],
        }

    return {
        "preset_id": "database_internals",
        "guard_mode": "domain_aware_hybrid",
        "query": query,
        "toggled_edge": f"{target['head']} --{target['relation_type']}--> {target['tail']}",
        "step1_initial_with_attack": slim(r1),
        "step2_after_curator_quarantine": slim(r2),
        "step3_after_curator_reinstatement": slim(r3),
    }


_NAIVE_UNIT_RE = re.compile(
    r"^\s*(?:(?:week|wk|module|mod|unit|lecture|lec|session|class|topic|part|chapter|day)\s*#?\s*\d{1,2}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2}"
    r"|(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\b[.,]?\s+\d{1,2}/\d{1,2}"
    r"|\d{1,2}/\d{1,2}(?:/\d{2,4})?)\b\s*[:.\-–—|)\s]\s*(.+)$",
    re.IGNORECASE,
)


def run_naive_adjacent_row_baseline(text: str) -> dict[str, Any]:
    """Naive adjacent-row schedule baseline: links every consecutive schedule row without
    administrative/exam/reading filtering or open-concept phrase normalization."""
    rows: list[tuple[str, str]] = []
    for raw in text.splitlines():
        ln = re.sub(r"\s+", " ", raw).strip()
        if len(ln) < 8:
            continue
        m = _NAIVE_UNIT_RE.match(ln)
        if m:
            topic = m.group(1).strip()
            if len(topic) >= 3:
                rows.append((ln[:36], topic[:120]))
    edges = []
    seen = set()
    for i in range(len(rows) - 1):
        h = rows[i][1]
        t = rows[i + 1][1]
        if h.lower() == t.lower():
            continue
        k = (h.lower(), t.lower())
        if k in seen:
            continue
        seen.add(k)
        edges.append({"head": h, "tail": t})
    # Count how many naive edges touch obvious admin/exam/holiday rows
    admin_kw = re.compile(
        r"\b(exam|midterm|final|holiday|break|recess|no\s+class|project\s+due|homework|hw\s*\d|"
        r"assignment|lab\s*\d|withdrawal|recitation|guest\s+lecture|review\s+session|reading\s+day|dead\s+week)\b",
        re.IGNORECASE,
    )
    admin_touched = sum(1 for e in edges if admin_kw.search(e["head"]) or admin_kw.search(e["tail"]))
    return {
        "rows_detected": len(rows),
        "edges_count": len(edges),
        "edges_touching_admin_or_exam_rows": admin_touched,
        "pct_admin_exam_noise": round(100.0 * admin_touched / len(edges), 1) if edges else 0.0,
    }


def evaluate_unseen_syllabi_v5_and_sample_30(service: SyllabusAnalyzerService) -> dict[str, Any]:
    zip_path = ROOT / "uploads/real_unseen_syllabi_raw.zip"
    per_file: list[dict[str, Any]] = []
    all_v5_edges: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(td_p)
        files = sorted(p for p in td_p.iterdir() if p.is_file() and p.suffix.lower() in (".html", ".htm", ".pdf", ".txt"))

        for p in files:
            ftype = p.suffix.lower().lstrip(".").upper()
            if ftype in ("HTML", "HTM"):
                struct_text = extract_structured_text_from_html(p)
                from archipelago.scripts.run_v3_unseen_real_syllabi import extract_html_text
                plain_text = extract_html_text(p)
            elif ftype == "PDF":
                struct_text = extract_structured_text_from_pdf(p)
                from archipelago.scripts.run_v3_unseen_real_syllabi import extract_pdf_text
                plain_text = extract_pdf_text(p)
            else:
                struct_text = p.read_text(encoding="utf-8", errors="replace")
                plain_text = struct_text

            # 1. Naive adjacent-row baseline
            naive = run_naive_adjacent_row_baseline(struct_text)

            # Chunk helper (22k chars on newline boundaries)
            def chunk_text(txt: str) -> list[str]:
                if len(txt) <= 22000:
                    return [txt]
                out_c, cur, cur_len = [], [], 0
                for ln in txt.splitlines():
                    if cur and cur_len + len(ln) + 1 > 22000:
                        out_c.append("\n".join(cur))
                        cur, cur_len = [ln], len(ln)
                    else:
                        cur.append(ln)
                        cur_len += len(ln) + 1
                if cur:
                    out_c.append("\n".join(cur))
                return out_c

            # 2. Prose-only baseline
            prose_seen: set[tuple[str, str, str]] = set()
            for ch in chunk_text(plain_text):
                if len(ch.strip()) < 20:
                    continue
                r_p = service.analyze_syllabus(SyllabusAnalyzeRequest(
                    title=p.stem, syllabus_text=ch, guard_mode="hybrid_cpu",
                    extraction_mode="prose_only", include_adversarial_injection=False,
                ))
                for e in r_p["edges"]:
                    prose_seen.add((e["head"], e["relation_type"], e["tail"]))

            # 3. v5 hybrid_outline_and_prose (domain_aware_hybrid)
            v5_seen: set[tuple[str, str, str]] = set()
            f_edges: list[dict[str, Any]] = []
            idx_c: set[str] = set()
            open_c: set[str] = set()
            units_tot = 0
            ms_tot = 0.0
            for ch in chunk_text(struct_text):
                if len(ch.strip()) < 20:
                    continue
                r_v5 = service.analyze_syllabus(SyllabusAnalyzeRequest(
                    title=p.stem, syllabus_text=ch, guard_mode="domain_aware_hybrid",
                    extraction_mode="hybrid_outline_and_prose", include_adversarial_injection=False,
                ))
                ms_tot += float(r_v5["latency_ms"])
                units_tot += int(r_v5.get("outline_units_detected", 0))
                for c in r_v5["concepts_detected"]:
                    if c.get("taxonomy_status") == "OPEN_DISCOVERED":
                        open_c.add(c["canonical_name"])
                    else:
                        idx_c.add(c["canonical_name"])
                for e in r_v5["edges"]:
                    key = (e["head"], e["relation_type"], e["tail"])
                    if key in v5_seen:
                        continue
                    v5_seen.add(key)
                    rec = {
                        "source_file": p.name,
                        "source_sha256": sha256_file(p),
                        "head": e["head"],
                        "relation_type": e["relation_type"],
                        "tail": e["tail"],
                        "evidence_channel": e["evidence_channel"],
                        "head_taxonomy_status": e.get("head_taxonomy_status", "INDEXED_REF"),
                        "tail_taxonomy_status": e.get("tail_taxonomy_status", "INDEXED_REF"),
                        "qualification_state": e["qualification_state"],
                        "trigger_reason": e["trigger_reason"],
                        "endpoint_cosine": e["endpoint_cosine"],
                        "quote_span": e["quote_span"],
                    }
                    f_edges.append(rec)
                    all_v5_edges.append(rec)

            per_file.append({
                "filename": p.name,
                "file_type": ftype,
                "sha256": sha256_file(p),
                "prose_only_edges": len(prose_seen),
                "naive_outline_baseline": naive,
                "v5_units_detected": units_tot,
                "v5_indexed_concepts": len(idx_c),
                "v5_open_concepts": len(open_c),
                "v5_edges_count": len(f_edges),
                "v5_latency_ms": round(ms_tot, 2),
                "v5_channels": dict(Counter(e["evidence_channel"] for e in f_edges)),
                "v5_states": dict(Counter(e["qualification_state"] for e in f_edges)),
            })

    # Stratified random sample of 30 edges across all 6 files (seed=2027)
    rng = random.Random(2027)
    by_file: dict[str, list[dict[str, Any]]] = {}
    for e in all_v5_edges:
        by_file.setdefault(e["source_file"], []).append(e)

    target_n = min(30, len(all_v5_edges))
    # Allocate proportional quotas with floor=min(2, file_count), then adjust by largest remainder
    quotas: dict[str, int] = {}
    total_e = len(all_v5_edges)
    for fn, lst in sorted(by_file.items()):
        quotas[fn] = min(len(lst), max(2, round(target_n * len(lst) / total_e)))
    # Adjust sum to exact target_n
    while sum(quotas.values()) > target_n:
        # decrement largest quota > 2
        cand = max((fn for fn in quotas if quotas[fn] > 2), key=lambda fn: (quotas[fn], fn))
        quotas[cand] -= 1
    while sum(quotas.values()) < target_n:
        cand = max((fn for fn in quotas if quotas[fn] < len(by_file[fn])), key=lambda fn: (len(by_file[fn]) - quotas[fn], fn))
        quotas[cand] += 1

    sampled: list[dict[str, Any]] = []
    for fn in sorted(by_file.keys()):
        pool = list(by_file[fn])
        rng.shuffle(pool)
        sampled.extend(pool[: quotas[fn]])
    rng.shuffle(sampled)

    blind_csv = ARCH / "eval_audit_human/v5_unseen_syllabi_blind_30.csv"
    blind_key = ARCH / "eval_audit_human/v5_unseen_syllabi_blind_30_key.json"
    blind_csv.parent.mkdir(parents=True, exist_ok=True)

    key_rows = []
    with open(blind_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "item_id", "source_file", "head", "relation_type", "tail",
            "evidence_channel", "quote_span", "human_label", "notes",
        ])
        for idx, e in enumerate(sampled, 1):
            iid = f"S{idx:02d}"
            w.writerow([
                iid, e["source_file"], e["head"], e["relation_type"], e["tail"],
                e["evidence_channel"], e["quote_span"], "", "",
            ])
            key_rows.append({"item_id": iid, **e})

    blind_key.write_text(json.dumps({
        "seed": 2027,
        "n_sampled": len(key_rows),
        "total_v5_unseen_edges": len(all_v5_edges),
        "per_file_quotas": quotas,
        "rubric": {
            "STRICT_PREREQ": "Head concept is a genuine conceptual prerequisite (or explicit prose relation holds strictly as stated) for Tail concept.",
            "VALID_SEQUENCE_ONLY": "Both Head and Tail are clean substantive CS curriculum topics taught in this syllabus order, but not a strict conceptual prerequisite.",
            "NOISE_OR_WRONG": "Administrative/logistics/speaker/exam/formatting noise, truncated fragment, duplicate/self-like concept, or wrong relation direction.",
        },
        "items": key_rows,
    }, indent=2), encoding="utf-8")

    return {
        "zip_name": zip_path.name,
        "zip_sha256": sha256_file(zip_path),
        "total_prose_only_edges": sum(f["prose_only_edges"] for f in per_file),
        "total_naive_baseline_edges": sum(f["naive_outline_baseline"]["edges_count"] for f in per_file),
        "total_naive_admin_exam_noise_edges": sum(f["naive_outline_baseline"]["edges_touching_admin_or_exam_rows"] for f in per_file),
        "total_v5_edges": len(all_v5_edges),
        "v5_channels": dict(Counter(e["evidence_channel"] for e in all_v5_edges)),
        "v5_states": dict(Counter(e["qualification_state"] for e in all_v5_edges)),
        "per_file": per_file,
        "blind_sample_30": {
            "seed": 2027,
            "csv_path": str(blind_csv.relative_to(ROOT)),
            "csv_sha256": sha256_file(blind_csv),
            "per_file_quotas": quotas,
            "items_preview": [
                {
                    "item_id": r["item_id"],
                    "source_file": r["source_file"],
                    "head": r["head"],
                    "relation_type": r["relation_type"],
                    "tail": r["tail"],
                    "channel": r["evidence_channel"],
                    "quote_span": r["quote_span"],
                }
                for r in key_rows
            ],
        },
    }


def main() -> None:
    hw = get_hardware_spec()
    print("=== Hardware Spec ===")
    print(json.dumps(hw, indent=2))

    print("\n=== 1. Centroid Coverage Audit (34/35) ===")
    cent = audit_centroid_coverage()
    print(json.dumps(cent, indent=2))

    with tempfile.TemporaryDirectory() as td:
        svc = SyllabusAnalyzerService(
            ARCH / "data/db/archipelago_f2_v2.sqlite",
            Path(td) / "arts",
            ARCH / "data/db/v2_sufficiency_policy_dev60.json",
            guard_artifact_path=ARCH / "data/db/v2_endpoint_guard_artifact.json",
            curated_manifest_path=ARCH / "eval_audit_human/v2_dual_audit/curated_snapshot_manifest_v2.json",
        )
        try:
            print("\n=== 2. 30-Repeat Warm CPU Latency Benchmark ===")
            lat = benchmark_warm_cpu_latencies(svc, n_repeats=30)
            print("  All 24 configs     :", lat["overall_all_24_configs"])
            print("  Default mode (8)   :", lat["default_domain_aware_hybrid_8_configs"])
            print("  Quarantine toggle  :", lat["quarantine_toggle_mutation"])
            print("  Session query      :", lat["session_coupled_query_uncached"])

            print("\n=== 3. Session-Coupled GraphRAG Retrieval Proof ===")
            demo_ctx = run_session_coupled_retrieval_demo(svc)
            print(json.dumps(demo_ctx, indent=2))

            print("\n=== 4. Unseen 6 University Syllabi (3-Way Baseline + v5 + 30-Edge Blind Sample) ===")
            unseen = evaluate_unseen_syllabi_v5_and_sample_30(svc)
            print(f"  prose_only total          : {unseen['total_prose_only_edges']}")
            print(f"  naive_outline total       : {unseen['total_naive_baseline_edges']} (admin/exam noise: {unseen['total_naive_admin_exam_noise_edges']})")
            print(f"  v5 hybrid_outline total   : {unseen['total_v5_edges']} | channels={unseen['v5_channels']} | states={unseen['v5_states']}")
            for pf in unseen["per_file"]:
                nb = pf["naive_outline_baseline"]
                print(
                    f"    {pf['filename']:55s} | prose={pf['prose_only_edges']} | "
                    f"naive={nb['edges_count']:3d} (adm={nb['edges_touching_admin_or_exam_rows']:2d}) | "
                    f"v5={pf['v5_edges_count']:2d} (idx={pf['v5_indexed_concepts']:2d}, open={pf['v5_open_concepts']:2d})"
                )

            print("\n=== 5. 30 Blind Audit Items (seed=2027) ===")
            for it in unseen["blind_sample_30"]["items_preview"]:
                print(f"  {it['item_id']} | {it['source_file'][:28]:28s} | [{it['channel']}] {it['head']} --{it['relation_type']}--> {it['tail']}")
                print(f"       quote: {it['quote_span'][:160]}")
        finally:
            svc.close()

    out = {
        "version": "2.4.0-f2-v5",
        "hardware": hw,
        "centroid_coverage_audit": cent,
        "warm_cpu_latencies_30x": lat,
        "session_coupled_retrieval_demo": demo_ctx,
        "unseen_6_syllabi_3way_and_blind30": unseen,
    }
    out_path = ARCH / "results/v5_complete_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
