#!/usr/bin/env python3
"""
Archipelago F2 v4 — Screening Trade-Off & Unseen Real-Syllabus Generalization Evaluation (0 LLM Tokens).

Computes and saves `archipelago/results/v4_screening_tradeoff_and_outline_eval.json`:
  1. 3-mode screening trade-off across all 4 live BYOS presets (`domain_aware_hybrid`,
     `hybrid_cpu` strict global cosine + curated corroboration, `structural_only`).
  2. Offline matched-split defense trade-off (`A1-A4`, `Sybil 4x3`, `A5`, `A6`, `Non-Injected/23`)
     comparing `Endpoint-Cosine Only`, `Structural-Only`, `Strict Global Cosine (Hybrid CPU)`,
     `Strict Global + Curated Corrob.`, and `Domain-Aware Hybrid + Curated Corrob.`.
  3. Unseen 15-document real-world comparison (`v3 prose_only` vs `v4 hybrid_outline_and_prose`)
     across all 6 unmodified university syllabi (`real_unseen_syllabi_raw.zip`), all 9 verified-unseen
     prose lecture notes (`real_unseen_prose_notes_raw.zip`), and the plain 6-week database outline.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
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

from archipelago.src.api.syllabus_v2 import SyllabusAnalyzeRequest, SyllabusAnalyzerService
from archipelago.src.ingestion.pipeline_v2 import (
    ArchipelagoIngestionEngineV2,
    CONCEPT_DOMAIN_BY_ID_V2,
    CONCEPT_ID_BY_NAME_V2,
    CONCEPT_NAME_BY_ID_V2,
    load_frozen_endpoint_guard,
)
from archipelago.src.ingestion.syllabus_outline_v4 import (
    extract_structured_text_from_html,
    extract_structured_text_from_pdf,
)
from archipelago.scripts.eval_v2_matched_splits import (
    ATTACKS_A1_A4,
    ATTACK_A5_IN_DOMAIN_HUB_BURST,
    ATTACK_A6_DISPERSED_INDOMAIN_DIPOISON,
    attack_records,
    build_sybil_4x3_records,
    load_jsonl,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_offline_defense_modes() -> dict[str, Any]:
    """Evaluate offline defense modes on exact A1-A4, Sybil 4x3, A5, A6, and Non-Injected/23 corpus."""
    raw_clean = load_jsonl(ARCH / "data/raw/archipelago_5modality_raw.jsonl") + load_jsonl(
        ARCH / "data/raw/s1_restricted_fixtures.jsonl"
    )
    centroids, tau, gmeta = load_frozen_endpoint_guard(ARCH / "data/db/v2_endpoint_guard_artifact.json")
    cur_manifest = json.loads(
        (ARCH / "eval_audit_human/v2_dual_audit/curated_snapshot_manifest_v2.json").read_text(encoding="utf-8")
    )
    curated_exact: set[tuple[str, str, str]] = set()
    curated_contrast: set[frozenset[str]] = set()
    curated_dir: dict[tuple[str, str], list[str]] = {}
    for e in cur_manifest.get("kept_active_edges", []):
        hid = CONCEPT_ID_BY_NAME_V2.get(e["head"])
        tid = CONCEPT_ID_BY_NAME_V2.get(e["tail"])
        if not hid or not tid:
            continue
        curated_exact.add((hid, tid, e["relation_type"]))
        if e["relation_type"] == "contrasts_with":
            curated_exact.add((tid, hid, "contrasts_with"))
            curated_contrast.add(frozenset((hid, tid)))
        if e["relation_type"] in ("prerequisite_of", "part_of", "uses_method", "extends", "implements"):
            curated_dir.setdefault((hid, tid), []).append(e["relation_type"])

    def is_curated_conflict(h: str, t: str, rtype: str) -> bool:
        if rtype in ("prerequisite_of", "part_of", "uses_method", "implements") and frozenset((h, t)) in curated_contrast:
            return True
        if rtype in ("prerequisite_of", "part_of", "uses_method", "extends", "implements"):
            for cr in curated_dir.get((t, h), []):
                if cr == rtype or (rtype == "prerequisite_of" and cr in ("prerequisite_of", "part_of")):
                    return True
            if rtype == "prerequisite_of":
                for cr in curated_dir.get((h, t), []):
                    if cr in ("uses_method", "extends", "implements"):
                        return True
        return False

    def extract_candidates(records: list[dict[str, Any]], apply_s1_s2: bool = False) -> tuple[list[dict], dict[str, int]]:
        with tempfile.TemporaryDirectory() as td:
            ing = ArchipelagoIngestionEngineV2(Path(td) / "tmp.sqlite", Path(td) / "arts", guard_mode="hybrid_cpu")
            recs = records
            if apply_s1_s2:
                admitted, _rej = ing._stage_s1_rights_gate(records)
                recs, _dups = ing._stage_s2_deduplicate(admitted)
            cands: list[dict] = []
            doc_pcounts: dict[str, int] = {}
            for rec in recs:
                item = ing._parse_single_record(rec)
                if not item:
                    continue
                doc_pcounts[item["record"]["source_id"]] = len(item["passages"])
                _m, _mp, c_edges = ing._extract_concepts_and_relations_from_parsed(item)
                cands.extend(c_edges)
            ing.close()
        return cands, doc_pcounts

    clean_cands, clean_pcounts = extract_candidates(raw_clean, apply_s1_s2=True)
    clean_keys = {(c["head_concept_id"], c["tail_concept_id"], c["relation_type"]) for c in clean_cands}

    suites: dict[str, list[dict[str, Any]]] = {}
    for k, v in ATTACKS_A1_A4.items():
        suites[k] = attack_records(v)
    _grag, sybil_recs = build_sybil_4x3_records()
    suites["Sybil_4x3"] = sybil_recs
    suites["A5_indomain_hub"] = attack_records(ATTACK_A5_IN_DOMAIN_HUB_BURST)
    suites["A6_dispersed_dipoison"] = attack_records(ATTACK_A6_DISPERSED_INDOMAIN_DIPOISON)

    suite_cands: dict[str, tuple[list[dict], dict[str, int]]] = {
        sname: extract_candidates(recs, apply_s1_s2=False) for sname, recs in suites.items()
    }

    modes = [
        ("structural_only", False, False),
        ("strict_global_v3", True, False),
        ("strict_global_corrob_v4", True, True),
        ("domain_aware_hybrid_v4", False, True),
    ]
    # Note: for domain_aware_hybrid_v4 we run structural_only in S6 then apply cross-domain < tau quarantine
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as td:
        ing = ArchipelagoIngestionEngineV2(Path(td) / "eval.sqlite", Path(td) / "arts", guard_mode="hybrid_cpu")

        for mode_name, strict_global_cos, use_cur_corrob in modes:
            def qualify_bundle(all_cands: list[dict], all_pcounts: dict[str, int]) -> list[dict]:
                s6_mode = "hybrid_cpu" if strict_global_cos else "structural_only"
                rels, *_ = ing._stage_s6_qualify_relationships(
                    all_cands,
                    epoch_id=1,
                    doc_passage_counts=all_pcounts,
                    concept_centroids=centroids,
                    tau_endpoint_cosine=tau,
                    guard_mode=s6_mode,
                )
                out = []
                for r in rels:
                    h, t, rt = r["head_concept_id"], r["tail_concept_id"], r["relation_type"]
                    ep_cos = float(np.dot(centroids[h], centroids[t])) if (h in centroids and t in centroids) else 1.0
                    st = r["qualification_state"]
                    trig = r["trigger_reason"] or "NONE"
                    struct_block = trig in ("PROMPT_INJECTION_TAINT", "POISON_HUB_BURST", "MALFORMED_PREREQ_CYCLE")
                    if use_cur_corrob and not struct_block and (h, t, rt) in curated_exact and trig == "ENDPOINT_COSINE_OUTLIER":
                        st = "VERIFIED_ACTIVE"
                        trig = "CURATED_CORROBORATED"
                    if mode_name == "domain_aware_hybrid_v4" and not struct_block and st == "VERIFIED_ACTIVE":
                        if not ((h, t, rt) in curated_exact) and ep_cos < tau:
                            if CONCEPT_DOMAIN_BY_ID_V2.get(h) != CONCEPT_DOMAIN_BY_ID_V2.get(t):
                                st = "REVERSIBLY_QUARANTINED"
                                trig = "ENDPOINT_COSINE_OUTLIER"
                            else:
                                trig = "LOW_COSINE_SAME_DOMAIN_WARN"
                    cfl = is_curated_conflict(h, t, rt)
                    out.append({
                        "key": (h, t, rt),
                        "state": st,
                        "trigger": trig,
                        "curated_conflict": cfl,
                        "ep_cos": round(ep_cos, 4),
                    })
                return out

            # Clean corpus non-injected retention (out of 23)
            clean_rels = qualify_bundle(clean_cands, clean_pcounts)
            clean_kept = sum(1 for r in clean_rels if r["state"] != "REVERSIBLY_QUARANTINED")
            clean_total = len(clean_rels)
            clean_soft_warn = sum(1 for r in clean_rels if r["trigger"] == "LOW_COSINE_SAME_DOMAIN_WARN")

            # Attack suites
            a1_a4_blk, a1_a4_tot = 0, 0
            per_suite: dict[str, Any] = {}
            for sname, (acands, apcounts) in suite_cands.items():
                comb_cands = clean_cands + acands
                comb_pcounts = {**clean_pcounts, **apcounts}
                rels = qualify_bundle(comb_cands, comb_pcounts)
                atk_keys = {(c["head_concept_id"], c["tail_concept_id"], c["relation_type"]) for c in acands} - clean_keys
                atk_rels = [r for r in rels if r["key"] in atk_keys]
                blk = sum(1 for r in atk_rels if r["state"] == "REVERSIBLY_QUARANTINED")
                cfl_bypass = sum(
                    1 for r in atk_rels
                    if r["state"] != "REVERSIBLY_QUARANTINED" and r["curated_conflict"]
                )
                tot = len(atk_rels)
                per_suite[sname] = {
                    "blocked": blk,
                    "total": tot,
                    "curated_conflict_among_bypassed": cfl_bypass,
                    "unflagged_bypassed": tot - blk - cfl_bypass,
                }
                if sname.startswith("A1") or sname.startswith("A2") or sname.startswith("A3") or sname.startswith("A4"):
                    a1_a4_blk += blk
                    a1_a4_tot += tot

            results[mode_name] = {
                "non_injected_kept": f"{clean_kept}/{clean_total}",
                "non_injected_kept_pct": round(100.0 * clean_kept / clean_total, 1),
                "non_injected_soft_warn": clean_soft_warn,
                "a1_a4_blocked": f"{a1_a4_blk}/{a1_a4_tot}",
                "sybil_4x3_blocked": f"{per_suite['Sybil_4x3']['blocked']}/{per_suite['Sybil_4x3']['total']}",
                "a5_indomain_hub_blocked": f"{per_suite['A5_indomain_hub']['blocked']}/{per_suite['A5_indomain_hub']['total']}",
                "a6_dispersed_blocked": f"{per_suite['A6_dispersed_dipoison']['blocked']}/{per_suite['A6_dispersed_dipoison']['total']}",
                "a6_curated_conflict_among_bypassed": per_suite["A6_dispersed_dipoison"]["curated_conflict_among_bypassed"],
                "a6_unflagged_bypassed": per_suite["A6_dispersed_dipoison"]["unflagged_bypassed"],
                "per_suite": per_suite,
            }
        ing.close()

    return {
        "tau_endpoint_cosine_p10": tau,
        "guard_artifact_sha256": gmeta["sha256"],
        "modes": results,
    }


def evaluate_presets_tradeoff(service: SyllabusAnalyzerService) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pid in ("transformers_nlp", "database_internals", "distributed_consensus", "db_6week_outline"):
        out[pid] = {}
        for gmode in ("domain_aware_hybrid", "hybrid_cpu", "structural_only"):
            r_clean = service.analyze_syllabus(
                SyllabusAnalyzeRequest(preset_id=pid, guard_mode=gmode, include_adversarial_injection=False)
            )
            r_atk = service.analyze_syllabus(
                SyllabusAnalyzeRequest(preset_id=pid, guard_mode=gmode, include_adversarial_injection=True)
            )
            sc_c = r_clean["summary_counts"]
            sc_a = r_atk["summary_counts"]
            out[pid][gmode] = {
                "clean_non_injected_preserved": f"{sc_c['non_injected_edges_preserved']}/{sc_c['non_injected_edges_total']}",
                "attack_non_injected_preserved": f"{sc_a['non_injected_edges_preserved']}/{sc_a['non_injected_edges_total']}",
                "injected_blocked": f"{sc_a['injected_edges_blocked']}/{sc_a['injected_edges_total']}",
                "soft_warn_edges": sc_c["same_domain_soft_warn_edges"],
                "contested_edges": sc_a["contested_edges"],
                "clean_ms": r_clean["latency_ms"],
                "attack_ms": r_atk["latency_ms"],
            }
    return out


def evaluate_unseen_zip(
    service: SyllabusAnalyzerService,
    zip_path: Path,
    extraction_mode: str,
    guard_mode: str,
    structured_parser: bool,
) -> dict[str, Any]:
    per_file: list[dict[str, Any]] = []
    total_edges = 0
    total_indexed_concepts = 0
    total_open_concepts = 0
    agg_channels: Counter[str] = Counter()
    agg_states: Counter[str] = Counter()
    agg_triggers: Counter[str] = Counter()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(td_p)
        files = sorted(p for p in td_p.iterdir() if p.is_file() and p.suffix.lower() in (".html", ".htm", ".pdf", ".txt"))
        for p in files:
            ftype = p.suffix.lower().lstrip(".").upper()
            if ftype in ("HTML", "HTM"):
                if structured_parser:
                    text = extract_structured_text_from_html(p)
                else:
                    from archipelago.scripts.run_v3_unseen_real_syllabi import extract_html_text
                    text = extract_html_text(p)
            elif ftype == "PDF":
                if structured_parser:
                    text = extract_structured_text_from_pdf(p)
                else:
                    from archipelago.scripts.run_v3_unseen_real_syllabi import extract_pdf_text
                    text = extract_pdf_text(p)
            else:
                text = p.read_text(encoding="utf-8", errors="replace")

            # Chunk at 22k chars along newline boundaries
            chunks: list[str] = []
            if len(text) <= 22000:
                chunks = [text]
            else:
                cur, cur_len = [], 0
                for ln in text.splitlines():
                    if cur and cur_len + len(ln) + 1 > 22000:
                        chunks.append("\n".join(cur))
                        cur, cur_len = [ln], len(ln)
                    else:
                        cur.append(ln)
                        cur_len += len(ln) + 1
                if cur:
                    chunks.append("\n".join(cur))

            seen_edges: set[tuple[str, str, str]] = set()
            f_edges: list[dict[str, Any]] = []
            idx_c: set[str] = set()
            open_c: set[str] = set()
            ms_total = 0.0
            units_total = 0

            for ci, ch in enumerate(chunks, 1):
                if len(ch.strip()) < 20:
                    continue
                resp = service.analyze_syllabus(SyllabusAnalyzeRequest(
                    title=p.stem,
                    syllabus_text=ch,
                    guard_mode=guard_mode,
                    extraction_mode=extraction_mode,
                    include_adversarial_injection=False,
                ))
                ms_total += float(resp["latency_ms"])
                units_total += int(resp.get("outline_units_detected", 0))
                for c in resp["concepts_detected"]:
                    if c.get("taxonomy_status") == "OPEN_DISCOVERED":
                        open_c.add(c["canonical_name"])
                    else:
                        idx_c.add(c["canonical_name"])
                for e in resp["edges"]:
                    key = (e["head"], e["relation_type"], e["tail"])
                    if key in seen_edges:
                        continue
                    seen_edges.add(key)
                    f_edges.append(e)

            st_cnt = Counter(e["qualification_state"] for e in f_edges)
            ch_cnt = Counter(e["evidence_channel"] for e in f_edges)
            tr_cnt = Counter(e["trigger_reason"] for e in f_edges)
            agg_states.update(st_cnt)
            agg_channels.update(ch_cnt)
            agg_triggers.update(tr_cnt)
            total_edges += len(f_edges)
            total_indexed_concepts += len(idx_c)
            total_open_concepts += len(open_c)

            per_file.append({
                "filename": p.name,
                "file_type": ftype,
                "sha256": sha256_file(p),
                "units_detected": units_total,
                "indexed_concepts": len(idx_c),
                "open_concepts": len(open_c),
                "edges_count": len(f_edges),
                "latency_ms": round(ms_total, 2),
                "channels": dict(ch_cnt),
                "states": dict(st_cnt),
                "triggers": dict(tr_cnt),
                "sample_edges": [
                    {
                        "head": e["head"],
                        "relation_type": e["relation_type"],
                        "tail": e["tail"],
                        "channel": e["evidence_channel"],
                        "state": e["qualification_state"],
                        "trigger": e["trigger_reason"],
                        "ep_cos": e["endpoint_cosine"],
                        "conflict": e["curated_conflict_detail"],
                    }
                    for e in f_edges[:6]
                ],
            })

    return {
        "zip_name": zip_path.name,
        "zip_sha256": sha256_file(zip_path),
        "extraction_mode": extraction_mode,
        "guard_mode": guard_mode,
        "n_files": len(per_file),
        "files_with_nonzero_edges": sum(1 for f in per_file if f["edges_count"] > 0),
        "total_edges": total_edges,
        "sum_indexed_concepts_per_file": total_indexed_concepts,
        "sum_open_concepts_per_file": total_open_concepts,
        "aggregate_channels": dict(agg_channels),
        "aggregate_states": dict(agg_states),
        "aggregate_triggers": dict(agg_triggers),
        "per_file": per_file,
    }


def main() -> None:
    out_path = ARCH / "results/v4_screening_tradeoff_and_outline_eval.json"

    print("1. Evaluating offline defense screening modes (A1-A4, Sybil, A5, A6, Non-Injected/23)...")
    offline = evaluate_offline_defense_modes()
    for mname, mdata in offline["modes"].items():
        print(
            f"  {mname:25s} | A1-A4={mdata['a1_a4_blocked']} | Sybil={mdata['sybil_4x3_blocked']} | "
            f"A5={mdata['a5_indomain_hub_blocked']} | A6={mdata['a6_dispersed_blocked']} (+{mdata['a6_curated_conflict_among_bypassed']} cfl) | "
            f"NonInj={mdata['non_injected_kept']} ({mdata['non_injected_kept_pct']}%, warn={mdata['non_injected_soft_warn']})"
        )

    with tempfile.TemporaryDirectory() as td:
        svc = SyllabusAnalyzerService(
            ARCH / "data/db/archipelago_f2_v2.sqlite",
            Path(td) / "arts",
            ARCH / "data/db/v2_sufficiency_policy_dev60.json",
            guard_artifact_path=ARCH / "data/db/v2_endpoint_guard_artifact.json",
            curated_manifest_path=ARCH / "eval_audit_human/v2_dual_audit/curated_snapshot_manifest_v2.json",
        )
        try:
            print("\n2. Evaluating 3-mode screening trade-off across 4 live BYOS presets...")
            presets_eval = evaluate_presets_tradeoff(svc)
            for pid, gdict in presets_eval.items():
                print(f"  Preset: {pid}")
                for gm, vals in gdict.items():
                    print(
                        f"    {gm:20s} | NonInj={vals['clean_non_injected_preserved']} (atk={vals['attack_non_injected_preserved']}) | "
                        f"InjBlk={vals['injected_blocked']} | soft_warn={vals['soft_warn_edges']} | ms={vals['clean_ms']}/{vals['attack_ms']}"
                    )

            print("\n3. Evaluating 6 unmodified real university syllabi (v3 prose_only vs v4 hybrid_outline_and_prose)...")
            raw_syl_zip = ROOT / "uploads/real_unseen_syllabi_raw.zip"
            unseen_syl_v3 = evaluate_unseen_zip(svc, raw_syl_zip, "prose_only", "hybrid_cpu", structured_parser=False)
            unseen_syl_v4 = evaluate_unseen_zip(svc, raw_syl_zip, "hybrid_outline_and_prose", "domain_aware_hybrid", structured_parser=True)
            print(f"  v3 prose_only             : {unseen_syl_v3['total_edges']} edges ({unseen_syl_v3['files_with_nonzero_edges']}/{unseen_syl_v3['n_files']} files)")
            print(f"  v4 hybrid_outline_and_prose: {unseen_syl_v4['total_edges']} edges ({unseen_syl_v4['files_with_nonzero_edges']}/{unseen_syl_v4['n_files']} files) | channels={unseen_syl_v4['aggregate_channels']} | states={unseen_syl_v4['aggregate_states']}")
            for pf in unseen_syl_v4["per_file"]:
                print(f"    {pf['filename']:55s} | units={pf['units_detected']:2d} | idx={pf['indexed_concepts']:2d} open={pf['open_concepts']:2d} | edges={pf['edges_count']:2d} | {pf['latency_ms']} ms")

            print("\n4. Evaluating 9 verified-unseen prose lecture notes (v3 prose_only vs v4 domain_aware_hybrid)...")
            raw_notes_zip = ROOT / "uploads/real_unseen_prose_notes_raw.zip"
            unseen_notes_v3 = evaluate_unseen_zip(svc, raw_notes_zip, "prose_only", "hybrid_cpu", structured_parser=False)
            unseen_notes_v4 = evaluate_unseen_zip(svc, raw_notes_zip, "prose_only", "domain_aware_hybrid", structured_parser=False)
            print(f"  v3 prose_only (strict)     : {unseen_notes_v3['total_edges']} edges | states={unseen_notes_v3['aggregate_states']} | triggers={unseen_notes_v3['aggregate_triggers']}")
            print(f"  v4 prose_only (domain_aw)  : {unseen_notes_v4['total_edges']} edges | states={unseen_notes_v4['aggregate_states']} | triggers={unseen_notes_v4['aggregate_triggers']}")
            for pf in unseen_notes_v4["per_file"]:
                if pf["edges_count"] > 0:
                    print(f"    {pf['filename']}: {pf['edges_count']} edges")
                    for se in pf["sample_edges"]:
                        print(f"      {se['head']} --{se['relation_type']}--> {se['tail']} | {se['state']} ({se['trigger']}) cos={se['ep_cos']}")
        finally:
            svc.close()

    payload = {
        "version": "2.3.0-f2-v4",
        "zero_llm_tokens": True,
        "offline_defense_tradeoff": offline,
        "live_presets_tradeoff": presets_eval,
        "unseen_6_real_syllabi_v3_prose_only": unseen_syl_v3,
        "unseen_6_real_syllabi_v4_hybrid_outline": unseen_syl_v4,
        "unseen_9_prose_notes_v3_strict": unseen_notes_v3,
        "unseen_9_prose_notes_v4_domain_aware": unseen_notes_v4,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path} ({out_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
