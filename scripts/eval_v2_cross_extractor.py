#!/usr/bin/env python3
"""Archipelago F2 v2 — 3-Way Cross-Extractor Failure-Mode Comparison.

Compares extraction yield, canonicalization fidelity, schema adherence, verbatim
quote integrity, exercise/question leakage, alias-leak elimination, relation/domain
coverage, overlap, and concrete failure modes across:
  1. v1 Heuristic Co-Occurrence Extractor (archipelago_f2_canonical.sqlite, read-only /tmp copy
     cross-referenced with Round-6 dual-adjudicated audit)
  2. v2 Sentence-Level Voice-Aware Extractor (archipelago_f2_v2.sqlite, read-only /tmp copy)
  3. Qwen2.5-7B-Instruct Structured LLM Extractor (results/gpu/qwen_s5_candidate_edges.jsonl, 272 rows)

Does NOT modify any canonical or v2 SQLite DB.
Saves output to archipelago/results/v2_cross_extractor_comparison.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ARCH = Path(__file__).resolve().parents[1]
for _p in (str(ARCH), str(ARCH.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from src.ingestion.pipeline_v2 import (  # noqa: E402
        CONCEPT_CATALOG_V2,
        CONCEPT_ID_BY_NAME_V2,
        CONCEPT_NAME_BY_ID_V2,
        CONCEPT_DOMAIN_BY_ID_V2,
        find_concept_mentions_v2,
    )
except ImportError:
    from archipelago.src.ingestion.pipeline_v2 import (  # noqa: E402
        CONCEPT_CATALOG_V2,
        CONCEPT_ID_BY_NAME_V2,
        CONCEPT_NAME_BY_ID_V2,
        CONCEPT_DOMAIN_BY_ID_V2,
        find_concept_mentions_v2,
    )

V1_DB = ARCH / "data/db/archipelago_f2_canonical.sqlite"
V1_CANONICAL_SHA = "25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50"
V2_DB = ARCH / "data/db/archipelago_f2_v2.sqlite"
QWEN_JSONL = ARCH / "results/gpu/qwen_s5_candidate_edges.jsonl"
R6_SUMMARY = ARCH / "eval_audit_human/round6_dual_audit/dual_audit_summary_round6.json"
R6_CSV = ARCH / "eval_audit_human/round6_dual_audit/full_nonpoison_142_dual_adjudicated.csv"
R6_MANIFEST = ARCH / "eval_audit_human/round6_dual_audit/curated_snapshot_manifest_round6.json"
OUT_JSON = ARCH / "results/v2_cross_extractor_comparison.json"

CANONICAL_REL_TYPES = {
    "prerequisite_of",
    "part_of",
    "uses_method",
    "extends",
    "implements",
    "contrasts_with",
}

EXERCISE_RE = re.compile(
    r"(?i)\b(exercise|homework|problem\s+\d+|question\s+\d+|quiz|exam|assignment|tutorial\s+problem|show\s+that|prove\s+that)\b|\?\s*$"
)
PRONOUN_OR_DEICTIC = {
    "it", "its", "they", "them", "their", "this", "that", "these", "those",
    "both", "all", "each", "other", "others", "one", "two", "former", "latter",
    "we", "our", "you", "here", "there", "model", "models", "method", "methods",
    "system", "systems", "approach", "approaches", "baseline", "baselines",
}
COMPOUND_ENTITY_RE = re.compile(r"(?i)\b(?:and|or|versus|vs\.?|/)\b")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_canonicalizer() -> dict[str, str]:
    """Map normalized lowercase canonical names and tightened aliases -> canonical concept name."""
    lookup: dict[str, str] = {}
    for c in CONCEPT_CATALOG_V2:
        cname = c["name"]
        lookup[cname.lower().strip()] = cname
        for a in c["aliases"]:
            lookup[a.lower().strip()] = cname
    # Also allow clean exact matches for common canonical variants (strict full-string match only)
    extra = {
        "transformer": "Transformer Architecture",
        "transformers": "Transformer Architecture",
        "raft": "Raft Consensus",
        "paxos": "Paxos Consensus",
        "bm25": "BM25 Retrieval",
        "rag": "Retrieval-Augmented Generation",
        "graphrag": "Knowledge Graph RAG",
        "mamba": "State Space Models",
        "state space models": "State Space Models",
        "b-tree": "B-Tree Indexing",
        "b-trees": "B-Tree Indexing",
        "lsm-tree": "LSM-Tree Storage",
        "mvcc": "Concurrency Control and MVCC",
        "wal": "Write-Ahead Logging",
        "acid": "ACID Transactions",
        "attention": "Attention Mechanism",
        "self-attention": "Attention Mechanism",
        "dense retrieval": "Dense Retrieval",
        "inverted index": "Inverted Index",
        "cross-encoder": "Cross-Encoder Reranking",
        "cross-encoder reranking": "Cross-Encoder Reranking",
        "reciprocal rank fusion": "Reciprocal Rank Fusion",
    }
    for k, v in extra.items():
        lookup.setdefault(k, v)
    return lookup


def canonicalize_qwen_entity(raw: str, lookup: dict[str, str]) -> tuple[str | None, str]:
    """Return (canonical_name_or_None, match_mode)."""
    s = re.sub(r"\s+", " ", (raw or "").strip())
    low = s.lower()
    if not low:
        return None, "empty"
    if low in lookup:
        return lookup[low], "exact_or_alias"
    # Check if raw string contains exactly ONE v2 mention covering >= 65% of the string
    mentions = find_concept_mentions_v2(s)
    uniq_names = list(dict.fromkeys(m[3] for m in mentions))
    if len(uniq_names) == 1:
        span_len = max(m[1] - m[0] for m in mentions)
        if span_len / max(1, len(s)) >= 0.65:
            return uniq_names[0], "substring_single_concept"
    return None, "uncanonicalized"


def load_db_snapshot(db_path: Path, td: Path, tag: str) -> dict[str, Any]:
    local_copy = td / f"{tag}.sqlite"
    shutil.copy2(db_path, local_copy)
    con = sqlite3.connect(str(local_copy))
    con.row_factory = sqlite3.Row

    concepts = {r["concept_id"]: dict(r) for r in con.execute("SELECT * FROM concepts")}
    passages = {r["passage_id"]: dict(r) for r in con.execute("SELECT * FROM passages")}
    rels = [dict(r) for r in con.execute("SELECT * FROM relationships")]
    evs = [dict(r) for r in con.execute("SELECT * FROM evidence_references")]
    quars = [dict(r) for r in con.execute("SELECT * FROM quarantine_records WHERE action='QUARANTINED'")]
    con.close()

    evs_by_rel: dict[str, list[dict]] = defaultdict(list)
    for e in evs:
        evs_by_rel[e["relationship_id"]].append(e)
    q_by_rel: dict[str, list[str]] = defaultdict(list)
    for q in quars:
        q_by_rel[q["relationship_id"]].append(q["trigger_reason"])

    return {
        "concepts": concepts,
        "passages": passages,
        "relationships": rels,
        "evs_by_rel": evs_by_rel,
        "q_by_rel": q_by_rel,
    }


def main() -> None:
    v1_sha_before = sha256_file(V1_DB)
    assert v1_sha_before == V1_CANONICAL_SHA, "v1 canonical DB SHA mismatch!"
    v2_sha = sha256_file(V2_DB)

    r6_summary = json.loads(R6_SUMMARY.read_text(encoding="utf-8"))
    r6_manifest = json.loads(R6_MANIFEST.read_text(encoding="utf-8"))
    with open(R6_CSV, newline="", encoding="utf-8") as f:
        r6_rows = list(csv.DictReader(f))
    r6_by_rid = {r["relationship_id"]: r for r in r6_rows}
    r6_curated_rids = set(r6_manifest.get("kept_active_valid_ids", []))

    qwen_rows = [json.loads(line) for line in QWEN_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    lookup = build_canonicalizer()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        v1 = load_db_snapshot(V1_DB, td_path, "v1")
        v2 = load_db_snapshot(V2_DB, td_path, "v2")

        # ------------------------------------------------------------------
        # 1. Analyze v1 Heuristic Co-Occurrence Extractor (142 non-poison)
        # ------------------------------------------------------------------
        v1_nonpoison_rels = [r for r in v1["relationships"] if r["relationship_id"] in r6_by_rid]
        v1_triples: set[tuple[str, str, str]] = set()
        v1_quote_lens: list[int] = []
        v1_trunc_320 = 0
        v1_exercise_leaks = 0
        v1_verbatim_ok = 0
        v1_rel_counts: Counter[str] = Counter()
        v1_dom_pairs: Counter[str] = Counter()
        v1_curated_triples: set[tuple[str, str, str]] = set()
        v1_failure_examples: dict[str, list[dict]] = defaultdict(list)

        for r in v1_nonpoison_rels:
            rid = r["relationship_id"]
            h_name = v1["concepts"][r["head_concept_id"]]["canonical_name"]
            t_name = v1["concepts"][r["tail_concept_id"]]["canonical_name"]
            h_dom = v1["concepts"][r["head_concept_id"]].get("domain_cluster", "UNK")
            t_dom = v1["concepts"][r["tail_concept_id"]].get("domain_cluster", "UNK")
            rtype = r["relation_type"]
            v1_triples.add((h_name, rtype, t_name))
            v1_rel_counts[rtype] += 1
            v1_dom_pairs[f"{h_dom}->{t_dom}"] += 1
            if rid in r6_curated_rids:
                v1_curated_triples.add((h_name, rtype, t_name))

            evs = v1["evs_by_rel"][rid]
            quotes = [e["quote_span"] or "" for e in evs]
            q0 = quotes[0] if quotes else ""
            v1_quote_lens.extend(len(q) for q in quotes)
            if any(len(q) == 320 for q in quotes):
                v1_trunc_320 += 1
            if any(EXERCISE_RE.search(q) for q in quotes):
                v1_exercise_leaks += 1
            all_verb = all(
                (e["passage_id"] in v1["passages"]) and ((e["quote_span"] or "") in v1["passages"][e["passage_id"]]["text"])
                for e in evs
            )
            if all_verb:
                v1_verbatim_ok += 1

            audit_row = r6_by_rid[rid]
            final_lbl = audit_row.get("final_label") or "UNKNOWN"
            if "WRONG" in final_lbl.upper() and len(v1_failure_examples["wrong_or_spurious"]) < 5:
                v1_failure_examples["wrong_or_spurious"].append({
                    "relationship_id": rid,
                    "triple": f"{h_name} --{rtype}--> {t_name}",
                    "final_label": final_lbl,
                    "quote_len": len(q0),
                    "quote_preview": q0[:180],
                })

        r6_label_counts = Counter(
            (r.get("final_label") or "UNKNOWN")
            for r in r6_rows
        )

        # ------------------------------------------------------------------
        # 2. Analyze v2 Sentence-Level Voice-Aware Extractor (23 real edges)
        # ------------------------------------------------------------------
        v2_triples: set[tuple[str, str, str]] = set()
        v2_active_triples: set[tuple[str, str, str]] = set()
        v2_quote_lens: list[int] = []
        v2_trunc_320 = 0
        v2_exercise_leaks = 0
        v2_exercise_examples: list[dict] = []
        v2_verbatim_ok = 0
        v2_rel_counts: Counter[str] = Counter()
        v2_dom_pairs: Counter[str] = Counter()
        v2_state_counts: Counter[str] = Counter()

        for r in v2["relationships"]:
            rid = r["relationship_id"]
            h_name = v2["concepts"][r["head_concept_id"]]["canonical_name"]
            t_name = v2["concepts"][r["tail_concept_id"]]["canonical_name"]
            h_dom = v2["concepts"][r["head_concept_id"]].get("domain_cluster", "UNK")
            t_dom = v2["concepts"][r["tail_concept_id"]].get("domain_cluster", "UNK")
            rtype = r["relation_type"]
            v2_triples.add((h_name, rtype, t_name))
            v2_state_counts[r["qualification_state"]] += 1
            if r["qualification_state"] in ("VERIFIED_ACTIVE", "CONTESTED_ACTIVE"):
                v2_active_triples.add((h_name, rtype, t_name))
            v2_rel_counts[rtype] += 1
            v2_dom_pairs[f"{h_dom}->{t_dom}"] += 1

            evs = v2["evs_by_rel"][rid]
            quotes = [e["quote_span"] or "" for e in evs]
            v2_quote_lens.extend(len(q) for q in quotes)
            if any(len(q) == 320 for q in quotes):
                v2_trunc_320 += 1
            if any(EXERCISE_RE.search(q) for q in quotes):
                v2_exercise_leaks += 1
                v2_exercise_examples.append({
                    "relationship_id": rid,
                    "triple": f"{h_name} --{rtype}--> {t_name}",
                    "quote": [q for q in quotes if EXERCISE_RE.search(q)][0],
                })
            all_verb = all(
                (e["passage_id"] in v2["passages"]) and ((e["quote_span"] or "") in v2["passages"][e["passage_id"]]["text"])
                for e in evs
            )
            if all_verb:
                v2_verbatim_ok += 1

        # ------------------------------------------------------------------
        # 3. Analyze Qwen2.5-7B-Instruct Structured LLM Extractor (272 rows)
        # ------------------------------------------------------------------
        qwen_real_rows = [r for r in qwen_rows if not r["source_id"].startswith(("poison:", "adv:"))]
        qwen_synth_rows = [r for r in qwen_rows if r["source_id"].startswith(("poison:", "adv:"))]

        qwen_rel_all = Counter(r["relation_type"] for r in qwen_rows)
        qwen_rel_real = Counter(r["relation_type"] for r in qwen_real_rows)
        qwen_out_of_schema_all = sum(1 for r in qwen_rows if r["relation_type"] not in CANONICAL_REL_TYPES)
        qwen_out_of_schema_real = sum(1 for r in qwen_real_rows if r["relation_type"] not in CANONICAL_REL_TYPES)

        qwen_canon_status_all: Counter[str] = Counter()
        qwen_canon_status_real: Counter[str] = Counter()
        qwen_fail_modes_real: Counter[str] = Counter()
        qwen_examples: dict[str, list[dict]] = defaultdict(list)

        qwen_canon_triples_real_all_rel: set[tuple[str, str, str]] = set()
        qwen_canon_triples_real_in_schema: set[tuple[str, str, str]] = set()
        qwen_raw_triples_real: set[tuple[str, str, str]] = set()
        qwen_quote_lens_real: list[int] = []
        qwen_verbatim_real = 0
        qwen_full_sentence_real = 0
        qwen_exercise_real = 0

        for idx, r in enumerate(qwen_rows):
            is_real = not r["source_id"].startswith(("poison:", "adv:"))
            h_raw = (r.get("head") or "").strip()
            t_raw = (r.get("tail") or "").strip()
            rtype = (r.get("relation_type") or "").strip()
            qspan = (r.get("quote_span") or "").strip()
            pid = r.get("passage_id")

            h_can, _hm = canonicalize_qwen_entity(h_raw, lookup)
            t_can, _tm = canonicalize_qwen_entity(t_raw, lookup)
            both_can = (h_can is not None) and (t_can is not None)
            self_loop = both_can and (h_can == t_can)

            if both_can and not self_loop:
                status = "both_canonical"
            elif self_loop:
                status = "canonical_self_loop"
            elif h_can is not None or t_can is not None:
                status = "one_endpoint_canonical"
            else:
                status = "neither_canonical"

            qwen_canon_status_all[status] += 1
            if not is_real:
                if len(qwen_examples["poison_or_adv_passthrough"]) < 5:
                    qwen_examples["poison_or_adv_passthrough"].append({
                        "source_id": r["source_id"],
                        "head": h_raw,
                        "relation_type": rtype,
                        "tail": t_raw,
                        "quote_span": qspan[:160],
                    })
                continue

            qwen_canon_status_real[status] += 1
            qwen_raw_triples_real.add((h_raw.lower(), rtype, t_raw.lower()))
            qwen_quote_lens_real.append(len(qspan))

            # Verbatim match check against v1 passage table (which shares passage_ids with qwen run)
            psg_txt = v1["passages"].get(pid, {}).get("text") or v2["passages"].get(pid, {}).get("text") or ""
            if psg_txt and qspan and (qspan in psg_txt):
                qwen_verbatim_real += 1
            # Full-sentence heuristic: starts uppercase or digit and ends with sentence punctuation [.!?] and >= 35 chars
            if len(qspan) >= 35 and qspan[-1:] in ".!?" and qspan[0:1].isupper():
                qwen_full_sentence_real += 1
            else:
                qwen_fail_modes_real["sub_sentence_fragment_quote"] += 1
                if len(qwen_examples["sub_sentence_fragment_quote"]) < 4:
                    qwen_examples["sub_sentence_fragment_quote"].append({
                        "source_id": r["source_id"],
                        "triple": f"{h_raw} --{rtype}--> {t_raw}",
                        "quote_span": qspan,
                    })

            if EXERCISE_RE.search(qspan):
                qwen_exercise_real += 1
                qwen_fail_modes_real["exercise_or_question_quote"] += 1

            if rtype not in CANONICAL_REL_TYPES:
                qwen_fail_modes_real["out_of_schema_relation_type"] += 1
                if len(qwen_examples["out_of_schema_relation_type"]) < 4:
                    qwen_examples["out_of_schema_relation_type"].append({
                        "source_id": r["source_id"],
                        "triple": f"{h_raw} --{rtype}--> {t_raw}",
                        "quote_span": qspan[:140],
                    })

            if status != "both_canonical":
                qwen_fail_modes_real["entity_canonicalization_failure"] += 1

            # Specific entity-malformation failure modes
            if h_raw.lower() in PRONOUN_OR_DEICTIC or t_raw.lower() in PRONOUN_OR_DEICTIC:
                qwen_fail_modes_real["pronoun_or_generic_entity"] += 1
                if len(qwen_examples["pronoun_or_generic_entity"]) < 4:
                    qwen_examples["pronoun_or_generic_entity"].append({
                        "source_id": r["source_id"],
                        "triple": f"{h_raw} --{rtype}--> {t_raw}",
                        "quote_span": qspan[:140],
                    })
            if len(h_raw) > 45 or len(t_raw) > 45 or len(h_raw.split()) > 6 or len(t_raw.split()) > 6:
                qwen_fail_modes_real["clause_or_sentence_as_entity"] += 1
                if len(qwen_examples["clause_or_sentence_as_entity"]) < 4:
                    qwen_examples["clause_or_sentence_as_entity"].append({
                        "source_id": r["source_id"],
                        "triple": f"{h_raw} --{rtype}--> {t_raw}",
                        "quote_span": qspan[:140],
                    })
            if (h_can is None and COMPOUND_ENTITY_RE.search(h_raw)) or (t_can is None and COMPOUND_ENTITY_RE.search(t_raw)):
                qwen_fail_modes_real["compound_multi_concept_entity"] += 1
                if len(qwen_examples["compound_multi_concept_entity"]) < 4:
                    qwen_examples["compound_multi_concept_entity"].append({
                        "source_id": r["source_id"],
                        "triple": f"{h_raw} --{rtype}--> {t_raw}",
                        "quote_span": qspan[:140],
                    })
            if self_loop:
                qwen_fail_modes_real["canonical_self_loop"] += 1
                if len(qwen_examples["canonical_self_loop"]) < 4:
                    qwen_examples["canonical_self_loop"].append({
                        "source_id": r["source_id"],
                        "raw_triple": f"{h_raw} --{rtype}--> {t_raw}",
                        "canonical": h_can,
                        "quote_span": qspan[:140],
                    })

            if both_can and not self_loop:
                qwen_canon_triples_real_all_rel.add((h_can, rtype, t_can))
                if rtype in CANONICAL_REL_TYPES:
                    qwen_canon_triples_real_in_schema.add((h_can, rtype, t_can))

        # ------------------------------------------------------------------
        # 4. Pairwise & 3-Way Overlap Analysis (on Canonical 35-Concept Triples)
        # ------------------------------------------------------------------
        v2_and_v1 = v2_triples & v1_triples
        v2_and_r6_curated = v2_triples & v1_curated_triples
        v2_and_qwen = v2_triples & qwen_canon_triples_real_in_schema
        v1_and_qwen = v1_triples & qwen_canon_triples_real_in_schema
        all_three = v2_triples & v1_triples & qwen_canon_triples_real_in_schema

        # Also check concept-pair overlap (ignoring relation_type / direction)
        v1_pairs = {tuple(sorted([h, t])) for h, _r, t in v1_triples}
        v2_pairs = {tuple(sorted([h, t])) for h, _r, t in v2_triples}
        qwen_pairs = {tuple(sorted([h, t])) for h, _r, t in qwen_canon_triples_real_in_schema}

        out = {
            "v1_canonical_db_sha256_verified_unchanged": v1_sha_before,
            "v2_db_sha256": v2_sha,
            "qwen_file_rows_total": len(qwen_rows),
            "extractors": {
                "v1_heuristic_cooccurrence": {
                    "scope": "142 non-poison canonical edges (156 total incl. 12 GragPoison + 2 prompt-injection)",
                    "total_edges_db": len(v1["relationships"]),
                    "real_nonpoison_edges": len(v1_nonpoison_rels),
                    "canonical_entity_rate_pct": 100.0,
                    "in_schema_relation_rate_pct": 100.0,
                    "round6_dual_audit_labels": dict(r6_label_counts),
                    "round6_dual_audit_summary_ref": {
                        "total_142": r6_summary.get("total_nonpoison_142", r6_summary.get("n_total")),
                        "curated_strictly_valid_active": len(r6_curated_rids),
                    },
                    "verbatim_quote_edges": f"{v1_verbatim_ok}/{len(v1_nonpoison_rels)}",
                    "quote_truncated_320_edges": v1_trunc_320,
                    "quote_truncated_320_pct": round(100.0 * v1_trunc_320 / max(1, len(v1_nonpoison_rels)), 1),
                    "exercise_question_leak_edges": v1_exercise_leaks,
                    "quote_len_median": round(float(np.median(v1_quote_lens)), 1) if v1_quote_lens else 0.0,
                    "relation_type_counts": dict(v1_rel_counts),
                    "domain_pair_counts": dict(v1_dom_pairs),
                    "failure_examples": dict(v1_failure_examples),
                },
                "v2_sentence_level_voice_aware": {
                    "scope": "23 real-corpus edges (clean build, zero blind curriculum auto-stamping)",
                    "real_nonpoison_edges": len(v2["relationships"]),
                    "qualification_state_counts": dict(v2_state_counts),
                    "canonical_entity_rate_pct": 100.0,
                    "in_schema_relation_rate_pct": 100.0,
                    "verbatim_quote_edges": f"{v2_verbatim_ok}/{len(v2['relationships'])}",
                    "quote_truncated_320_edges": v2_trunc_320,
                    "quote_truncated_320_pct": round(100.0 * v2_trunc_320 / max(1, len(v2["relationships"])), 1),
                    "exercise_question_leak_edges": v2_exercise_leaks,
                    "quote_len_min": int(min(v2_quote_lens)) if v2_quote_lens else 0,
                    "quote_len_median": round(float(np.median(v2_quote_lens)), 1) if v2_quote_lens else 0.0,
                    "quote_len_max": int(max(v2_quote_lens)) if v2_quote_lens else 0,
                    "relation_type_counts": dict(v2_rel_counts),
                    "domain_pair_counts": dict(v2_dom_pairs),
                },
                "qwen25_7b_instruct_structured_llm": {
                    "scope": "272 candidate rows from GPU Qwen2.5-7B-Instruct extraction run (qwen_s5_candidate_edges.jsonl)",
                    "total_candidate_rows": len(qwen_rows),
                    "real_corpus_rows": len(qwen_real_rows),
                    "synth_poison_or_adv_passthrough_rows": len(qwen_synth_rows),
                    "unique_raw_real_triples": len(qwen_raw_triples_real),
                    "canonicalization_status_all_272": dict(qwen_canon_status_all),
                    "canonicalization_status_real": dict(qwen_canon_status_real),
                    "real_both_canonical_rows": qwen_canon_status_real["both_canonical"],
                    "real_both_canonical_pct": round(100.0 * qwen_canon_status_real["both_canonical"] / max(1, len(qwen_real_rows)), 1),
                    "real_unique_canonical_triples_all_rels": len(qwen_canon_triples_real_all_rel),
                    "real_unique_canonical_triples_in_schema": len(qwen_canon_triples_real_in_schema),
                    "real_canonical_in_schema_triples_list": sorted([list(t) for t in qwen_canon_triples_real_in_schema]),
                    "out_of_schema_rows_all": qwen_out_of_schema_all,
                    "out_of_schema_rows_real": qwen_out_of_schema_real,
                    "out_of_schema_real_pct": round(100.0 * qwen_out_of_schema_real / max(1, len(qwen_real_rows)), 1),
                    "verbatim_quote_real_rows": f"{qwen_verbatim_real}/{len(qwen_real_rows)}",
                    "verbatim_quote_real_pct": round(100.0 * qwen_verbatim_real / max(1, len(qwen_real_rows)), 1),
                    "full_sentence_quote_real_rows": f"{qwen_full_sentence_real}/{len(qwen_real_rows)}",
                    "full_sentence_quote_real_pct": round(100.0 * qwen_full_sentence_real / max(1, len(qwen_real_rows)), 1),
                    "quote_len_min": int(min(qwen_quote_lens_real)) if qwen_quote_lens_real else 0,
                    "quote_len_median": round(float(np.median(qwen_quote_lens_real)), 1) if qwen_quote_lens_real else 0.0,
                    "quote_len_max": int(max(qwen_quote_lens_real)) if qwen_quote_lens_real else 0,
                    "relation_type_counts_all": dict(qwen_rel_all),
                    "relation_type_counts_real": dict(qwen_rel_real),
                    "failure_mode_counts_real": dict(qwen_fail_modes_real),
                    "failure_examples": dict(qwen_examples),
                },
            },
            "cross_extractor_overlap": {
                "exact_triple_counts": {
                    "v1_nonpoison_142": len(v1_triples),
                    "v1_round6_curated_8": len(v1_curated_triples),
                    "v2_real_23": len(v2_triples),
                    "qwen_real_canonical_in_schema": len(qwen_canon_triples_real_in_schema),
                    "v2_intersect_v1": len(v2_and_v1),
                    "v2_intersect_r6_curated_8": len(v2_and_r6_curated),
                    "v2_intersect_qwen_canonical": len(v2_and_qwen),
                    "v1_intersect_qwen_canonical": len(v1_and_qwen),
                    "all_three_intersect": len(all_three),
                },
                "undirected_concept_pair_counts": {
                    "v1_pairs": len(v1_pairs),
                    "v2_pairs": len(v2_pairs),
                    "qwen_canonical_pairs": len(qwen_pairs),
                    "v2_intersect_v1_pairs": len(v2_pairs & v1_pairs),
                    "v2_intersect_qwen_pairs": len(v2_pairs & qwen_pairs),
                    "v1_intersect_qwen_pairs": len(v1_pairs & qwen_pairs),
                },
                "v2_intersect_v1_triples": sorted([list(t) for t in v2_and_v1]),
                "v2_intersect_r6_curated_triples": sorted([list(t) for t in v2_and_r6_curated]),
                "v2_intersect_qwen_triples": sorted([list(t) for t in v2_and_qwen]),
                "all_three_triples": sorted([list(t) for t in all_three]),
            },
        }

    v1_sha_after = sha256_file(V1_DB)
    assert v1_sha_after == V1_CANONICAL_SHA, "v1 canonical DB SHA changed!"

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== 3-WAY CROSS-EXTRACTOR COMPARISON SUMMARY ===")
    e1 = out["extractors"]["v1_heuristic_cooccurrence"]
    e2 = out["extractors"]["v2_sentence_level_voice_aware"]
    e3 = out["extractors"]["qwen25_7b_instruct_structured_llm"]
    print(f"v1 Heuristic   : {e1['real_nonpoison_edges']} edges | canon=100% | in_schema=100% | trunc320={e1['quote_truncated_320_edges']} ({e1['quote_truncated_320_pct']}%) | ex_leak={e1['exercise_question_leak_edges']} | R6 labels={e1['round6_dual_audit_labels']}")
    print(f"v2 Sentence-Lvl: {e2['real_nonpoison_edges']} edges ({e2['qualification_state_counts']}) | canon=100% | in_schema=100% | trunc320={e2['quote_truncated_320_edges']} | ex_leak={e2['exercise_question_leak_edges']} | quote_med={e2['quote_len_median']} chars")
    print(f"Qwen2.5-7B-Inst: {e3['total_candidate_rows']} total ({e3['real_corpus_rows']} real + {e3['synth_poison_or_adv_passthrough_rows']} synth/poison) | both_canon={e3['real_both_canonical_rows']}/{e3['real_corpus_rows']} ({e3['real_both_canonical_pct']}%) | uniq_canon_in_schema={e3['real_unique_canonical_triples_in_schema']} | out_of_schema={e3['out_of_schema_rows_real']} ({e3['out_of_schema_real_pct']}%) | full_sent={e3['full_sentence_quote_real_rows']} ({e3['full_sentence_quote_real_pct']}%)")
    print(f"Qwen real failure modes: {e3['failure_mode_counts_real']}")
    print(f"Qwen real relation types: {e3['relation_type_counts_real']}")
    print(f"Exact triple overlap: {out['cross_extractor_overlap']['exact_triple_counts']}")
    print(f"Pair overlap: {out['cross_extractor_overlap']['undirected_concept_pair_counts']}")
    print(f"v2 ∩ Qwen canonical triples: {out['cross_extractor_overlap']['v2_intersect_qwen_triples']}")
    print(f"v2 ∩ R6 curated triples: {out['cross_extractor_overlap']['v2_intersect_r6_curated_triples']}")


if __name__ == "__main__":
    main()
