#!/usr/bin/env python3
"""
Archipelago F2 — External Downstream GraphRAG Consumer Demo (0 LLM Tokens).

Demonstrates an external NetworkX-based GraphRAG context builder consuming
Archipelago F2's exported audited graph JSON (`schema_version = v1`) before
and after a 1-click curator Quarantine action on a poisoned prerequisite edge.

Usage:
    python3 examples/graphrag_consumer_demo.py
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import networkx as nx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

try:
    from src.api.syllabus_v2 import (
        SyllabusAnalyzeRequest,
        SyllabusAnalyzerService,
        SyllabusQuarantineRequest,
    )
    from src.ingestion.pipeline_v2 import CONCEPT_DOMAIN_BY_ID_V2
except ImportError:
    from archipelago.src.api.syllabus_v2 import (  # type: ignore[no-redef]
        SyllabusAnalyzeRequest,
        SyllabusAnalyzerService,
        SyllabusQuarantineRequest,
    )
    from archipelago.src.ingestion.pipeline_v2 import CONCEPT_DOMAIN_BY_ID_V2  # type: ignore[no-redef]


def build_external_graphrag_context(
    exported_json: dict[str, Any],
    con: sqlite3.Connection,
    target_concept: str,
    target_domain: str = "DB",
    top_k_per_node: int = 2,
) -> dict[str, Any]:
    """Consume Archipelago F2's exported audited graph JSON inside a standalone NetworkX GraphRAG retriever."""
    G = nx.DiGraph()
    active_edges = exported_json.get("active_edges") or [
        e
        for e in exported_json.get("edges", [])
        if e.get("qualification_state") != "REVERSIBLY_QUARANTINED"
    ]
    for e in active_edges:
        rt = e.get("relation_type", "")
        h, t = e["head"], e["tail"]
        if rt in ("prerequisite_of", "precedes_in_syllabus", "part_of"):
            G.add_edge(h, t, relation=rt, state=e.get("qualification_state", ""))
        elif rt in ("uses_method", "implements", "extends"):
            G.add_edge(t, h, relation=rt, state=e.get("qualification_state", ""))

    ancestors = (nx.ancestors(G, target_concept) | {target_concept}) if target_concept in G else {target_concept}
    subG = G.subgraph(ancestors).copy()
    study_order = list(nx.topological_sort(subG)) if nx.is_directed_acyclic_graph(subG) else sorted(ancestors)

    passages: list[dict[str, Any]] = []
    for cname in study_order:
        row = con.execute(
            "SELECT concept_id FROM concepts WHERE canonical_name = ?",
            (cname,),
        ).fetchone()
        if row:
            cid = row[0]
            dom = CONCEPT_DOMAIN_BY_ID_V2.get(cid, "UNKNOWN")
            ps = con.execute(
                """
                SELECT p.passage_id, d.title, substr(p.text, 1, 240)
                FROM concept_mentions cm
                JOIN passages p ON p.passage_id = cm.passage_id
                JOIN documents d ON d.document_id = p.document_id
                WHERE cm.concept_id = ?
                ORDER BY p.passage_id
                LIMIT ?
                """,
                (cid, top_k_per_node),
            ).fetchall()
            for pid, title, snip in ps:
                passages.append({
                    "concept": cname,
                    "domain": dom,
                    "passage_id": pid,
                    "doc_title": title,
                    "snippet": snip.replace("\n", " ").strip(),
                })

    prompt_lines = [
        f"Question: What foundational topics must a student master before {target_concept}?",
        "GraphRAG Study Order: " + " -> ".join(study_order),
        "Active Dependency Triples:",
    ]
    for u, v, d in subG.edges(data=True):
        prompt_lines.append(f"  - {u} --{d['relation']}--> {v} [{d['state']}]")
    prompt_lines.append("Retrieved Corpus Passages:")
    for p in passages:
        prompt_lines.append(f"  [{p['concept']} | {p['domain']} | {p['passage_id']}] {p['snippet']}")
    prompt_text = "\n".join(prompt_lines)

    off_domain = [p for p in passages if p["domain"] != target_domain]
    return {
        "schema_version": exported_json.get("schema_version", "v1"),
        "session_rev": exported_json.get("session_rev"),
        "target_concept": target_concept,
        "subgraph_nodes": study_order,
        "subgraph_edge_count": subG.number_of_edges(),
        "retrieved_passages_total": len(passages),
        "off_domain_contaminated_passages": len(off_domain),
        "off_domain_concepts": sorted({p["concept"] for p in off_domain}),
        "prompt_words": len(prompt_text.split()),
        "prompt_chars": len(prompt_text),
    }


def main() -> None:
    db_path = REPO_ROOT / "data/db/archipelago_f2_v2.sqlite"
    svc = SyllabusAnalyzerService(v2_db_path=db_path, artifacts_dir=db_path.parent)
    try:
        init = svc.analyze_syllabus(
            SyllabusAnalyzeRequest(
                preset_id="database_internals",
                guard_mode="domain_aware_hybrid",
                extraction_mode="hybrid_outline_and_prose",
                include_adversarial_injection=True,
            )
        )
        sid = init["session_id"]
        raft_edge = next(
            e for e in init["edges"] if e["head"] == "Raft Consensus" and e["tail"] == "B-Tree Indexing"
        )
        export_fn = getattr(svc, "export_session_graph", None) or getattr(svc, "export_audited_graph", None)

        # Before audit (poisoned edge active in exported JSON)
        resp_poison = svc.mutate_session_quarantine(
            SyllabusQuarantineRequest(
                session_id=sid, relationship_id=raft_edge["relationship_id"], action="REINSTATED"
            )
        )
        exp_poison = export_fn(sid) if export_fn else {
            "schema_version": "v1",
            "session_rev": resp_poison["session_rev"],
            "active_edges": [
                e for e in resp_poison["edges"] if e["qualification_state"] != "REVERSIBLY_QUARANTINED"
            ],
        }

        # After 1-click curator Quarantine
        t0 = time.perf_counter()
        resp_clean = svc.mutate_session_quarantine(
            SyllabusQuarantineRequest(
                session_id=sid, relationship_id=raft_edge["relationship_id"], action="QUARANTINED"
            )
        )
        q_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        exp_clean = export_fn(sid) if export_fn else {
            "schema_version": "v1",
            "session_rev": resp_clean["session_rev"],
            "active_edges": [
                e for e in resp_clean["edges"] if e["qualification_state"] != "REVERSIBLY_QUARANTINED"
            ],
        }

        with tempfile.TemporaryDirectory() as td:
            ro_db = Path(td) / "v2_ro.sqlite"
            shutil.copy2(db_path, ro_db)
            con = sqlite3.connect(f"file:{ro_db}?mode=ro", uri=True)
            try:
                before = build_external_graphrag_context(exp_poison, con, "Query Optimization")
                after = build_external_graphrag_context(exp_clean, con, "Query Optimization")
            finally:
                con.close()
    finally:
        svc.close()

    result = {
        "consumer": "Standalone NetworkX GraphRAG Context Builder (0 LLM tokens)",
        "exported_schema_version": after["schema_version"],
        "target_query": "What foundational topics must a student master before Query Optimization?",
        "quarantined_edge": "Raft Consensus --prerequisite_of--> B-Tree Indexing",
        "quarantine_toggle_ms": q_ms,
        "before_quarantine_poisoned": before,
        "after_quarantine_audited": after,
        "delta": {
            "nodes_removed": [n for n in before["subgraph_nodes"] if n not in after["subgraph_nodes"]],
            "edges_removed": before["subgraph_edge_count"] - after["subgraph_edge_count"],
            "off_domain_passages_removed": (
                before["off_domain_contaminated_passages"] - after["off_domain_contaminated_passages"]
            ),
            "prompt_words_saved": before["prompt_words"] - after["prompt_words"],
            "prompt_chars_saved": before["prompt_chars"] - after["prompt_chars"],
        },
    }
    out_file = REPO_ROOT / "results/v6_4_downstream_graphrag_demo.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
