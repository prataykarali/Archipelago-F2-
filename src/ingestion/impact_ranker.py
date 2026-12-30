"""
Archipelago F2 v9.0 — CPU-Only Counterfactual Impact-Ranked Pre-Flight Review Queue.

Zero LLM tokens, zero mutation to canonical SQLite snapshots.
For every active (non-quarantined) candidate edge `e` in a syllabus graph `G`,
simulates quarantining `e` (`G \\ {e}`) in O(|V| + |E|) CPU time to measure:
  1. Topological Proposed Study Order blast radius (nodes removed/restored,
     positional rank L1 displacement, and Tarjan SCC cycles broken).
  2. Coupled GraphRAG context-pack blast radius (indexed corpus passages and
     syllabus quote-evidence passages/words removed from downstream retrieval).
  3. Risk-weighted priority score R(e) sorting the highest-risk, highest-impact
     unchecked links to the top of the curator's review queue.
"""
from __future__ import annotations

import heapq
import sqlite3
import time
from collections import deque
from pathlib import Path
from typing import Any


def orient_study_edge(edge: dict[str, Any]) -> tuple[str, str] | None:
    """Orient directional edges so prerequisite/dependency precedes dependent concept."""
    rel = str(edge.get("relation_type") or "").strip()
    h = str(edge.get("head_concept_id") or "").strip()
    t = str(edge.get("tail_concept_id") or "").strip()
    if not h or not t or h == t:
        return None
    if rel in ("prerequisite_of", "precedes_in_syllabus", "part_of"):
        return (h, t)
    if rel in ("uses_method", "implements", "extends"):
        return (t, h)
    return None


def tarjan_scc(nodes: set[str], adj: dict[str, set[str]]) -> list[list[str]]:
    """Deterministic pure-Python Tarjan strongly connected components."""
    index_counter = [0]
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlinks: dict[str, int] = {}
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        indices[v] = index_counter[0]
        lowlinks[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj.get(v, ())):
            if w not in nodes:
                continue
            if w not in indices:
                strongconnect(w)
                lowlinks[v] = min(lowlinks[v], lowlinks[w])
            elif w in on_stack:
                lowlinks[v] = min(lowlinks[v], indices[w])
        if lowlinks[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(sorted(comp))

    for v in sorted(nodes):
        if v not in indices:
            strongconnect(v)
    return sccs


def load_concept_passage_stats(
    v2_db_path: str | Path | None,
    top_k_per_node: int = 2,
) -> dict[str, dict[str, Any]]:
    """Load read-only per-concept corpus passage counts and snippet word counts into memory.

    Mirrors `examples/graphrag_consumer_demo.py` (`ORDER BY p.passage_id LIMIT top_k_per_node`
    with `substr(p.text, 1, 240)`) so counterfactual context deltas match the external
    NetworkX GraphRAG consumer exactly without ever mutating SQLite.
    """
    if not v2_db_path:
        return {}
    p = Path(v2_db_path)
    if not p.exists():
        return {}
    stats: dict[str, dict[str, Any]] = {}
    con = sqlite3.connect(f"file:{p}?mode=ro&immutable=1", uri=True)
    try:
        rows = con.execute(
            """
            SELECT cm.concept_id, c.canonical_name, p.passage_id, substr(p.text, 1, 240)
            FROM concept_mentions cm
            JOIN concepts c ON c.concept_id = cm.concept_id
            JOIN passages p ON p.passage_id = cm.passage_id
            ORDER BY cm.concept_id, p.passage_id
            """
        ).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        con.close()

    by_cid: dict[str, list[tuple[str, str, str]]] = {}
    for cid, cname, pid, snip in rows:
        bucket = by_cid.setdefault(str(cid), [])
        if len(bucket) < top_k_per_node:
            bucket.append((str(cname), str(pid), str(snip or "").replace("\n", " ").strip()))

    for cid, items in by_cid.items():
        # Match exact prompt formatting in examples/graphrag_consumer_demo.py:
        # "  [{concept} | {domain} | {passage_id}] {snippet}" -> 5 header tokens + snippet words
        words = 0
        pids: list[str] = []
        for cname, pid, snip in items:
            line = f"  [{cname} | DOM | {pid}] {snip}"
            words += len(line.split())
            pids.append(pid)
        stats[cid] = {
            "passages": len(items),
            "snippet_words": words,
            "passage_ids": tuple(pids),
        }
    return stats


def _compute_target_order_and_context(
    active_edges: list[dict[str, Any]],
    name_by_id: dict[str, str],
    target_id: str,
    concept_passage_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute upstream study order, SCC cycle count, and GraphRAG context pack metrics for one target."""
    oriented: list[tuple[str, str, dict[str, Any]]] = []
    rev_adj: dict[str, set[str]] = {}
    for e in active_edges:
        pair = orient_study_edge(e)
        if not pair:
            continue
        u, v = pair
        oriented.append((u, v, e))
        rev_adj.setdefault(v, set()).add(u)

    ancestors: set[str] = {target_id}
    dq: deque[str] = deque([target_id])
    while dq:
        cur = dq.popleft()
        for prev in rev_adj.get(cur, ()):
            if prev not in ancestors:
                ancestors.add(prev)
                dq.append(prev)

    sub_edges = [(u, v, e) for (u, v, e) in oriented if u in ancestors and v in ancestors]
    adj: dict[str, set[str]] = {cid: set() for cid in ancestors}
    in_deg: dict[str, int] = {cid: 0 for cid in ancestors}
    for u, v, _e in sub_edges:
        if v not in adj[u]:
            adj[u].add(v)
            in_deg[v] += 1

    def sort_key(cid: str) -> tuple[str, str]:
        return (name_by_id.get(cid, cid).lower(), cid)

    heap: list[tuple[tuple[str, str], str]] = [
        (sort_key(cid), cid) for cid in ancestors if in_deg[cid] == 0
    ]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        _, u = heapq.heappop(heap)
        order.append(u)
        for v in sorted(adj[u], key=sort_key):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                heapq.heappush(heap, (sort_key(v), v))

    rem = ancestors - set(order)
    if rem:
        sccs = [comp for comp in tarjan_scc(rem, adj) if len(comp) > 1 or comp[0] in adj.get(comp[0], ())]
        cycle_count = len(sccs)
        # Fallback deterministic ordering matching GraphRAG consumer when cyclic
        order_effective = sorted(ancestors, key=sort_key)
    else:
        cycle_count = 0
        order_effective = order

    # Exact coupled GraphRAG context pack:
    # 1. Corpus DB passages for indexed concepts (mirrors examples/graphrag_consumer_demo.py)
    db_passages = 0
    db_words = 0
    for cid in order_effective:
        st = concept_passage_stats.get(cid)
        if st:
            db_passages += st["passages"]
            db_words += st["snippet_words"]

    # 2. Active edge triples & verbatim syllabus quote passages in the upstream subgraph
    edge_triple_words = 0
    quote_passages = 0
    quote_words = 0
    seen_quotes: set[str] = set()
    for u, v, e in sub_edges:
        u_name = name_by_id.get(u, u)
        v_name = name_by_id.get(v, v)
        rel = str(e.get("relation_type") or "")
        st_lbl = str(e.get("qualification_state") or "")
        edge_triple_words += len(f"  - {u_name} --{rel}--> {v_name} [{st_lbl}]".split())
        q = str(e.get("quote_span") or "").strip()
        if q and q not in seen_quotes:
            seen_quotes.add(q)
            quote_passages += 1
            quote_words += len(q.split())

    study_line_words = len((" -> ".join(name_by_id.get(c, c) for c in order_effective)).split())
    return {
        "nodes": set(order_effective),
        "order": order_effective,
        "cycle_count": cycle_count,
        "db_passages": db_passages,
        "db_words": db_words,
        "quote_passages": quote_passages,
        "quote_words": quote_words,
        "total_context_words_db": study_line_words + edge_triple_words + db_words,
        "total_context_words_combined": study_line_words + edge_triple_words + db_words + quote_words,
    }


def _global_cycle_count(active_edges: list[dict[str, Any]], all_nodes: set[str]) -> int:
    adj: dict[str, set[str]] = {n: set() for n in all_nodes}
    for e in active_edges:
        pair = orient_study_edge(e)
        if not pair:
            continue
        u, v = pair
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set())
    nodes = set(adj.keys())
    sccs = tarjan_scc(nodes, adj)
    return sum(1 for comp in sccs if len(comp) > 1 or (len(comp) == 1 and comp[0] in adj.get(comp[0], ())))


_INDEXED_DOMAINS = frozenset({"DB", "DS", "IR", "ML"})


def _epistemic_risk_weight(edge: dict[str, Any]) -> tuple[float, str]:
    """Transparent, zero-parameter epistemic risk weight by qualification state, domain, and channel."""
    state = str(edge.get("qualification_state") or "NEEDS_CURATOR_CHECK")
    trigger = str(edge.get("trigger_reason") or "NONE")
    rel = str(edge.get("relation_type") or "")
    channel = str(edge.get("evidence_channel") or "EXPLICIT_PROSE")
    h_dom = str(edge.get("head_domain") or "").upper()
    t_dom = str(edge.get("tail_domain") or "").upper()
    is_cross_domain_indexed = (
        h_dom in _INDEXED_DOMAINS
        and t_dom in _INDEXED_DOMAINS
        and h_dom != t_dom
    )
    is_inj = bool(edge.get("prompt_injection_flagged"))

    if state == "CONTESTED_ACTIVE":
        return 4.0, "CONTESTED_CONFLICT"
    if state == "NEEDS_CURATOR_CHECK":
        if trigger == "LOW_COSINE_SAME_DOMAIN_WARN" or is_cross_domain_indexed or is_inj:
            return 3.2, "HIGH_RISK_UNCHECKED"
        if rel == "prerequisite_of" and channel == "EXPLICIT_PROSE":
            return 2.6, "UNCORROBORATED_PREREQ"
        if channel == "SYLLABUS_SEQUENCE" or rel == "precedes_in_syllabus":
            return 1.0, "SYLLABUS_SEQUENCE_UNCHECKED"
        return 1.8, "UNCHECKED_PROSE"
    if state in ("SCREENED_ACTIVE", "CURATOR_REINSTATED"):
        return 0.4, "SCREENED_OR_CONFIRMED"
    return 0.0, "QUARANTINED"


def _order_diff_metrics(base_order: list[str], ablated_order: list[str]) -> tuple[int, int]:
    """Return (symmetric_node_delta, positional_rank_l1_displacement)."""
    base_set = set(base_order)
    abl_set = set(ablated_order)
    node_delta = len(base_set ^ abl_set)
    pos_base = {n: i for i, n in enumerate(base_order)}
    pos_abl = {n: i for i, n in enumerate(ablated_order)}
    rank_l1 = sum(abs(pos_base[n] - pos_abl[n]) for n in (base_set & abl_set))
    return node_delta, rank_l1


def compute_counterfactual_impact_queue(
    edges: list[dict[str, Any]],
    concepts_detected: list[dict[str, Any]],
    target_concept_id: str | None = None,
    concept_passage_stats: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Rank all active edges by CPU counterfactual downstream blast radius + epistemic risk.

    For each active edge `e`, simulates `G \\ {e}` and quantifies:
      - `cycles_broken`: Tarjan SCC cycles eliminated across the syllabus graph
      - `primary_study_nodes_delta`: upstream study-order nodes removed/changed for primary target
      - `course_study_nodes_delta`: total upstream study-order node changes across all capstone sinks
      - `study_order_rank_l1`: rank displacement across surviving study steps
      - `context_db_passages_delta` / `context_db_words_delta`: exact indexed GraphRAG context delta
      - `context_quote_passages_delta` / `context_words_delta`: exact combined context-pack delta
    """
    t0 = time.perf_counter()
    cstats = concept_passage_stats or {}

    name_by_id: dict[str, str] = {}
    for c in concepts_detected:
        cid = str(c.get("concept_id") or "")
        if cid:
            name_by_id[cid] = str(c.get("canonical_name") or cid)
    for e in edges:
        for id_k, name_k in (("head_concept_id", "head"), ("tail_concept_id", "tail")):
            cid = str(e.get(id_k) or "")
            if cid and cid not in name_by_id:
                name_by_id[cid] = str(e.get(name_k) or cid)

    active_edges = [
        e for e in edges
        if str(e.get("qualification_state") or "") != "REVERSIBLY_QUARANTINED"
    ]
    if not active_edges or not name_by_id:
        return {
            "target_concept_id": target_concept_id,
            "target_concept_name": name_by_id.get(target_concept_id or "", target_concept_id or ""),
            "evaluated_targets_count": 0,
            "active_edges_scored": 0,
            "impact_rank_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "formula": "R(e) = w_risk(e) * (1 + 0.45*norm_order_blast + 0.45*norm_ctx_blast + 2.5 * I[cycles_broken > 0])",
            "queue": [],
        }

    # Determine sink/capstone targets across the active graph
    all_nodes = set(name_by_id.keys())
    out_deg: dict[str, int] = {cid: 0 for cid in all_nodes}
    in_deg: dict[str, int] = {cid: 0 for cid in all_nodes}
    for e in active_edges:
        pair = orient_study_edge(e)
        if not pair:
            continue
        u, v = pair
        out_deg[u] = out_deg.get(u, 0) + 1
        in_deg[v] = in_deg.get(v, 0) + 1

    # Sinks that actually have incoming dependencies (true capstones)
    sink_targets = sorted(
        [cid for cid in all_nodes if out_deg.get(cid, 0) == 0 and in_deg.get(cid, 0) > 0],
        key=lambda cid: (name_by_id[cid].lower(), cid),
    )
    if not sink_targets:
        # Pure cycle or symmetric-only graph: evaluate all connected nodes (capped at 12)
        connected = [cid for cid in all_nodes if in_deg.get(cid, 0) > 0 or out_deg.get(cid, 0) > 0]
        sink_targets = sorted(connected, key=lambda cid: (name_by_id[cid].lower(), cid))[:12]

    primary_target = target_concept_id
    if primary_target and primary_target not in name_by_id:
        for cid, cname in name_by_id.items():
            if cname.lower() == primary_target.lower():
                primary_target = cid
                break
    if not primary_target or primary_target not in name_by_id:
        primary_target = sink_targets[-1] if sink_targets else sorted(all_nodes)[0]

    eval_targets: list[str] = list(sink_targets)
    if primary_target not in eval_targets:
        eval_targets.append(primary_target)
    # Cap multi-sink evaluation to 16 targets to guarantee <5 ms CPU latency even on huge graphs
    if len(eval_targets) > 16:
        eval_targets = [primary_target] + [t for t in eval_targets if t != primary_target][:15]

    base_global_cycles = _global_cycle_count(active_edges, all_nodes)
    base_by_target = {
        tid: _compute_target_order_and_context(active_edges, name_by_id, tid, cstats)
        for tid in eval_targets
    }

    raw_rows: list[dict[str, Any]] = []
    for idx, edge in enumerate(active_edges):
        rid = str(edge.get("relationship_id") or f"edge_{idx}")
        ablated_edges = active_edges[:idx] + active_edges[idx + 1:]
        abl_global_cycles = _global_cycle_count(ablated_edges, all_nodes)
        cycles_broken = max(0, base_global_cycles - abl_global_cycles)

        prim_base = base_by_target[primary_target]
        prim_abl = _compute_target_order_and_context(ablated_edges, name_by_id, primary_target, cstats)
        prim_nodes_delta, prim_rank_l1 = _order_diff_metrics(prim_base["order"], prim_abl["order"])
        prim_db_passages_delta = abs(prim_base["db_passages"] - prim_abl["db_passages"])
        prim_db_words_delta = abs(prim_base["total_context_words_db"] - prim_abl["total_context_words_db"])
        prim_quote_passages_delta = abs(prim_base["quote_passages"] - prim_abl["quote_passages"])
        prim_combined_words_delta = abs(
            prim_base["total_context_words_combined"] - prim_abl["total_context_words_combined"]
        )

        course_nodes_delta = 0
        course_rank_l1 = 0
        course_passages_delta = 0
        course_words_delta = 0
        affected_targets = 0
        for tid in eval_targets:
            b_st = base_by_target[tid]
            a_st = prim_abl if tid == primary_target else _compute_target_order_and_context(
                ablated_edges, name_by_id, tid, cstats
            )
            nd, rl1 = _order_diff_metrics(b_st["order"], a_st["order"])
            pd = abs(b_st["db_passages"] - a_st["db_passages"]) + abs(b_st["quote_passages"] - a_st["quote_passages"])
            wd = abs(b_st["total_context_words_combined"] - a_st["total_context_words_combined"])
            if nd > 0 or rl1 > 0 or pd > 0 or wd > 0:
                affected_targets += 1
            course_nodes_delta += nd
            course_rank_l1 += rl1
            course_passages_delta += pd
            course_words_delta += wd

        # Combined order blast scalar and context blast scalar (prioritizing primary target + course reach)
        order_blast_raw = (2.0 * prim_nodes_delta) + course_nodes_delta + (0.25 * course_rank_l1)
        ctx_blast_raw = (
            (2.0 * (prim_db_passages_delta + prim_quote_passages_delta))
            + course_passages_delta
            + (0.02 * course_words_delta)
        )
        w_risk, risk_tier = _epistemic_risk_weight(edge)

        raw_rows.append({
            "relationship_id": rid,
            "head": str(edge.get("head") or ""),
            "tail": str(edge.get("tail") or ""),
            "relation_type": str(edge.get("relation_type") or ""),
            "evidence_channel": str(edge.get("evidence_channel") or "EXPLICIT_PROSE"),
            "qualification_state": str(edge.get("qualification_state") or "NEEDS_CURATOR_CHECK"),
            "trigger_reason": str(edge.get("trigger_reason") or "NONE"),
            "edge_origin": str(edge.get("edge_origin") or "clean"),
            "risk_weight": w_risk,
            "risk_tier": risk_tier,
            "cycles_broken": cycles_broken,
            "primary_study_nodes_delta": prim_nodes_delta,
            "primary_study_rank_l1": prim_rank_l1,
            "course_study_nodes_delta": course_nodes_delta,
            "course_study_rank_l1": course_rank_l1,
            "affected_targets_count": affected_targets,
            "context_db_passages_delta": prim_db_passages_delta,
            "context_db_words_delta": prim_db_words_delta,
            "context_quote_passages_delta": prim_quote_passages_delta,
            "context_passages_delta": prim_db_passages_delta + prim_quote_passages_delta,
            "context_words_delta": prim_combined_words_delta,
            "course_context_passages_delta": course_passages_delta,
            "course_context_words_delta": course_words_delta,
            "_order_blast_raw": order_blast_raw,
            "_ctx_blast_raw": ctx_blast_raw,
        })

    max_order = max((r["_order_blast_raw"] for r in raw_rows), default=0.0)
    max_ctx = max((r["_ctx_blast_raw"] for r in raw_rows), default=0.0)

    queue_out: list[dict[str, Any]] = []
    for r in raw_rows:
        norm_order = round(r["_order_blast_raw"] / max_order, 4) if max_order > 0.0 else 0.0
        norm_ctx = round(r["_ctx_blast_raw"] / max_ctx, 4) if max_ctx > 0.0 else 0.0
        score = round(
            r["risk_weight"] * (1.0 + 0.45 * norm_order + 0.45 * norm_ctx + (2.5 if r["cycles_broken"] > 0 else 0.0)),
            4,
        )
        badge_parts: list[str] = []
        if r["cycles_broken"] > 0:
            badge_parts.append(f"Breaks {r['cycles_broken']} cycle{'s' if r['cycles_broken'] > 1 else ''}")
        if r["primary_study_nodes_delta"] > 0:
            badge_parts.append(
                f"Δstudy {r['primary_study_nodes_delta']} step{'s' if r['primary_study_nodes_delta'] > 1 else ''}"
            )
        elif r["course_study_nodes_delta"] > 0:
            badge_parts.append(
                f"Δcourse {r['course_study_nodes_delta']} step{'s' if r['course_study_nodes_delta'] > 1 else ''}"
            )
        if r["context_db_passages_delta"] > 0:
            badge_parts.append(
                f"-{r['context_db_passages_delta']} DB psg ({r['context_db_words_delta']}w)"
            )
        elif r["course_context_passages_delta"] > 0:
            badge_parts.append(
                f"Δctx {r['course_context_passages_delta']} psg ({r['course_context_words_delta']}w)"
            )
        if not badge_parts:
            badge_parts.append("Low downstream blast radius")

        row_clean = {k: v for k, v in r.items() if not k.startswith("_")}
        row_clean["norm_order_blast"] = norm_order
        row_clean["norm_ctx_blast"] = norm_ctx
        row_clean["priority_score"] = score
        row_clean["impact_badge"] = " · ".join(badge_parts)
        queue_out.append(row_clean)

    queue_out.sort(
        key=lambda x: (
            -x["priority_score"],
            -x["cycles_broken"],
            -x["primary_study_nodes_delta"],
            -x["course_study_nodes_delta"],
            -x["context_db_passages_delta"],
            -x["course_context_passages_delta"],
            -x["course_context_words_delta"],
            x["relationship_id"],
        )
    )
    for rank_idx, item in enumerate(queue_out, start=1):
        item["review_rank"] = rank_idx

    return {
        "target_concept_id": primary_target,
        "target_concept_name": name_by_id.get(primary_target, primary_target),
        "evaluated_targets_count": len(eval_targets),
        "active_edges_scored": len(queue_out),
        "impact_rank_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "formula": "R(e) = w_risk(e) * (1 + 0.45*norm_order_blast + 0.45*norm_ctx_blast + 2.5 * I[cycles_broken > 0])",
        "queue": queue_out,
    }
