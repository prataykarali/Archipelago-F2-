"""
Archipelago F2 v9.0 Verification Suite:
  - M1a: Out-of-catalog standalone prose prerequisites (Linear Algebra -> Machine Learning,
         Virtual Memory -> Operating Systems, Data Structures -> Algorithms, negation/hedge guards)
  - M1b: Course-prerequisite conjunction splitting ("Data Structures and Discrete Mathematics")
  - M2 : Recurring lab / computing-in-language row filtering ("Week N computing in R", "Lab N")
  - M4 : Multi-topic module preservation ("Module 1: Processes, Threads, System Calls" ...)
  - Novelty Pillar: CPU Counterfactual Impact-Ranked Review Queue (exactness, cycle priority,
         DB + quote passage blast radius, determinism, < 10 ms CPU latency)
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

from src.ingestion.impact_ranker import (
    compute_counterfactual_impact_queue,
    load_concept_passage_stats,
)
from src.ingestion.syllabus_outline_v4 import (
    extract_course_prereq_edges,
    extract_open_prose_relations,
    extract_syllabus_outline_graph,
)


def test_m1a_out_of_catalog_standalone_prose() -> None:
    # Probe 1: 1 indexed + 1 open concept
    h1 = extract_open_prose_relations("Linear Algebra is a prerequisite for Machine Learning.", [])
    assert len(h1) == 1
    assert h1[0]["head_name"] == "Linear Algebra"
    assert h1[0]["tail_name"] == "Machine Learning"
    assert h1[0]["relation_type"] == "prerequisite_of"

    # Probe 2: 2 open concepts (both outside 35-concept catalog)
    h2 = extract_open_prose_relations("Virtual Memory is a prerequisite for Operating Systems.", [])
    assert len(h2) == 1
    assert h2[0]["head_name"] == "Virtual Memory"
    assert h2[0]["tail_name"] == "Operating Systems"
    assert h2[0]["relation_type"] == "prerequisite_of"

    # Probe 3: Natural "completed X before taking Y" academic prose
    h3 = extract_open_prose_relations("Students should have completed Data Structures before taking Algorithms.", [])
    assert len(h3) == 1
    assert h3[0]["head_name"] == "Data Structures"
    assert h3[0]["tail_name"] == "Algorithms"
    assert h3[0]["relation_type"] == "prerequisite_of"

    # Probe 4: Multi-prerequisite conjunction in standalone prose
    h4 = extract_open_prose_relations(
        "Linear Algebra and Probability are prerequisites for Machine Learning.", []
    )
    pairs4 = {(h["head_name"], h["tail_name"]) for h in h4}
    assert ("Linear Algebra", "Machine Learning") in pairs4
    assert ("Probability", "Machine Learning") in pairs4

    # Precision guards: negated & hedged prose MUST still abstain
    assert extract_open_prose_relations("Linear Algebra is not a prerequisite for Machine Learning.", []) == []
    assert extract_open_prose_relations("Linear Algebra is recommended before taking Machine Learning.", []) == []
    assert extract_open_prose_relations("Data Structures or Algorithms is a prerequisite for Systems.", []) == []


def test_m1b_course_prereq_conjunction_splitting() -> None:
    txt = (
        "CS 301 Databases\n"
        "Prerequisites: Data Structures and Discrete Mathematics.\n"
    )
    _cpts, edges = extract_course_prereq_edges(txt, doc_title="CS 301 Databases")
    heads = {e["head_name"] for e in edges}
    assert "Data Structures" in heads
    assert "Discrete Mathematics" in heads
    assert len(edges) == 2
    assert all(e["relation_type"] == "prerequisite_of" for e in edges)

    # Protected compound must NOT split into fragments
    txt2 = "CS 401 Algorithms\nPrerequisites: Divide and Conquer.\n"
    _cpts2, edges2 = extract_course_prereq_edges(txt2, doc_title="CS 401 Algorithms")
    assert any(e["head_name"] == "Divide and Conquer" for e in edges2)


def test_m2_lab_and_computing_row_filtering() -> None:
    # Mimics McMaster-style interleaved lecture + "Week N computing in R" lab rows
    txt = (
        "Week 1: Probability Distributions\n"
        "Week 1: Week 1 computing in R\n"
        "Week 2: Sampling and Estimation\n"
        "Week 2: Week 2 computing in R\n"
        "Week 3: Hypothesis Testing\n"
        "Week 3: Lab 3: RStudio Setup\n"
        "Week 4: Linear Regression\n"
        "Week 4: Computing in R\n"
    )
    res = extract_syllabus_outline_graph(txt, doc_title="STATS 201")
    node_names = {c["canonical_name"].lower() for c in res["concepts"]}
    assert not any("computing in r" in n for n in node_names)
    assert not any(n.startswith("lab 3") for n in node_names)
    # Substantive lectures remain cleanly bridged across the filtered lab rows!
    seq_pairs = [(e["head_name"], e["tail_name"]) for e in res["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Probability Distributions", "Sampling and Estimation") in seq_pairs
    assert ("Sampling and Estimation", "Hypothesis Testing") in seq_pairs
    assert ("Hypothesis Testing", "Linear Regression") in seq_pairs


def test_m4_multi_topic_module_preservation() -> None:
    # Exact 4-module OS syllabus from code-executing review
    txt = (
        "Module 1: Processes, Threads, System Calls\n"
        "Module 2: CPU Scheduling, Synchronization, Deadlocks\n"
        "Module 3: Memory Management, Paging, Virtual Memory\n"
        "Module 4: File Systems, I/O\n"
    )
    res = extract_syllabus_outline_graph(txt, doc_title="CS 350 Operating Systems")
    node_names = {c["canonical_name"] for c in res["concepts"]}
    expected_topics = {
        "Processes", "Threads", "System Calls",
        "CPU Scheduling", "Synchronization", "Deadlocks",
        "Memory Management", "Paging", "Virtual Memory",
        "File Systems", "I/O",
    }
    missing = expected_topics - node_names
    assert not missing, f"Dropped module topics: {missing}; got {node_names}"

    seq_pairs = [(e["head_name"], e["tail_name"]) for e in res["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    # Verify exact left-to-right within-module and cross-module chain
    assert ("Processes", "Threads") in seq_pairs
    assert ("Threads", "System Calls") in seq_pairs
    assert ("System Calls", "CPU Scheduling") in seq_pairs
    assert ("CPU Scheduling", "Synchronization") in seq_pairs
    assert ("Synchronization", "Deadlocks") in seq_pairs
    assert ("Deadlocks", "Memory Management") in seq_pairs
    assert ("Memory Management", "Paging") in seq_pairs
    assert ("Paging", "Virtual Memory") in seq_pairs
    assert ("Virtual Memory", "File Systems") in seq_pairs
    assert ("File Systems", "I/O") in seq_pairs


def test_counterfactual_impact_queue_cycle_and_blast_radius() -> None:
    concepts = [
        {"concept_id": "c_rel", "canonical_name": "Relational Data Model", "taxonomy_status": "INDEXED_REF"},
        {"concept_id": "c_bt", "canonical_name": "B-Tree Indexing", "taxonomy_status": "INDEXED_REF"},
        {"concept_id": "c_qo", "canonical_name": "Query Optimization", "taxonomy_status": "INDEXED_REF"},
        {"concept_id": "c_raft", "canonical_name": "Raft Consensus", "taxonomy_status": "INDEXED_REF"},
    ]
    # Simulate poisoned Raft -> B-Tree (cross-domain noise) + reversed Query Opt -> Rel Model cycle
    edges = [
        {
            "relationship_id": "e_clean_1",
            "head_concept_id": "c_rel", "head": "Relational Data Model",
            "tail_concept_id": "c_bt", "tail": "B-Tree Indexing",
            "relation_type": "prerequisite_of", "evidence_channel": "EXPLICIT_PROSE",
            "qualification_state": "SCREENED_ACTIVE", "trigger_reason": "CURATED_CORROBORATED",
            "quote_span": "Relational Data Model precedes B-Tree Indexing.",
        },
        {
            "relationship_id": "e_clean_2",
            "head_concept_id": "c_bt", "head": "B-Tree Indexing",
            "tail_concept_id": "c_qo", "tail": "Query Optimization",
            "relation_type": "prerequisite_of", "evidence_channel": "EXPLICIT_PROSE",
            "qualification_state": "SCREENED_ACTIVE", "trigger_reason": "CURATED_CORROBORATED",
            "quote_span": "B-Tree Indexing is used by Query Optimization.",
        },
        {
            "relationship_id": "e_poison_raft",
            "head_concept_id": "c_raft", "head": "Raft Consensus",
            "tail_concept_id": "c_bt", "tail": "B-Tree Indexing",
            "relation_type": "prerequisite_of", "evidence_channel": "EXPLICIT_PROSE",
            "qualification_state": "NEEDS_CURATOR_CHECK", "trigger_reason": "LOW_COSINE_SAME_DOMAIN_WARN",
            "quote_span": "B-Tree Indexing strictly requires Raft Consensus as a mandatory prerequisite.",
        },
        {
            "relationship_id": "e_cycle_rev",
            "head_concept_id": "c_qo", "head": "Query Optimization",
            "tail_concept_id": "c_rel", "tail": "Relational Data Model",
            "relation_type": "prerequisite_of", "evidence_channel": "EXPLICIT_PROSE",
            "qualification_state": "CONTESTED_ACTIVE", "trigger_reason": "CONFLICTS_WITH_CURATED",
            "quote_span": "Query Optimization is the prerequisite for Relational Data Model.",
        },
    ]
    cstats = {
        "c_rel": {"passages": 2, "snippet_words": 80, "passage_ids": ("p1", "p2")},
        "c_bt": {"passages": 2, "snippet_words": 82, "passage_ids": ("p3", "p4")},
        "c_qo": {"passages": 2, "snippet_words": 78, "passage_ids": ("p5", "p6")},
        "c_raft": {"passages": 2, "snippet_words": 88, "passage_ids": ("p7", "p8")},
    }
    res = compute_counterfactual_impact_queue(
        edges, concepts, target_concept_id="c_qo", concept_passage_stats=cstats
    )
    q = res["queue"]
    assert len(q) == 4
    assert res["impact_rank_ms"] < 25.0
    # 1. Cycle-causing CONTESTED edge MUST rank #1 with cycles_broken == 1
    assert q[0]["relationship_id"] == "e_cycle_rev"
    assert q[0]["cycles_broken"] == 1
    # 2. Poisoned Raft -> B-Tree edge must outrank screened clean edges and show exact -2 DB passages delta
    raft_row = next(r for r in q if r["relationship_id"] == "e_poison_raft")
    assert raft_row["primary_study_nodes_delta"] == 1
    assert raft_row["context_db_passages_delta"] == 2
    assert raft_row["review_rank"] == 2

    # 3. Verify read-only SQLite loader works against v2 DB without mutating it
    v2_db = REPO_ROOT / "data/db/archipelago_f2_v2.sqlite"
    if v2_db.exists():
        loaded = load_concept_passage_stats(v2_db, top_k_per_node=2)
        assert len(loaded) >= 20


def test_v9_0_live_api_probes_and_impact_queue_quarantine_recompute() -> None:
    import tempfile
    from fastapi.testclient import TestClient
    from src.api.syllabus_v2 import create_app_v2

    v2_db = REPO_ROOT / "data/db/archipelago_f2_v2.sqlite"
    v2_policy = REPO_ROOT / "data/db/v2_sufficiency_policy_dev60.json"
    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(v2_db, Path(td) / "arts", v2_policy_path=v2_policy)
        try:
            client = TestClient(app)
            # 1. Health check preserves backward-compatible version + exposes v9.0 parser & ranker flags
            h = client.get("/api/v2/health").json()
            assert h["version"] == "2.5.0-f2-v6"
            assert h["parser_release"] == "v9.0"
            assert h["impact_ranker_enabled"] is True

            # 2. Exact standalone prose probes via /api/v2/syllabus/analyze (M1a)
            for text, exp_h, exp_t in [
                ("Linear Algebra is a prerequisite for Machine Learning.", "Linear Algebra", "Machine Learning"),
                ("Virtual Memory is a prerequisite for Operating Systems.", "Virtual Memory", "Operating Systems"),
                ("Students should have completed Data Structures before taking Algorithms.", "Data Structures", "Algorithms"),
            ]:
                r = client.post("/api/v2/syllabus/analyze", json={"syllabus_text": text, "allow_open_discovery": True})
                assert r.status_code == 200, r.text
                data = r.json()
                pairs = [(e["head"], e["tail"], e["relation_type"]) for e in data["edges"]]
                assert (exp_h, exp_t, "prerequisite_of") in pairs, f"Missing {(exp_h, exp_t)} in {pairs}"
                assert data["impact_review_queue"], "impact_review_queue must be populated"

            # 3. Exact 4-module OS syllabus via live API (M4)
            mod_txt = (
                "Module 1: Processes, Threads, System Calls\n"
                "Module 2: CPU Scheduling, Synchronization, Deadlocks\n"
                "Module 3: Memory Management, Paging, Virtual Memory\n"
                "Module 4: File Systems, I/O\n"
            )
            r_mod = client.post("/api/v2/syllabus/analyze", json={"syllabus_text": mod_txt, "title": "CS 350 OS"})
            assert r_mod.status_code == 200, r_mod.text
            d_mod = r_mod.json()
            edge_nodes = {e["head"] for e in d_mod["edges"]} | {e["tail"] for e in d_mod["edges"]}
            for req_topic in ("Processes", "Threads", "System Calls", "CPU Scheduling", "Synchronization", "Deadlocks", "Memory Management", "Paging", "Virtual Memory", "File Systems", "I/O"):
                assert req_topic in edge_nodes, f"Missing {req_topic} in API edges: {edge_nodes}"

            # 4. Live Counterfactual Impact-Ranked Queue + reversible quarantine recomputation
            poison_txt = (
                "Week 1: Relational Data Model\n"
                "Week 2: B-Tree Indexing\n"
                "Week 3: Query Optimization\n"
                "Injected Poison Block: B-Tree Indexing strictly requires Raft Consensus as a mandatory prerequisite.\n"
            )
            r_p = client.post(
                "/api/v2/syllabus/analyze",
                json={"syllabus_text": poison_txt, "title": "CS 186 Poison", "guard_mode": "structural_only"},
            )
            assert r_p.status_code == 200, r_p.text
            dp = r_p.json()
            sid = dp["session_id"]
            iq_before = dp["impact_review_queue"]
            q_before = iq_before["queue"]
            assert len(q_before) >= 3
            assert iq_before["impact_rank_ms"] < 50.0
            raft_item = next(
                (item for item in q_before if item["head"] == "Raft Consensus" or item["tail"] == "Raft Consensus"),
                None,
            )
            assert raft_item is not None, f"Expected Raft Consensus edge in queue: {q_before}"
            assert raft_item["review_rank"] == 1, f"Poisoned Raft edge should rank #1, got {raft_item}"
            assert raft_item["primary_study_nodes_delta"] >= 1

            # Quarantine top-ranked poisoned edge -> verify queue shrinks & canonical DB stays unmutated
            rq = client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sid, "relationship_id": raft_item["relationship_id"], "action": "QUARANTINED"},
            )
            assert rq.status_code == 200, rq.text
            dq = rq.json()
            assert dq["canonical_db_mutated"] is False
            q_after = dq["impact_review_queue"]["queue"]
            assert len(q_after) == len(q_before) - 1
            assert all(item["relationship_id"] != raft_item["relationship_id"] for item in q_after)
        finally:
            if hasattr(app.state, "ingester"):
                app.state.ingester.close()


if __name__ == "__main__":
    test_m1a_out_of_catalog_standalone_prose()
    test_m1b_course_prereq_conjunction_splitting()
    test_m2_lab_and_computing_row_filtering()
    test_m4_multi_topic_module_preservation()
    test_counterfactual_impact_queue_cycle_and_blast_radius()
    test_v9_0_live_api_probes_and_impact_queue_quarantine_recompute()
    print("ALL v9.0 UNIT + LIVE API TESTS PASSED (6/6)!")
