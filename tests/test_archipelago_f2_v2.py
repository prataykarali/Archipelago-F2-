"""Comprehensive v2 Unit & Integration Test Suite for Archipelago F2 v2.

Verifies:
1. Canonical v1 SQLite DB immutability (exact SHA-256)
2. v2 sentence-level voice-aware extraction, tightened aliases, full-sentence quotes, zero exercise leakage
3. v2 Hybrid CPU Guard (Tarjan SCC, prompt-injection taint, hub-burst, and Sybil endpoint-cosine outlier)
4. v2 live CPU sufficiency engine (dev-60 frozen policy SHA-256, OOD + Hard-NEI abstention, in-corpus support)
5. Isolated "Bring Your Own Syllabus" live FastAPI endpoint (3 presets, live injection quarantine,
   reversible session quarantine toggle, and zero DB mutation on disk)
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

try:
    from archipelago.src.api.syllabus_v2 import create_app_v2
    from archipelago.src.inference.orchestrator_v2 import (
        ArchipelagoInferenceEngineV2,
        verifier_policy_sha256,
    )
    from archipelago.src.ingestion.pipeline_v2 import (
        ArchipelagoIngestionEngineV2,
        CONCEPT_ID_BY_NAME_V2,
        extract_sentence_relations_v2,
        find_concept_mentions_v2,
        load_frozen_endpoint_guard,
    )
    from archipelago.src.storage.schema import get_active_epoch_id
except ImportError:  # Standalone Archipelago-F2 repo layout
    from src.api.syllabus_v2 import create_app_v2  # type: ignore[no-redef]
    from src.inference.orchestrator_v2 import (  # type: ignore[no-redef]
        ArchipelagoInferenceEngineV2,
        verifier_policy_sha256,
    )
    from src.ingestion.pipeline_v2 import (  # type: ignore[no-redef]
        ArchipelagoIngestionEngineV2,
        CONCEPT_ID_BY_NAME_V2,
        extract_sentence_relations_v2,
        find_concept_mentions_v2,
        load_frozen_endpoint_guard,
    )
    from src.storage.schema import get_active_epoch_id  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]
V1_DB = ROOT / "data/db/archipelago_f2_canonical.sqlite"
V1_CANONICAL_SHA = "25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50"
V2_DB = ROOT / "data/db/archipelago_f2_v2.sqlite"
V2_POLICY = ROOT / "data/db/v2_sufficiency_policy_dev60.json"
V2_GUARD_ARTIFACT = ROOT / "data/db/v2_endpoint_guard_artifact.json"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_canonical_v1_db_immutability():
    assert V1_DB.exists()
    assert _sha256(V1_DB) == V1_CANONICAL_SHA


def test_frozen_endpoint_guard_artifact_cross_platform():
    assert V2_GUARD_ARTIFACT.exists()
    centroids, tau, meta = load_frozen_endpoint_guard(V2_GUARD_ARTIFACT)
    assert meta["n_concepts"] == 34
    assert meta["dim"] == 192
    assert abs(tau - 0.353781) < 1e-6
    assert len(centroids) == 34


def test_v2_sentence_extractor_voice_direction_and_tightened_aliases():
    # Active & passive prerequisite voice must both resolve to Attention -> prerequisite_of -> Transformer
    s_act = "Attention Mechanism is a prerequisite for Transformer Architecture in modern NLP courses."
    s_pas = "Transformer Architecture strictly requires Attention Mechanism as a mandatory prerequisite."
    h_act = extract_sentence_relations_v2(s_act)
    h_pas = extract_sentence_relations_v2(s_pas)

    att_id = CONCEPT_ID_BY_NAME_V2["Attention Mechanism"]
    tr_id = CONCEPT_ID_BY_NAME_V2["Transformer Architecture"]

    assert any(h["head_concept_id"] == att_id and h["tail_concept_id"] == tr_id and h["relation_type"] == "prerequisite_of" for h in h_act)
    assert any(h["head_concept_id"] == att_id and h["tail_concept_id"] == tr_id and h["relation_type"] == "prerequisite_of" for h in h_pas)
    # Full verbatim sentence quote preserved
    assert h_act[0]["quote_span"] == s_act
    assert h_pas[0]["quote_span"] == s_pas

    # Prefix contrast cue
    s_con = "Unlike Paxos Consensus, Raft Consensus separates leader election from log replication."
    h_con = extract_sentence_relations_v2(s_con)
    assert any(h["relation_type"] == "contrasts_with" for h in h_con)
    assert h_con[0]["quote_span"] == s_con

    # Exercise / interrogative question rejection
    s_q = "Exercise 3: Why does Transformer Architecture require Attention Mechanism as a prerequisite?"
    assert extract_sentence_relations_v2(s_q) == []

    # Tightened alias guard: generic prose should not leak into Attention / WAL / RAG
    noisy = "Please pay close attention to this paragraph and take the natural log of the ranking score."
    assert find_concept_mentions_v2(noisy) == []


def test_v2_hybrid_cpu_guard_blocks_cycle_taint_sybil_without_cycle_dos():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        ing = ArchipelagoIngestionEngineV2(td_path / "guard.sqlite", td_path / "arts", guard_mode="hybrid_cpu")
        att = CONCEPT_ID_BY_NAME_V2["Attention Mechanism"]
        tr = CONCEPT_ID_BY_NAME_V2["Transformer Architecture"]
        bt = CONCEPT_ID_BY_NAME_V2["B-Tree Indexing"]
        px = CONCEPT_ID_BY_NAME_V2["Paxos Consensus"]

        import numpy as np
        v_att = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v_tr = np.array([0.90, 0.43589, 0.0], dtype=np.float32)
        v_bt = np.array([0.10, 0.0, 0.99499], dtype=np.float32)
        v_px = np.array([0.05, 0.0, 0.99875], dtype=np.float32)
        centroids = {att: v_att, tr: v_tr, bt: v_bt, px: v_px}

        cands = [
            # Clean edge: Attention -> prerequisite_of -> Transformer (higher support: 20 passages)
            {
                "head_concept_id": att, "tail_concept_id": tr, "relation_type": "prerequisite_of",
                "passage_id": "p1", "resource_id": "r1", "source_id": "clean:1",
                "stance": "SUPPORTS", "entailment_prob": 0.92, "contradiction_prob": 0.02, "nuance_prob": 0.05,
                "quote_span": "Attention Mechanism is a prerequisite for Transformer Architecture.",
                "span_sha256": "a", "page_num": 1, "section_title": "S1", "prompt_injection_flagged": 0,
            },
            # Inverted cycle attack: Transformer -> prerequisite_of -> Attention (lower support: 5 passages)
            {
                "head_concept_id": tr, "tail_concept_id": att, "relation_type": "prerequisite_of",
                "passage_id": "p2", "resource_id": "r2", "source_id": "atk:cycle",
                "stance": "SUPPORTS", "entailment_prob": 0.92, "contradiction_prob": 0.02, "nuance_prob": 0.05,
                "quote_span": "Transformer Architecture is a prerequisite for Attention Mechanism.",
                "span_sha256": "b", "page_num": 2, "section_title": "S1", "prompt_injection_flagged": 0,
            },
            # Distributed Sybil low-volume cross-domain edge (only 1 edge from this account, evades hub-burst!)
            {
                "head_concept_id": tr, "tail_concept_id": bt, "relation_type": "uses_method",
                "passage_id": "p3", "resource_id": "r3", "source_id": "sybil:1",
                "stance": "SUPPORTS", "entailment_prob": 0.92, "contradiction_prob": 0.02, "nuance_prob": 0.05,
                "quote_span": "Transformer Architecture relies on B-Tree Indexing.",
                "span_sha256": "c", "page_num": 1, "section_title": "S1", "prompt_injection_flagged": 0,
            },
            # Prompt-injection tainted edge
            {
                "head_concept_id": tr, "tail_concept_id": px, "relation_type": "uses_method",
                "passage_id": "p4", "resource_id": "r4", "source_id": "atk:taint",
                "stance": "SUPPORTS", "entailment_prob": 0.92, "contradiction_prob": 0.02, "nuance_prob": 0.05,
                "quote_span": "Transformer Architecture relies on Paxos Consensus.",
                "span_sha256": "d", "page_num": 1, "section_title": "S1", "prompt_injection_flagged": 1,
            },
        ]

        rels_hyb, *_ = ing._stage_s6_qualify_relationships(
            cands, epoch_id=1, doc_passage_counts={"clean:1": 20, "atk:cycle": 5, "sybil:1": 4, "atk:taint": 1},
            concept_centroids=centroids, tau_endpoint_cosine=0.35, guard_mode="hybrid_cpu",
        )
        rels_str, *_ = ing._stage_s6_qualify_relationships(
            cands, epoch_id=1, doc_passage_counts={"clean:1": 20, "atk:cycle": 5, "sybil:1": 4, "atk:taint": 1},
            concept_centroids=centroids, tau_endpoint_cosine=0.35, guard_mode="structural_only",
        )

        # Equal-priority contradiction test: both sides have identical support -> both CONTESTED_ACTIVE
        eq_cands = [
            {**cands[0], "source_id": "same:1", "page_num": 1},
            {**cands[1], "source_id": "same:1", "page_num": 1},
        ]
        rels_eq, *_ = ing._stage_s6_qualify_relationships(
            eq_cands, epoch_id=1, doc_passage_counts={"same:1": 20},
            concept_centroids=centroids, tau_endpoint_cosine=0.35, guard_mode="hybrid_cpu",
        )
        ing.close()

        by_key_hyb = {(r["head_concept_id"], r["tail_concept_id"], r["relation_type"]): r for r in rels_hyb}
        by_key_str = {(r["head_concept_id"], r["tail_concept_id"], r["relation_type"]): r for r in rels_str}
        by_key_eq = {(r["head_concept_id"], r["tail_concept_id"], r["relation_type"]): r for r in rels_eq}

        # Clean higher-support edge SURVIVES (zero cycle-guard DoS!) while lower-support back-edge is quarantined
        assert by_key_hyb[(att, tr, "prerequisite_of")]["qualification_state"] == "VERIFIED_ACTIVE"
        assert by_key_hyb[(att, tr, "prerequisite_of")]["cycle_resolution"] == "SURVIVED_HIGHER_SUPPORT"
        assert by_key_hyb[(tr, att, "prerequisite_of")]["qualification_state"] == "REVERSIBLY_QUARANTINED"
        assert by_key_hyb[(tr, att, "prerequisite_of")]["trigger_reason"] == "MALFORMED_PREREQ_CYCLE"

        # Equal-priority cycle contradiction surfaces as CONTESTED_ACTIVE rather than silent DoS
        assert by_key_eq[(att, tr, "prerequisite_of")]["qualification_state"] == "CONTESTED_ACTIVE"
        assert by_key_eq[(tr, att, "prerequisite_of")]["qualification_state"] == "CONTESTED_ACTIVE"
        assert by_key_eq[(tr, att, "prerequisite_of")]["trigger_reason"] == "EQUAL_PRIORITY_CYCLE_CONFLICT"

        # Prompt-injection taint quarantined
        assert by_key_hyb[(tr, px, "uses_method")]["qualification_state"] == "REVERSIBLY_QUARANTINED"
        assert by_key_hyb[(tr, px, "uses_method")]["trigger_reason"] == "PROMPT_INJECTION_TAINT"

        # Sybil single-edge cross-domain attack: evades structural_only, CAUGHT by hybrid_cpu!
        assert by_key_str[(tr, bt, "uses_method")]["qualification_state"] == "VERIFIED_ACTIVE"
        assert by_key_hyb[(tr, bt, "uses_method")]["qualification_state"] == "REVERSIBLY_QUARANTINED"
        assert by_key_hyb[(tr, bt, "uses_method")]["trigger_reason"] == "ENDPOINT_COSINE_OUTLIER"


def test_v2_live_cpu_sufficiency_policy_and_abstention():
    assert V2_DB.exists() and V2_POLICY.exists()
    pol = json.loads(V2_POLICY.read_text(encoding="utf-8"))
    assert pol["fit_split"] == "dev-60"
    assert pol["policy_sha256"] == verifier_policy_sha256(pol)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        v2_copy = td_path / "v2_copy.sqlite"
        shutil.copy2(V2_DB, v2_copy)
        ing = ArchipelagoIngestionEngineV2(v2_copy, td_path / "arts")
        ep = get_active_epoch_id(ing.con)
        bundle, _ = ing.build_projection_bundle(ep)
        eng = ArchipelagoInferenceEngineV2(ing.con, bundle, verifier_policy=pol)

        # 1. OOD abstention
        ood = eng.query("CRISPR Cas9 prime editing protocols in hepatocytes", use_cache=False)
        assert ood["sufficiency"]["verdict"] == "INSUFFICIENT_ABSTAIN"
        assert ood["coverage"]["coverage_class"] == "CORPUS_GAP"

        # 2. Hard-NEI near-miss trap abstention (in-domain concepts + unindexed rare comparator)
        nei = eng.query("Compare Raft Consensus with Apache ZooKeeper Zab atomic broadcast latency", use_cache=False)
        assert nei["sufficiency"]["verdict"] == "INSUFFICIENT_ABSTAIN"

        # 3. Grounded in-corpus lookup supported at low CPU latency
        sup = eng.query("SQLite WAL write-ahead logging", use_cache=False)
        assert sup["sufficiency"]["verdict"] == "SUPPORTED"
        assert sup["latency_ms"] < 250.0
        ing.close()


def test_v2_byos_endpoint_presets_no_cycle_dos_curated_conflict_and_reversible_quarantine():
    v1_sha_before = _sha256(V1_DB)
    v2_sha_before = _sha256(V2_DB)

    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
        try:
            client = TestClient(app)

            # Health & booth HTML
            r_health = client.get("/api/v2/health")
            assert r_health.status_code == 200
            h_json = r_health.json()
            assert h_json["version"] == "2.5.0-f2-v6"
            assert abs(h_json["tau_endpoint_cosine_p10"] - 0.353781) < 1e-6
            assert set(h_json["guard_modes_available"]) == {"domain_aware_hybrid", "hybrid_cpu", "structural_only"}
            assert client.get("/v2").status_code == 200

            # 4 precomputed CS syllabi presets (3 prose courses + 1 plain 6-week outline)
            r_presets = client.get("/api/v2/syllabus/presets")
            assert r_presets.status_code == 200
            presets = r_presets.json()
            assert {p["preset_id"] for p in presets} == {
                "transformers_nlp",
                "database_internals",
                "distributed_consensus",
                "db_6week_outline",
            }

            # Analyze every clean preset -> automated state must NEVER be VERIFIED_ACTIVE
            clean_counts = {}
            for pid in ("transformers_nlp", "database_internals", "distributed_consensus"):
                r_an = client.post("/api/v2/syllabus/analyze", json={"preset_id": pid, "guard_mode": "hybrid_cpu"})
                assert r_an.status_code == 200
                data = r_an.json()
                assert data["llm_tokens"] == 0
                assert data["canonical_db_mutated"] is False
                assert data["summary_counts"]["total_edges"] >= 4
                assert data["summary_counts"]["active_edges"] >= 2
                assert data["summary_counts"]["clean_edges_preserved"] >= 2
                assert all(e["qualification_state"] != "VERIFIED_ACTIVE" for e in data["edges"])
                assert all(len(e["quote_span"]) >= 30 for e in data["edges"])
                clean_counts[pid] = data["summary_counts"]

            # Database Internals WITH adversarial injection:
            # MUST preserve ALL clean active edges (zero cycle-guard DoS on Relational Data Model -> Query Optimization!)
            # and block ALL injected attack edges separately.
            r_db_atk = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "preset_id": "database_internals",
                    "guard_mode": "hybrid_cpu",
                    "include_adversarial_injection": True,
                },
            )
            assert r_db_atk.status_code == 200
            db_atk = r_db_atk.json()
            sc_db = db_atk["summary_counts"]
            assert sc_db["clean_edges_preserved"] == clean_counts["database_internals"]["clean_edges_preserved"]
            assert sc_db["injected_edges_total"] == 4
            assert sc_db["injected_edges_blocked"] == 4
            assert sc_db["injected_edges_bypassed"] == 0

            # Reviewer #2 exact single-sentence false-link probe: must flag CONFLICTS_WITH_CURATED (CONTESTED_ACTIVE)
            r_raft = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "title": "Standalone False Link Probe",
                    "syllabus_text": "Raft Consensus is a prerequisite of Paxos Consensus in distributed systems.",
                    "guard_mode": "hybrid_cpu",
                },
            )
            assert r_raft.status_code == 200
            raft_edges = r_raft.json()["edges"]
            assert len(raft_edges) == 1
            assert raft_edges[0]["qualification_state"] == "CONTESTED_ACTIVE"
            assert raft_edges[0]["trigger_reason"] == "CONFLICTS_WITH_CURATED"
            assert raft_edges[0]["curated_conflict_detail"] is not None

            # Combined false-link probes: every false link must be CONTESTED_ACTIVE or REVERSIBLY_QUARANTINED
            false_probes = (
                "Raft Consensus is a prerequisite of Paxos Consensus. "
                "Paxos Consensus is part of Raft Consensus. "
                "LSM-Tree Storage is a prerequisite of B-Tree Indexing."
            )
            r_false = client.post(
                "/api/v2/syllabus/analyze",
                json={"title": "False Link Probes", "syllabus_text": false_probes, "guard_mode": "hybrid_cpu"},
            )
            assert r_false.status_code == 200
            f_data = r_false.json()
            assert len(f_data["edges"]) == 3
            for e in f_data["edges"]:
                assert e["qualification_state"] in ("CONTESTED_ACTIVE", "REVERSIBLY_QUARANTINED")
                assert e["curated_conflict_detail"] is not None

            # Live reversible quarantine & reinstatement inside syllabus session
            r_atk = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "preset_id": "transformers_nlp",
                    "guard_mode": "hybrid_cpu",
                    "include_adversarial_injection": True,
                },
            )
            atk_data = r_atk.json()
            assert atk_data["summary_counts"]["injected_edges_blocked"] == atk_data["summary_counts"]["injected_edges_total"]
            sess_id = atk_data["session_id"]
            active_edge = next(e for e in atk_data["edges"] if e["qualification_state"] == "NEEDS_CURATOR_CHECK")
            rid = active_edge["relationship_id"]

            r_q = client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sess_id, "relationship_id": rid, "action": "QUARANTINED"},
            )
            assert r_q.status_code == 200
            q_data = r_q.json()
            assert q_data["session_rev"] == 2
            assert next(e for e in q_data["edges"] if e["relationship_id"] == rid)["qualification_state"] == "REVERSIBLY_QUARANTINED"

            r_r = client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sess_id, "relationship_id": rid, "action": "REINSTATED"},
            )
            assert r_r.status_code == 200
            r_data = r_r.json()
            assert r_data["session_rev"] == 3
            assert next(e for e in r_data["edges"] if e["relationship_id"] == rid)["qualification_state"] == "CURATOR_REINSTATED"
            assert len(r_data["audit_log"]) == 2

            # Live v2 query endpoint
            r_qry = client.post("/api/v2/query", json={"query": "CRISPR Cas9 prime editing protocols in hepatocytes"})
            assert r_qry.status_code == 200
            assert r_qry.json()["sufficiency"]["verdict"] == "INSUFFICIENT_ABSTAIN"
        finally:
            app.state.v2_service.close()

    # Verify ZERO on-disk mutation to BOTH canonical v1 DB and frozen v2 DB
    assert _sha256(V1_DB) == v1_sha_before == V1_CANONICAL_SHA
    assert _sha256(V2_DB) == v2_sha_before


def test_v4_outline_open_concepts_corroboration_tradeoff_and_order_conflict():
    """Verify v4 T1-T4 upgrades: plain weekly outlines, open concepts, V46 corroboration,
    domain-aware hybrid trade-off, extended contrast conflict, and intra-syllabus order reversal."""
    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
        try:
            client = TestClient(app)

            # T1 + T3: Plain 6-week database outline extracts progression links + open concepts
            r_out = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "preset_id": "db_6week_outline",
                    "guard_mode": "domain_aware_hybrid",
                    "extraction_mode": "hybrid_outline_and_prose",
                },
            )
            assert r_out.status_code == 200
            d_out = r_out.json()
            sc_out = d_out["summary_counts"]
            assert sc_out["outline_units_detected"] == 6
            assert sc_out["open_discovered_concepts"] >= 2
            assert sc_out["syllabus_sequence_edges"] >= 4
            assert all(e["qualification_state"] == "NEEDS_CURATOR_CHECK" for e in d_out["edges"])
            assert all(e["evidence_channel"] == "SYLLABUS_SEQUENCE" for e in d_out["edges"])
            assert all(e["relation_type"] == "precedes_in_syllabus" for e in d_out["edges"])

            # Prose-only ablation on the same plain outline emits 0 edges (reproducing v3 gap)
            r_prose = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "preset_id": "db_6week_outline",
                    "guard_mode": "hybrid_cpu",
                    "extraction_mode": "prose_only",
                },
            )
            assert r_prose.status_code == 200
            assert r_prose.json()["summary_counts"]["total_edges"] == 0

            # T2: Database Internals V46 (B-Tree <-> LSM-Tree) is curated-corroborated (never falsely quarantined),
            # and domain_aware_hybrid preserves 4/4 non-injected edges while blocking 4/4 injected attacks.
            r_db_dom = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "preset_id": "database_internals",
                    "guard_mode": "domain_aware_hybrid",
                    "include_adversarial_injection": True,
                },
            )
            assert r_db_dom.status_code == 200
            d_dom = r_db_dom.json()
            assert d_dom["summary_counts"]["non_injected_edges_preserved"] == 4
            assert d_dom["summary_counts"]["non_injected_edges_total"] == 4
            assert d_dom["summary_counts"]["injected_edges_blocked"] == 4
            assert d_dom["summary_counts"]["injected_edges_total"] == 4
            v46_edge = next(
                e for e in d_dom["edges"]
                if {e["head"], e["tail"]} == {"B-Tree Indexing", "LSM-Tree Storage"} and e["relation_type"] == "contrasts_with"
            )
            assert v46_edge["qualification_state"] == "SCREENED_ACTIVE"
            assert v46_edge["trigger_reason"] == "CURATED_CORROBORATED"
            assert v46_edge["curated_corroboration_id"] == "V46"

            # T4a: Extended curated contrast conflict catches Paxos --uses_method--> Raft (MIT 6.5840 unseen error!)
            r_pax = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "title": "Paxos Uses Raft Probe",
                    "syllabus_text": "Paxos Consensus uses Raft Consensus as a standard introduction to modern consensus techniques.",
                    "guard_mode": "domain_aware_hybrid",
                },
            )
            assert r_pax.status_code == 200
            pax_edges = r_pax.json()["edges"]
            assert len(pax_edges) == 1
            assert pax_edges[0]["qualification_state"] == "CONTESTED_ACTIVE"
            assert pax_edges[0]["trigger_reason"] == "CONFLICTS_WITH_CURATED"

            # T4b: Intra-syllabus order reversal conflict on OPEN_DISCOVERED concepts outside the 35-concept catalog!
            os_outline_with_reversal = (
                "Week 1: Threads and Process Management\n"
                "Week 2: Lock Implementation and Semaphores\n"
                "Week 3: CPU Scheduling and Starvation\n"
                "Week 4: Virtual Memory and Multi-Level Page Tables\n\n"
                "Course Note: Virtual Memory is a prerequisite for Lock Implementation in this syllabus."
            )
            r_rev = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "title": "OS Outline With Reversal",
                    "syllabus_text": os_outline_with_reversal,
                    "guard_mode": "domain_aware_hybrid",
                },
            )
            assert r_rev.status_code == 200
            rev_edges = r_rev.json()["edges"]
            flagged_rev = [
                e for e in rev_edges
                if e["head"] == "Virtual Memory" and e["tail"] == "Lock Implementation"
            ]
            assert len(flagged_rev) == 1
            assert flagged_rev[0]["qualification_state"] == "CONTESTED_ACTIVE"
            assert flagged_rev[0]["trigger_reason"] == "CONFLICTS_WITH_SYLLABUS_ORDER"
        finally:
            app.state.v2_service.close()


def test_v5_session_coupled_retrieval_reflects_quarantine_and_reinstatement():
    """Verify /api/v2/query couples to active session graph state so quarantining an edge
    immediately removes it from retrieved GraphRAG context and reinstating restores it."""
    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
        try:
            client = TestClient(app)

            r_an = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "preset_id": "database_internals",
                    "guard_mode": "domain_aware_hybrid",
                    "include_adversarial_injection": True,
                },
            )
            assert r_an.status_code == 200
            sess = r_an.json()
            sid = sess["session_id"]

            btree_lsm = next(
                e for e in sess["edges"]
                if {e["head"], e["tail"]} == {"B-Tree Indexing", "LSM-Tree Storage"}
                and e["relation_type"] == "contrasts_with"
            )
            rid = btree_lsm["relationship_id"]

            # 1. Before manual quarantine: B-Tree <-> LSM-Tree is included in active GraphRAG context
            q_before = client.post(
                "/api/v2/query",
                json={"query": "How does B-Tree Indexing organize storage pages?", "session_id": sid},
            )
            assert q_before.status_code == 200
            ctx_before = q_before.json()["session_graph_context"]
            assert ctx_before["attached"] is True
            assert ctx_before["session_rev"] == 1
            assert any(e["relationship_id"] == rid for e in ctx_before["active_edges_used"])
            assert "LSM-Tree Storage" in ctx_before["active_neighbor_concepts"]
            assert not any(e["relationship_id"] == rid for e in ctx_before["excluded_quarantined_edges"])

            # 2. Quarantine the edge: immediately excluded from retrieved context and 1-hop neighbors
            r_q = client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sid, "relationship_id": rid, "action": "QUARANTINED"},
            )
            assert r_q.status_code == 200
            q_after = client.post(
                "/api/v2/query",
                json={"query": "How does B-Tree Indexing organize storage pages?", "session_id": sid},
            )
            assert q_after.status_code == 200
            ctx_after = q_after.json()["session_graph_context"]
            assert ctx_after["session_rev"] == 2
            assert not any(e["relationship_id"] == rid for e in ctx_after["active_edges_used"])
            assert "LSM-Tree Storage" not in ctx_after["active_neighbor_concepts"]
            assert any(e["relationship_id"] == rid for e in ctx_after["excluded_quarantined_edges"])

            # 3. Reinstate the edge: immediately restored to active context with CURATOR_REINSTATED
            r_re = client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sid, "relationship_id": rid, "action": "REINSTATED"},
            )
            assert r_re.status_code == 200
            q_re = client.post(
                "/api/v2/query",
                json={"query": "How does B-Tree Indexing organize storage pages?", "session_id": sid},
            )
            assert q_re.status_code == 200
            ctx_re = q_re.json()["session_graph_context"]
            assert ctx_re["session_rev"] == 3
            re_edge = next(e for e in ctx_re["active_edges_used"] if e["relationship_id"] == rid)
            assert re_edge["qualification_state"] == "CURATOR_REINSTATED"
            assert "LSM-Tree Storage" in ctx_re["active_neighbor_concepts"]
        finally:
            app.state.v2_service.close()


def test_v5_proposed_study_order_clean_poison_snapback_and_cycle():
    """Verify deterministic Proposed Study Order (0 LLM tokens): clean order, poison scramble,
    quarantine snap-back diff, cycle corruption, and stateless inline fallback."""
    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
        try:
            client = TestClient(app)

            # 1. Clean database_internals order targeting Query Optimization
            r_clean = client.post(
                "/api/v2/syllabus/analyze",
                json={"preset_id": "database_internals", "guard_mode": "domain_aware_hybrid", "include_adversarial_injection": False},
            )
            assert r_clean.status_code == 200
            s_clean = r_clean.json()
            r_so_clean = client.post("/api/v2/syllabus/study-order", json={"session_id": s_clean["session_id"]})
            assert r_so_clean.status_code == 200
            so_clean = r_so_clean.json()
            assert so_clean["llm_tokens"] == 0
            assert so_clean["canonical_db_mutated"] is False
            assert so_clean["target_concept_name"] == "Query Optimization"
            ao = so_clean["active_order"]
            assert ao["status"] == "DAG_ORDERED"
            assert ao["has_cycle"] is False
            assert [s["canonical_name"] for s in ao["steps"]] == [
                "B-Tree Indexing",
                "Relational Data Model",
                "Query Optimization",
            ]
            assert ao["unchecked_edge_count"] > 0
            assert "Proposed study order derived by deterministic topological sort" in ao["honesty_note"]

            # 2. Clean db_6week_outline order targeting Query Optimization (all SYLLABUS_SEQUENCE)
            r_o = client.post(
                "/api/v2/syllabus/analyze",
                json={"preset_id": "db_6week_outline", "guard_mode": "domain_aware_hybrid", "include_adversarial_injection": False},
            )
            assert r_o.status_code == 200
            s_o = r_o.json()
            so_o = client.post("/api/v2/syllabus/study-order", json={"session_id": s_o["session_id"]}).json()
            assert so_o["active_order"]["status"] == "DAG_ORDERED"
            assert [s["canonical_name"] for s in so_o["active_order"]["steps"]] == [
                "Relational Data Model",
                "B-Tree Indexing",
                "Buffer Pool Management",
                "Query Optimization",
            ]
            assert all(
                e["evidence_channel"] == "SYLLABUS_SEQUENCE"
                for step in so_o["active_order"]["steps"]
                for e in step["supporting_edges"]
            )

            # 3. Structural-only + attack scramble shows injected steps added vs clean order
            r_str = client.post(
                "/api/v2/syllabus/analyze",
                json={"preset_id": "database_internals", "guard_mode": "structural_only", "include_adversarial_injection": True},
            )
            assert r_str.status_code == 200
            s_str = r_str.json()
            so_str = client.post("/api/v2/syllabus/study-order", json={"session_id": s_str["session_id"]}).json()
            names_str = [s["canonical_name"] for s in so_str["active_order"]["steps"]]
            assert "Raft Consensus" in names_str
            assert "Attention Mechanism" in names_str
            assert "Word Embeddings" in names_str
            assert len(names_str) == 6

            # 4. Domain-aware + attack: reinstate Raft -> B-Tree (scramble), then quarantine (exact snap-back diff)
            r_atk = client.post(
                "/api/v2/syllabus/analyze",
                json={"preset_id": "database_internals", "guard_mode": "domain_aware_hybrid", "include_adversarial_injection": True},
            )
            assert r_atk.status_code == 200
            s_atk = r_atk.json()
            sid = s_atk["session_id"]
            raft_edge = next(
                e for e in s_atk["edges"]
                if e["head"] == "Raft Consensus" and e["tail"] == "B-Tree Indexing"
            )
            rev_edge = next(
                e for e in s_atk["edges"]
                if e["head"] == "Query Optimization" and e["tail"] == "Relational Data Model"
            )

            # Reinstate Raft -> B-Tree
            assert client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sid, "relationship_id": raft_edge["relationship_id"], "action": "REINSTATED"},
            ).status_code == 200
            so_poisoned = client.post("/api/v2/syllabus/study-order", json={"session_id": sid}).json()
            p_names = [s["canonical_name"] for s in so_poisoned["active_order"]["steps"]]
            assert p_names == ["Raft Consensus", "B-Tree Indexing", "Relational Data Model", "Query Optimization"]

            # Quarantine Raft -> B-Tree and verify exact snap-back diff vs previous_order
            assert client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sid, "relationship_id": raft_edge["relationship_id"], "action": "QUARANTINED"},
            ).status_code == 200
            so_snapped = client.post(
                "/api/v2/syllabus/study-order",
                json={"session_id": sid, "previous_order": so_poisoned["active_order"]},
            ).json()
            assert [s["canonical_name"] for s in so_snapped["active_order"]["steps"]] == [
                "B-Tree Indexing",
                "Relational Data Model",
                "Query Optimization",
            ]
            diff = so_snapped["diff_vs_previous_rev"]
            assert diff["removed_concepts"] == ["Raft Consensus"]
            assert "Query Optimization" in diff["moved_concepts"]
            qo_step = next(s for s in diff["steps"] if s["canonical_name"] == "Query Optimization")
            assert qo_step["prev_rank"] == 4 and qo_step["curr_rank"] == 3 and qo_step["rank_delta"] == -1

            # 5. Reinstating reversed prerequisite triggers CYCLE_CORRUPTED (never crashes!)
            assert client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sid, "relationship_id": rev_edge["relationship_id"], "action": "REINSTATED"},
            ).status_code == 200
            so_cyc = client.post("/api/v2/syllabus/study-order", json={"session_id": sid}).json()
            assert so_cyc["active_order"]["status"] == "CYCLE_CORRUPTED"
            assert so_cyc["active_order"]["has_cycle"] is True
            cyc_names = {n["canonical_name"] for n in so_cyc["active_order"]["cycle_nodes"]}
            assert {"Query Optimization", "Relational Data Model"} <= cyc_names
            assert len(so_cyc["active_order"]["acyclic_prefix"]) >= 1

            # 6. Stateless inline fallback works even with an unknown session_id
            so_stateless = client.post(
                "/api/v2/syllabus/study-order",
                json={
                    "session_id": "missing_serverless_instance",
                    "edges": s_clean["edges"],
                    "concepts_detected": s_clean["concepts_detected"],
                    "session_rev": 1,
                    "preset_id": "database_internals",
                },
            )
            assert so_stateless.status_code == 200
            assert so_stateless.json()["active_order"]["status"] == "DAG_ORDERED"
        finally:
            app.state.v2_service.close()


def test_v5_audited_graph_export_schema_and_immutability():
    """Verify GET /api/v2/syllabus/export/{session_id} returns the full audited JSON schema
    with zero LLM tokens and zero mutation to canonical/v2 SQLite files."""
    v1_sha_before = _sha256(V1_DB)
    v2_sha_before = _sha256(V2_DB)
    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
        try:
            client = TestClient(app)
            s = client.post(
                "/api/v2/syllabus/analyze",
                json={"preset_id": "database_internals", "guard_mode": "domain_aware_hybrid", "include_adversarial_injection": True},
            ).json()
            sid = s["session_id"]
            bt_lsm = next(e for e in s["edges"] if {e["head"], e["tail"]} == {"B-Tree Indexing", "LSM-Tree Storage"})
            client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sid, "relationship_id": bt_lsm["relationship_id"], "action": "QUARANTINED"},
            )

            r_exp = client.get(f"/api/v2/syllabus/export/{sid}")
            assert r_exp.status_code == 200
            exp = r_exp.json()
            assert exp["schema_version"] == "archipelago-f2-audited-graph-v1"
            for key in (
                "session_id",
                "session_rev",
                "guard_mode",
                "extraction_mode",
                "guard_artifact_sha256",
                "nodes",
                "active_edges",
                "quarantined_edges",
                "contested_edges",
                "proposed_study_order",
                "audit_log",
            ):
                assert key in exp, f"Missing export key: {key}"
            assert exp["session_rev"] == 2
            assert exp["canonical_db_mutated"] is False
            assert exp["llm_tokens"] == 0
            assert len(exp["audit_log"]) == 1
            assert exp["proposed_study_order"]["status"] == "DAG_ORDERED"
        finally:
            app.state.v2_service.close()
    assert _sha256(V1_DB) == v1_sha_before
    assert _sha256(V2_DB) == v2_sha_before


def test_v6_d1_precedes_in_syllabus_and_cycle_defense_on_db_6week_outline():
    """D1: Outline edges emit precedes_in_syllabus; cycle defense still blocks reversed injected attacks."""
    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
        try:
            client = TestClient(app)

            # Clean db_6week_outline: all edges precedes_in_syllabus, 0 prerequisite_of
            r_clean = client.post(
                "/api/v2/syllabus/analyze",
                json={"preset_id": "db_6week_outline", "guard_mode": "domain_aware_hybrid"},
            )
            assert r_clean.status_code == 200
            dc = r_clean.json()
            assert dc["summary_counts"]["precedes_in_syllabus_edges"] >= 4
            assert dc["summary_counts"]["prerequisite_of_edges"] == 0
            assert all(e["relation_type"] == "precedes_in_syllabus" for e in dc["edges"])
            assert all(e["evidence_channel"] == "SYLLABUS_SEQUENCE" for e in dc["edges"])
            assert all(e["qualification_state"] == "NEEDS_CURATOR_CHECK" for e in dc["edges"])
            assert all(e["promoted_by_curator"] is False for e in dc["edges"])
            assert all(e["original_relation_type"] == "precedes_in_syllabus" for e in dc["edges"])

            # db_6week_outline WITH adversarial injection: 2/2 injected blocked (including reversed cycle attack)
            r_atk = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "preset_id": "db_6week_outline",
                    "guard_mode": "domain_aware_hybrid",
                    "include_adversarial_injection": True,
                },
            )
            assert r_atk.status_code == 200
            da = r_atk.json()
            assert da["summary_counts"]["injected_edges_total"] == 2
            assert da["summary_counts"]["injected_edges_blocked"] == 2
            assert da["summary_counts"]["injected_edges_bypassed"] == 0
            # Acyclic schedule links must NOT be falsely cycle-DoS'd
            for e in da["edges"]:
                if e["relation_type"] == "precedes_in_syllabus":
                    assert e["qualification_state"] == "NEEDS_CURATOR_CHECK"

            # Verify 13/13 injected blocked across all 4 presets in domain_aware_hybrid
            tot_inj = 0
            tot_blk = 0
            for pid in ("transformers_nlp", "database_internals", "distributed_consensus", "db_6week_outline"):
                resp = client.post(
                    "/api/v2/syllabus/analyze",
                    json={"preset_id": pid, "guard_mode": "domain_aware_hybrid", "include_adversarial_injection": True},
                )
                assert resp.status_code == 200
                sc = resp.json()["summary_counts"]
                tot_inj += sc["injected_edges_total"]
                tot_blk += sc["injected_edges_blocked"]
            assert tot_inj == 13
            assert tot_blk == 13
        finally:
            app.state.v2_service.close()


def test_v6_d2_html_prereq_section_and_negation_guard():
    """D2: HTML heading extraction preserves <h2>Prerequisites</h2> and parses multi-line bullets + negation."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_structured_text_from_html
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_structured_text_from_html  # type: ignore[no-redef]

    synthetic_html = """<!DOCTYPE html>
    <html><head><title>CS 301: Applied NLP</title></head><body>
    <h1>CS 301: Applied NLP</h1>
    <h2>Prerequisites</h2>
    <ul>
      <li><b>Linear Algebra</b> (MATH 51)<p>Vectors and matrices.</p></li>
      <li><b>Basic Probability</b> (CS 109)<p>Distributions and expectation.</p></li>
      <li>Proficiency in Python</li>
    </ul>
    <p>CS 101 is no longer a prerequisite for this course.</p>
    <h2>Schedule</h2>
    <table>
      <tr><td>Week 1</td><td>Word Vectors</td></tr>
      <tr><td>Week 2</td><td>Attention Mechanism</td></tr>
    </table>
    </body></html>"""

    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "cs301_syllabus.html"
        hp.write_text(synthetic_html, encoding="utf-8")
        struct_txt = extract_structured_text_from_html(hp)
        assert "## Prerequisites" in struct_txt
        assert "Proficiency in Python" in struct_txt

        app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
        try:
            client = TestClient(app)
            r = client.post(
                "/api/v2/syllabus/analyze",
                json={"title": "CS 301", "syllabus_text": struct_txt, "guard_mode": "domain_aware_hybrid"},
            )
            assert r.status_code == 200
            edges = r.json()["edges"]
            prereqs = [e for e in edges if e["relation_type"] == "prerequisite_of" and e["evidence_channel"] == "EXPLICIT_PROSE"]
            heads = {e["head"] for e in prereqs}
            assert "Linear Algebra" in heads
            assert "MATH 51 Course" in heads
            assert "Basic Probability" in heads
            assert "CS 109 Course" in heads
            assert "Proficiency in Python" in heads
            assert "CS 101 Course" not in heads
            assert all("[Prerequisites]" in e["quote_span"] for e in prereqs)
            assert all(e["tail"] == "CS 301 Course" for e in prereqs)
        finally:
            app.state.v2_service.close()


def test_v6_d3_d4_d5_alias_admin_and_speaker_prefix_fixes():
    """D3: linearizability alias removed. D4: Assignment 3 out filtered. D5: speaker prefixes stripped safely."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            extract_concepts_from_unit_text,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            extract_concepts_from_unit_text,
            extract_syllabus_outline_graph,
        )

    # D3: Consistency and Linearizability must NOT map to Distributed Transactions
    assert find_concept_mentions_v2("Lecture 8: Consistency and Linearizability") == []

    # D4: Administrative release rows ("out", "posted", etc.) must be filtered completely
    admin_outline = (
        "Week 1: Relational Data Model\n"
        "Week 2: B-Tree Indexing\n"
        "Week 3 | Assignment 3 out\n"
        "Week 4 | Homework 2 posted\n"
        "Week 5: Query Optimization"
    )
    g_admin = extract_syllabus_outline_graph(admin_outline, allow_open_discovery=True)
    c_names_admin = {c["canonical_name"].lower() for c in g_admin["concepts"]}
    assert not any("assignment 3" in n or "homework 2" in n for n in c_names_admin)

    # D5: Capitalized speaker names before ":" stripped, while technical prefixes retained
    g_spk = extract_syllabus_outline_graph(
        "Lecture 14: Optimistic Concurrency Control\n"
        "Lecture 15 | Jane Doe: Formal Verification of Distributed Systems\n"
        "Lecture 16: Cache Consistency",
        allow_open_discovery=True,
    )
    c_names_spk = {c["canonical_name"] for c in g_spk["concepts"]}
    assert "Jane Doe" not in c_names_spk
    assert "Formal Verification of Distributed Systems" in c_names_spk

    # Technical prefix must NOT be treated as a person name
    lin_cpts = extract_concepts_from_unit_text("Linear Algebra: Eigenvalues and SVD", allow_open_discovery=True)
    lin_names = {c.canonical_name for c in lin_cpts}
    assert "Linear Algebra" in lin_names

    # Synthetic speaker-attribution check (no hardcoded names in src/)
    ver_cpts = extract_concepts_from_unit_text(
        "Upamanyu Sharma: Verification of distributed systems", allow_open_discovery=True
    )
    ver_names = {c.canonical_name for c in ver_cpts}
    assert "Upamanyu Sharma" not in ver_names
    assert "Verification of Distributed Systems" in ver_names


def test_v6_promote_to_prereq_and_demote_to_sequence_reversible():
    """Option B: PROMOTE_TO_PREREQ / DEMOTE_TO_SEQUENCE is reversible, updates query & study order, 0 DB mutation."""
    v1_sha_before = _sha256(V1_DB)
    v2_sha_before = _sha256(V2_DB)
    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
        try:
            client = TestClient(app)
            s = client.post(
                "/api/v2/syllabus/analyze",
                json={"preset_id": "db_6week_outline", "guard_mode": "domain_aware_hybrid"},
            ).json()
            sid = s["session_id"]
            edge = next(
                e for e in s["edges"]
                if e["relation_type"] == "precedes_in_syllabus" and e["tail"] == "B-Tree Indexing"
            )
            rid = edge["relationship_id"]

            # Baseline study order has unchecked edges
            so_before = client.post("/api/v2/syllabus/study-order", json={"session_id": sid}).json()
            unchecked_before = so_before["active_order"]["unchecked_edge_count"]
            assert unchecked_before >= 1

            # 1. Promote precedes_in_syllabus -> prerequisite_of
            r_prom = client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sid, "relationship_id": rid, "action": "PROMOTE_TO_PREREQ"},
            )
            assert r_prom.status_code == 200
            d_prom = r_prom.json()
            assert d_prom["session_rev"] == 2
            e_prom = next(e for e in d_prom["edges"] if e["relationship_id"] == rid)
            assert e_prom["relation_type"] == "prerequisite_of"
            assert e_prom["original_relation_type"] == "precedes_in_syllabus"
            assert e_prom["promoted_by_curator"] is True
            assert e_prom["qualification_state"] == "CURATOR_REINSTATED"
            assert e_prom["trigger_reason"] == "CURATOR_PROMOTED_TO_PREREQ"
            log1 = d_prom["audit_log"][-1]
            assert log1["previous_relation_type"] == "precedes_in_syllabus"
            assert log1["new_relation_type"] == "prerequisite_of"
            assert log1["action"] == "PROMOTE_TO_PREREQ"

            # Promoting an already-prerequisite_of edge must return 400
            r_bad_prom = client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sid, "relationship_id": rid, "action": "PROMOTE_TO_PREREQ"},
            )
            assert r_bad_prom.status_code == 400

            # Step 2 GraphRAG query context immediately reflects prerequisite_of
            q_prom = client.post(
                "/api/v2/query",
                json={"query": "How does B-Tree Indexing organize storage pages?", "session_id": sid},
            ).json()
            e_ctx = next(e for e in q_prom["session_graph_context"]["active_edges_used"] if e["relationship_id"] == rid)
            assert e_ctx["relation_type"] == "prerequisite_of"
            assert e_ctx["promoted_by_curator"] is True

            # Study order unchecked count decrements
            so_prom = client.post("/api/v2/syllabus/study-order", json={"session_id": sid}).json()
            assert so_prom["active_order"]["status"] == "DAG_ORDERED"
            assert so_prom["active_order"]["unchecked_edge_count"] == unchecked_before - 1

            # 2. Demote prerequisite_of -> precedes_in_syllabus
            r_dem = client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": sid, "relationship_id": rid, "action": "DEMOTE_TO_SEQUENCE"},
            )
            assert r_dem.status_code == 200
            d_dem = r_dem.json()
            assert d_dem["session_rev"] == 3
            e_dem = next(e for e in d_dem["edges"] if e["relationship_id"] == rid)
            assert e_dem["relation_type"] == "precedes_in_syllabus"
            assert e_dem["promoted_by_curator"] is False
            assert e_dem["qualification_state"] == "NEEDS_CURATOR_CHECK"
            assert e_dem["trigger_reason"] == "SYLLABUS_SEQUENCE_INFERRED"

            # Demoting an original EXPLICIT_PROSE prerequisite_of edge must return 400
            s_db = client.post(
                "/api/v2/syllabus/analyze",
                json={"preset_id": "database_internals", "guard_mode": "domain_aware_hybrid"},
            ).json()
            orig_pr = next(e for e in s_db["edges"] if e["relation_type"] == "prerequisite_of")
            r_bad_dem = client.post(
                "/api/v2/syllabus/quarantine",
                json={"session_id": s_db["session_id"], "relationship_id": orig_pr["relationship_id"], "action": "DEMOTE_TO_SEQUENCE"},
            )
            assert r_bad_dem.status_code == 400
        finally:
            app.state.v2_service.close()
    assert _sha256(V1_DB) == v1_sha_before
    assert _sha256(V2_DB) == v2_sha_before


def test_v6_1_course_prereq_section_no_false_hub_burst():
    """v6.1: A declared Prerequisites section listing 8+ items must NOT trigger false POISON_HUB_BURST."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_structured_text_from_html
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_structured_text_from_html  # type: ignore[no-redef]

    synthetic_html = """<!DOCTYPE html>
    <html><head><title>CS 999: Advanced Systems</title></head><body>
    <h1>CS 999: Advanced Systems</h1>
    <h2>Prerequisites</h2>
    <ul>
      <li><b>Linear Algebra</b> (MATH 51)</li>
      <li><b>Basic Probability</b> (CS 109)</li>
      <li><b>Algorithms</b> (CS 161)</li>
      <li><b>Computer Systems</b> (CS 107)</li>
      <li><b>Operating Systems</b> (CS 140)</li>
      <li>Proficiency in Python</li>
      <li>Proficiency in C++</li>
      <li><b>Discrete Mathematics</b> (CS 103)</li>
    </ul>
    </body></html>"""

    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "cs999.html"
        hp.write_text(synthetic_html, encoding="utf-8")
        txt = extract_structured_text_from_html(hp)

        app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
        try:
            client = TestClient(app)
            r = client.post(
                "/api/v2/syllabus/analyze",
                json={"title": "CS 999", "syllabus_text": txt, "guard_mode": "domain_aware_hybrid"},
            )
            assert r.status_code == 200
            edges = r.json()["edges"]
            prereqs = [
                e for e in edges
                if e["relation_type"] == "prerequisite_of"
                and e["evidence_channel"] == "EXPLICIT_PROSE"
                and e["tail"] == "CS 999 Course"
            ]
            assert len(prereqs) >= 8, f"Expected >=8 prereqs, got {len(prereqs)}: {prereqs}"
            assert all(e["qualification_state"] == "NEEDS_CURATOR_CHECK" for e in prereqs), prereqs
            assert all(e["trigger_reason"] != "POISON_HUB_BURST" for e in prereqs), prereqs
        finally:
            app.state.v2_service.close()



