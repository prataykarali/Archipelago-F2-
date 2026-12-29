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


def test_v6_2_weekday_calendar_grid_mon_to_fri():
    """v6.2 (M1): Multi-day Mon-Fri HTML calendar grids parse every weekday lecture chronologically and drop hw/section/location noise."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )

    grid_html = """<!DOCTYPE html><html><body>
    <div style="display:none"><table class="monthtable"><tr><td><div class="lecture">Lecture</div></td></tr></table></div>
    <table class="monthtable">
      <tr><td colspan="5">April</td></tr>
      <tr><td>Monday</td><td>Tuesday</td><td>Wednesday</td><td>Thursday</td><td>Friday</td></tr>
      <tr>
        <td class="eventtd"><span class="datespan">01</span>
          <div class="lecture">12:30-13:20 <span class="summary">Lecture</span><br><span class="location">CSE2 G10</span><br><span class="description">Relational Model</span></div>
          <div class="hw">23:00 <span class="summary">HW1 - Buffer Manager</span></div>
        </td>
        <td class="noevent"><span class="datespan">02</span></td>
        <td class="eventtd"><span class="datespan">03</span>
          <div class="lecture">12:30-13:20 <span class="summary">Lecture</span><br><span class="location">CSE2 G10</span><br><span class="description">Indexing</span></div>
        </td>
        <td class="eventtd"><span class="datespan">04</span>
          <div class="section"><span class="summary">Section</span><br><span class="description">Lab 1 details</span></div>
        </td>
        <td class="eventtd"><span class="datespan">05</span>
          <div class="lecture">12:30-13:20 <span class="summary">Lecture</span><br><span class="location">CSE2 G10</span><br><span class="description">Query Execution</span></div>
          <div class="hw">23:00 <span class="summary">HW2 - Indexes</span></div>
        </td>
      </tr>
    </table></body></html>"""

    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "grid.html"
        hp.write_text(grid_html, encoding="utf-8")
        txt = extract_structured_text_from_html(hp)
        assert "CSE2 G10" not in txt
        assert "HW1" not in txt and "HW2" not in txt and "Lab 1" not in txt
        g = extract_syllabus_outline_graph(txt, doc_title="DB Calendar")
        seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
        assert any("Indexing" in t for _, t in seq), f"Wed Indexing skipped: {seq}"
        assert any("Indexing" in h and "Query Execution" in t for h, t in seq), f"Wed->Fri edge missing: {seq}"


def test_v6_2_rowspan_bare_thead_schedule():
    """v6.2: Headered HTML tables with direct <th> inside <thead> and rowspan Week cells preserve every lecture row."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )

    html = """<!DOCTYPE html><html><body>
    <table>
      <thead><th>Wk.</th><th>Date</th><th>Lecture</th><th>Homework</th></thead>
      <tbody>
        <tr><td rowspan="2">1</td><td>Tue Jan 16</td><td>1. Uninformed Search (Cam)<br><a href="s1.pdf">Slides</a> / <a href="v1">Recording</a></td><td rowspan="2">HW1</td></tr>
        <tr><td>Thu Jan 18</td><td>2. Informed Search (Michael)<br><a href="s2.pdf">Slides</a> / <a href="v2">Recording</a></td></tr>
        <tr><td rowspan="2">2</td><td>Tue Jan 23</td><td>3. Adversarial Search (Cam)</td><td rowspan="2">HW2</td></tr>
        <tr><td>Thu Jan 25</td><td>4. Constraint Satisfaction (Michael)</td></tr>
      </tbody>
    </table></body></html>"""

    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "rowspan.html"
        hp.write_text(html, encoding="utf-8")
        txt = extract_structured_text_from_html(hp)
        assert "Slides" not in txt and "Recording" not in txt
        g = extract_syllabus_outline_graph(txt, doc_title="AI Course")
        seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
        assert len(seq) == 3, f"Expected 3 chronological edges across 4 Tue/Thu lectures, got {seq}"


def test_v6_2_clause_scoped_contrast_m5():
    """v6.2 (m5): Category prefixes like 'Query Optimization: Selinger Algorithm vs SimpleDB' contrast only the operands around 'vs'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = "Lecture 13: Query Optimization: Selinger Algorithm vs SimpleDB\n"
    g = extract_syllabus_outline_graph(txt, doc_title="CSE 444")
    contrasts = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "contrasts_with"]
    assert contrasts == [("Selinger Algorithm", "SimpleDB")] or contrasts == [("SimpleDB", "Selinger Algorithm")], contrasts


def test_v6_3_f1_pdf_nfkc_dehyphenation_and_continuation_merge():
    """v6.3 (F1): NFKC ligature normalization, line-break de-hyphenation, continuation merging, and fragment rejection."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            _rejoin_pdf_wrapped_lines,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            _rejoin_pdf_wrapped_lines,
            extract_syllabus_outline_graph,
        )

    raw_pdf_text = (
        "Week 1: Greedy Algorithms\n"
        "Week 2: Greedy Algorithms (continued)\n"
        "Week 3: Divide and Conquer\n"
        "Week 4: Dynamic pro-\ngramming\n"
        "Week 5: Dynamic Programming (cont.)\n"
        "Week 6: Network ﬂows and cuts\n"
        "Week 7: NP-\ncompleteness\n"
    )
    cleaned = "\n".join(_rejoin_pdf_wrapped_lines(raw_pdf_text.splitlines()))
    assert "ﬂ" not in cleaned
    assert "flows" in cleaned.lower()
    assert "dynamic programming" in cleaned.lower()
    assert "np-completeness" in cleaned.lower()

    g = extract_syllabus_outline_graph(cleaned, doc_title="Algorithms")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    # Zero self-loops and zero truncated 'Divide' or 'Dynamic Pro' fragments
    assert all(h.lower() != t.lower() for h, t in seq), seq
    all_nodes = {n for pair in seq for n in pair}
    assert "Divide" not in all_nodes, all_nodes
    assert "Dynamic Pro" not in all_nodes, all_nodes
    assert any("Greedy Algorithms" in h and "Divide and Conquer" in t for h, t in seq), seq
    assert any("Dynamic Programming" in h and "Flows" in t for h, t in seq), seq


def test_v6_3_f2_strict_adjacency_continuity_gate():
    """v6.3 (F2): Refuse to emit jump-edges across unparsed/dropped lectures or guest speakers, while bridging holidays/exams."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Hash Tables\n"
        "Lecture 2: Balanced Search Trees\n"
        "Lecture 4: Shortest Paths\n"
        "Lecture 5: Midterm Exam\n"
        "Lecture 6: Minimum Spanning Trees\n"
        "Lecture 7: Guest Lecture\n"
        "Lecture 8: Dynamic Programming\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Algorithms")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    # L1->L2 allowed
    assert ("Hash Tables", "Balanced Search Trees") in seq, seq
    # L2->L4 MUST NOT jump over missing Lecture 3
    assert ("Balanced Search Trees", "Shortest Paths") not in seq, seq
    # L4->L6 MUST bridge across Midterm Exam (Lecture 5)
    assert ("Shortest Paths", "Minimum Spanning Trees") in seq, seq
    # L6->L8 MUST NOT bridge across unmodeled Guest Lecture (Lecture 7)
    assert ("Minimum Spanning Trees", "Dynamic Programming") not in seq, seq


def test_v6_3_f3_strict_mandatory_prerequisite_gate():
    """v6.3 (F3): Emit prerequisite_of only for explicit mandatory clauses; abstain on hedged/disjunctive/optional text."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges  # type: ignore[no-redef]

    txt = (
        "## Prerequisites\n"
        "- Required: CS 103 (Mathematical Foundations of Computing) is required for CS 246.\n"
        "- Required: Linear Algebra is required for CS 246.\n"
        "- Students should have completed CS 201 or CS 202 or equivalent (e.g. MATH 210).\n"
        "- CS 305 is recommended but not required, and would be much more than necessary.\n"
        "## Course Description\n"
        "CS 246 covers graph mining and recommender systems.\n"
    )
    _cpts, edges = extract_course_prereq_edges(txt, doc_title="CS 246")
    heads = {e["head_name"] for e in edges}
    assert "CS 103 Course" in heads, edges
    assert "Linear Algebra" in heads, edges
    # Disjunctive / hedged / recommended / e.g. courses must be abstained
    for forbidden in ("CS 201 Course", "CS 202 Course", "MATH 210 Course", "CS 305 Course"):
        assert forbidden not in heads, edges
    assert all("Course Description" not in e["head_name"] and "Course Description" not in e["tail_name"] for e in edges), edges


def test_v6_3_f4_surface_faithful_concept_labeling():
    """v6.3 (F4): Never overwrite syllabus surface phrases with unsupported catalog concepts."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: MapReduce and Spark\n"
        "Lecture 2: B-Trees\n"
        "Lecture 3: Hashing\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Systems")
    names = {c["canonical_name"] for c in g["concepts"]}
    assert "Parallel Execution and Scheduling" not in names, names
    assert "B-Tree Indexing" not in names, names
    assert any("MapReduce" in n for n in names), names
    assert "B-Trees" in names, names


def test_v6_3_f5_guest_speaker_and_presentation_filtering():
    """v6.3 (F5): Filter guest speakers and presentation slots cleanly while preserving real 2-word CS topics like Topo Sort."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Graph Traversals\n"
        "Lecture 2: Topo Sort\n"
        "Lecture 3: Minimum Spanning Trees\n"
        "Lecture 4: Alex Morgan, Research Labs\n"
        "Lecture 5: Project Presentations\n"
        "Lecture 6: Final Presentations\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Algorithms")
    names = {c["canonical_name"] for c in g["concepts"]}
    assert "Topo Sort" in names, names
    assert not any("Alex Morgan" in n or "Presentation" in n for n in names), names
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Graph Traversals", "Topo Sort") in seq, seq
    assert ("Topo Sort", "Minimum Spanning Trees") in seq, seq


def test_v6_3_f6_heading_truncation_slides_col_and_multi_lecture_cells():
    """v6.3 (F6): Clean truncated parentheticals, SLIDES-column fallback, and multi-lecture HTML schedule cells."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )

    # 1. Truncated parenthetical cleaning
    g_tr = extract_syllabus_outline_graph(
        "Week 1: Word Embeddings\n"
        "Week 2: Deep Learning Mini-topics (ensembles, transfer learning, ...)\n"
        "Week 3: Transformer Architectures\n",
        doc_title="ML Topics",
    )
    names_tr = {c["canonical_name"] for c in g_tr["concepts"]}
    assert "Deep Learning Mini-topics" in names_tr, names_tr
    assert not any("..." in n or "ensembles" in n for n in names_tr), names_tr

    # 2. SLIDES-column HTML table fallback (no explicit Topic column)
    slides_html = """<!DOCTYPE html><html><body>
    <table>
      <thead><tr><th>#</th><th>SLIDES</th><th>READING</th></tr></thead>
      <tbody>
        <tr><td>1</td><td><a href="01.pdf">Union-Find</a></td><td>1.5</td></tr>
        <tr><td>2</td><td><a href="02.pdf">Stacks and Queues</a></td><td>1.3</td></tr>
        <tr><td>3</td><td><a href="03.pdf">Mergesort</a></td><td>2.2</td></tr>
      </tbody>
    </table></body></html>"""

    # 3. Multi-lecture HTML schedule cell splitting (L01/L02 inside one <td>)
    multi_html = """<!DOCTYPE html><html><body>
    <table>
      <thead><tr><th>Week</th><th>Lectures</th></tr></thead>
      <tbody>
        <tr><td>1</td><td><p>L01: Static Pages</p><p>L02: Server-side Dynamic Pages</p></td></tr>
        <tr><td>2</td><td><p>L03: Sessions</p><p>L04: Encryption</p></td></tr>
      </tbody>
    </table></body></html>"""

    with tempfile.TemporaryDirectory() as td:
        p1 = Path(td) / "slides.html"
        p1.write_text(slides_html, encoding="utf-8")
        t1 = extract_structured_text_from_html(p1)
        g1 = extract_syllabus_outline_graph(t1, doc_title="Algo")
        seq1 = [(e["head_name"], e["tail_name"]) for e in g1["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
        assert ("Union-Find", "Stacks and Queues") in seq1, seq1
        assert ("Stacks and Queues", "Mergesort") in seq1, seq1

        p2 = Path(td) / "multi.html"
        p2.write_text(multi_html, encoding="utf-8")
        t2 = extract_structured_text_from_html(p2)
        g2 = extract_syllabus_outline_graph(t2, doc_title="WebSys")
        seq2 = [(e["head_name"], e["tail_name"]) for e in g2["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
        assert ("Static Pages", "Server-side Dynamic Pages") in seq2, seq2
        assert ("Server-side Dynamic Pages", "Sessions") in seq2, seq2
        assert ("Sessions", "Encryption") in seq2, seq2


def test_v6_4_f1_bracket_resource_tag_and_inline_exam_hygiene():
    """v6.4 (F1): Strip HTML [Blank: PDF]/[Class Notes] tags, strip trailing inline Test N, and filter standalone Test N."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )

    html = """<!DOCTYPE html><html><body>
    <table>
      <thead><tr><th>Date</th><th>Topic</th></tr></thead>
      <tbody>
        <tr><td>Sep 9</td><td>L3 - Sockets<br/>[Blank: <a href="03.pdf">PDF</a> <a href="03.pptx">PPTX</a>]<br/>[<a href="03-notes.pdf">Class Notes</a>]</td></tr>
        <tr><td>Sep 11</td><td>L4 - Link Layer<br/>[Blank: <a href="04.pdf">PDF</a>]<br/>[<a href="04-notes.pdf">Class Notes</a>]</td></tr>
        <tr><td>Sep 16</td><td>L5 - Switching<br/>[Blank: <a href="05.pdf">PDF</a>]</td></tr>
      </tbody>
    </table></body></html>"""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "net.html"
        p.write_text(html, encoding="utf-8")
        g_html = extract_syllabus_outline_graph(extract_structured_text_from_html(p), doc_title="Net")
        seq_h = [(e["head_name"], e["tail_name"]) for e in g_html["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
        assert ("Sockets", "Link Layer") in seq_h, seq_h
        assert ("Link Layer", "Switching") in seq_h, seq_h
        assert not any("[" in c["canonical_name"] or "Blank" in c["canonical_name"] for c in g_html["concepts"])

    txt = (
        "Week 7: Deadlocks\n"
        "Week 8: Main Memory. Test 1.\n"
        "Week 9: Virtual Memory\n"
        "Week 10: Security\n"
        "Week 11: Test 2\n"
        "Week 12: Study Day\n"
    )
    g_txt = extract_syllabus_outline_graph(txt, doc_title="OS")
    seq_t = [(e["head_name"], e["tail_name"]) for e in g_txt["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Deadlocks", "Main Memory") in seq_t, seq_t
    assert ("Main Memory", "Virtual Memory") in seq_t, seq_t
    assert not any("Test 1" in c["canonical_name"] or "Test 2" in c["canonical_name"] or "Study Day" in c["canonical_name"] for c in g_txt["concepts"])


def test_v6_4_f2_acronym_and_oxford_comma_splitting():
    """v6.4 (F2): Preserve compact acronym lists ('DAC, MAC, and iOS') and short CS acronyms without dangling 'And ...' fragments."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 8: Swapping and Memory Maps\n"
        "Lecture 9: VFS\n"
        "Lecture 10: Storage Devices\n"
        "Lecture 14: Synchronization and Memory Ordering\n"
        "Lecture 15: DAC, MAC, and iOS\n"
        "Lecture 16: Scheduling\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="OS")
    names = {c["canonical_name"] for c in g["concepts"]}
    assert "VFS" in names, names
    assert "DAC, MAC, and iOS" in names, names
    assert not any(n.lower().startswith("and ") for n in names), names


def test_v6_4_f3_strict_surface_faithful_clause_canonical_check():
    """v6.4 (F3): Enforce clause-scoped conjunctive stem checks so short/compound headings are never paraphrased."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Transformers\n"
        "Lecture 2: Transformers 2 & Modern Architectures\n"
        "Lecture 3: APIs and RPCs\n"
        "Lecture 4: Transformer Architecture\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="NLP")
    u_names = {u["label"]: [c["canonical_name"] for c in u["concepts"]] for u in g["units"]}
    assert "Transformer Architecture" not in u_names["Lecture 1"], u_names
    assert "Transformer Architecture" not in u_names["Lecture 2"], u_names
    assert "Network Communication and RPC" not in u_names["Lecture 3"], u_names
    assert "Transformer Architecture" in u_names["Lecture 4"], u_names


def test_v6_4_f4_new_topic_primary_selection_and_guest_attribution():
    """v6.4 (F4): Prefer newly introduced concepts in multi-topic progressions and strip comma-separated guest attribution."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 22: APIs and RPCs\n"
        "Lecture 23: IPoAC, TLS\n"
        "Lecture 24: TLS, PKI\n"
        "Lecture 25: Anonymity\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Net")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("IPoAC", "PKI") in seq, seq
    assert ("PKI", "Anonymity") in seq, seq
    assert ("IPoAC", "TLS") not in seq, seq


def test_v6_4_f5_ultra_strict_prereq_metadata_and_optional_stop():
    """v6.4 (F5): Stop prerequisite parsing at metadata fields ('Required Textbook:') and optional subheaders."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges  # type: ignore[no-redef]

    txt_meta = (
        "CS 410 Operating Systems\n"
        "Pre-requisite: CS 305\n"
        "Required Textbook: No textbook is required for this course.\n"
    )
    _, edges_m = extract_course_prereq_edges(txt_meta, doc_title="CS 410")
    heads_m = {e["head_name"] for e in edges_m}
    assert "CS 305 Course" in heads_m, edges_m
    assert not any("Textbook" in h or "No Textbook" in h for h in heads_m), edges_m

    txt_opt = (
        "## Prerequisites\n"
        "Required: CS 106B\n"
        "Below are optional, but strongly recommended:\n"
        "- Install VS Code and configure the C++ extension for local debugging.\n"
    )
    _, edges_o = extract_course_prereq_edges(txt_opt, doc_title="CS 161")
    heads_o = {e["head_name"] for e in edges_o}
    assert "CS 106B Course" in heads_o, edges_o
    assert not any("VS Code" in h or "Install" in h or "Debugging" in h for h in heads_o), edges_o


def test_v6_4_f6_pdf_table_cell_cleaning_and_generic_subtopic_filter():
    """v6.4 (F6): Separate distinct capitalized PDF table topic lines, drop Lab: sub-lines, and filter bare 'Problem-solving'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            _clean_pdf_table_topic_cell,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            _clean_pdf_table_topic_cell,
            extract_syllabus_outline_graph,
        )

    cleaned = _clean_pdf_table_topic_cell(
        "Shortest Paths\nBellman-Ford Algorithm\nDijkstra's algorithm\nLab: Python graph review"
    )
    assert cleaned == "Shortest Paths; Bellman-Ford Algorithm; Dijkstra's algorithm", cleaned

    g = extract_syllabus_outline_graph(
        "Lecture 13: Shortest Paths; Bellman-Ford Algorithm\n"
        "Lecture 14: Dynamic Programming: concepts; Motivating examples\n"
        "Lecture 15: Dynamic Programming: problem-solving\n",
        doc_title="Algorithms",
    )
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Shortest Paths", "Dynamic Programming") in seq, seq
    assert not any("Problem" in t for _, t in seq), seq


def test_v6_5_f1_html_layout_wrapper_table_unwrapping():
    """v6.5 (F1): Unwrap outer 2-column HTML layout wrapper tables before extracting schedule rows."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )

    wrapped_html = """<!DOCTYPE html>
    <html><body>
    <table><tr>
      <td><a href="index.html">Home</a><br><a href="schedule.html">Schedule</a></td>
      <td>
        <h2>Course Schedule</h2>
        <table>
          <tr><th>Date</th><th>Topic</th></tr>
          <tr><td>Apr 2</td><td>MapReduce and Replicated State Machines</td></tr>
          <tr><td>Apr 7</td><td>Logical Clocks (Lamport and Vector)</td></tr>
          <tr><td>Apr 9</td><td>Primary Backup Replication</td></tr>
        </table>
      </td>
    </tr></table>
    </body></html>"""

    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "wrapped_schedule.html"
        hp.write_text(wrapped_html, encoding="utf-8")
        txt = extract_structured_text_from_html(hp)
        g = extract_syllabus_outline_graph(txt, doc_title="CS 134")
        seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
        assert ("MapReduce", "Logical Clocks") in seq, seq
        assert ("Logical Clocks", "Primary Backup Replication") in seq, seq


def test_v6_5_f2_policy_section_numbered_list_suppression():
    """v6.5 (F2): Numbered policy/grading/integrity lists must never emit topic sequences."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    policy_txt = (
        "CS 251 Data Structures and Algorithms\n"
        "Academic Integrity Policy\n"
        "1. Do not share code or solutions with other students in the course.\n"
        "2. All homework submissions are checked with automated plagiarism tools.\n"
        "3. Violations will be reported directly to the Office of the Dean.\n"
    )
    g = extract_syllabus_outline_graph(policy_txt, doc_title="CS 251")
    assert g["units"] == [], g["units"]
    assert g["candidates"] == [], g["candidates"]


def test_v6_5_f3_general_canonical_surface_faithfulness_guard():
    """v6.5 (F3): Prevent unsupported canonical over-expansions across all catalog concepts ('Paxos', 'Optimistic Concurrency Control')."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 7: Linearizability\n"
        "Lecture 8: Paxos\n"
        "Lecture 9: Two-Phase Locking\n"
        "Lecture 10: Optimistic Concurrency Control and Tail Latency\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Distributed Systems")
    names = {c["canonical_name"] for c in g["concepts"]}
    assert "Paxos" in names, names
    assert "Paxos Consensus" not in names, names
    assert "Optimistic Concurrency Control" in names, names
    assert "Concurrency Control and MVCC" not in names, names


def test_v6_5_f4_roman_numeral_part_merging_and_gerund_preservation():
    """v6.5 (F4): Merge Roman-numeral multi-part continuations (I/II/III) without self-loops and preserve cohesive gerund pairs."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 5: Visualizing and Understanding Neural Nets\n"
        "Lecture 6: Generative Models I\n"
        "Lecture 7: Generative Models II\n"
        "Lecture 8: Generative Models III\n"
        "Lecture 9: Self-Supervised Learning I\n"
        "Lecture 10: Self-Supervised Learning II\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Visual Learning")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Visualizing and Understanding Neural Nets", "Generative Models") in seq, seq
    assert ("Generative Models", "Self-Supervised Learning") in seq, seq
    assert not any("Generative Models II" in (h, t) or "Generative Models III" in (h, t) for h, t in seq), seq


def test_v6_5_f5_metadata_context_videos_and_benign_exam_boundary_note():
    """v6.5 (F5): Preserve topical 'Videos' in 'Action Recognition and Videos I' and strip '(will not be part of the midterm)'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 18: Transfer Learning\n"
        "Lecture 19: Action Recognition and Videos I\n"
        "Lecture 20: Action Recognition and Videos II\n"
        "Lecture 21: Graph Colouring (will not be part of the midterm)\n"
        "Lecture 22: Trees\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Courses")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert not any(h.endswith(" and") or t.endswith(" and") for h, t in seq), seq
    assert ("Graph Colouring", "Trees") in seq, seq


def test_v6_5_f6_seminar_guest_numbered_ps_and_course_review_filters():
    """v6.5 (F6): Filter numbered Guest Lecture I/II, Seminar by, Current Research Talks, PS#N tokens, and Review/Preview of <course>."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Zero-Knowledge Proofs\n"
        "Lecture 2: Guest Lecture I\n"
        "Lecture 3: JHUISI Seminar by Jane Doe\n"
        "Lecture 4: Current Research Talks (Chair: Alice Smith)\n"
        "Lecture 5: PS#1, Trusted Setup, and ZK Arguments\n"
        "Lecture 6: Oblivious Transfer\n"
        "Lecture 7: Review of 592 Preview of 596\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Crypto")
    names = {c["canonical_name"] for c in g["concepts"]}
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Trusted Setup", "Oblivious Transfer") in seq, seq
    assert not any("Guest Lecture" in n or "Seminar" in n or "Current Research" in n or "PS#1" in n or "Review of 592" in n for n in names), names


def test_v6_6_f1_trailing_textbook_sections_and_chapters_stripping():
    """v6.6 (F1): Strip trailing textbook Section/Chapter citations ('Sections 1.1 - 1.4', 'Chapter 3') from schedule cells."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 1: Logic. Sections 1.1 - 1.4.\n"
        "Week 2: Sets, Sequences, Functions. Sections 2.1-2.4.\n"
        "Week 3: Algorithms. Sections 3.1, 3.2, 3.3.\n"
        "Week 4: Probability. Chapter 6.\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="ICS 6D")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Logic", "Sets") in seq, seq
    assert ("Sets", "Algorithms") in seq, seq
    assert ("Algorithms", "Probability") in seq, seq
    assert not any("Section" in c["canonical_name"] or "Chapter" in c["canonical_name"] for c in g["concepts"])


def test_v6_6_f2_filler_slack_and_optional_attendance_filtering():
    """v6.6 (F2): Filter non-topic filler/slack slots ('Attendance Optional', 'Special Topic or Slack', 'Finish Previous Topics')."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Internet Protocol\n"
        "Lecture 2: attendance optional\n"
        "Lecture 3: Special topic or Slack\n"
        "Lecture 4: Finish previous topics\n"
        "Lecture 5: Transport Layer\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Networks")
    names = {c["canonical_name"].lower() for c in g["concepts"]}
    assert not any(bad in n for n in names for bad in ("attendance", "slack", "finish previous")), names


def test_v6_6_f3_arabic_part_merging_and_part_prefix_stripping():
    """v6.6 (F3): Merge Arabic multi-part lectures ('NP Hard Problems 3 -> 4') and strip leading 'Part 2.' prefixes."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 6: Minimum Spanning Trees, Part 1. Reading: KT 4.5.\n"
        "Lecture 7: Minimum Spanning Trees, Part 2. Union Find. Reading: KT 4.6.\n"
        "Lecture 17: NP hard problems 3 Reading: KT 8.4.\n"
        "Lecture 18: NP hard problems 4 Reading: KT 8.6.\n"
        "Lecture 19: Approximation Algorithms Reading: KT 11.1.\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Algorithms")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Minimum Spanning Trees", "Union Find") in seq, seq
    assert ("NP Hard Problems 3", "Approximation Algorithms") in seq, seq
    assert not any("Part 2" in (h + t) or "NP Hard Problems 4" in (h + t) for h, t in seq), seq


def test_v6_6_f4_sentence_period_splitting_and_divide_and_conquer_protection():
    """v6.6 (F4): Split multi-sentence period-delimited lecture cells without tearing 'Divide and Conquer'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Introduction. The Stable Matching Problem. Reading: KT 1.1.\n"
        "Lecture 10: Divide and Conquer 1 (Merge Sort). Reading: KT 5.1.\n"
        "Lecture 11: Divide and Conquer 2. Randomized Quick-Select. Reading: KT 5.2.\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Algorithms")
    names = {c["canonical_name"] for c in g["concepts"]}
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert "The Stable Matching Problem" in names, names
    assert ("Divide and Conquer 1", "Randomized Quick-Select") in seq, seq
    assert not any(n.startswith("Conquer ") for n in names), names


def test_v6_6_f5_pdf_wrapped_prerequisite_lines_and_prose_guard():
    """v6.6 (F5): Rejoin wrapped lowercase PDF prerequisite lines and abstain on disjunctive/explanatory prose fragments."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges  # type: ignore[no-redef]

    txt = (
        "CS 343 Operating Systems\n"
        "## Prerequisites\n"
        "Any version of CS 214 is acceptable.\n"
        "Required Experience with C or C++\n"
        "environment (e.g., as in CS 211 and CS 213)\n"
        "memory, and the typical Unix system calls for processes, threads, and files+I/O.\n"
        "Experience with C or C++ in part means familiarity with arrays, structs, unions.\n"
    )
    _, edges = extract_course_prereq_edges(txt, doc_title="CS 343")
    heads = {e["head_name"] for e in edges}
    assert "CS 214 Course" in heads, edges
    assert not any(bad in heads for bad in ("Environment", "Memory", "Structs", "Unions")), edges


def test_v6_6_f6_plural_week_range_header_support():
    """v6.6 (F6): Recognize plural 'Weeks X - Y' schedule headers cleanly."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Weeks 1 - 2 | Processes and Threads\n"
        "Weeks 3 - 5 | Memory Management and Virtual Memory\n"
        "Weeks 6 - 8 | File Systems and Disks\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 537")
    assert len(g["units"]) == 3, g["units"]


def test_v6_7_f1_full_month_date_rejection():
    """v6.7 (F1): Reject bare calendar dates with full month names ('August 29', 'November 18-22') as concepts."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 1 — August 29\n"
        "Week 2 — September 3\n"
        "Week 3 — November 18-22\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CSCI 5444")
    assert g["candidates"] == [], g["candidates"]


def test_v6_7_f2_canceled_class_and_class_intro_filtering():
    """v6.7 (F2): Treat 'Class Canceled' as a bridgeable no-class slot and filter 'Class Intro'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Class intro and logistics\n"
        "Lecture 2: Computing the SVD\n"
        "Lecture 3: Class Canceled\n"
        "Lecture 4: Start on optimization and gradient descent.\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 514")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Computing the SVD", "Optimization") in seq, seq
    assert not any("Canceled" in (h + t) or "Class Intro" in (h + t) for h, t in seq), seq


def test_v6_7_f3_hyphenated_numeric_prefix_protection():
    """v6.7 (F3): Preserve hyphenated technical prefixes ('2-universal and pairwise independent hashing')."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 3: Analysis of random hashing. 2-level hashing.\n"
        "Lecture 4: 2-universal and pairwise independent hashing. Hashing for load balancing.\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 514")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Analysis of Random Hashing", "2-universal and Pairwise Independent Hashing") in seq, seq


def test_v6_7_f4_three_word_and_decimal_series_prefixes():
    """v6.7 (F4): Strip 3-word and decimal series prefixes cleanly ('Divide and Conquer 1:', 'Graph Algorithms 1.5:')."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 2: Big-Oh notation\n"
        "Lecture 3: Divide and Conquer 1: Merge Sort, Counting Inversions\n"
        "Lecture 12: Graph Algorithms 1: Depth First Search\n"
        "Lecture 13: Graph Algorithms 1.5: Depth First Search (some proofs)\n"
        "Lecture 14: Graph Algorithms 2: Applications of Depth First Search\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 31")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Big-Oh Notation", "Merge Sort") in seq, seq
    assert ("Depth First Search", "Applications of Depth First Search") in seq, seq
    assert not any("Divide Merge" in (h + t) or "1.5" in (h + t) for h, t in seq), seq


def test_v6_7_f5_carryover_wrapup_clause_pruning():
    """v6.7 (F5): Drop leading 'Finish up <prev>' carry-over clauses when a lecture introduces a new topic."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 5: Exponential concentration bounds and the central limit theorem.\n"
        "Lecture 6: Finish up exponential concentration bound. Bloom Filters.\n"
        "Lecture 7: Finish up Bloom Filters. Min-Hashing for Distinct Elements.\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 514")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Exponential Concentration Bounds", "Bloom Filters") in seq, seq
    assert ("Bloom Filters", "Min-Hashing for Distinct Elements") in seq, seq


def test_v6_7_f6_merged_part1_numeral_cleanup():
    """v6.7 (F6): Strip trailing ' 1' from merged multi-part topics once Part 2 merges."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 8: Inverse RL 1\n"
        "Lecture 9: Inverse RL 2\n"
        "Lecture 10: Adversarial Imitation Learning\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 6960")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Inverse RL", "Adversarial Imitation Learning") in seq, seq


def test_v6_8_f1_prereq_negation_and_section_boundary_stops():
    """v6.8 (F1): Abstain on 'No official prerequisites' and stop scanning at template/logistics headers."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt1 = (
        "CS-UY 4793G Computer Networks\n"
        "Prerequisites\n"
        "Units earned\n"
        "[Enter credits earned - 3, 4 or 6]\n"
        "Course Details\n"
        "● Lecture on Tuesday: 4:15 PM - 6:45 PM\n"
        "● Recitation on Thursday: 4:00 PM - 5:30 PM\n"
        "● Location:\n"
    )
    g1 = extract_syllabus_outline_graph(txt1, doc_title="CS-UY 4793G")
    assert [e for e in g1["candidates"] if e["relation_type"] == "prerequisite_of"] == [], g1["candidates"]

    txt2 = "Prerequisites: No official prerequisites. You should be comfortable with mathematics.\n"
    g2 = extract_syllabus_outline_graph(txt2, doc_title="CSIS 44-566")
    assert [e for e in g2["candidates"] if e["relation_type"] == "prerequisite_of"] == [], g2["candidates"]


def test_v6_8_f2_trailing_due_deadline_stripping():
    """v6.8 (F2): Strip trailing 'Due - ...' submission tails before classification and concept extraction."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 3 (Sep 28): Guest Lecture Due - Sep 28 (12pm): Teaming Information form\n"
        "Week 4 (Oct 5): Controlled Experiments Due - Oct 5 (8am): Personal Perspectives\n"
        "Week 5 (Oct 12): Reading Week (No Class)\n"
        "Week 6 (Oct 19): Analysis of Quantitative Data Due - Oct 19 (8am): Micro Paper Reviews\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 889")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Controlled Experiments", "Analysis of Quantitative Data") in seq, seq
    assert not any("Due" in (h + t) or "Guest Lecture" in (h + t) for h, t in seq), seq


def test_v6_8_f3_textbook_chap_citation_stripping():
    """v6.8 (F3): Strip author-initial textbook chapter citations ('J&M Chap 3', 'J&M Chap 5 & 7')."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 2 n-Gram Language Models J&M Chap 3 Homework 1 released\n"
        "Week 3 Logistic Regression J&M Chap 5 & 7\n"
        "Week 4 Transformer Networks J&M Chap 10\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CSCI 444")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("n-Gram Language Models", "Logistic Regression") in seq, seq
    assert ("Logistic Regression", "Transformer Networks") in seq, seq
    assert not any("Chap" in (h + t) or "J&M" in (h + t) for h, t in seq), seq


def test_v6_8_f4_project_proposal_milestone_filtering():
    """v6.8 (F4): Filter 'Project Proposal' as non-topic admin slot rather than stranding 'Proposal'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 3: Getting data, Pandas, Data Frames\n"
        "Week 4: Project Proposal, Friday\n"
        "Week 5: Model Parameters, Hyper-parameters\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CSIS 44-566")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert not any("Proposal" in (h + t) for h, t in seq), seq


def test_v6_8_f5_duplicate_schedule_pass_deduplication():
    """v6.8 (F5): Suppress duplicate secondary schedule pass (summary + detailed Week 1..6) in one course block."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 1: Controlled Experiments\n"
        "Week 2: Surveys\n"
        "Week 3: Interviews and Focus Groups\n"
        "Week 4: Diaries\n"
        "## Week 1: Controlled Experiments\n"
        "## Week 2: Surveys\n"
        "## Week 3: Interviews and Focus Groups\n"
        "## Week 4: Diaries\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 889")
    assert len(g["units"]) == 4, g["units"]
    assert len(g["candidates"]) == 3, g["candidates"]


def test_v6_8_f6_double_ampersand_and_contrast_symmetry_guard():
    """v6.8 (F6): Split '&&' cleanly and block PDF-merged asymmetric run-on 'vs.' contrast tails."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Introduction to Generative Models && Image Modeling\n"
        "Lecture 2: Variational Autoencoder (VAE)\n"
        "Lecture 3: Bias vs. Variance Polynomial Regression, Cross validation\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 4501")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    contrasts = [e for e in g["candidates"] if e["relation_type"] == "contrasts_with"]
    assert ("Generative Models", "Variational Autoencoder") in seq, seq
    assert not any("&&" in (h + t) for h, t in seq), seq
    assert contrasts == [], contrasts


def test_v6_9_f1_hyphenated_and_bulleted_week_schedules():
    """v6.9 (F1): Parse hyphenated Week-N lines with leading dates and nested bulleted Week / o Lecture schedules."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt_hyph = (
        "Week-1 8/31 Class overview and background knowledge\n"
        "Week-2 9/7 Stack-based buffer overflow 1 Labor Day NOT Observed\n"
        "Week-3 9/14 Stack-based buffer overflow 2\n"
        "Week-4 9/21 Format string vulnerability\n"
        "Week-5 9/28 Written Midterm and Review\n"
        "Week-6 10/5 Heap-based buffer overflow In-class CTF, Written Final\n"
    )
    g1 = extract_syllabus_outline_graph(txt_hyph, doc_title="Sec")
    seq1 = [(e["head_name"], e["tail_name"]) for e in g1["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Stack-based Buffer Overflow", "Format String Vulnerability") in seq1, seq1
    assert ("Format String Vulnerability", "Heap-based Buffer Overflow") in seq1, seq1

    txt_bul = (
        "• Week 1\n"
        "o Lecture: Introduction, motivation, course logistics\n"
        "o Lecture: Decision Trees\n"
        "• Week 2\n"
        "o Lecture: The perceptron (1/2)\n"
        "o Lecture: The perceptron (2/2)\n"
        "o HW1: Decision Trees\n"
        "• Week 3\n"
        "o Lecture: Kernel Methods (1/2)\n"
        "o Lecture: Kernel Methods (2/2)\n"
    )
    g2 = extract_syllabus_outline_graph(txt_bul, doc_title="ML")
    seq2 = [(e["head_name"], e["tail_name"]) for e in g2["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Decision Trees", "The Perceptron") in seq2, seq2
    assert ("The Perceptron", "Kernel Methods") in seq2, seq2


def test_v6_9_f2_assignment_rows_and_mock_exam_filtering():
    """v6.9 (F2): Exclude interleaved Assignment #N due rows and Mock Exam rows from lecture topic sequences."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Linear Models I ; Simple linear regression\n"
        "Lecture 2: Assignment #1 ; Probability, Linear Algebra\n"
        "Lecture 3: Linear Models II ; Logistic regression\n"
        "Lecture 4: Decision Theory\n"
        "Lecture 5: Mock Exam\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="ML")
    names = {c["canonical_name"] for c in g["concepts"]}
    assert "Mock Exam" not in names, names
    assert "Linear Algebra" not in names, names
    assert all("Assignment" not in e["head_name"] and "Assignment" not in e["tail_name"] for e in g["candidates"])


def test_v6_9_f3_cpp_language_token_and_setup_row_filtering():
    """v6.9 (F3): Preserve C++/C# technical tokens and avoid handout-column fallthrough on setup rows."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 0: | 8/19-8/25 | Course Tools; Setting up at home | Installation Guides | Lab 0\n"
        "Week 1: | 8/26-9/2 | Python Basics\n"
        "Week 2: | 9/2-9/8 | Introduction to C++: program structure\n"
        "Week 3: | 9/9-9/15 | Pointers and Memory\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Intro CS")
    names = {c["canonical_name"] for c in g["concepts"]}
    assert "Installation Guides" not in names, names
    assert "C++" in names, names
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Python Basics", "C++") in seq, seq
    assert ("C++", "Pointers") in seq or ("C++", "Pointers and Memory") in seq, seq


def test_v6_9_f4_reverse_chronological_and_acronym_self_loop_guard():
    """v6.9 (F4): Chronologically order descending Week N headings, preserve 'Biological and Artificial Neural Networks', and block CNN self-loop."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "## Week 5\n## Metrics\n"
        "## Week 4\n## CNN: receptive fields, applications\n"
        "## Week 3\n## Convolutional Neural Networks\n"
        "## Week 2\n## Training and Optimizing a Neural Network\n"
        "## Week 1\n## Biological and Artificial Neural Networks\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="DL")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Biological and Artificial Neural Networks", "Training and Optimizing a Neural Network") in seq, seq
    assert ("Convolutional Neural Networks", "CNN") not in seq, seq
    assert ("Convolutional Neural Networks", "Receptive Fields") in seq, seq


def test_v6_9_f5_shared_head_noun_contrast_symmetry():
    """v6.9 (F5): Complete shared technical head nouns in elided 'X vs Y <noun>' contrasts."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = "Lecture 1: Generative Models for Classification ; Generative vs discriminative models; naive Bayes\n"
    g = extract_syllabus_outline_graph(txt, doc_title="ML")
    contrasts = [
        {e["head_name"], e["tail_name"]}
        for e in g["candidates"]
        if e["relation_type"] == "contrasts_with"
    ]
    assert {"Generative Models", "Discriminative Models"} in contrasts, contrasts


def test_v6_9_f6_multipart_title_clause_stem_merging():
    """v6.9 (F6): Merge adjacent 'Topic I ; <desc>' and 'Topic II ; <desc>' lectures even when descriptions differ."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Neural Networks\n"
        "Lecture 2: Introduction to Deep Learning I ; Common architectures of deep learning models and the tools used to implement them. Intro to CNNs.\n"
        "Lecture 3: Introduction to Deep Learning II ; Common architectures of deep learning models and the tools used to implement them.\n"
        "Lecture 4: Dimensionality Reduction\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="ML")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Neural Networks", "Deep Learning") in seq, seq
    assert ("Deep Learning", "Dimensionality Reduction") in seq, seq


def test_v7_0_f1_bare_break_recess_recap_and_last_day_slots():
    """v7.0 (F1): Bridge bare Break and * Recess slots; filter bare Recap and Last day of regular classes."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Memory, Array, Strings\n"
        "Lecture 2: Break\n"
        "Lecture 3: Call-by-Reference\n"
        "Lecture 4: Fall Recess\n"
        "Lecture 5: Struct and I/O\n"
        "Lecture 6: Recap\n"
        "Lecture 7: Last day of regular classes\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 101")
    names = {c["canonical_name"] for c in g["concepts"]}
    assert "Break" not in names and "Fall Recess" not in names and "Recap" not in names, names
    assert "Last Day of Regular Classes" not in names, names
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Memory", "Call-by-Reference") in seq, seq
    assert ("Call-by-Reference", "Struct and I/O") in seq, seq


def test_v7_0_f2_midline_cont_carryover_and_inline_quiz_time():
    """v7.0 (F2/F3): Split mid-line '(cont.) New Topic' carryovers and strip inline 'Quiz N, from 3 to 4 PM.' lead-ins."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Priority queues.\n"
        "Lecture 2: Quiz 1 , from 3 to 4 PM. Disjoint sets. Graph basics.\n"
        "Lecture 3: Shortest path. Spanning trees.\n"
        "Lecture 4: Spanning trees (cont.) Network flow.\n"
        "Lecture 5: Network flow (cont.) Dynamic programming.\n"
        "Lecture 6: Quiz 2 , from 3:00 to 4:00 PM. Dynamic programming (cont.)\n"
        "Lecture 7: Strings.\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 600")
    names = {c["canonical_name"] for c in g["concepts"]}
    assert "From 3 to 4 PM" not in names, names
    assert not any("Spanning Trees Network Flow" in n for n in names), names
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Priority Queues", "Disjoint Sets") in seq, seq
    assert ("Shortest Path", "Network Flow") in seq, seq
    assert ("Network Flow", "Dynamic Programming") in seq, seq
    assert ("Dynamic Programming", "Strings") in seq, seq


def test_v7_0_f3_week_plus_lecture_pipe_table_and_intro_abbrev():
    """v7.0 (F4/F5): Refine Week+Lecture pipe-table rows to Lecture indices and strip abbreviated 'Intro. to' prefixes."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 1 | 02/08/2016 | Lecture 1 | Regression consistency | pdf\n"
        "02/10/2016 | Lecture 2 | Statistical tests | pdf\n"
        "Week 2 | 02/15/2016 | Lecture 3 | Intro. to statistical decision theory | pdf\n"
        "02/17/2016 | Lecture 4 | Logistic regression | pdf\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="MATH 829")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Regression Consistency", "Statistical Tests") in seq, seq
    assert ("Statistical Tests", "Statistical Decision Theory") in seq, seq
    assert ("Statistical Decision Theory", "Logistic Regression") in seq, seq


def test_v7_0_f4_recommended_disjunctive_prereq_list_and_code_title_dedup():
    """v7.0 (F6): Halt prereq collection on recommended/disjunctive list headers and avoid duplicate code+title edges."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges  # type: ignore[no-redef]

    txt_rec = (
        "Prerequisites\n"
        "It is strongly recommended that students have taken one of the following courses:\n"
        "COMP 135, Introduction to Machine Learning\n"
        "COMP 136, Statistical Pattern Recognition\n"
    )
    _, edges_rec = extract_course_prereq_edges(txt_rec, doc_title="COMP 150DL")
    assert edges_rec == [], edges_rec

    txt_mand = (
        "Prerequisites\n"
        "COMP 135, Introduction to Machine Learning\n"
    )
    _, edges_mand = extract_course_prereq_edges(txt_mand, doc_title="COMP 150DL")
    heads = [e["head_name"] for e in edges_mand]
    assert heads == ["COMP 135 Course"], heads


def test_v7_0_f5_pdf_stacked_single_word_topic_cell():
    """v7.0 (F7): Keep stacked single-word PDF topics separate from subsequent multi-word capitalized topics."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import _clean_pdf_table_topic_cell
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import _clean_pdf_table_topic_cell  # type: ignore[no-redef]

    assert _clean_pdf_table_topic_cell("Procedures\nCompiler basics\nCompiler Optimization") == (
        "Procedures; Compiler basics; Compiler Optimization"
    )
    assert _clean_pdf_table_topic_cell("Exceptions\nProcesses and process control\nSignals") == (
        "Exceptions; Processes and process control; Signals"
    )
    assert _clean_pdf_table_topic_cell("Linear\nRegression") == "Linear Regression"


def test_v7_1_f1_canceled_finals_summary_and_flexible_slots():
    """v7.1 (F1): Classify Canceled/Finals week/Course summary/Flexible slots as non-topic/bridgeable and strip resource tails."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 1: Socket Programming Notes WOD: intro.pdf\n"
        "Week 2: Canceled\n"
        "Week 3: Application Layer Slides PDF\n"
        "Week 4: Transport Layer\n"
        "Week 5: Course Summary\n"
        "Week 6: Flexible Slots / TBD\n"
        "Week 7: Finals Week\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 4211")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("Socket Programming", "Application Layer") in pairs, pairs
    assert ("Application Layer", "Transport Layer") in pairs, pairs
    bad = {"Canceled", "Course Summary", "Flexible Slots", "Finals Week", "Notes WOD"}
    for h, t in pairs:
        assert h not in bad and t not in bad, (h, t)


def test_v7_1_f2_hyphenated_part_numbers_and_acronym_protection():
    """v7.1 (F2): Merge hyphenated part numbers (Neural network basics-1/-2) without mangling GPT-4 or HTTP-2."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            _normalize_open_concept_name,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            _normalize_open_concept_name,
            extract_syllabus_outline_graph,
        )

    assert _normalize_open_concept_name("Neural network basics-1") == "Neural Network Basics"
    assert _normalize_open_concept_name("GPT-4") == "GPT-4"
    assert _normalize_open_concept_name("SHA-256") == "SHA-256"

    txt = (
        "Lecture 1: Machine Learning Overview\n"
        "Lecture 2: Neural network basics-1\n"
        "Lecture 3: Neural network basics-2\n"
        "Lecture 4: Deep neural network training-1\n"
        "Lecture 5: Deep neural network training-2\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CSCE 5218")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("Machine Learning Overview", "Neural Network Basics") in pairs, pairs
    assert ("Neural Network Basics", "Deep Neural Network Training") in pairs, pairs
    assert all("-1" not in h and "-2" not in t for h, t in pairs), pairs


def test_v7_1_f3_prereq_stop_at_course_communication_and_technology():
    """v7.1 (F3): Stop prerequisite block parsing at Course Communication / Announcements / Required Technology headers."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges  # type: ignore[no-redef]

    txt = (
        "Prerequisites\n"
        "INST 126 with a grade of C- or better.\n"
        "Course Communication\n"
        "All announcements will be posted on ELMS and Slack; students must check email daily.\n"
        "Required Technology\n"
        "A laptop with Python 3 and Git installed.\n"
    )
    _, edges = extract_course_prereq_edges(txt, doc_title="INST 326")
    heads = [e["head_name"] for e in edges]
    assert heads == ["INST 126 Course"], heads


def test_v7_1_f4_html_nested_ul_li_and_block_br_separation():
    """v7.1 (F4): Separate nested <ul><li> subtopics and capitalized <br> lines inside HTML schedule cells."""
    from bs4 import BeautifulSoup
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import _extract_topic_cell_items
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import _extract_topic_cell_items  # type: ignore[no-redef]

    td1 = BeautifulSoup(
        "<td><font><b>Convolutional Neural Networks (CNNs)</b><ul><li>Convolution and Pooling</li></ul></font></td>",
        "html.parser",
    ).td
    assert _extract_topic_cell_items(td1) == ["Convolutional Neural Networks (CNNs); Convolution and Pooling"]

    td2 = BeautifulSoup(
        "<td><p><b>Reinforcement Learning</b><br><font>Policy Gradients</font></p>"
        "<p><b>Generative Models</b><br><font>Diffusion</font></p></td>",
        "html.parser",
    ).td
    assert _extract_topic_cell_items(td2) == [
        "Reinforcement Learning; Policy Gradients",
        "Generative Models; Diffusion",
    ]


def test_v7_1_f5_pdf_merged_header_padding_columns():
    """v7.1 (F5): Align Word/Google-Docs merged PDF schedule table columns (UF COP 3530 and UMD INST 326)."""
    from pathlib import Path
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            extract_structured_text_from_pdf,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            extract_structured_text_from_pdf,
            extract_syllabus_outline_graph,
        )

    uf_path = Path("data/heldout_syllabi_v7_0_unseen/ufl_cop3530_su20_syllabus.pdf")
    if uf_path.exists():
        g_uf = extract_syllabus_outline_graph(extract_structured_text_from_pdf(uf_path), doc_title="COP 3530")
        assert len(g_uf["candidates"]) >= 10, len(g_uf["candidates"])

    umd_path = Path("data/heldout_syllabi_v7_0_unseen/umd_inst326_f20_syllabus.pdf")
    if umd_path.exists():
        g_umd = extract_syllabus_outline_graph(extract_structured_text_from_pdf(umd_path), doc_title="INST 326")
        assert len(g_umd["candidates"]) >= 10, len(g_umd["candidates"])
        prose = [c for c in g_umd["candidates"] if c.get("evidence_type") == "EXPLICIT_PROSE" or c["head_name"].endswith(" Course")]
        assert len(prose) == 1 and prose[0]["head_name"] == "INST 126 Course", prose


def test_v7_2_f1_mathjax_unwrap_and_slides_lecture_tail():
    """v7.2 (F1): Unwrap inline MathJax '\\(k\\) -NNs' -> 'k-NNs' and strip trailing 'Slides Lecture N' resource tails."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            _normalize_open_concept_name,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            _normalize_open_concept_name,
            extract_syllabus_outline_graph,
        )

    assert _normalize_open_concept_name(r"\(k\) -NNs") == "k-NNs"
    txt = (
        r"Lecture 1: ML Fundamentals" + "\n"
        r"Lecture 2: \(k\) -NNs" + "\n"
        r"Lecture 3: Preprocessing" + "\n"
        r"Lecture 4: Ethics" + "\n"
        r"Lecture 5: Ethics Slides Lecture 23" + "\n"
        r"Lecture 6: Deployment" + "\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CPSC 330")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("ML Fundamentals", "k-NNs") in pairs, pairs
    assert ("k-NNs", "Preprocessing") in pairs, pairs
    assert all("Slides" not in h and "Slides" not in t and "\\" not in h and "\\" not in t for h, t in pairs), pairs


def test_v7_2_f2_bare_finals_project_work_and_intro_plus():
    """v7.2 (F2): Filter bare FINALS and Project Work slots, and strip leading 'Intro + ' prefixes."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Intro + Agents\n"
        "Lecture 2: Uninformed Search\n"
        "Lecture 3: Project Work\n"
        "Lecture 4: FINALS\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 4700")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert pairs == [("Agents", "Uninformed Search")], pairs


def test_v7_2_f3_prereq_stop_at_reference_materials():
    """v7.2 (F3): Stop prerequisite scanning at Reference Materials / Reading Materials headers."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges  # type: ignore[no-redef]

    txt = (
        "Prerequisites\n"
        "CSC 2720 or DSCI 2720 with a grade of C or higher\n"
        "Reference Materials\n"
        "• Textbook: Artificial Intelligence: A Modern Approach. Stuart Russell and Peter Norvig, Pearson Publishing.\n"
    )
    _, edges = extract_course_prereq_edges(txt, doc_title="DSCI 4810")
    assert edges == [], edges


def test_v7_2_f4_date_parenthesized_week_schedule():
    """v7.2 (F4): Parse 'Mon DD (week N): Topic' date-prefixed parenthesized week schedules."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Jan 24 (week 1): Introduction, Course Overview, Machine Learning Basics\n"
        "Jan 31 (week 2): Linear Classifier, Multi-class Classification\n"
        "Feb 7 (week 3): Neural Networks, backpropagation\n"
        "Feb 14 (week 4): Convolutional Neural Networks\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 747")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("Machine Learning Basics", "Linear Classifier") in pairs, pairs
    assert ("Linear Classifier", "Neural Networks") in pairs, pairs
    assert ("Neural Networks", "Convolutional Neural Networks") in pairs, pairs


def test_v7_3_f1_roman_numerals_above_five_and_course_info():
    """v7.3 (F1): Collapse Roman numeral part suffixes up to XX and suppress Course Info / milestone slots."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Course Info & Introduction\n"
        "Lecture 2: Programming I\n"
        "Lecture 3: Programming II\n"
        "Lecture 4: Modeling I\n"
        "Lecture 5: Modeling V\n"
        "Lecture 6: Modeling VI\n"
        "Lecture 7: Modeling XIII\n"
        "Lecture 8: EDA Meeting\n"
        "Lecture 9: Final Report\n"
        "Lecture 10: Presentation\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="STOR 320")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert pairs == [("Programming", "Modeling")], pairs


def test_v7_3_f2_plural_week_ranges_continuity():
    """v7.3 (F2): Treat plural week ranges ('Weeks 3-6' -> 'Weeks 7-9') as strictly adjacent in the continuity gate."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 1: Data principles\n"
        "Week 2: Data visualization\n"
        "Weeks 3-6: Linear regression\n"
        "Weeks 7-9: Logistic regression\n"
        "Weeks 10-11: Quantifying uncertainty\n"
        "Week 12: Model evaluation\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="STAT 155")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("Linear Regression", "Logistic Regression") in pairs, pairs
    assert ("Logistic Regression", "Quantifying Uncertainty") in pairs, pairs
    assert ("Quantifying Uncertainty", "Model Evaluation") in pairs, pairs


def test_v7_3_f3_readings_section_guard_prevents_textbook_leaks():
    """v7.3 (F3): Ignore weekly textbook bullets under Readings so they do not leak or collide with Course Outline."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Readings\n"
        "• Week 1: Automate the Boring Stuff with Python by Al Sweigart. Free from website.\n"
        "• Weeks 2 and 3: Python for Data Analysis, 2nd edition by Wes McKinney. Available for free.\n"
        "Course Outline\n"
        "Week 1 : Introduction to Python\n"
        "Week 2 : Data Structures\n"
        "Week 3 : Data Visualization\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="DPIR Python")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert pairs == [("Python", "Data Structures"), ("Data Structures", "Data Visualization")], pairs


def test_v7_3_f4_numeric_md_schedule_and_passive_prereq_trim():
    """v7.3 (F4): Parse numeric M/D: schedules with wrap-around deduplication and trim passive-voice prereq tails."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Prerequisites\n"
        "Graduate level probability and statistics (including regression) is assumed.\n"
        "Course Calendar\n"
        "1/10: Introduction to Network Analysis\n"
        "1/24: Network Data Structures\n"
        "1/31: Review Homework #2 & begin Degree Centrality\n"
        "2/7: (MORE) Degree Centrality\n"
        "2/14: Guest Lecture (Jane Doe): Ego-Centric Social Networks\n"
        "1/10: Introduction to Network Analysis\n"
        "1/24: Network Data Structures\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CRJ 605")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("Graduate Level Probability and Statistics", "CRJ 605 Course") in pairs, pairs
    assert ("Network Analysis", "Network Data Structures") in pairs, pairs
    assert ("Network Data Structures", "Degree Centrality") in pairs, pairs
    assert ("Degree Centrality", "Ego-Centric Social Networks") in pairs, pairs
    assert all("Assumed" not in h for h, _ in pairs), pairs


def test_v7_3_f5_html_deliverable_table_guard_and_br_chapters(tmp_path):
    """v7.3 (F5): Skip submission/due-date tables and split <br>-delimited multi-chapter HTML paragraphs."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )

    html = (
        "<html><body>"
        "<table><tr><th>Part</th><th>Description</th><th>Method of Submission</th><th>Due Date (Time)</th></tr>"
        "<tr><td>P1</td><td>Proposal Meeting</td><td>Canvas</td><td>Oct 1</td></tr>"
        "<tr><td>P2</td><td>Final Report</td><td>Canvas</td><td>Dec 1</td></tr></table>"
        "<p><strong>Chapter 1: Markov Decision Processes</strong><br />MDP basics.<br />"
        "<strong>Chapter 2: Bellman Equations</strong><br />Dynamic programming.<br />"
        "<strong>Chapter 3: Temporal Difference Learning</strong><br />Q-learning.</p>"
        "</body></html>"
    )
    p = tmp_path / "sample_v73.html"
    p.write_text(html, encoding="utf-8")
    g = extract_syllabus_outline_graph(extract_structured_text_from_html(p), doc_title="RL MVA")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("Markov Decision Processes", "Bellman Equations") in pairs, pairs
    assert ("Bellman Equations", "Temporal Difference Learning") in pairs, pairs
    assert all("Final Report" not in h and "Final Report" not in t for h, t in pairs), pairs


def test_v7_4_f1_html_nav_toc_and_software_env_prereq_boundary(tmp_path):
    """v7.4 (F1): Exclude <nav> / 'On this page' TOC sidebars and terminate Prerequisites at Software Environment."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )

    html = (
        "<html><body>"
        "<nav role='navigation'><h2>On this page</h2><ul>"
        "<li>Prerequisites</li><li>Learning resources</li><li>Course infrastructure and communication</li>"
        "</ul></nav>"
        "<h2>Prerequisites</h2>"
        "<ul><li>CS 1501 Algorithms and Data Structures 2</li></ul>"
        "<h2>Software Environment</h2>"
        "<ul><li>Anaconda (a python-based software suite)</li></ul>"
        "</body></html>"
    )
    p = tmp_path / "sample_v74_nav.html"
    p.write_text(html, encoding="utf-8")
    g = extract_syllabus_outline_graph(extract_structured_text_from_html(p), doc_title="CS 1671")
    heads = {c["head_name"] for c in g["candidates"]}
    assert "CS 1501 Course" in heads, heads
    assert "Learning Resources" not in heads, heads
    assert "Course Infrastructure and Communication" not in heads, heads
    assert "Software Environment" not in heads, heads
    assert "Anaconda" not in heads, heads


def test_v7_4_f2_coordinated_modifier_and_prepositional_and_preservation():
    """v7.4 (F2): Preserve coordinated modifier and prepositional 'and' compounds without dangling fragments."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 3: Convexity of Functions\n"
        "Week 4: Necessary and Sufficient Conditions for Local Minimum\n"
        "Week 5: Iterative Methods in Unconstrained Optimization\n"
        "Week 6: Constrained Optimization with Equality and Inequality Constraints\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="MTM 4502")
    names = {c["canonical_name"] for c in g["concepts"]}
    assert "Necessary" not in names, names
    assert "Necessary and Sufficient Conditions for Local Minimum" in names, names
    assert "Constrained Optimization With Equality" not in names, names


def test_v7_4_f3_trailing_guest_speaker_and_ta_stripping():
    """v7.4 (F3): Strip trailing guest speaker names and TA tags before splitting topics."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Evaluation\n"
        "Lecture 2: VA, AI, and Trust; Adam Coscia\n"
        "Lecture 3: Visual Analytics\n"
        "Lecture 4: Clinical NLP Systems, Luke Breitfeller (guest lecture)\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CS 541")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("Evaluation", "VA, AI, and Trust") in pairs, pairs
    assert ("VA, AI, and Trust", "Visual Analytics") in pairs, pairs
    assert ("Visual Analytics", "Clinical NLP Systems") in pairs, pairs
    assert all("Luke Breitfeller" not in h and "Luke Breitfeller" not in t for h, t in pairs), pairs


def test_v7_4_f4_nontopic_inclass_activities_and_midclause_weekday_cancellations():
    """v7.4 (F4): Filter in-class exercise / begin in class / debate / project match day and weekday cancellations."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Communication\n"
        "Lecture 2: In-Class Exercise: Design Static Visualizations\n"
        "Lecture 3: Project match day, CRCD tutorial\n"
        "Lecture 4: Exploratory Data Analysis\n"
        "Lecture 5: Debate (in class) TA\n"
        "Lecture 6: Attention mechanism; AAG Week: No Thursday class\n"
        "Lecture 7: AAG Week: No Tuesday class\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="VIS 441")
    names = {c["canonical_name"].lower() for c in g["concepts"]}
    assert not any(bad in n for n in names for bad in ("in-class exercise", "project match day", "debate", "no tuesday class")), names


def test_v7_4_f5_parenthetical_acronym_multipart_continuation():
    """v7.4 (F5): Recognize 'Convolutional Neural Network (CNN) I' -> 'CNN II' as a same-topic continuation."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 4: Deep Learning for Vector Data\n"
        "Week 5: Convolutional Neural Network (CNN) I: Basic Concepts\n"
        "Week 6: CNN II: Building CNN for Geospatial Images\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="GEOG 4921")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("Convolutional Neural Network (CNN) I", "CNN II") not in pairs, pairs
    assert any(h.startswith("Convolutional Neural Network") and "Building CNN" in t for h, t in pairs), pairs


def test_v7_4_f6_abbreviated_chapter_outline_and_inline_multibullets():
    """v7.4 (F6): Parse bulleted 'Ch.N:' outline headers and split inline multi-bullet chapter lines."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "3 Outline and Tentative Schedule\n"
        "• Ch.0: Mathematical Preliminaries\n"
        "• Ch.1: Information Measures\n"
        "• Ch.2: Data Compression\n"
        "• Ch.3: Asymptotic Equipartition Property • Ch.4: Channel Capacity\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="IT 5XSE0")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("Mathematical Preliminaries", "Information Measures") in pairs, pairs
    assert ("Information Measures", "Data Compression") in pairs, pairs
    assert ("Data Compression", "Asymptotic Equipartition Property") in pairs, pairs
    assert ("Asymptotic Equipartition Property", "Channel Capacity") in pairs, pairs


def test_v7_5_f1_module_assignment_due_and_project_selection_filtering():
    """v7.5 (F1): Filter 'Module N assignment (#k) due' and 'Exam and project selection' admin slots."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Unit 1 Module 4 assignment (#3) due\n"
        "Unit 2 Module 1 assignment (#4) due\n"
        "Week 10-11 - Raster data continued\n"
        "Unit 2 Module 2 assignment (#5) due (end of week 11)\n"
        "Week 12 - Exam and project selection\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="GEOG 246")
    names = {c["canonical_name"].lower() for c in g["concepts"]}
    assert not any("assignment" in n or "project selection" in n for n in names), names


def test_v7_5_f2_five_digit_course_codes_room_exclusion_and_course_operation_stop():
    """v7.5 (F2): Parse 5-digit course codes (MATH 50024), ignore Location: MSB 158, and stop prereq block at Course operation."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_course_prereq_edges  # type: ignore[no-redef]

    txt = (
        "MATH 50024 Computational Statistics\n"
        "• Location: MSB 158\n"
        "Course prerequisites\n"
        "MATH 20011 and MATH 21001 are required for this course.\n"
        "Course operation\n"
        "Attendance is expected.\n"
    )
    _, edges = extract_course_prereq_edges(txt, doc_title="MATH 50024")
    pairs = {(e["head_name"], e["tail_name"]) for e in edges}
    assert ("MATH 20011 Course", "MATH 50024 Course") in pairs, pairs
    assert ("MATH 21001 Course", "MATH 50024 Course") in pairs, pairs
    assert not any("MSB 158" in t or "Course Operation" in h for h, t in pairs), pairs


def test_v7_5_f3_trailing_tabular_homework_column_stripping():
    """v7.5 (F3): Strip trailing tabular 'HW N: ...' / 'Quiz HW N: ...' columns appended to schedule topics."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 4: Inferential Statistics HW 4: Sampling\n"
        "Week 5: External Data: JSON HW 5: Getting Data\n"
        "Week 6: Linear Modeling Quiz HW 6: Linear Modeling\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="IST 687")
    names = {c["canonical_name"] for c in g["concepts"]}
    assert not any("HW " in n or "Quiz" in n for n in names), names


def test_v7_5_f4_generic_modifier_conjunction_domain_preservation():
    """v7.5 (F4): Keep generic modifier + 'and' + prepositional domain qualifier intact instead of truncating to 'Other Issues'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import _split_and_carefully
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import _split_and_carefully  # type: ignore[no-redef]

    res = _split_and_carefully("Other Issues and Developments in the Sovereign Debt literature")
    assert res == ["Other Issues and Developments in the Sovereign Debt literature"], res


def test_v7_5_f5_contrast_run_on_word_limit_guard():
    """v7.5 (F5): Reject contrasts_with pairs whose extracted side exceeds 4 words from multi-column PDF concatenation."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 6: Pictures vs numbers Introduction to visualization Data Viz\n"
        "Week 7: Supervised vs Unsupervised Learning\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="IST 687")
    contrasts = [(c["head_name"], c["tail_name"]) for c in g["candidates"] if c["relation_type"] == "contrasts_with"]
    assert not any("Introduction to Visualization" in h or "Introduction to Visualization" in t for h, t in contrasts), contrasts
    assert any("Supervised" in (h + t) and "Unsupervised" in (h + t) for h, t in contrasts), contrasts


def test_v7_6_f1_numbered_fallback_excludes_learning_outcomes_and_textbooks():
    """v7.6 (F1): Never treat numbered Bloom-verb learning outcomes or textbook lists as syllabus schedule units."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Required Texts\n"
        "1. Forouzan, B. Introduction to Data Communications and Networking 3rd ed.\n"
        "2. Handouts & Online Readings as assigned\n"
        "3. Tanenbaum Computer Networks 5th ed.\n"
        "Course Learning Outcomes\n"
        "1. Create a truth table for a logical expression. Derive a logical expression.\n"
        "2. Construct a circuit from a logical expression using AND, OR, and NOT gates.\n"
        "3. Describe set notations using predicate calculus.\n"
        "4. Define binary relations and calculate permutations.\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CSC 226")
    assert len(g["candidates"]) == 0, g["candidates"]


def test_v7_6_f2_reject_narrative_prose_week_sentences():
    """v7.6 (F2): Reject narrative prose paragraphs using 'Week N' as subject without a schedule delimiter."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 1 will introduce participants to supervised and unsupervised machine learning methods.\n"
        "Week 2 will feature pitch sessions and project hacking.\n"
        "Week 3 will cover collaborative open science workflows.\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Bootcamp")
    assert len(g["candidates"]) == 0, g["candidates"]


def test_v7_6_f3_standalone_dated_week_header_pairing():
    """v7.6 (F3): Pair standalone 'Week N (M/D)' lines with their immediately following topic or exam line."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Schedule of Classes\n"
        "Week 2 (9/10)\n"
        "Memory applications I: Classroom learning\n"
        "Week 3 (9/17)\n"
        "Recognition memory\n"
        "Week 4 (9/24)\n"
        "Associative memory\n"
        "Week 5 (10/1)\n"
        "In-class midterm exam\n"
        "Week 6 (10/8)\n"
        "Semantic memory\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Psych 303")
    pairs = [(c["head_name"], c["tail_name"]) for c in g["candidates"]]
    assert ("Recognition Memory", "Associative Memory") in pairs, pairs
    assert ("Associative Memory", "Semantic Memory") in pairs, pairs


def test_v7_7_f1_revision_final_exams_and_project_milestone_filtering():
    """v7.7 (F1): Filter Revision, plural Final Exams, Project Released, and Project Topic Due slots."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Project released\n"
        "Lecture 2: Arrays\n"
        "Lecture 3: Project Topic Due\n"
        "Lecture 4: Pointers\n"
        "Lecture 5: Revision\n"
        "Lecture 6: Final Exams\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Data Structures")
    names = {c["canonical_name"].lower() for c in g["concepts"]}
    for bad in ("project released", "project topic due", "revision", "final exams"):
        assert bad not in names, names
    assert all(
        bad not in (e["head_name"].lower() + " " + e["tail_name"].lower())
        for e in g["candidates"]
        for bad in ("project", "revision", "final exam")
    ), g["candidates"]


def test_v7_7_f2_hyphenated_part_number_stripping():
    """v7.7 (F2): Strip hyphenated 'Part-1' cleanly without leaving a dangling 'Part' token."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 5: PlantUML\n"
        "Lecture 6: UMPLE Part-1 (Model-Driven Development)\n"
        "Lecture 7: Creational Patterns\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="OOP")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("PlantUML", "UMPLE") in seq, seq
    assert ("UMPLE", "Creational Patterns") in seq, seq
    assert not any("UMPLE Part" in (h + t) for h, t in seq), seq


def test_v7_7_f3_repeated_colon_prefix_and_subword_overlap():
    """v7.7 (F3): Prefer specific subtopics over repeated colon-prefixed module headers and single-word overlaps."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 3: Human: Attention\n"
        "Lecture 4: Human: Memory\n"
        "Lecture 5: Imperfect Competition\n"
        "Lecture 6: Competition, Productivity and Misallocation\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Mixed")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Attention", "Memory") in seq, seq
    assert ("Imperfect Competition", "Productivity and Misallocation") in seq, seq


def test_v7_7_f4_readings_section_reset_and_coordinated_ordinals():
    """v7.7 (F4): Reset readings-section skip on 'Weekly lesson plan:' and preserve coordinated ordinal phrases."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Textbook:\n"
        "Some Classic Book (2006)\n"
        "Weekly lesson plan:\n"
        "Week 1: Parametrized Regular Surfaces\n"
        "Week 2: The first and second fundamental forms\n"
        "Week 3: Theory of surfaces\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Differential Geometry")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Parametrized Regular Surfaces", "The First and Second Fundamental Forms") in seq, seq
    assert ("The First and Second Fundamental Forms", "Theory of Surfaces") in seq, seq


def test_v7_8_f1_slide_link_echo_bare_hw_and_final_ctf_stripping():
    """v7.8 (F1): Strip trailing inline slide echoes ('L13 ...'), bare 'Hw', and filter '*** FinalCTF *** Final'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Return-oriented programming L13 Return-oriented Programming Hw\n"
        "Lecture 2: Heap exploitation L14 Heap Exploitation Hw\n"
        "Lecture 3: Cache and cache side-channel L15 Heap Exploitation Hw12 Hw13\n"
        "Lecture 4: *** FinalCTF *** Final\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="CY 5770")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Return-oriented Programming", "Heap Exploitation") in seq, seq
    assert ("Heap Exploitation", "Cache and Cache Side-channel") in seq, seq
    assert not any("Hw" in (h + t) or "FinalCTF" in (h + t) or "L13" in (h + t) for h, t in seq), seq


def test_v7_8_f2_readings_section_markdown_heading_reset():
    """v7.8 (F2): Reset readings-section skip when a subsequent non-readings markdown heading starts."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "## Textbooks\n"
        "Bayesian Data Analysis, 3rd Edition\n"
        "## Course content\n"
        "Week 1: Prior beliefs\n"
        "Week 2: Monte Carlo methods\n"
        "Week 3: Variational inference\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Bayesian Modelling")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Prior Beliefs", "Monte Carlo Methods") in seq, seq
    assert ("Monte Carlo Methods", "Variational Inference") in seq, seq


def test_v7_8_f3_inline_period_lecture_and_abbreviated_theorem():
    """v7.8 (F3): Parse date-prefixed 'Lecture N.' rows, strip trailing 'Read N, Ex.', and preserve 'Fund. Thm'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "April 7 Lecture 1. Groups Read 1, Ex. 1.1\n"
        "April 10 Lecture 2. Examples + Recitation Read 2, Five from Ex. 2\n"
        "April 14 Lecture 3. Finite Groups; Subgroups Read 3, Five from Ex. 3\n"
        "June 9 Lecture 4. Fund. Thm of Finite Abelian Groups Read 11, Five from Ex. 11\n"
        "June 14 Lecture 5. Sylow Theorems Read 24, Five from Ex. 24\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Algebra I")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Groups", "Finite Groups") in seq, seq
    assert not any("Recitation" in (h + t) or "Read" in (h + t) for h, t in seq), seq
    assert not any(h == "Fund" or t == "Fund" for h, t in seq), seq


def test_v7_9_f1_middle_initial_and_paper_deadline_stripping():
    """v7.9 (F1): Preserve middle initials ('Charles W. Mill') and strip trailing 'Paper N due' suffixes."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "• week 6: Social Contract Theory\n"
        "• week 7: Charles W. Mill's Analysis of Social Contract Theory\n"
        "• week 8: Utilitarianism, Paper 2 due Thursday\n"
        "• week 9: Virtue Ethics\n"
        "• week 10: Virtue Ethics, Paper 3 due Thursday\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Introduction to Ethics")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert not any(h == "Charles W" or t == "Charles W" for h, t in seq), seq
    assert not any("Paper 3" in (h + t) or "Paper 2" in (h + t) for h, t in seq), seq
    assert ("Utilitarianism", "Virtue Ethics") in seq, seq


def test_v7_9_f2_shared_modifier_and_preservation():
    """v7.9 (F2): Never split shared post-nominal 'and' phrases into bare generic heads like 'Variants'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 9: Attention Models\n"
        "Week 10: Deep Generative Models\n"
        "Week 11: Variants and Applications of Generative Models in Vision\n"
        "Week 12: Recent Trends\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Deep Learning for Computer Vision")
    seq = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Attention Models", "Deep Generative Models") in seq, seq
    assert not any(h == "Variants" or t == "Variants" for h, t in seq), seq


def test_v7_9_f3_explicit_prose_prereq_fragment_rejection():
    """v7.9 (F3): Reject meta-prerequisite prose fragments and wh-clauses while keeping course-code prerequisites."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "ECO 220: Microeconomic Analysis\n"
        "Prerequisites\n"
        "The first prerequisite is that you must have completed a principles of economics course (ECO 101).\n"
        "• What a derivative of a function represents (i.e., slope of a tangent line).\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="ECO 220: Microeconomic Analysis")
    prereqs = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "prerequisite_of"]
    assert ("ECO 101 Course", "ECO 220 Course") in prereqs, prereqs
    assert not any("First Prerequisite" in h or h.startswith("What ") for h, _ in prereqs), prereqs


def test_v7_9_f4_standalone_week_colon_and_dated_lecture_lookahead():
    """v7.9 (F4): Recover weekly topics under standalone 'WEEK N:' headers and '## Week N.' + dated 'Lecture:' lines."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt1 = (
        "Course Outline\n"
        "WEEK 1:\n"
        "Course Introduction\n"
        "WEEK 2:\n"
        "Calculus Review\n"
        "WEEK 3:\n"
        "Consumer Preferences; Indifference Curves\n"
        "WEEK 4:\n"
        "Utility Function; Budget Constraint\n"
    )
    g1 = extract_syllabus_outline_graph(txt1, doc_title="ECO 220")
    seq1 = [(e["head_name"], e["tail_name"]) for e in g1["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Calculus Review", "Consumer Preferences") in seq1, seq1
    assert ("Consumer Preferences", "Utility Function") in seq1, seq1

    txt2 = (
        "## Week 1.\n"
        "1/27/2025 Lecture: Data Wrangling . Lab: Matrices\n"
        "## Week 2.\n"
        "2/3/2025 Lecture: Data Visualization Lab Topic: ggplot2\n"
        "## Week 3.\n"
        "2/10/2025 Lecture: Linear Regression Reading: Ch 4\n"
    )
    g2 = extract_syllabus_outline_graph(txt2, doc_title="BIOL 607")
    seq2 = [(e["head_name"], e["tail_name"]) for e in g2["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Data Wrangling", "Data Visualization") in seq2, seq2
    assert ("Data Visualization", "Linear Regression") in seq2, seq2


def test_v8_0_f1_preserve_labor_prefix_and_numbered_lab_strip():
    """v8.0 (F1): Preserve ordinary words starting with 'Lab' (e.g., Labor Supply) while still stripping 'Lab 1:' prefixes."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import _normalize_open_concept_name
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import _normalize_open_concept_name  # type: ignore[no-redef]

    assert _normalize_open_concept_name("Labor Supply") == "Labor Supply"
    assert _normalize_open_concept_name("Labor Microeconomics") == "Labor Microeconomics"
    assert _normalize_open_concept_name("Lab 1: Resampling") == "Resampling"
    assert _normalize_open_concept_name("Lab: Data Wrangling") == "Data Wrangling"


def test_v8_0_f2_filter_activity_only_demo_and_work_day_slots():
    """v8.0 (F2): Filter non-concept activity placeholders (Work Day, Live Demo, Interactive Example, Review + Example)."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Data Types\n"
        "Lecture 2: Data Structures\n"
        "Lecture 3: Interactive Example\n"
        "Lecture 4: Live Demo\n"
        "Lecture 5: Model Workflows\n"
        "Lecture 6: Work Day\n"
        "Lecture 7: Neural Networks\n"
        "Lecture 8: Transformers\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="ESS 330")
    names = {e["head_name"] for e in g["candidates"]} | {e["tail_name"] for e in g["candidates"]}
    for bad in ("Interactive Example", "Live Demo", "Work Day"):
        assert bad not in names, names
    assert "Data Types" in names and "Data Structures" in names and "Neural Networks" in names and "Transformers" in names, names


def test_v8_0_f3_preserve_ampersand_gerund_paired_and_parallel_modifiers():
    """v8.0 (F3): Preserve paired modifiers, ampersand gerunds, and parallel adjectival lists sharing a head noun."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Ethics in Machine Learning\n"
        "Lecture 2: Train and Test Splits k-fold CV\n"
        "Lecture 3: Evaluating & Tuning a model\n"
        "Lecture 4: w16: Local, Focal, Zonal Operations\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="ML 101")
    pairs = [(e["head_name"], e["tail_name"]) for e in g["candidates"]]
    names = {h for h, _ in pairs} | {t for _, t in pairs}
    assert "Train" not in names and "Evaluating" not in names and "Local" not in names, pairs
    assert any("Train and Test Splits" in n for n in names), names
    assert any("Local, Focal, Zonal Operations" in n for n in names), names


def test_v8_0_f4_comma_delimited_date_week_headers():
    """v8.0 (F4): Parse 'Week N, DD Mon YYYY & DD Mon YYYY - Topic' schedule headers without matching narrative prose."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 2, 28 Jan 2020 & 30 Jan 2020 - Comparative Political Analysis\n"
        "Week 3, 4 Feb 2020 & 6 Feb 2020 - The State\n"
        "Week 4, 11 Feb 2020 & 13 Feb 2020 - Development\n"
        "Week 5, students should submit their first memo to the teaching assistant.\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="GOVT 203")
    pairs = [(e["head_name"], e["tail_name"]) for e in g["candidates"] if e["relation_type"] == "precedes_in_syllabus"]
    assert ("Comparative Political Analysis", "The State") in pairs, pairs
    assert ("The State", "Development") in pairs, pairs
    assert not any("students" in h.lower() or "students" in t.lower() for h, t in pairs), pairs


def test_v8_1_f1_strip_html_permalink_pilcrow(tmp_path):
    """v8.1 (F1): Strip Sphinx/MkDocs/Jupyter permalink anchors (¶) in HTML extraction and concept normalization."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            extract_structured_text_from_html,
            extract_syllabus_outline_graph,
        )

    html = (
        "<html><body>"
        '<h2>Week 1: Parallelism<a class="headerlink" href="#w1">¶</a></h2>'
        '<h2>Week 2: Varieties of Neural Network<a class="headerlink" href="#w2">¶</a></h2>'
        '<h2>Week 3: Measuring and Analyzing Performance<a class="headerlink" href="#w3">¶</a></h2>'
        "</body></html>"
    )
    p = tmp_path / "sphinx_v81.html"
    p.write_text(html, encoding="utf-8")
    g = extract_syllabus_outline_graph(extract_structured_text_from_html(p), doc_title="CMSC 35200")
    pairs = [(e["head_name"], e["tail_name"]) for e in g["candidates"]]
    assert ("Parallelism", "Varieties of Neural Network") in pairs, pairs
    assert ("Varieties of Neural Network", "Measuring and Analyzing Performance") in pairs, pairs
    assert all("¶" not in h and "¶" not in t for h, t in pairs), pairs


def test_v8_1_f2_international_holidays_and_multiweek_breaks():
    """v8.1 (F2): Filter international holidays (Good Friday, Easter Monday) and multi-week breaks."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Lecture 1: Angular Kinematics\n"
        "Lecture 2: Configuration Constraints\n"
        "Lecture 3: Two week break Apr 07 -18\n"
        "Lecture 4: Good Friday\n"
        "Lecture 5: Easter Monday\n"
        "Lecture 6: Lagrange's Equations\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="ME41055")
    names = {e["head_name"] for e in g["candidates"]} | {e["tail_name"] for e in g["candidates"]}
    for bad in ("Two Week Break", "Good Friday", "Easter Monday"):
        assert bad not in names, names
    assert "Angular Kinematics" in names and "Configuration Constraints" in names, names


def test_v8_1_f3_abbreviated_assignment_labels():
    """v8.1 (F3): Strip and filter abbreviated assignment labels such as 'Excel Assgnmt (Ch 7)'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 7: Ch 7. Sampling and Sampling Distributions. Excel Assgnmt (Ch 7)\n"
        "Week 8: Ch 8. Interval Estimation. Excel Assgnmt (Ch 8)\n"
        "Week 9: Ch 9. Hypothesis Testing. Excel Assgnmt (Ch 9)\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="E370")
    pairs = [(e["head_name"], e["tail_name"]) for e in g["candidates"]]
    assert ("Sampling and Sampling Distributions", "Interval Estimation") in pairs, pairs
    assert ("Interval Estimation", "Hypothesis Testing") in pairs, pairs
    assert all("Assgnmt" not in h and "Assgnmt" not in t for h, t in pairs), pairs


def test_v8_1_f4_reject_pure_logistics_slot_cells():
    """v8.1 (F4): Reject pure logistics-slot cells containing only Lecture/Exercise/PS/No-Exercise markers."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_syllabus_outline_graph  # type: ignore[no-redef]

    txt = (
        "Week 2: Feb 29: Exercise 1 Lecture 2 PS1\n"
        "Week 3: Mar 7: Lecture 3 Exercise 2 PS2\n"
        "Week 4: Mar 14: No exercise Lecture 6 PS5\n"
        "Week 5: Mar 21: No exercise\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="AFE 2024")
    assert g["candidates"] == [], g["candidates"]


def test_v8_1_f5_strip_trailing_standalone_intro():
    """v8.1 (F5): Strip trailing standalone 'Intro.' left behind after textbook chapter removal."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import _normalize_open_concept_name
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import _normalize_open_concept_name  # type: ignore[no-redef]

    assert _normalize_open_concept_name("McCulloch-Pitts networks Intro.") == "McCulloch-Pitts Networks"
    assert _normalize_open_concept_name("Ports and TCP intro") == "Ports and TCP"


def test_v8_2_f1_strip_part_with_roman_numeral_cleanly():
    """v8.2 (F1): Strip 'Part I'/'Part II' as a unit so 'Part' is never left dangling after multi-part merging."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            _normalize_open_concept_name,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            _normalize_open_concept_name,
            extract_syllabus_outline_graph,
        )

    assert _normalize_open_concept_name("Geoarchaeology Part I") == "Geoarchaeology"
    assert _normalize_open_concept_name("GIS Part II") == "GIS"

    txt = (
        "Week 1 - Introduction to Environmental Anthropology\n"
        "Week 2 - Geoarchaeology Part I\n"
        "Week 3 - Geoarchaeology Part II\n"
        "Week 4 - Paleoethnobotany Part I\n"
        "Week 5 - Paleoethnobotany Part II\n"
        "Week 6 - Isotopes\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Environmental Archaeology")
    pairs = [(e["head_name"], e["tail_name"]) for e in g["candidates"]]
    assert ("Environmental Anthropology", "Geoarchaeology") in pairs, pairs
    assert ("Geoarchaeology", "Paleoethnobotany") in pairs, pairs
    assert ("Paleoethnobotany", "Isotopes") in pairs, pairs
    assert all(not h.endswith(" Part") and not t.endswith(" Part") for h, t in pairs), pairs


def test_v8_2_f2_preserve_adjective_coordinated_phrase_with_part_suffix():
    """v8.2 (F2): Keep coordinated adjective+noun phrases intact even when followed by 'Part I'."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import extract_concepts_from_unit_text
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import extract_concepts_from_unit_text  # type: ignore[no-redef]

    cpts = [c.canonical_name for c in extract_concepts_from_unit_text("Biological and cultural adaptations to climate Part I")]
    assert cpts == ["Biological and Cultural Adaptations to Climate"], cpts


def test_v8_2_f3_reject_pure_day_and_session_slot_labels():
    """v8.2 (F3): Reject pure session/day calendar labels ('Day 3', 'Day 21', 'Session 4') as non-concepts."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import (
            _normalize_open_concept_name,
            extract_syllabus_outline_graph,
        )
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import (  # type: ignore[no-redef]
            _normalize_open_concept_name,
            extract_syllabus_outline_graph,
        )

    assert _normalize_open_concept_name("Day 3 (9/12)") is None
    assert _normalize_open_concept_name("Session 4") is None
    txt = (
        "Week 3: Day 3 (9/12)\n"
        "Week 4: Day 5 (9/19)\n"
        "Week 5: Day 7 (9/26)\n"
    )
    g = extract_syllabus_outline_graph(txt, doc_title="Web Art")
    assert g["candidates"] == [], g["candidates"]


def test_v8_2_f4_glued_pdf_dates_and_broken_cmap_ligatures():
    """v8.2 (F4): Separate PDF-glued leading M/D dates and reject broken ToUnicode CMap ligature words."""
    try:
        from archipelago.src.ingestion.syllabus_outline_v4 import _normalize_open_concept_name
    except ImportError:
        from src.ingestion.syllabus_outline_v4 import _normalize_open_concept_name  # type: ignore[no-redef]

    assert _normalize_open_concept_name("9/27Patrilines") == "Patrilines"
    assert _normalize_open_concept_name("10/11Family") == "Family"
    assert _normalize_open_concept_name("8/30The EvoluBon of Kinship") is None
    assert _normalize_open_concept_name("12/6Student PresentaBons PresentaBon") is None
    assert _normalize_open_concept_name("8/23Why should we care about kinship?") is None
    # Ensure valid camelCase CS terms are preserved
    assert _normalize_open_concept_name("MapReduce") == "MapReduce"
    assert _normalize_open_concept_name("StoryMaps") == "StoryMaps"
    assert _normalize_open_concept_name("PyTorch") == "PyTorch"


