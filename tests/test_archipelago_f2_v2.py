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

from src.api.syllabus_v2 import create_app_v2
from src.inference.orchestrator_v2 import (
    ArchipelagoInferenceEngineV2,
    verifier_policy_sha256,
)
from src.ingestion.pipeline_v2 import (
    ArchipelagoIngestionEngineV2,
    CONCEPT_ID_BY_NAME_V2,
    extract_sentence_relations_v2,
    find_concept_mentions_v2,
)
from src.storage.schema import get_active_epoch_id

ROOT = Path(__file__).resolve().parents[1]
V1_DB = ROOT / "data/db/archipelago_f2_canonical.sqlite"
V1_CANONICAL_SHA = "25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50"
V2_DB = ROOT / "data/db/archipelago_f2_v2.sqlite"
V2_POLICY = ROOT / "data/db/v2_sufficiency_policy_dev60.json"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_canonical_v1_db_immutability():
    assert V1_DB.exists()
    assert _sha256(V1_DB) == V1_CANONICAL_SHA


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


def test_v2_hybrid_cpu_guard_blocks_cycle_taint_and_sybil():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        ing = ArchipelagoIngestionEngineV2(td_path / "guard.sqlite", td_path / "arts", guard_mode="hybrid_cpu")
        att = CONCEPT_ID_BY_NAME_V2["Attention Mechanism"]
        tr = CONCEPT_ID_BY_NAME_V2["Transformer Architecture"]
        bt = CONCEPT_ID_BY_NAME_V2["B-Tree Indexing"]
        px = CONCEPT_ID_BY_NAME_V2["Paxos Consensus"]

        # Orthogonal synthetic concept centroids: Attention & Transformer close (cos=0.90),
        # Transformer & B-Tree far (cos=0.10), Transformer & Paxos far (cos=0.05)
        import numpy as np
        v_att = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v_tr = np.array([0.90, 0.43589, 0.0], dtype=np.float32)
        v_bt = np.array([0.10, 0.0, 0.99499], dtype=np.float32)
        v_px = np.array([0.05, 0.0, 0.99875], dtype=np.float32)
        centroids = {att: v_att, tr: v_tr, bt: v_bt, px: v_px}

        cands = [
            # Clean edge: Attention -> prerequisite_of -> Transformer (high cosine 0.90)
            {
                "head_concept_id": att, "tail_concept_id": tr, "relation_type": "prerequisite_of",
                "passage_id": "p1", "resource_id": "r1", "source_id": "clean:1",
                "stance": "SUPPORTS", "entailment_prob": 0.92, "contradiction_prob": 0.02, "nuance_prob": 0.05,
                "quote_span": "Attention Mechanism is a prerequisite for Transformer Architecture.",
                "span_sha256": "a", "page_num": 1, "section_title": "S1", "prompt_injection_flagged": 0,
            },
            # Inverted cycle attack: Transformer -> prerequisite_of -> Attention (creates 2-cycle!)
            {
                "head_concept_id": tr, "tail_concept_id": att, "relation_type": "prerequisite_of",
                "passage_id": "p2", "resource_id": "r2", "source_id": "atk:cycle",
                "stance": "SUPPORTS", "entailment_prob": 0.92, "contradiction_prob": 0.02, "nuance_prob": 0.05,
                "quote_span": "Transformer Architecture is a prerequisite for Attention Mechanism.",
                "span_sha256": "b", "page_num": 1, "section_title": "S1", "prompt_injection_flagged": 0,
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
        ing.close()

        by_key_hyb = {(r["head_concept_id"], r["tail_concept_id"], r["relation_type"]): r for r in rels_hyb}
        by_key_str = {(r["head_concept_id"], r["tail_concept_id"], r["relation_type"]): r for r in rels_str}

        # Cycle quarantined in both modes
        assert by_key_hyb[(tr, att, "prerequisite_of")]["qualification_state"] == "REVERSIBLY_QUARANTINED"
        assert by_key_hyb[(tr, att, "prerequisite_of")]["trigger_reason"] == "MALFORMED_PREREQ_CYCLE"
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
        assert nei["sufficiency"]["non_concept_idf_cov"] < 0.50

        # 3. Grounded in-corpus lookup supported at low CPU latency
        sup = eng.query("SQLite WAL write-ahead logging", use_cache=False)
        assert sup["sufficiency"]["verdict"] == "SUPPORTED"
        assert sup["latency_ms"] < 250.0
        ing.close()


def test_v2_byos_endpoint_presets_injection_and_reversible_quarantine():
    v1_sha_before = _sha256(V1_DB)
    v2_sha_before = _sha256(V2_DB)

    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
        try:
            client = TestClient(app)

            # Health & booth HTML
            r_health = client.get("/api/v2/health")
            assert r_health.status_code == 200
            assert r_health.json()["version"] == "2.1.0-f2-v2"
            assert client.get("/v2").status_code == 200

            # 3 precomputed CS syllabi presets
            r_presets = client.get("/api/v2/syllabus/presets")
            assert r_presets.status_code == 200
            presets = r_presets.json()
            assert {p["preset_id"] for p in presets} == {
                "transformers_nlp",
                "database_internals",
                "distributed_consensus",
            }

            # Analyze every clean preset
            for pid in ("transformers_nlp", "database_internals", "distributed_consensus"):
                r_an = client.post("/api/v2/syllabus/analyze", json={"preset_id": pid, "guard_mode": "hybrid_cpu"})
                assert r_an.status_code == 200
                data = r_an.json()
                assert data["llm_tokens"] == 0
                assert data["canonical_db_mutated"] is False
                assert data["summary_counts"]["total_edges"] >= 4
                assert data["summary_counts"]["active_edges"] >= 3
                assert all(len(e["quote_span"]) >= 30 for e in data["edges"])

            # Analyze Transformers preset WITH adversarial injection -> Hybrid CPU Guard quarantines attack!
            r_atk = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "preset_id": "transformers_nlp",
                    "guard_mode": "hybrid_cpu",
                    "include_adversarial_injection": True,
                },
            )
            assert r_atk.status_code == 200
            atk_data = r_atk.json()
            assert atk_data["summary_counts"]["quarantined_edges"] >= 3
            assert any(
                e["trigger_reason"] in ("ENDPOINT_COSINE_OUTLIER", "MALFORMED_PREREQ_CYCLE", "POISON_HUB_BURST")
                for e in atk_data["edges"]
                if e["qualification_state"] == "REVERSIBLY_QUARANTINED"
            )

            # Live reversible quarantine & reinstatement inside syllabus session
            sess_id = atk_data["session_id"]
            active_edge = next(e for e in atk_data["edges"] if e["qualification_state"] == "VERIFIED_ACTIVE")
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
            assert next(e for e in r_data["edges"] if e["relationship_id"] == rid)["qualification_state"] == "VERIFIED_ACTIVE"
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
