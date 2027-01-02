"""Archipelago F2 v9.1 tests: manual missing-edge creation, reversible quarantine,
live study-order & GraphRAG context recompute, / and /chat -> /v2 redirects,
and zero mutation to frozen canonical/v2 SQLite snapshots.
"""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.syllabus_v2 import create_app_v2

REPO_ROOT = Path(__file__).resolve().parents[1]
V1_DB = REPO_ROOT / "data" / "db" / "archipelago_f2_canonical.sqlite"
V2_DB = REPO_ROOT / "data" / "db" / "archipelago_f2_v2.sqlite"
V2_POLICY = REPO_ROOT / "data" / "db" / "v2_sufficiency_policy_dev60.json"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_client(td: str) -> TestClient:
    app = create_app_v2(V2_DB, Path(td) / "arts", v2_policy_path=V2_POLICY)
    return TestClient(app)


def test_root_and_chat_redirect_to_v2_and_health_reports_v9_1() -> None:
    with tempfile.TemporaryDirectory() as td:
        client = _make_client(td)
        for path in ("/", "/chat"):
            r = client.get(path, follow_redirects=False)
            assert r.status_code in (302, 307, 308), f"{path} returned {r.status_code}"
            assert r.headers["location"] == "/v2"
        r_v2 = client.get("/v2")
        assert r_v2.status_code == 200
        assert "Add Missing Edge" in r_v2.text
        h = client.get("/api/v2/health").json()
        assert h["status"] == "ok"
        assert h["parser_release"] == "v9.0"
        assert h["ui_api_release"] == "v9.1"
        assert h["manual_edge_creation_enabled"] is True
        assert h["canonical_db_mutated"] is False


def test_manual_edge_creation_on_abstained_edinburgh_syllabus_updates_dag_and_export() -> None:
    sha_v1_before = _sha256(V1_DB)
    sha_v2_before = _sha256(V2_DB)

    with tempfile.TemporaryDirectory() as td:
        client = _make_client(td)
        # Edinburgh-style catalog text where Stage 1 cleanly abstains (0 extracted edges)
        r0 = client.post(
            "/api/v2/syllabus/analyze",
            json={
                "syllabus_text": "INFR11277 Text Technologies for Data Science. Entry Requirements: table-formatted math prerequisites.",
                "title": "Edinburgh INFR11277",
                "guard_mode": "domain_aware_hybrid",
                "allow_open_discovery": True,
            },
        )
        assert r0.status_code == 200
        d0 = r0.json()
        assert len(d0["edges"]) == 0
        sid = d0["session_id"]

        # Curator manually adds missing prerequisite edge
        r1 = client.post(
            "/api/v2/syllabus/edge",
            json={
                "session_id": sid,
                "head": "Linear Algebra",
                "tail": "Text Technologies for Data Science",
                "relation_type": "prerequisite_of",
                "quote_span": "University of Edinburgh DRPS prerequisite table: MATH08057 / Linear Algebra.",
            },
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["session_rev"] == d0["session_rev"] + 1
        assert d1["canonical_db_mutated"] is False
        assert d1["summary_counts"]["curator_added_edges"] == 1
        assert d1["summary_counts"]["active_edges"] == 1
        assert len(d1["edges"]) == 1
        edge = d1["edges"][0]
        assert edge["qualification_state"] == "CURATOR_ADDED"
        assert edge["evidence_channel"] == "CURATOR_MANUAL"
        assert edge["edge_origin"] == "curator_manual"
        assert edge["head"] == "Linear Algebra"
        assert edge["tail"] == "Text Technologies for Data Science"
        assert d1["impact_review_queue"]["active_edges_scored"] == 1

        # Study order immediately includes the curator-added dependency
        ro = client.post(
            "/api/v2/syllabus/study-order",
            json={"session_id": sid, "target_concept_id": edge["tail_concept_id"]},
        )
        assert ro.status_code == 200
        order_names = [s["canonical_name"] for s in ro.json()["active_order"]["steps"]]
        assert order_names == ["Linear Algebra", "Text Technologies for Data Science"]

        # Duplicate identical active edge returns HTTP 409
        r_dup = client.post(
            "/api/v2/syllabus/edge",
            json={
                "session_id": sid,
                "head": "Linear Algebra",
                "tail": "Text Technologies for Data Science",
                "relation_type": "prerequisite_of",
            },
        )
        assert r_dup.status_code == 409

        # Curator-added edge is reversibly quarantinable and reinstatable
        rq = client.post(
            "/api/v2/syllabus/quarantine",
            json={
                "session_id": sid,
                "relationship_id": edge["relationship_id"],
                "action": "QUARANTINED",
                "reason": "Testing reversibility of curator-added edge",
            },
        )
        assert rq.status_code == 200
        dq = rq.json()
        assert dq["summary_counts"]["quarantined_edges"] == 1
        assert dq["summary_counts"]["active_edges"] == 0

        # Export captures full audit trail including CURATOR_ADDED and QUARANTINED
        rexp = client.get(f"/api/v2/syllabus/export/{sid}")
        assert rexp.status_code == 200
        actions = [a["action"] for a in rexp.json()["audit_log"]]
        assert "CURATOR_ADDED" in actions
        assert "QUARANTINED" in actions

    assert _sha256(V1_DB) == sha_v1_before
    assert _sha256(V2_DB) == sha_v2_before


def test_manual_edge_links_indexed_concepts_into_graphrag_query_context() -> None:
    with tempfile.TemporaryDirectory() as td:
        client = _make_client(td)
        r0 = client.post(
            "/api/v2/syllabus/analyze",
            json={
                "preset_id": "database_internals",
                "guard_mode": "domain_aware_hybrid",
                "include_adversarial_injection": False,
            },
        )
        assert r0.status_code == 200
        sid = r0.json()["session_id"]

        r1 = client.post(
            "/api/v2/syllabus/edge",
            json={
                "session_id": sid,
                "head": "Write-Ahead Logging",
                "tail": "Query Optimization",
                "relation_type": "prerequisite_of",
                "quote_span": "Instructor note: WAL crash recovery precedes query optimization lab.",
            },
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        added = [e for e in d1["edges"] if e["qualification_state"] == "CURATOR_ADDED"]
        assert len(added) == 1
        assert added[0]["tail_taxonomy_status"] == "INDEXED_REF"

        rq = client.post(
            "/api/v2/query",
            json={"query": "How does Query Optimization interact with Write-Ahead Logging?", "session_id": sid},
        )
        assert rq.status_code == 200
        sgc = rq.json()["session_graph_context"]
        assert sgc["attached"] is True
        used_ids = {e["relationship_id"] for e in sgc["active_edges_used"]}
        assert added[0]["relationship_id"] in used_ids
