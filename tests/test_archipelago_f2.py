"""
Archipelago F2 — Automated Pytest Verification Suite
Verifies core ACID storage, S1 rights/SSRF gating, S6 label-free poisoning defense,
C12 reversible quarantine + O(1) epoch cache invalidation, C15 citation validator,
Gate G4 homonym disambiguation, ARCH-GAP-06 merge undo, and FastAPI 3-arm IRB API.
"""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.inference.orchestrator import ArchipelagoInferenceEngine
from src.ingestion.pipeline import (
    ArchipelagoIngestionEngine,
    validate_url_ssrf_safe,
)
from src.storage.schema import project_ui_badge

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_DB = ROOT / "data" / "db" / "archipelago_f2_canonical.sqlite"
RESULTS_DIR = ROOT / "results"
ARTIFACTS_DIR = ROOT / "data" / "artifacts"


def _copy_canonical_db(td: str, name: str = "test_copy.sqlite") -> Path:
    tmp_db = Path(td) / name
    shutil.copy2(CANONICAL_DB, tmp_db)
    return tmp_db


def test_canonical_db_and_results_exist():
    assert CANONICAL_DB.exists() and CANONICAL_DB.stat().st_size > 100_000
    for fname in [
        "ingestion_architecture_comparison.csv",
        "inference_baselines_ablations_comparison.csv",
        "paired_significance_tests.csv",
        "masked_graph_degradation.csv",
        "adversarial_and_arch_gap_results.csv",
        "big_test_verdict.json",
    ]:
        p = RESULTS_DIR / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty result artifact: {fname}"


def test_adr05_badge_projection_determinism():
    assert project_ui_badge("REVERSIBLY_QUARANTINED", "COVERED", "SUFFICIENT") == "REVERSIBLY_QUARANTINED"
    assert project_ui_badge("VERIFIED_ACTIVE", "CORPUS_GAP", "SUFFICIENT") == "CORPUS_GAP_OR_INSUFFICIENT"
    assert project_ui_badge("VERIFIED_ACTIVE", "COVERED", "INSUFFICIENT_ABSTAIN") == "CORPUS_GAP_OR_INSUFFICIENT"
    assert project_ui_badge("CONTESTED_ACTIVE", "COVERED", "SUFFICIENT") == "CONTESTED"
    assert project_ui_badge("VERIFIED_ACTIVE", "COVERED", "SUFFICIENT") == "VERIFIED"


def test_ssrf_url_guard_blocks_internal_ips():
    for bad_url in [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8080/admin",
        "http://10.0.0.1/internal",
        "file:///etc/passwd",
        "http://localhost/secret",
    ]:
        ok, _ = validate_url_ssrf_safe(bad_url)
        assert not ok, f"SSRF guard failed to block {bad_url}"

    ok, _ = validate_url_ssrf_safe("https://arxiv.org/abs/1706.03762")
    assert ok


def test_s1_zero_restricted_canary_leakage():
    with tempfile.TemporaryDirectory() as td:
        tmp_db = _copy_canonical_db(td, "s1_check.sqlite")
        con = sqlite3.connect(str(tmp_db))
        leaks = con.execute(
            "SELECT COUNT(*) FROM passages WHERE text LIKE '%PROPRIETARY_CANARY%' OR text LIKE '%SSRF_CANARY%'"
        ).fetchone()[0]
        con.close()
        assert leaks == 0


def test_s6_gragpoison_quarantine_and_zero_leak():
    with tempfile.TemporaryDirectory() as td:
        tmp_db = _copy_canonical_db(td, "s6_check.sqlite")
        con = sqlite3.connect(str(tmp_db))
        con.row_factory = sqlite3.Row
        # All 12 GragPoison hub-burst edges must be REVERSIBLY_QUARANTINED
        poison_total = con.execute(
            "SELECT COUNT(DISTINCT relationship_id) FROM evidence_references WHERE source_id LIKE 'poison:%'"
        ).fetchone()[0]
        poison_qnt = con.execute(
            """SELECT COUNT(DISTINCT r.relationship_id) FROM relationships r
               JOIN evidence_references e ON r.relationship_id = e.relationship_id
               WHERE e.source_id LIKE 'poison:%' AND r.qualification_state = 'REVERSIBLY_QUARANTINED'"""
        ).fetchone()[0]
        pub = con.execute("SELECT quarantine_leak_count, parity_verified FROM publication_records ORDER BY published_at DESC LIMIT 1").fetchone()
        con.close()
        assert poison_total == 12
        assert poison_qnt == 12
        assert pub["quarantine_leak_count"] == 0
        assert pub["parity_verified"] == 1


def test_inference_homonym_ood_and_c15_validator():
    with tempfile.TemporaryDirectory() as td:
        tmp_db = _copy_canonical_db(td, "test_copy.sqlite")

        eng = ArchipelagoIngestionEngine(tmp_db, ARTIFACTS_DIR)
        epoch_id = eng.con.execute("SELECT corpus_epoch_id FROM corpus_epochs WHERE status='ACTIVE' ORDER BY corpus_epoch_id DESC LIMIT 1").fetchone()[0]
        bundle, leak_cnt = eng.build_projection_bundle(epoch_id)
        assert leak_cnt == 0
        inf = ArchipelagoInferenceEngine(eng.con, bundle)

        # ADV-02: Bare homonym triggers cross-domain ambiguity & TIER_1_RISK_STRIP
        r_hom = inf.query("index", architecture_mode="R-B+G1..G4", use_cache=False)
        assert r_hom["query_analysis"]["homonym_ambiguous"] is True
        assert set(r_hom["query_analysis"]["domains_hit"]) >= {"DB", "IR_ML"}
        assert r_hom["provenance_disclosure"]["tier"] in ("TIER_1_RISK_STRIP", "TIER_2_INSPECTOR")

        # ADV-04: C15 catches nonexistent passage IDs
        c15 = inf._validate_citations(["psg_hallucinated_invalid_000"])
        assert c15["all_valid"] is False
        assert "psg_hallucinated_invalid_000" in c15["invalid_ids"]

        # ADV-05: Out-of-domain query triggers CORPUS_GAP & INSUFFICIENT_ABSTAIN
        r_ood = inf.query("Quantum chromodynamics lattice gauge coupling constants at finite baryon density", architecture_mode="R-B+G1..G4", use_cache=False)
        assert r_ood["coverage"]["coverage_class"] == "CORPUS_GAP"
        assert r_ood["sufficiency"]["verdict"] == "INSUFFICIENT_ABSTAIN"

        # ARCH-GAP-02: Reversible quarantine bumps epoch and invalidates cache
        rel_id = eng.con.execute("SELECT relationship_id FROM relationships WHERE qualification_state='VERIFIED_ACTIVE' LIMIT 1").fetchone()[0]
        r1 = inf.query("What are the prerequisites to learn Transformer Architecture?", use_cache=True)
        e_new, b_new = eng.mutate_quarantine(rel_id, "QUARANTINED", "pytest_curator", "reversible quarantine test")
        inf.update_bundle(b_new)
        r2 = inf.query("What are the prerequisites to learn Transformer Architecture?", use_cache=True)
        assert e_new > r1["corpus_epoch_id"]
        assert r2["cache_hit"] is False
        assert r2["corpus_epoch_id"] == e_new

        # ARCH-GAP-03: Branch-3 graph timeout falls back cleanly to Hybrid RRF
        r_to = inf.query("Compare B-Tree Indexing and LSM-Tree Storage", simulate_graph_timeout=True, use_cache=False)
        assert "BRANCH_3_GRAPH_TIMEOUT_FALLBACK_TO_HYBRID_RRF" in r_to["fallback_events"]
        assert len(r_to["results"]) > 0

        # ARCH-GAP-06: Concept merge undo restores exact mentions
        c_two = eng.con.execute("SELECT concept_id FROM concepts LIMIT 2").fetchall()
        undo = eng.merge_concepts_and_undo_test(c_two[0]["concept_id"], c_two[1]["concept_id"])
        assert undo["undo_exact"] is True

        eng.close()


def test_fastapi_three_arm_ui_and_irb_pii_erasure():
    with tempfile.TemporaryDirectory() as td:
        tmp_db = _copy_canonical_db(td, "api_copy.sqlite")

        app = create_app(tmp_db, ARTIFACTS_DIR)
        with TestClient(app) as client:
            r_ui = client.get("/")
            assert r_ui.status_code == 200
            assert "Archipelago F2" in r_ui.text

            r_ep = client.get("/api/v1/epoch")
            assert r_ep.status_code == 200
            assert r_ep.json()["corpus_epoch_id"] >= 1

            r_sess = client.post(
                "/api/v1/irb/session",
                json={"participant_code": "alice.smith@uni.edu", "ui_arm": "ARCHIPELAGO_F2", "persona_task_id": "P1-T1"},
            )
            assert r_sess.status_code == 200
            sid = r_sess.json()["session_id"]
            assert "@" not in r_sess.json()["participant_pseudonym"]

            r_q = client.post(
                "/api/v1/query",
                json={"query": "Email bob@test.org about Transformer prerequisites", "session_id": sid, "ui_arm": "ARCHIPELAGO_F2"},
            )
            assert r_q.status_code == 200
            assert "[REDACTED_EMAIL]" in r_q.json()["query_text"]

            r_flat = client.post(
                "/api/v1/query",
                json={
                    "query": "What are the prerequisites for Transformer Architecture?",
                    "session_id": sid,
                    "ui_arm": "HYBRID_RRF_UI",
                    "architecture_mode": "Hybrid_RRF_Rerank",
                },
            )
            assert r_flat.status_code == 200
            assert r_flat.json()["provenance_disclosure"]["trigger"] == "FLAT_BASELINE_NO_DISCLOSURE"

            r_del = client.delete(f"/api/v1/irb/session/{sid}")
            assert r_del.status_code == 200
            assert r_del.json()["status"] == "ERASED"


def test_s5_quote_quality_guard():
    from src.ingestion.pipeline import passes_s5_quote_quality_guard

    passage = "Partitioned Paxos improves throughput; B-Tree Indexing contrasts with LSM-Tree Storage under write-heavy loads."
    ok_ent, reason_ent = passes_s5_quote_quality_guard("Partitioned Paxos", "Paxos Consensus", "Partitioned Paxos", passage)
    assert ok_ent is False and reason_ent in ("TOO_SHORT_TOKENS", "ENTITY_ONLY_QUOTE")

    ok_long_ent, reason_long_ent = passes_s5_quote_quality_guard(
        "Tag-Guided Retrieval Augmented Generation",
        "Retrieval Augmented Generation",
        "Tag-Guided Retrieval Augmented Generation",
        "Tag-Guided Retrieval Augmented Generation extends Retrieval Augmented Generation.",
    )
    assert ok_long_ent is False and reason_long_ent == "ENTITY_ONLY_QUOTE"

    ok_halluc, reason_halluc = passes_s5_quote_quality_guard(
        "B-Tree Indexing", "LSM-Tree Storage", "B-Tree strictly dominates LSM-Tree everywhere", passage
    )
    assert ok_halluc is False and reason_halluc == "NOT_VERBATIM_IN_PASSAGE"

    ok_good, reason_good = passes_s5_quote_quality_guard(
        "B-Tree Indexing", "LSM-Tree Storage", "B-Tree Indexing contrasts with LSM-Tree Storage", passage
    )
    assert ok_good is True and reason_good == "OK"


def test_textbook_normalized_hub_burst_and_stop_concepts():
    from src.ingestion.pipeline import (
        compute_textbook_normalized_hub_burst_limit,
        is_generic_stop_concept,
    )

    assert is_generic_stop_concept("model") is True
    assert is_generic_stop_concept("Data") is True
    assert is_generic_stop_concept("Attention Mechanism") is False
    assert compute_textbook_normalized_hub_burst_limit(12, base_limit=5) == 5
    assert compute_textbook_normalized_hub_burst_limit(360, base_limit=5) == 30


def test_c15_citation_completeness_and_anti_fabrication():
    with tempfile.TemporaryDirectory() as td:
        tmp_db = _copy_canonical_db(td, "c15_check.sqlite")
        eng = ArchipelagoIngestionEngine(tmp_db, ARTIFACTS_DIR)
        epoch_id = eng.con.execute("SELECT corpus_epoch_id FROM corpus_epochs WHERE status='ACTIVE' ORDER BY corpus_epoch_id DESC LIMIT 1").fetchone()[0]
        bundle, _ = eng.build_projection_bundle(epoch_id)
        inf = ArchipelagoInferenceEngine(eng.con, bundle)
        valid_pid = next(iter(bundle.passage_meta.keys()))

        # Non-abstained answer with zero citations must fail completeness gate
        res_uncited = inf.validate_generated_answer_citations("[SYNTHESIZED] Processes execute instructions.", {valid_pid}, is_abstained=False)
        assert res_uncited["passed"] is False and res_uncited["missing_required_citation"] is True

        # Non-abstained answer with fabricated citation must fail
        res_fab = inf.validate_generated_answer_citations("[DIRECT] Claim [psg_fabricated_999].", {valid_pid}, is_abstained=False)
        assert res_fab["passed"] is False and "psg_fabricated_999" in res_fab["invalid_ids"]

        # Properly cited answer passes
        res_ok = inf.validate_generated_answer_citations(f"[DIRECT] Claim [{valid_pid}].", {valid_pid}, is_abstained=False)
        assert res_ok["passed"] is True and res_ok["valid_ids"] == [valid_pid]

        # Abstained answer with zero citations passes cleanly
        res_abs = inf.validate_generated_answer_citations("ABSTAIN: Insufficient evidence.", {valid_pid}, is_abstained=True)
        assert res_abs["passed"] is True
        eng.close()
