"""
Archipelago F2 — 22-Entity Relational ACID Source of Truth (SQLite WAL).

Implements ADR-03, ADR-04, ADR-05:
- All 22 canonical entities from ARCHIPELAGO_CORE_DATA_MODEL.md
- 7 orthogonal reliability/coverage dimensions (D1..D7) deterministically projected
  to the 4 UI badges: VERIFIED, CONTESTED, REVERSIBLY_QUARANTINED, CORPUS_GAP_OR_INSUFFICIENT
- Atomic CorpusEpoch publication with O(1) epoch-keyed cache invalidation
- ConceptMergeAudit table supporting reversible concept-merge undo (ARCH-GAP-06)
- Strict foreign-key and CHECK constraints preserving source-level vs. graph-level separation
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "2.0.0-f2"

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

-- 1. CorpusEpoch / EpochRegistry
CREATE TABLE IF NOT EXISTS corpus_epochs (
    corpus_epoch_id INTEGER PRIMARY KEY AUTOINCREMENT,
    epoch_tag TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL CHECK (status IN ('BUILDING', 'ACTIVE', 'SUPERSEDED', 'ROLLED_BACK')),
    policy_threshold_config_sha256 TEXT NOT NULL DEFAULT '',
    schema_version TEXT NOT NULL DEFAULT '2.0.0-f2',
    created_at TEXT NOT NULL,
    published_at TEXT,
    parent_epoch_id INTEGER REFERENCES corpus_epochs(corpus_epoch_id),
    notes TEXT DEFAULT ''
);

-- 2. Source
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    canonical_url TEXT NOT NULL,
    doi TEXT DEFAULT '',
    isbn TEXT DEFAULT '',
    modality TEXT NOT NULL CHECK (modality IN (
        'SCHOLARLY_PAPER', 'OPEN_TEXTBOOK', 'OER_LECTURE_NOTE',
        'LIBRARY_HOLDING_METADATA_ONLY', 'TECH_WEB_DOC'
    )),
    domain TEXT NOT NULL,
    spdx_license TEXT NOT NULL,
    rights_status TEXT NOT NULL CHECK (rights_status IN (
        'OPEN_FULL_TEXT_ALLOWED', 'METADATA_ONLY_ALLOWED', 'RESTRICTED_NO_FULL_TEXT', 'RIGHTS_REJECTED'
    )),
    access_mode TEXT NOT NULL,
    url_health_status TEXT NOT NULL DEFAULT 'UNCHECKED' CHECK (url_health_status IN (
        'ACCESSIBLE', 'TEMPORARILY_UNAVAILABLE', 'DEAD_OR_404', 'PAYWALLED', 'LOCAL_ONLY', 'UNCHECKED'
    )),
    content_sha256 TEXT NOT NULL,
    retrieved_at TEXT NOT NULL,
    created_epoch_id INTEGER REFERENCES corpus_epochs(corpus_epoch_id)
);

-- 3. Document (normalized textual carrier; bypassed for metadata-only physical holdings)
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    normalized_title TEXT NOT NULL,
    authors_json TEXT NOT NULL,
    pub_year INTEGER,
    parse_status TEXT NOT NULL CHECK (parse_status IN (
        'PARSED_OK', 'METADATA_ONLY_BYPASS', 'PARSE_QUARANTINED'
    )),
    parser_version TEXT NOT NULL DEFAULT 's3-v1',
    char_count INTEGER NOT NULL DEFAULT 0,
    content_sha256 TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- 4. Resource (user-navigable item: digital file, web snapshot, or physical library holding)
CREATE TABLE IF NOT EXISTS resources (
    resource_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    document_id TEXT REFERENCES documents(document_id) ON DELETE SET NULL,
    resource_type TEXT NOT NULL CHECK (resource_type IN (
        'SCHOLARLY_PAPER', 'OPEN_TEXTBOOK', 'OER_LECTURE_NOTE',
        'LIBRARY_HOLDING_METADATA_ONLY', 'TECH_WEB_DOC'
    )),
    title TEXT NOT NULL,
    canonical_locator TEXT NOT NULL,
    call_number TEXT DEFAULT '',
    isbn TEXT DEFAULT '',
    subjects_json TEXT DEFAULT '[]',
    availability_dimension TEXT NOT NULL CHECK (availability_dimension IN (
        'DIGITAL_OPEN_ACCESS', 'PHYSICAL_CATALOG_HOLDING', 'LINK_TEMPORARILY_UNAVAILABLE', 'RESTRICTED_METADATA_ONLY'
    )),
    bib_metadata_text TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

-- 5. Passage (lossless span-anchored textual unit)
CREATE TABLE IF NOT EXISTS passages (
    passage_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    resource_id TEXT NOT NULL REFERENCES resources(resource_id) ON DELETE CASCADE,
    section_title TEXT NOT NULL,
    page_num INTEGER NOT NULL DEFAULT 1,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL CHECK (char_end > char_start),
    text TEXT NOT NULL,
    span_sha256 TEXT NOT NULL,
    domain TEXT NOT NULL,
    modality TEXT NOT NULL,
    prompt_injection_flagged INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

-- SQLite FTS5 mirror for fast lexical diagnostics
CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(
    passage_id UNINDEXED,
    title,
    section_title,
    text
);

-- 6. Concept (namespace-scoped canonical concept)
CREATE TABLE IF NOT EXISTS concepts (
    concept_id TEXT PRIMARY KEY,
    canonical_name TEXT NOT NULL,
    namespace_domain TEXT NOT NULL,
    definition TEXT DEFAULT '',
    is_merged INTEGER NOT NULL DEFAULT 0,
    merged_into_concept_id TEXT REFERENCES concepts(concept_id),
    created_at TEXT NOT NULL,
    UNIQUE(canonical_name, namespace_domain)
);

-- 7. ConceptAlias
CREATE TABLE IF NOT EXISTS concept_aliases (
    alias_id TEXT PRIMARY KEY,
    concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
    alias_text TEXT NOT NULL,
    normalized_alias TEXT NOT NULL,
    alias_type TEXT NOT NULL DEFAULT 'SYNONYM',
    UNIQUE(concept_id, normalized_alias)
);

-- 8. ConceptMention (distinguishes mention from verified conceptual relationship)
CREATE TABLE IF NOT EXISTS concept_mentions (
    mention_id TEXT PRIMARY KEY,
    concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
    passage_id TEXT REFERENCES passages(passage_id) ON DELETE CASCADE,
    resource_id TEXT NOT NULL REFERENCES resources(resource_id) ON DELETE CASCADE,
    char_start INTEGER DEFAULT 0,
    char_end INTEGER DEFAULT 0,
    surface_form TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0
);

-- Reversible Concept Merge Undo Ledger (ARCH-GAP-06)
CREATE TABLE IF NOT EXISTS concept_merge_audit (
    merge_id TEXT PRIMARY KEY,
    source_concept_id TEXT NOT NULL REFERENCES concepts(concept_id),
    target_concept_id TEXT NOT NULL REFERENCES concepts(concept_id),
    moved_mention_ids_json TEXT NOT NULL,
    moved_relationship_ids_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('APPLIED', 'UNDONE')),
    created_at TEXT NOT NULL,
    undone_at TEXT
);

-- 9. Relationship (typed directional edge with explicit qualification state)
CREATE TABLE IF NOT EXISTS relationships (
    relationship_id TEXT PRIMARY KEY,
    head_concept_id TEXT NOT NULL REFERENCES concepts(concept_id),
    tail_concept_id TEXT NOT NULL REFERENCES concepts(concept_id),
    relation_type TEXT NOT NULL CHECK (relation_type IN (
        'prerequisite_of', 'precedes_in_syllabus', 'extends', 'contrasts_with', 'part_of', 'evaluates_on', 'uses_method', 'implements'
    )),
    direction_type TEXT NOT NULL DEFAULT 'DIRECTED_ACYCLIC' CHECK (direction_type IN (
        'DIRECTED_ACYCLIC', 'LEGITIMATE_BIDIRECTIONAL', 'MALFORMED_PREREQ_CYCLE'
    )),
    -- Orthogonal D2 Relationship Qualification Dimension
    qualification_state TEXT NOT NULL CHECK (qualification_state IN (
        'UNASSESSED', 'VERIFIED_ACTIVE', 'CONTESTED_ACTIVE', 'REVERSIBLY_QUARANTINED'
    )),
    entailment_score REAL NOT NULL DEFAULT 0.0,
    contradiction_score REAL NOT NULL DEFAULT 0.0,
    nuance_score REAL NOT NULL DEFAULT 0.0,
    poison_risk_score REAL NOT NULL DEFAULT 0.0,
    supporting_source_count INTEGER NOT NULL DEFAULT 0,
    epoch_id INTEGER REFERENCES corpus_epochs(corpus_epoch_id),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(head_concept_id, tail_concept_id, relation_type)
);

-- 10. EvidenceReference (strictly span-anchored evidence linking Relationship -> Passage)
CREATE TABLE IF NOT EXISTS evidence_references (
    evidence_id TEXT PRIMARY KEY,
    relationship_id TEXT NOT NULL REFERENCES relationships(relationship_id) ON DELETE CASCADE,
    passage_id TEXT NOT NULL REFERENCES passages(passage_id) ON DELETE CASCADE,
    resource_id TEXT NOT NULL REFERENCES resources(resource_id) ON DELETE CASCADE,
    source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    stance TEXT NOT NULL CHECK (stance IN ('SUPPORTS', 'CONTRADICTS', 'NUANCED_QUALIFIES', 'INSUFFICIENT')),
    entailment_prob REAL NOT NULL,
    quote_span TEXT NOT NULL,
    span_sha256 TEXT NOT NULL,
    page_num INTEGER NOT NULL DEFAULT 1,
    section_title TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

-- 11. RelationshipAssessment (context-only qualification verdict record)
CREATE TABLE IF NOT EXISTS relationship_assessments (
    assessment_id TEXT PRIMARY KEY,
    relationship_id TEXT NOT NULL REFERENCES relationships(relationship_id) ON DELETE CASCADE,
    verifier_model_id TEXT NOT NULL,
    context_only_enforced INTEGER NOT NULL DEFAULT 1,
    entailment_score REAL NOT NULL,
    contradiction_score REAL NOT NULL,
    nuance_score REAL NOT NULL,
    poison_risk_score REAL NOT NULL,
    recommended_state TEXT NOT NULL,
    rationale TEXT NOT NULL,
    policy_config_sha256 TEXT NOT NULL,
    assessed_at TEXT NOT NULL
);

-- 12. ResourceMapping (maps Concept -> Resource with explicit mapping reliability D3)
CREATE TABLE IF NOT EXISTS resource_mappings (
    mapping_id TEXT PRIMARY KEY,
    concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
    resource_id TEXT NOT NULL REFERENCES resources(resource_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN (
        'FOUNDATIONAL_TEXTBOOK', 'RESEARCH_PAPER', 'LECTURE_NOTE',
        'LIBRARY_HOLDING', 'OFFICIAL_DOCUMENTATION'
    )),
    mapping_reliability TEXT NOT NULL CHECK (mapping_reliability IN (
        'VERIFIED_MAPPING', 'CONTESTED_MAPPING', 'UNVERIFIED_MAPPING'
    )),
    relevance_score REAL NOT NULL DEFAULT 0.0,
    supporting_passage_id TEXT REFERENCES passages(passage_id),
    UNIQUE(concept_id, resource_id, role)
);

-- 13. CoverageObservation (6-layer corpus coverage snapshots)
CREATE TABLE IF NOT EXISTS coverage_observations (
    observation_id TEXT PRIMARY KEY,
    corpus_epoch_id INTEGER NOT NULL REFERENCES corpus_epochs(corpus_epoch_id),
    concept_id TEXT NOT NULL REFERENCES concepts(concept_id) ON DELETE CASCADE,
    concept_coverage_score REAL NOT NULL,
    resource_count INTEGER NOT NULL,
    modality_count INTEGER NOT NULL,
    passage_evidence_count INTEGER NOT NULL,
    active_edge_count INTEGER NOT NULL,
    quarantined_edge_count INTEGER NOT NULL,
    accessible_resource_ratio REAL NOT NULL,
    coverage_class TEXT NOT NULL CHECK (coverage_class IN ('COVERED', 'PARTIAL', 'CORPUS_GAP')),
    computed_at TEXT NOT NULL,
    UNIQUE(corpus_epoch_id, concept_id)
);

-- 14. ConflictCluster (separates genuine scientific controversy from contextual nuance)
CREATE TABLE IF NOT EXISTS conflict_clusters (
    conflict_id TEXT PRIMARY KEY,
    relationship_id TEXT NOT NULL REFERENCES relationships(relationship_id) ON DELETE CASCADE,
    supporting_evidence_ids_json TEXT NOT NULL,
    contradicting_evidence_ids_json TEXT NOT NULL,
    conflict_type TEXT NOT NULL CHECK (conflict_type IN (
        'GENUINE_CONTRADICTION', 'CONTEXTUAL_NUANCE', 'METHODOLOGICAL_DIFFERENCE'
    )),
    conflict_salience REAL NOT NULL,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- 15. QuarantineRecord (immutable append-only reversible quarantine & reinstatement ledger)
CREATE TABLE IF NOT EXISTS quarantine_records (
    quarantine_id TEXT PRIMARY KEY,
    relationship_id TEXT NOT NULL REFERENCES relationships(relationship_id) ON DELETE CASCADE,
    action TEXT NOT NULL CHECK (action IN ('QUARANTINED', 'REINSTATED')),
    trigger_reason TEXT NOT NULL CHECK (trigger_reason IN (
        'LOW_ENTAILMENT_UNSUPPORTED', 'POISON_HUB_BURST', 'MALFORMED_PREREQ_CYCLE',
        'PROMPT_INJECTION_TAINT', 'CURATOR_MANUAL_QUARANTINE', 'CURATOR_REINSTATEMENT'
    )),
    actor TEXT NOT NULL,
    evidence_snapshot_json TEXT NOT NULL,
    prior_state TEXT NOT NULL,
    new_state TEXT NOT NULL,
    effective_epoch_id INTEGER NOT NULL REFERENCES corpus_epochs(corpus_epoch_id),
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

-- 16. NavigationSession (IRB-compliant pseudonymized session)
CREATE TABLE IF NOT EXISTS navigation_sessions (
    session_id TEXT PRIMARY KEY,
    participant_pseudonym TEXT NOT NULL,
    ui_arm TEXT NOT NULL CHECK (ui_arm IN ('ARCHIPELAGO_F2', 'HYBRID_RRF_UI', 'STATIC_PROVENANCE_UI')),
    persona_task_id TEXT DEFAULT '',
    started_at TEXT NOT NULL,
    ended_at TEXT,
    pii_scrubbed INTEGER NOT NULL DEFAULT 1,
    erased INTEGER NOT NULL DEFAULT 0
);

-- 17. RetrievalEvent
CREATE TABLE IF NOT EXISTS retrieval_events (
    event_id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES navigation_sessions(session_id) ON DELETE SET NULL,
    corpus_epoch_id INTEGER NOT NULL REFERENCES corpus_epochs(corpus_epoch_id),
    architecture_mode TEXT NOT NULL,
    ablation_profile_id TEXT NOT NULL DEFAULT 'FULL_F2',
    query_text TEXT NOT NULL,
    resolved_concept_ids_json TEXT NOT NULL,
    coverage_class TEXT NOT NULL,
    sufficiency_verdict TEXT NOT NULL CHECK (sufficiency_verdict IN (
        'SUPPORTED', 'CONTESTED', 'INSUFFICIENT_ABSTAIN'
    )),
    ui_badge TEXT NOT NULL CHECK (ui_badge IN (
        'VERIFIED', 'CONTESTED', 'REVERSIBLY_QUARANTINED', 'CORPUS_GAP_OR_INSUFFICIENT'
    )),
    gates_triggered_json TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);

-- 18. ProvenanceDisclosureEvent
CREATE TABLE IF NOT EXISTS provenance_disclosure_events (
    disclosure_id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL REFERENCES retrieval_events(event_id) ON DELETE CASCADE,
    session_id TEXT REFERENCES navigation_sessions(session_id) ON DELETE SET NULL,
    disclosure_tier TEXT NOT NULL CHECK (disclosure_tier IN ('TIER_0_COMPACT', 'TIER_1_RISK_STRIP', 'TIER_2_AUDIT_DRAWER')),
    trigger_source TEXT NOT NULL CHECK (trigger_source IN ('AUTO_RISK_GATE_G4', 'USER_EXPAND_CLICK', 'STATIC_ALWAYS_ON')),
    target_entity_id TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

-- 19. IngestionCheckpoint (I-B restartable checkpoint state)
CREATE TABLE IF NOT EXISTS ingestion_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    stage_name TEXT NOT NULL,
    architecture_mode TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('STARTED', 'COMPLETED', 'FAILED')),
    input_manifest_sha256 TEXT NOT NULL,
    output_manifest_sha256 TEXT DEFAULT '',
    records_processed INTEGER NOT NULL DEFAULT 0,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    error_message TEXT DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE(run_id, stage_name)
);

-- 20. ArtifactManifest
CREATE TABLE IF NOT EXISTS artifact_manifests (
    artifact_id TEXT PRIMARY KEY,
    corpus_epoch_id INTEGER REFERENCES corpus_epochs(corpus_epoch_id),
    artifact_type TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

-- 21. PublicationRecord
CREATE TABLE IF NOT EXISTS publication_records (
    publication_id TEXT PRIMARY KEY,
    corpus_epoch_id INTEGER NOT NULL REFERENCES corpus_epochs(corpus_epoch_id),
    source_count INTEGER NOT NULL,
    passage_count INTEGER NOT NULL,
    active_relationship_count INTEGER NOT NULL,
    quarantined_relationship_count INTEGER NOT NULL,
    parity_verified INTEGER NOT NULL CHECK (parity_verified IN (0, 1)),
    quarantine_leak_count INTEGER NOT NULL DEFAULT 0,
    published_at TEXT NOT NULL
);

-- 22. AuditRecord
CREATE TABLE IF NOT EXISTS audit_records (
    audit_id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_passages_doc ON passages(document_id);
CREATE INDEX IF NOT EXISTS idx_passages_domain ON passages(domain);
CREATE INDEX IF NOT EXISTS idx_rel_state ON relationships(qualification_state);
CREATE INDEX IF NOT EXISTS idx_rel_head ON relationships(head_concept_id);
CREATE INDEX IF NOT EXISTS idx_rel_tail ON relationships(tail_concept_id);
CREATE INDEX IF NOT EXISTS idx_ev_rel ON evidence_references(relationship_id);
CREATE INDEX IF NOT EXISTS idx_cm_concept ON concept_mentions(concept_id);
CREATE INDEX IF NOT EXISTS idx_rm_concept ON resource_mappings(concept_id);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_id(prefix: str, *parts: Any) -> str:
    payload = "|".join(str(p) for p in parts)
    return f"{prefix}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def project_ui_badge(
    qualification_state: str,
    coverage_class: str,
    sufficiency_verdict: str,
) -> str:
    """
    Deterministic projection from orthogonal storage dimensions (D2, D4, D5)
    onto the 4 user-facing UI badges (ADR-05).
    """
    if qualification_state == "REVERSIBLY_QUARANTINED":
        return "REVERSIBLY_QUARANTINED"
    if coverage_class == "CORPUS_GAP" or sufficiency_verdict == "INSUFFICIENT_ABSTAIN":
        return "CORPUS_GAP_OR_INSUFFICIENT"
    if qualification_state == "CONTESTED_ACTIVE" or sufficiency_verdict == "CONTESTED":
        return "CONTESTED"
    return "VERIFIED"


def init_db(db_path: str | Path) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON;")
    try:
        con.execute("PRAGMA journal_mode = WAL;")
        con.execute("PRAGMA synchronous = NORMAL;")
    except sqlite3.OperationalError:
        # FUSE/network filesystems may disallow -shm mmap locks required by WAL;
        # fall back to standard ACID rollback journal mode.
        con.execute("PRAGMA journal_mode = DELETE;")
        con.execute("PRAGMA synchronous = FULL;")
    con.executescript(SCHEMA_SQL)
    con.commit()
    return con


def get_active_epoch_id(con: sqlite3.Connection) -> int | None:
    row = con.execute(
        "SELECT corpus_epoch_id FROM corpus_epochs WHERE status = 'ACTIVE' ORDER BY corpus_epoch_id DESC LIMIT 1"
    ).fetchone()
    return int(row["corpus_epoch_id"]) if row else None


def log_audit(con: sqlite3.Connection, event_type: str, entity_type: str, entity_id: str, details: dict) -> None:
    aid = stable_id("aud", event_type, entity_type, entity_id, utc_now(), json.dumps(details, sort_keys=True))
    con.execute(
        "INSERT OR IGNORE INTO audit_records(audit_id, event_type, entity_type, entity_id, details_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (aid, event_type, entity_type, entity_id, json.dumps(details, sort_keys=True), utc_now()),
    )
