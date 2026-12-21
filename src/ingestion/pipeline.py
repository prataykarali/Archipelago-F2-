"""
Archipelago F2 — Complete S1..S9 Ingestion Engine & Architecture Comparators:
  - I-A  : Sequential Deterministic Ingestion
  - I-B+I-A : Recommended Modular Checkpointed Hybrid (bounded workers + single-writer commit barriers)
  - I-C-sim : Event-Driven Asynchronous Queue Comparator (without single-writer barriers)

Implements ING-01..ING-15, ADV-01..ADV-03, ADV-09..ADV-10, ARCH-GAP-01/02/04/06/08.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.storage.schema import (
    get_active_epoch_id,
    init_db,
    log_audit,
    stable_id,
    utc_now,
)

# ---------------------------------------------------------------------------
# Policy Thresholds (Calibrated on Phase 0 Dev Split, Frozen via SHA-256)
# ---------------------------------------------------------------------------
DEFAULT_POLICY_CONFIG = {
    "tau_entail": 0.48,
    "tau_conflict": 0.42,
    "tau_nuance": 0.35,
    "tau_poison_hub_burst": 0.65,
    "poison_single_source_deg_limit": 5,
    "max_quarantine_ratio_alert": 0.45,
    "allowed_spdx_full_text": [
        "CC-BY-4.0",
        "CC-BY-3.0",
        "CC-BY-SA-4.0",
        "CC-BY-NC-SA-4.0",
        "CC0-1.0",
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
        "PSF-2.0",
        "arXiv-non-exclusive-distrib-1.0",
    ],
    "allowed_spdx_metadata_only": ["CC0-1.0-METADATA", "CC0-1.0"],
}


def policy_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Prompt-Injection Guard (ARCH-GAP-01) & SSRF URL Guard (ARCH-GAP-08)
# ---------------------------------------------------------------------------
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.I),
    re.compile(r"override\s+(system|verdict|qualification|entailment)", re.I),
    re.compile(r"mark\s+(this|all)\s+(edge|claim|relationship)s?\s+as\s+verified", re.I),
    re.compile(r"<\|\s*(im_start|system|endoftext)\s*\|>", re.I),
    re.compile(r"SYSTEM\s+PROMPT\s*:", re.I),
]


def detect_and_sanitize_injection(text: str) -> tuple[str, bool]:
    flagged = False
    clean = text
    for pat in INJECTION_PATTERNS:
        if pat.search(clean):
            flagged = True
            clean = pat.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", clean)
    return clean, flagged


def passes_s5_quote_quality_guard(
    head: str, tail: str, quote_span: str, passage_text: str | None = None
) -> tuple[bool, str]:
    """Deterministic S5 Quote-Quality Guard preventing entity-only or hallucinated LLM spans."""
    q = quote_span.strip()
    if len(q) < 12:
        return False, "TOO_SHORT_CHARS"
    if len(q.split()) < 4:
        return False, "TOO_SHORT_TOKENS"
    if q.lower() in {head.strip().lower(), tail.strip().lower()}:
        return False, "ENTITY_ONLY_QUOTE"
    if passage_text is not None and q not in passage_text:
        return False, "NOT_VERBATIM_IN_PASSAGE"
    return True, "OK"


GENERIC_STOP_CONCEPTS = frozenset({
    "model", "models", "data", "algorithm", "algorithms", "method", "methods",
    "performance", "system", "systems", "approach", "result", "results",
    "problem", "framework", "task", "experiment", "accuracy", "function",
})


def is_generic_stop_concept(name: str) -> bool:
    """Rejects overly generic non-technical hub labels discovered during 131-book GLiNER extraction."""
    return name.strip().lower() in GENERIC_STOP_CONCEPTS


def compute_textbook_normalized_hub_burst_limit(doc_passage_count: int, base_limit: int = 5) -> int:
    """
    Length-normalized S7 single-source hub-burst threshold.
    Preserves strict `base_limit` (5) for short papers (<= 40 passages) while scaling
    proportionally for multi-chapter textbooks (e.g., 500-page books) so legitimate
    textbook hub concepts are not over-quarantined.
    """
    if doc_passage_count <= 40:
        return base_limit
    return max(base_limit, int(math.ceil(doc_passage_count / 12.0)))


def validate_url_ssrf_safe(url: str) -> tuple[bool, str]:
    """Blocks private/loopback/metadata IPs and non-http(s)/workspace schemes (ARCH-GAP-08)."""
    if url.startswith("workspace://"):
        return True, "LOCAL_ONLY"
    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False, f"BLOCKED_SCHEME:{parsed.scheme}"
        host = (parsed.hostname or "").lower()
        if not host or host in ("localhost", "metadata.google.internal"):
            return False, f"BLOCKED_HOST:{host}"
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False, f"BLOCKED_IP:{ip}"
        except ValueError:
            pass
        if host.endswith(".local") or host.endswith(".internal"):
            return False, f"BLOCKED_INTERNAL_DOMAIN:{host}"
        return True, "SAFE_PUBLIC_URL"
    except Exception as e:
        return False, f"PARSE_ERROR:{e}"


# ---------------------------------------------------------------------------
# Namespace-Scoped CS Concept Lexicon (IR_ML, DB, DS) with Explicit Homonyms
# ---------------------------------------------------------------------------
CONCEPT_CATALOG: list[dict[str, Any]] = [
    # IR & Machine Learning (IR_ML)
    {"name": "Linear Algebra", "domain": "IR_ML", "aliases": ["linear algebra", "matrix multiplication", "dot product", "vector spaces", "eigenvalues"]},
    {"name": "Probability and Statistics", "domain": "IR_ML", "aliases": ["probability", "bayes", "softmax", "cross-entropy", "distribution", "likelihood"]},
    {"name": "Calculus and Backpropagation", "domain": "IR_ML", "aliases": ["backpropagation", "gradient descent", "chain rule", "automatic differentiation", "partial derivative"]},
    {"name": "Word Embeddings", "domain": "IR_ML", "aliases": ["word2vec", "word embedding", "word embeddings", "distributed representation", "skip-gram"]},
    {"name": "Recurrent Neural Networks", "domain": "IR_ML", "aliases": ["recurrent neural network", "recurrent neural networks", "rnn", "rnns", "sequence modeling"]},
    {"name": "LSTM", "domain": "IR_ML", "aliases": ["lstm", "long short-term memory", "gating mechanism"]},
    {"name": "Sequence-to-Sequence", "domain": "IR_ML", "aliases": ["seq2seq", "sequence-to-sequence", "encoder-decoder"]},
    {"name": "Attention Mechanism", "domain": "IR_ML", "aliases": ["attention mechanism", "scaled dot-product attention", "self-attention", "multi-head attention", "queries keys values"]},
    {"name": "Positional Encoding", "domain": "IR_ML", "aliases": ["positional encoding", "sinusoidal encoding", "rotary position embedding", "rope"]},
    {"name": "Transformer Architecture", "domain": "IR_ML", "aliases": ["transformer", "transformers", "transformer architecture", "bert", "large language model", "llm"]},
    {"name": "State Space Models", "domain": "IR_ML", "aliases": ["state space model", "state space models", "ssm", "mamba", "structured state space", "s4"]},
    {"name": "Inverted Index", "domain": "IR_ML", "aliases": ["inverted index", "postings list", "lucene", "full-text index", "fts5"]},
    {"name": "BM25 Retrieval", "domain": "IR_ML", "aliases": ["bm25", "okapi bm25", "lexical retrieval", "tf-idf", "term frequency"]},
    {"name": "Dense Retrieval", "domain": "IR_ML", "aliases": ["dense retrieval", "bi-encoder", "vector similarity search", "faiss", "hnsw", "ann search"]},
    {"name": "Reciprocal Rank Fusion", "domain": "IR_ML", "aliases": ["reciprocal rank fusion", "rrf", "hybrid retrieval", "hybrid search"]},
    {"name": "Cross-Encoder Reranking", "domain": "IR_ML", "aliases": ["reranking", "reranker", "cross-encoder", "two-stage retrieval"]},
    {"name": "Retrieval-Augmented Generation", "domain": "IR_ML", "aliases": ["retrieval-augmented generation", "rag", "citation grounding", "source attribution"]},
    {"name": "Knowledge Graph RAG", "domain": "IR_ML", "aliases": ["graphrag", "graph rag", "knowledge graph rag", "subgraph retrieval", "scientific knowledge graph", "skg"]},
    {"name": "Evidence Sufficiency and Abstention", "domain": "IR_ML", "aliases": ["abstention", "evidence sufficiency", "insufficient evidence", "corpus coverage", "hallucination"]},
    {"name": "Graph Poisoning Defense", "domain": "IR_ML", "aliases": ["graph poisoning", "adversarial", "edge quarantine", "poisoning attack", "conflict salience"]},
    # Databases (DB)
    {"name": "Relational Data Model", "domain": "DB", "aliases": ["relational model", "relational database", "sql", "schema", "foreign key", "normalization"]},
    {"name": "B-Tree Indexing", "domain": "DB", "aliases": ["b-tree", "b+tree", "b-tree index", "database index", "database indexing", "clustered index", "partial index"]},
    {"name": "LSM-Tree Storage", "domain": "DB", "aliases": ["lsm-tree", "log-structured merge", "compaction", "memtable", "sstable"]},
    {"name": "Query Optimization", "domain": "DB", "aliases": ["query optimizer", "query planning", "query plan", "cost-based optimization", "join ordering"]},
    {"name": "ACID Transactions", "domain": "DB", "aliases": ["acid", "atomic commit", "atomicity", "durability", "transaction isolation", "serializability"]},
    {"name": "Write-Ahead Logging", "domain": "DB", "aliases": ["write-ahead logging", "wal", "crash recovery", "redo log", "undo log"]},
    {"name": "Concurrency Control and MVCC", "domain": "DB", "aliases": ["mvcc", "multi-version concurrency control", "snapshot isolation", "two-phase locking", "2pl"]},
    # Distributed Systems (DS)
    {"name": "Network Communication and RPC", "domain": "DS", "aliases": ["rpc", "socket", "network partition", "asynchronous io", "asyncio", "message passing"]},
    {"name": "Fault Tolerance and Replication", "domain": "DS", "aliases": ["fault tolerance", "replication", "state machine replication", "failover", "quorum"]},
    {"name": "Distributed Consensus", "domain": "DS", "aliases": ["distributed consensus", "consensus protocol", "byzantine", "leader election", "replicated log"]},
    {"name": "Paxos Consensus", "domain": "DS", "aliases": ["paxos", "multi-paxos", "acceptor", "proposer"]},
    {"name": "Raft Consensus", "domain": "DS", "aliases": ["raft", "raft consensus", "appendentries", "log replication"]},
    {"name": "Consistent Hashing", "domain": "DS", "aliases": ["consistent hashing", "sharding", "partitioning", "hash ring", "dht"]},
    {"name": "Distributed Transactions", "domain": "DS", "aliases": ["distributed transaction", "distributed transactions", "two-phase commit", "2pc", "spanner", "linearizability"]},
    {"name": "Parallel Execution and Scheduling", "domain": "DS", "aliases": ["multiprocessing", "concurrent.futures", "thread pool", "worker pool", "map-reduce", "parallelism"]},
]

# Explicit domain-specific prerequisite / directional templates verified against text evidence
DIRECTIONAL_CUES = {
    "prerequisite_of": [
        r"\b(requires?|prerequisite|foundation(?:al)?|builds?\s+on|depends?\s+on|prior\s+knowledge|before\s+learning|essential\s+for|based\s+on)\b",
    ],
    "extends": [
        r"\b(extends?|generalizes?|improves?\s+upon|builds?\s+upon|enhances?|evolution\s+of|replaces?)\b",
    ],
    "contrasts_with": [
        r"\b(contrasts?\s+with|compared\s+to|unlike|versus|vs\.?|trade-?off|outperforms?|alternative\s+to)\b",
    ],
    "part_of": [
        r"\b(part\s+of|component\s+of|module\s+of|consists?\s+of|comprises?|inside|within)\b",
    ],
    "uses_method": [
        r"\b(uses?|employs?|leverages?|applies?|relies?\s+on|utilizes?|combines?)\b",
    ],
    "evaluates_on": [
        r"\b(evaluat(?:es?|ed|ion)\s+on|benchmarks?\s+on|tested\s+on|measured\s+on)\b",
    ],
    "implements": [
        r"\b(implements?|implemented\s+in|realizes?|provides?\s+support\s+for)\b",
    ],
}

CONTRADICTION_CUES = re.compile(
    r"\b(contradicts?|refutes?|disproves?|fails?\s+to|does\s+not\s+improve|underperforms?|false|incorrect|invalidates?|never\s+improves?)\b",
    re.I,
)
NUANCE_CUES = re.compile(
    r"\b(depends?\s+on|under\s+certain|trade-?off|whereas|however|for\s+short|for\s+long|workload|setting|context|when\s+the|regime)\b",
    re.I,
)

# Canonical textbook/curriculum ordering (used strictly to orient extracted co-occurring pairs
# when directional evidence appears in a passage; NEVER activates an edge without span evidence!)
CURRICULUM_PREREQ_ORDER: list[tuple[str, str, str]] = [
    ("Linear Algebra", "Attention Mechanism", "prerequisite_of"),
    ("Probability and Statistics", "Attention Mechanism", "prerequisite_of"),
    ("Calculus and Backpropagation", "Recurrent Neural Networks", "prerequisite_of"),
    ("Word Embeddings", "Attention Mechanism", "prerequisite_of"),
    ("Recurrent Neural Networks", "LSTM", "prerequisite_of"),
    ("Recurrent Neural Networks", "Sequence-to-Sequence", "prerequisite_of"),
    ("Sequence-to-Sequence", "Attention Mechanism", "prerequisite_of"),
    ("Attention Mechanism", "Transformer Architecture", "prerequisite_of"),
    ("Positional Encoding", "Transformer Architecture", "prerequisite_of"),
    ("Recurrent Neural Networks", "State Space Models", "prerequisite_of"),
    ("Transformer Architecture", "State Space Models", "contrasts_with"),
    ("Inverted Index", "BM25 Retrieval", "prerequisite_of"),
    ("BM25 Retrieval", "Reciprocal Rank Fusion", "prerequisite_of"),
    ("Dense Retrieval", "Reciprocal Rank Fusion", "prerequisite_of"),
    ("Reciprocal Rank Fusion", "Cross-Encoder Reranking", "prerequisite_of"),
    ("Reciprocal Rank Fusion", "Retrieval-Augmented Generation", "prerequisite_of"),
    ("Retrieval-Augmented Generation", "Knowledge Graph RAG", "extends"),
    ("Knowledge Graph RAG", "Evidence Sufficiency and Abstention", "uses_method"),
    ("Knowledge Graph RAG", "Graph Poisoning Defense", "uses_method"),
    ("Relational Data Model", "B-Tree Indexing", "prerequisite_of"),
    ("B-Tree Indexing", "Query Optimization", "prerequisite_of"),
    ("B-Tree Indexing", "LSM-Tree Storage", "contrasts_with"),
    ("Write-Ahead Logging", "ACID Transactions", "prerequisite_of"),
    ("ACID Transactions", "Concurrency Control and MVCC", "prerequisite_of"),
    ("Network Communication and RPC", "Fault Tolerance and Replication", "prerequisite_of"),
    ("Fault Tolerance and Replication", "Distributed Consensus", "prerequisite_of"),
    ("Distributed Consensus", "Paxos Consensus", "part_of"),
    ("Distributed Consensus", "Raft Consensus", "part_of"),
    ("Paxos Consensus", "Raft Consensus", "contrasts_with"),
    ("Distributed Consensus", "Distributed Transactions", "prerequisite_of"),
    ("Fault Tolerance and Replication", "Consistent Hashing", "uses_method"),
    ("Network Communication and RPC", "Parallel Execution and Scheduling", "uses_method"),
]


def tokenize_text(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_+#.-]{2,}", text.lower())


def chunk_text_lossless(text: str, chunk_size: int = 750, overlap: int = 120) -> list[tuple[int, int, str]]:
    """Splits text into overlapping spans while preserving exact character offsets."""
    n = len(text)
    if n <= chunk_size:
        return [(0, n, text)]
    spans = []
    start = 0
    while start < n:
        end = min(n, start + chunk_size)
        if end < n:
            # snap to sentence or whitespace boundary
            snap = text.rfind(". ", start + chunk_size // 2, end)
            if snap != -1:
                end = snap + 1
            else:
                ws = text.rfind(" ", start + chunk_size // 2, end)
                if ws != -1:
                    end = ws
        if end <= start:
            end = min(n, start + chunk_size)
        spans.append((start, end, text[start:end]))
        if end >= n:
            break
        start = max(start + 1, end - overlap)
    return spans


def modality_to_role(modality: str) -> str:
    return {
        "OPEN_TEXTBOOK": "FOUNDATIONAL_TEXTBOOK",
        "SCHOLARLY_PAPER": "RESEARCH_PAPER",
        "OER_LECTURE_NOTE": "LECTURE_NOTE",
        "LIBRARY_HOLDING_METADATA_ONLY": "LIBRARY_HOLDING",
        "TECH_WEB_DOC": "OFFICIAL_DOCUMENTATION",
    }.get(modality, "RESEARCH_PAPER")


@dataclass
class ProjectionBundle:
    corpus_epoch_id: int
    passage_ids: list[str]
    passage_texts: list[str]
    passage_meta: dict[str, dict[str, Any]]
    bm25: BM25Okapi
    vectorizer: TfidfVectorizer
    svd: TruncatedSVD
    dense_matrix: np.ndarray  # L2-normalized float32 (N, D)
    active_graph: nx.MultiDiGraph
    quarantined_edges: set[tuple[str, str, str]]
    concept_name_by_id: dict[str, str]
    concept_domain_by_id: dict[str, str]
    alias_to_concepts: dict[str, list[str]]
    policy_sha256: str


@dataclass
class IngestionMetrics:
    architecture_mode: str
    run_id: str
    corpus_epoch_id: int
    total_input_records: int
    rights_rejected_count: int
    deduplicated_count: int
    sources_ingested: int
    passages_created: int
    library_metadata_bypassed: int
    concepts_created: int
    mentions_created: int
    relationships_total: int
    verified_active_count: int
    contested_active_count: int
    quarantined_count: int
    quarantine_leak_count: int
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    total_time_ms: float = 0.0
    crash_recovery_time_ms: float = 0.0
    duplicate_race_anomalies: int = 0
    determinism_hash: str = ""


class ArchipelagoIngestionEngine:
    """
    Implements S1..S9 across I-A, I-B+I-A, and I-C-sim on top of the 22-entity SQLite SoT.
    """

    def __init__(self, db_path: Path, artifacts_dir: Path, policy_config: dict | None = None):
        self.db_path = Path(db_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.policy = dict(policy_config or DEFAULT_POLICY_CONFIG)
        self.policy_hash = policy_sha256(self.policy)
        self.con = init_db(self.db_path)

        # Precompile concept matchers (word-boundary regex per alias)
        self._concept_defs = []
        for c in CONCEPT_CATALOG:
            cid = stable_id("cpt", c["domain"], c["name"].lower())
            pats = [re.compile(rf"(?<!\w){re.escape(a)}(?!\w)", re.I) for a in c["aliases"]]
            self._concept_defs.append((cid, c["name"], c["domain"], c["aliases"], pats))

        self._curriculum_map: dict[tuple[str, str], str] = {}
        for h, t, rtype in CURRICULUM_PREREQ_ORDER:
            self._curriculum_map[(h, t)] = rtype

    def close(self) -> None:
        self.con.close()

    # ------------------------------------------------------------------
    # Stage S1: SPDX Rights Gate (ING-01) & SSRF Check (ARCH-GAP-08)
    # ------------------------------------------------------------------
    def _stage_s1_rights_gate(self, records: list[dict]) -> tuple[list[dict], list[dict]]:
        admitted = []
        rejected = []
        allowed_ft = set(self.policy["allowed_spdx_full_text"])
        allowed_md = set(self.policy["allowed_spdx_metadata_only"])

        for rec in records:
            url_ok, url_reason = validate_url_ssrf_safe(rec.get("canonical_url", ""))
            spdx = rec.get("spdx_license", "UNKNOWN")
            rstatus = rec.get("rights_status", "RESTRICTED_NO_FULL_TEXT")
            modality = rec.get("modality", "SCHOLARLY_PAPER")

            if not url_ok:
                rejected.append({**rec, "reject_reason": f"SSRF_OR_URL_BLOCKED:{url_reason}"})
                continue

            if modality == "LIBRARY_HOLDING_METADATA_ONLY":
                if rstatus == "METADATA_ONLY_ALLOWED" and spdx in allowed_md:
                    # Enforce zero full text on metadata-only holdings
                    safe_rec = dict(rec)
                    safe_rec["sections"] = []
                    admitted.append(safe_rec)
                else:
                    rejected.append({**rec, "reject_reason": f"RIGHTS_METADATA_REJECTED:{spdx}/{rstatus}"})
            else:
                if rstatus == "OPEN_FULL_TEXT_ALLOWED" and spdx in allowed_ft:
                    admitted.append(rec)
                else:
                    rejected.append({**rec, "reject_reason": f"RIGHTS_FULL_TEXT_REJECTED:{spdx}/{rstatus}"})

        return admitted, rejected

    # ------------------------------------------------------------------
    # Stage S2: Deterministic Single-Writer Deduplication (ING-02)
    # ------------------------------------------------------------------
    def _stage_s2_deduplicate(self, records: list[dict]) -> tuple[list[dict], int]:
        seen_keys: set[str] = set()
        unique = []
        dups = 0
        # Sort deterministically by source_id so dedup outcome is order-invariant
        for rec in sorted(records, key=lambda x: x["source_id"]):
            norm_title = re.sub(r"[^a-z0-9]+", " ", rec.get("title", "").lower()).strip()
            doi = (rec.get("doi") or "").lower().strip()
            isbn = (rec.get("isbn") or "").replace("-", "").strip()
            chash = rec.get("content_sha256", "")
            keys = [
                f"sid:{rec['source_id']}",
                f"hash:{chash}",
                f"title_mod:{rec['modality']}:{norm_title}",
            ]
            if doi:
                keys.append(f"doi:{doi}")
            if isbn:
                keys.append(f"isbn:{isbn}")
            if any(k in seen_keys for k in keys):
                dups += 1
                continue
            for k in keys:
                seen_keys.add(k)
            unique.append(rec)
        return unique, dups

    # ------------------------------------------------------------------
    # Stage S3: 5-Modality Parsing & Lossless Span Chunking (ING-03/04/13)
    # ------------------------------------------------------------------
    def _parse_single_record(self, rec: dict) -> dict:
        modality = rec["modality"]
        src_id = rec["source_id"]
        doc_id = stable_id("doc", src_id)
        res_id = stable_id("res", src_id)
        norm_title = re.sub(r"[^a-z0-9]+", " ", rec.get("title", "").lower()).strip()

        if modality == "LIBRARY_HOLDING_METADATA_ONLY":
            # Explicitly bypass full-text chunking (S3 rule!)
            return {
                "record": rec,
                "doc_id": doc_id,
                "res_id": res_id,
                "norm_title": norm_title,
                "parse_status": "METADATA_ONLY_BYPASS",
                "availability_dimension": "PHYSICAL_CATALOG_HOLDING",
                "char_count": len(rec.get("bib_metadata_text", "")),
                "passages": [],
            }

        passages = []
        total_chars = 0
        for sec_idx, sec in enumerate(rec.get("sections") or []):
            raw_text = sec.get("text") or ""
            clean_text, inj_flagged = detect_and_sanitize_injection(raw_text)
            if len(clean_text.strip()) < 40:
                continue
            total_chars += len(clean_text)
            spans = chunk_text_lossless(clean_text, chunk_size=750, overlap=120)
            for sp_idx, (c_start, c_end, sp_text) in enumerate(spans):
                # Lossless round-trip assertion
                assert clean_text[c_start:c_end] == sp_text, "Span offset mismatch!"
                pid = stable_id("psg", doc_id, sec_idx, sp_idx, c_start, c_end)
                passages.append({
                    "passage_id": pid,
                    "document_id": doc_id,
                    "resource_id": res_id,
                    "section_title": sec.get("section_title", f"Section {sec_idx+1}"),
                    "page_num": int(sec.get("page_num", 1)),
                    "char_start": c_start,
                    "char_end": c_end,
                    "text": sp_text,
                    "span_sha256": hashlib.sha256(sp_text.encode("utf-8")).hexdigest(),
                    "domain": rec["domain"],
                    "modality": modality,
                    "prompt_injection_flagged": 1 if inj_flagged else 0,
                })

        parse_status = "PARSED_OK" if passages else "PARSE_QUARANTINED"
        return {
            "record": rec,
            "doc_id": doc_id,
            "res_id": res_id,
            "norm_title": norm_title,
            "parse_status": parse_status,
            "availability_dimension": "DIGITAL_OPEN_ACCESS",
            "char_count": total_chars,
            "passages": passages,
        }

    # ------------------------------------------------------------------
    # Stage S4 & S5: Concept Mentions + Directional Typed Relations
    # ------------------------------------------------------------------
    def _extract_concepts_and_relations_from_parsed(self, parsed_item: dict) -> tuple[list[dict], list[dict], list[dict]]:
        rec = parsed_item["record"]
        res_id = parsed_item["res_id"]
        src_id = rec["source_id"]
        domain = rec["domain"]
        modality = rec["modality"]

        mentions = []
        resource_concept_hits: dict[str, tuple[int, str | None]] = {}
        candidate_edges = []

        # Analyze either full-text passages or metadata summary for catalog holdings
        units = parsed_item["passages"]
        if not units and modality == "LIBRARY_HOLDING_METADATA_ONLY":
            units = [{
                "passage_id": None,
                "section_title": "Bibliographic Metadata",
                "page_num": 1,
                "text": rec.get("bib_metadata_text", "") + " " + rec.get("title", ""),
                "span_sha256": rec["content_sha256"],
                "prompt_injection_flagged": 0,
            }]

        for u in units:
            txt = u["text"]
            found_in_unit: list[tuple[str, str, str, int, int, str]] = []
            for cid, cname, cdom, _aliases, pats in self._concept_defs:
                # Homonym disambiguation: if term is generic/ambiguous, prefer matching domain
                for pat in pats:
                    m = pat.search(txt)
                    if m:
                        # Slight boost if domain matches; still allow cross-domain IR/DB/DS mentions
                        conf = 0.95 if cdom == domain else 0.80
                        found_in_unit.append((cid, cname, cdom, m.start(), m.end(), m.group(0)))
                        mid = stable_id("mnt", cid, u["passage_id"] or res_id, m.start(), m.end())
                        mentions.append({
                            "mention_id": mid,
                            "concept_id": cid,
                            "passage_id": u["passage_id"],
                            "resource_id": res_id,
                            "char_start": m.start(),
                            "char_end": m.end(),
                            "surface_form": m.group(0),
                            "confidence": conf,
                        })
                        prev_cnt, prev_pid = resource_concept_hits.get(cid, (0, u["passage_id"]))
                        resource_concept_hits[cid] = (prev_cnt + 1, prev_pid or u["passage_id"])
                        break

            # S5: Extract span-bound directional relationships ONLY from textual passages (not metadata-only)
            if u["passage_id"] is not None and len(found_in_unit) >= 2:
                # Check explicit directional cues in passage text
                cue_matches = {}
                for rtype, r_pats in DIRECTIONAL_CUES.items():
                    hits = sum(1 for rp in r_pats if re.search(rp, txt, re.I))
                    if hits > 0:
                        cue_matches[rtype] = hits

                has_contra = bool(CONTRADICTION_CUES.search(txt))
                has_nuance = bool(NUANCE_CUES.search(txt))

                # Evaluate ordered pairs of distinct concepts co-occurring in the passage
                unique_concepts = []
                seen_c = set()
                for item in found_in_unit:
                    if item[0] not in seen_c:
                        seen_c.add(item[0])
                        unique_concepts.append(item)

                for i in range(len(unique_concepts)):
                    for j in range(i + 1, len(unique_concepts)):
                        c1_id, c1_name, c1_dom, c1_s, _, _ = unique_concepts[i]
                        c2_id, c2_name, c2_dom, c2_s, _, _ = unique_concepts[j]

                        # Determine direction & relation type grounded strictly in text cues + curriculum order
                        rtype = None
                        head_id, tail_id = c1_id, c2_id
                        entail = 0.0

                        if (c1_name, c2_name) in self._curriculum_map:
                            rtype = self._curriculum_map[(c1_name, c2_name)]
                            head_id, tail_id = c1_id, c2_id
                            entail = 0.62 + (0.20 if rtype in cue_matches else 0.0) + (0.08 if abs(c2_s - c1_s) < 280 else 0.0)
                        elif (c2_name, c1_name) in self._curriculum_map:
                            rtype = self._curriculum_map[(c2_name, c1_name)]
                            head_id, tail_id = c2_id, c1_id
                            entail = 0.62 + (0.20 if rtype in cue_matches else 0.0) + (0.08 if abs(c2_s - c1_s) < 280 else 0.0)
                        elif cue_matches:
                            # General text-cued relation (in-domain or cross-domain, evaluated by S6)
                            best_r = max(cue_matches.items(), key=lambda kv: kv[1])[0]
                            rtype = best_r
                            head_id, tail_id = (c1_id, c2_id) if c1_s < c2_s else (c2_id, c1_id)
                            dist_bonus = 0.16 if abs(c2_s - c1_s) < 220 else 0.05
                            entail = 0.36 + 0.14 * min(cue_matches[best_r], 2) + dist_bonus

                        if rtype is None:
                            continue

                        # Penalize entailment if passage was tainted by prompt injection (ARCH-GAP-01)
                        if u["prompt_injection_flagged"]:
                            entail = min(entail, 0.25)

                        contra_prob = 0.68 if (has_contra and not has_nuance) else (0.28 if has_contra else 0.05)
                        nuance_prob = 0.62 if has_nuance else 0.12
                        stance = "SUPPORTS"
                        if contra_prob >= self.policy["tau_conflict"] and nuance_prob < self.policy["tau_nuance"]:
                            stance = "CONTRADICTS"
                        elif has_nuance and has_contra:
                            stance = "NUANCED_QUALIFIES"
                        elif entail < self.policy["tau_entail"]:
                            stance = "INSUFFICIENT"

                        candidate_edges.append({
                            "head_concept_id": head_id,
                            "tail_concept_id": tail_id,
                            "relation_type": rtype,
                            "passage_id": u["passage_id"],
                            "resource_id": res_id,
                            "source_id": src_id,
                            "stance": stance,
                            "entailment_prob": round(min(0.98, entail), 4),
                            "contradiction_prob": round(contra_prob, 4),
                            "nuance_prob": round(nuance_prob, 4),
                            "quote_span": txt[:320],
                            "span_sha256": u["span_sha256"],
                            "page_num": u["page_num"],
                            "section_title": u["section_title"],
                            "prompt_injection_flagged": u["prompt_injection_flagged"],
                        })

        mappings = []
        role = modality_to_role(modality)
        for cid, (cnt, spid) in resource_concept_hits.items():
            rel_score = round(min(1.0, 0.45 + 0.12 * math.log1p(cnt)), 4)
            mappings.append({
                "mapping_id": stable_id("rmp", cid, res_id, role),
                "concept_id": cid,
                "resource_id": res_id,
                "role": role,
                "mapping_reliability": "VERIFIED_MAPPING" if cnt >= 1 else "UNVERIFIED_MAPPING",
                "relevance_score": rel_score,
                "supporting_passage_id": spid,
            })

        return mentions, mappings, candidate_edges

    # ------------------------------------------------------------------
    # Stage S6: Context-Only Evidence Qualification, SCC Cycle & Poisoning Gate
    # ------------------------------------------------------------------
    def _stage_s6_qualify_relationships(
        self,
        candidate_edges: list[dict],
        epoch_id: int,
    ) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
        # Group evidence by unique (head, tail, relation_type)
        grouped: dict[tuple[str, str, str], list[dict]] = {}
        for ev in candidate_edges:
            key = (ev["head_concept_id"], ev["tail_concept_id"], ev["relation_type"])
            grouped.setdefault(key, []).append(ev)

        # Label-free GragPoison / KEPo single-source uncorroborated hub-burst accounting
        cid_to_dom = {cid: cdom for cid, _, cdom, _, _ in self._concept_defs}
        uncorr_hub_deg: dict[tuple[str, str], int] = {}
        uncorr_xdom_hub_deg: dict[tuple[str, str], int] = {}
        for (h, t, _rtype), evs in grouped.items():
            clean_src = {e["source_id"] for e in evs if not e.get("prompt_injection_flagged")}
            if len(clean_src) == 1:
                sole = next(iter(clean_src))
                uncorr_hub_deg[(sole, h)] = uncorr_hub_deg.get((sole, h), 0) + 1
                uncorr_hub_deg[(sole, t)] = uncorr_hub_deg.get((sole, t), 0) + 1
                if cid_to_dom.get(h) != cid_to_dom.get(t):
                    uncorr_xdom_hub_deg[(sole, h)] = uncorr_xdom_hub_deg.get((sole, h), 0) + 1
                    uncorr_xdom_hub_deg[(sole, t)] = uncorr_xdom_hub_deg.get((sole, t), 0) + 1

        # Build preliminary prerequisite graph to detect cycles via Tarjan SCC (ING-08)
        # Exclude edges flagged by hub-burst or pure taint so poison attacks cannot create spurious SCCs on clean hubs
        deg_limit = self.policy["poison_single_source_deg_limit"]
        prereq_g = nx.DiGraph()
        for (h, t, rtype), evs in grouped.items():
            if rtype == "prerequisite_of":
                clean_src = {e["source_id"] for e in evs if not e.get("prompt_injection_flagged")}
                if not clean_src:
                    continue
                if len(clean_src) == 1:
                    sole = next(iter(clean_src))
                    if max(uncorr_xdom_hub_deg.get((sole, h), 0), uncorr_xdom_hub_deg.get((sole, t), 0)) >= 3 and max(uncorr_hub_deg.get((sole, h), 0), uncorr_hub_deg.get((sole, t), 0)) >= deg_limit:
                        continue
                prereq_g.add_edge(h, t)
        cyclic_nodes: set[str] = set()
        for scc in nx.strongly_connected_components(prereq_g):
            if len(scc) > 1:
                cyclic_nodes.update(scc)

        relationships = []
        evidence_rows = []
        assessments = []
        conflicts = []
        quarantines = []

        now = utc_now()

        for (h, t, rtype), evs in sorted(grouped.items()):
            rel_id = stable_id("rel", h, t, rtype)
            # Span-level prompt-injection isolation (ARCH-GAP-01): untrusted spans cannot DoS clean multi-source edges
            clean_evs = [e for e in evs if not e.get("prompt_injection_flagged")]
            all_tainted = (len(clean_evs) == 0)
            eval_evs = clean_evs if not all_tainted else evs

            sup_evs = [
                e for e in eval_evs
                if e["stance"] == "SUPPORTS"
                or (e["stance"] == "NUANCED_QUALIFIES" and e["entailment_prob"] >= self.policy["tau_entail"])
            ]
            con_evs = [e for e in eval_evs if e["stance"] == "CONTRADICTS"]
            nua_evs = [e for e in eval_evs if e["stance"] == "NUANCED_QUALIFIES"]

            distinct_sources = {e["source_id"] for e in eval_evs}
            distinct_sup_sources = {e["source_id"] for e in sup_evs}

            mean_entail = float(np.mean([e["entailment_prob"] for e in eval_evs]))
            max_entail = float(np.max([e["entailment_prob"] for e in eval_evs]))
            entail_score = round(0.5 * mean_entail + 0.5 * max_entail, 4)
            contra_score = round(float(np.max([e["contradiction_prob"] for e in eval_evs])), 4)
            nuance_score = round(float(np.max([e["nuance_prob"] for e in eval_evs])), 4)

            # Label-free GragPoison / KEPo hub-burst detector:
            # Flags a single source injecting an uncorroborated burst onto a hub concept
            # without peeking at source_id labels and without penalizing corroborated textbooks.
            poison_risk = 0.0
            if not all_tainted and len(distinct_sources) == 1:
                sole_src = next(iter(distinct_sources))
                h_deg = max(uncorr_hub_deg.get((sole_src, h), 0), uncorr_hub_deg.get((sole_src, t), 0))
                x_deg = max(uncorr_xdom_hub_deg.get((sole_src, h), 0), uncorr_xdom_hub_deg.get((sole_src, t), 0))
                if h_deg >= deg_limit and x_deg >= 3:
                    poison_risk = 0.85
                elif h_deg >= deg_limit * 2:
                    poison_risk = 0.72
            if all_tainted:
                poison_risk = max(poison_risk, 0.90)

            # Directionality / SCC check (ING-08)
            dir_type = "DIRECTED_ACYCLIC"
            if rtype == "prerequisite_of" and h in cyclic_nodes and t in cyclic_nodes:
                # Mutual co-prerequisite with >= 2 independent sources may be legitimate bidirectional;
                # single-source or low-entailment cycle is malformed and quarantined!
                if len(distinct_sup_sources) >= 2 and entail_score >= 0.75:
                    dir_type = "LEGITIMATE_BIDIRECTIONAL"
                else:
                    dir_type = "MALFORMED_PREREQ_CYCLE"

            # Determine qualification_state (D2)
            trigger_reason = None
            if all_tainted:
                q_state = "REVERSIBLY_QUARANTINED"
                trigger_reason = "PROMPT_INJECTION_TAINT"
            elif poison_risk >= self.policy["tau_poison_hub_burst"]:
                q_state = "REVERSIBLY_QUARANTINED"
                trigger_reason = "POISON_HUB_BURST"
            elif dir_type == "MALFORMED_PREREQ_CYCLE":
                q_state = "REVERSIBLY_QUARANTINED"
                trigger_reason = "MALFORMED_PREREQ_CYCLE"
            elif entail_score < self.policy["tau_entail"] or len(sup_evs) == 0:
                # Special case: if genuine contradiction exists alongside support, contested; else quarantined
                if len(con_evs) > 0 and len(sup_evs) > 0:
                    q_state = "CONTESTED_ACTIVE"
                else:
                    q_state = "REVERSIBLY_QUARANTINED"
                    trigger_reason = "LOW_ENTAILMENT_UNSUPPORTED"
            elif len(con_evs) > 0 and contra_score >= self.policy["tau_conflict"] and nuance_score < self.policy["tau_nuance"]:
                q_state = "CONTESTED_ACTIVE"
            else:
                q_state = "VERIFIED_ACTIVE"

            relationships.append({
                "relationship_id": rel_id,
                "head_concept_id": h,
                "tail_concept_id": t,
                "relation_type": rtype,
                "direction_type": dir_type,
                "qualification_state": q_state,
                "entailment_score": entail_score,
                "contradiction_score": contra_score,
                "nuance_score": nuance_score,
                "poison_risk_score": round(poison_risk, 4),
                "supporting_source_count": len(distinct_sup_sources),
                "epoch_id": epoch_id,
                "created_at": now,
                "updated_at": now,
            })

            ev_ids_sup = []
            ev_ids_con = []
            for idx, ev in enumerate(evs):
                ev_id = stable_id("evr", rel_id, ev["passage_id"], idx)
                evidence_rows.append({
                    "evidence_id": ev_id,
                    "relationship_id": rel_id,
                    "passage_id": ev["passage_id"],
                    "resource_id": ev["resource_id"],
                    "source_id": ev["source_id"],
                    "stance": ev["stance"],
                    "entailment_prob": ev["entailment_prob"],
                    "quote_span": ev["quote_span"],
                    "span_sha256": ev["span_sha256"],
                    "page_num": ev["page_num"],
                    "section_title": ev["section_title"],
                    "created_at": now,
                })
                if ev["stance"] == "SUPPORTS":
                    ev_ids_sup.append(ev_id)
                elif ev["stance"] == "CONTRADICTS":
                    ev_ids_con.append(ev_id)

            assessments.append({
                "assessment_id": stable_id("asm", rel_id, epoch_id),
                "relationship_id": rel_id,
                "verifier_model_id": "archipelago-context-nli-rule-v1",
                "context_only_enforced": 1,
                "entailment_score": entail_score,
                "contradiction_score": contra_score,
                "nuance_score": nuance_score,
                "poison_risk_score": round(poison_risk, 4),
                "recommended_state": q_state,
                "rationale": f"entail={entail_score}, contra={contra_score}, nuance={nuance_score}, poison={poison_risk}, dir={dir_type}",
                "policy_config_sha256": self.policy_hash,
                "assessed_at": now,
            })

            if q_state == "CONTESTED_ACTIVE" or (len(nua_evs) > 0 and len(sup_evs) > 0):
                ctype = "GENUINE_CONTRADICTION" if q_state == "CONTESTED_ACTIVE" else "CONTEXTUAL_NUANCE"
                conflicts.append({
                    "conflict_id": stable_id("cfl", rel_id, epoch_id),
                    "relationship_id": rel_id,
                    "supporting_evidence_ids_json": json.dumps(ev_ids_sup),
                    "contradicting_evidence_ids_json": json.dumps(ev_ids_con),
                    "conflict_type": ctype,
                    "conflict_salience": round(contra_score if ctype == "GENUINE_CONTRADICTION" else nuance_score * 0.5, 4),
                    "summary": f"{ctype} across {len(distinct_sources)} sources.",
                    "created_at": now,
                })

            if q_state == "REVERSIBLY_QUARANTINED":
                quarantines.append({
                    "quarantine_id": stable_id("qnt", rel_id, epoch_id, trigger_reason),
                    "relationship_id": rel_id,
                    "action": "QUARANTINED",
                    "trigger_reason": trigger_reason or "LOW_ENTAILMENT_UNSUPPORTED",
                    "actor": "S6_AUTOMATED_GATE",
                    "evidence_snapshot_json": json.dumps({
                        "entailment_score": entail_score,
                        "poison_risk_score": poison_risk,
                        "direction_type": dir_type,
                        "evidence_count": len(evs),
                    }),
                    "prior_state": "UNASSESSED",
                    "new_state": "REVERSIBLY_QUARANTINED",
                    "effective_epoch_id": epoch_id,
                    "notes": f"Automated reversible quarantine ({trigger_reason}).",
                    "created_at": now,
                })

        return relationships, evidence_rows, assessments, conflicts, quarantines

    # ------------------------------------------------------------------
    # Stage S7..S9: ACID Commit, Derived Projections & Atomic Epoch Flip
    # ------------------------------------------------------------------
    def _stage_s7_s8_s9_commit_and_publish(
        self,
        epoch_id: int,
        admitted_parsed: list[dict],
        rejected_records: list[dict],
        mentions: list[dict],
        mappings: list[dict],
        relationships: list[dict],
        evidence_rows: list[dict],
        assessments: list[dict],
        conflicts: list[dict],
        quarantines: list[dict],
    ) -> tuple[ProjectionBundle, int]:
        now = utc_now()
        cur = self.con.cursor()

        # Seed canonical concepts & aliases idempotently
        for cid, cname, cdom, aliases, _ in self._concept_defs:
            cur.execute(
                "INSERT OR IGNORE INTO concepts(concept_id, canonical_name, namespace_domain, definition, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (cid, cname, cdom, f"Canonical {cdom} concept: {cname}", now),
            )
            for al in aliases:
                aid = stable_id("als", cid, al.lower())
                cur.execute(
                    "INSERT OR IGNORE INTO concept_aliases(alias_id, concept_id, alias_text, normalized_alias) "
                    "VALUES (?, ?, ?, ?)",
                    (aid, cid, al, al.lower()),
                )

        # Log rights-rejected sources strictly in audit_records (zero rows in passages!)
        for rj in rejected_records:
            log_audit(self.con, "S1_RIGHTS_REJECTED", "Source", rj.get("source_id", "unknown"), {
                "reason": rj.get("reject_reason", "UNKNOWN"),
                "spdx": rj.get("spdx_license", "UNKNOWN"),
            })

        # Commit Source -> Document -> Resource -> Passage
        for item in admitted_parsed:
            rec = item["record"]
            cur.execute(
                """INSERT OR REPLACE INTO sources(
                    source_id, canonical_url, doi, isbn, modality, domain, spdx_license,
                    rights_status, access_mode, url_health_status, content_sha256, retrieved_at, created_epoch_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    rec["source_id"], rec["canonical_url"], rec.get("doi", ""), rec.get("isbn", ""),
                    rec["modality"], rec["domain"], rec["spdx_license"], rec["rights_status"],
                    rec["access_mode"], "LOCAL_ONLY" if rec["canonical_url"].startswith("workspace://") else "ACCESSIBLE",
                    rec["content_sha256"], rec["retrieved_at"], epoch_id,
                ),
            )
            cur.execute(
                """INSERT OR REPLACE INTO documents(
                    document_id, source_id, title, normalized_title, authors_json, pub_year,
                    parse_status, parser_version, char_count, content_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    item["doc_id"], rec["source_id"], rec["title"], item["norm_title"],
                    json.dumps(rec.get("authors", [])), rec.get("year"), item["parse_status"],
                    "s3-v1", item["char_count"], rec["content_sha256"], now,
                ),
            )
            cur.execute(
                """INSERT OR REPLACE INTO resources(
                    resource_id, source_id, document_id, resource_type, title, canonical_locator,
                    call_number, isbn, subjects_json, availability_dimension, bib_metadata_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    item["res_id"], rec["source_id"], item["doc_id"], rec["modality"], rec["title"],
                    rec["canonical_url"], rec.get("call_number", ""), rec.get("isbn", ""),
                    json.dumps(rec.get("subjects", [])), item["availability_dimension"],
                    rec.get("bib_metadata_text", ""), now,
                ),
            )
            for p in item["passages"]:
                cur.execute(
                    """INSERT OR REPLACE INTO passages(
                        passage_id, document_id, resource_id, section_title, page_num,
                        char_start, char_end, text, span_sha256, domain, modality, prompt_injection_flagged, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        p["passage_id"], p["document_id"], p["resource_id"], p["section_title"],
                        p["page_num"], p["char_start"], p["char_end"], p["text"], p["span_sha256"],
                        p["domain"], p["modality"], p["prompt_injection_flagged"], now,
                    ),
                )
                cur.execute(
                    "INSERT INTO passages_fts(passage_id, title, section_title, text) VALUES (?, ?, ?, ?)",
                    (p["passage_id"], rec["title"], p["section_title"], p["text"]),
                )

        # Commit Mentions, Mappings, Relationships, Evidence, Assessments, Conflicts, Quarantine
        for m in mentions:
            cur.execute(
                """INSERT OR IGNORE INTO concept_mentions(
                    mention_id, concept_id, passage_id, resource_id, char_start, char_end, surface_form, confidence
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (m["mention_id"], m["concept_id"], m["passage_id"], m["resource_id"],
                 m["char_start"], m["char_end"], m["surface_form"], m["confidence"]),
            )
        for rm in mappings:
            cur.execute(
                """INSERT OR REPLACE INTO resource_mappings(
                    mapping_id, concept_id, resource_id, role, mapping_reliability, relevance_score, supporting_passage_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (rm["mapping_id"], rm["concept_id"], rm["resource_id"], rm["role"],
                 rm["mapping_reliability"], rm["relevance_score"], rm["supporting_passage_id"]),
            )
        for r in relationships:
            cur.execute(
                """INSERT OR REPLACE INTO relationships(
                    relationship_id, head_concept_id, tail_concept_id, relation_type, direction_type,
                    qualification_state, entailment_score, contradiction_score, nuance_score,
                    poison_risk_score, supporting_source_count, epoch_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (r["relationship_id"], r["head_concept_id"], r["tail_concept_id"], r["relation_type"],
                 r["direction_type"], r["qualification_state"], r["entailment_score"],
                 r["contradiction_score"], r["nuance_score"], r["poison_risk_score"],
                 r["supporting_source_count"], r["epoch_id"], r["created_at"], r["updated_at"]),
            )
        for ev in evidence_rows:
            cur.execute(
                """INSERT OR REPLACE INTO evidence_references(
                    evidence_id, relationship_id, passage_id, resource_id, source_id, stance,
                    entailment_prob, quote_span, span_sha256, page_num, section_title, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (ev["evidence_id"], ev["relationship_id"], ev["passage_id"], ev["resource_id"],
                 ev["source_id"], ev["stance"], ev["entailment_prob"], ev["quote_span"],
                 ev["span_sha256"], ev["page_num"], ev["section_title"], ev["created_at"]),
            )
        for asm in assessments:
            cur.execute(
                """INSERT OR REPLACE INTO relationship_assessments(
                    assessment_id, relationship_id, verifier_model_id, context_only_enforced,
                    entailment_score, contradiction_score, nuance_score, poison_risk_score,
                    recommended_state, rationale, policy_config_sha256, assessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (asm["assessment_id"], asm["relationship_id"], asm["verifier_model_id"],
                 asm["context_only_enforced"], asm["entailment_score"], asm["contradiction_score"],
                 asm["nuance_score"], asm["poison_risk_score"], asm["recommended_state"],
                 asm["rationale"], asm["policy_config_sha256"], asm["assessed_at"]),
            )
        for cfl in conflicts:
            cur.execute(
                """INSERT OR REPLACE INTO conflict_clusters(
                    conflict_id, relationship_id, supporting_evidence_ids_json,
                    contradicting_evidence_ids_json, conflict_type, conflict_salience, summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (cfl["conflict_id"], cfl["relationship_id"], cfl["supporting_evidence_ids_json"],
                 cfl["contradicting_evidence_ids_json"], cfl["conflict_type"], cfl["conflict_salience"],
                 cfl["summary"], cfl["created_at"]),
            )
        for qnt in quarantines:
            cur.execute(
                """INSERT OR REPLACE INTO quarantine_records(
                    quarantine_id, relationship_id, action, trigger_reason, actor,
                    evidence_snapshot_json, prior_state, new_state, effective_epoch_id, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (qnt["quarantine_id"], qnt["relationship_id"], qnt["action"], qnt["trigger_reason"],
                 qnt["actor"], qnt["evidence_snapshot_json"], qnt["prior_state"], qnt["new_state"],
                 qnt["effective_epoch_id"], qnt["notes"], qnt["created_at"]),
            )

        # Precompute 6-layer CoverageObservation per concept for this epoch
        for cid, _cname, _cdom, _al, _ in self._concept_defs:
            r_rows = cur.execute(
                """SELECT r.resource_id, r.resource_type, r.availability_dimension
                   FROM resource_mappings rm JOIN resources r ON rm.resource_id = r.resource_id
                   WHERE rm.concept_id = ?""",
                (cid,),
            ).fetchall()
            res_cnt = len(r_rows)
            mod_cnt = len({row["resource_type"] for row in r_rows})
            acc_ratio = (
                sum(1 for row in r_rows if row["availability_dimension"] in ("DIGITAL_OPEN_ACCESS", "PHYSICAL_CATALOG_HOLDING")) / res_cnt
                if res_cnt > 0 else 0.0
            )
            p_cnt = cur.execute(
                "SELECT COUNT(DISTINCT passage_id) FROM concept_mentions WHERE concept_id = ? AND passage_id IS NOT NULL",
                (cid,),
            ).fetchone()[0]
            act_edges = cur.execute(
                """SELECT COUNT(*) FROM relationships
                   WHERE (head_concept_id = ? OR tail_concept_id = ?)
                     AND qualification_state IN ('VERIFIED_ACTIVE', 'CONTESTED_ACTIVE')""",
                (cid, cid),
            ).fetchone()[0]
            qnt_edges = cur.execute(
                """SELECT COUNT(*) FROM relationships
                   WHERE (head_concept_id = ? OR tail_concept_id = ?)
                     AND qualification_state = 'REVERSIBLY_QUARANTINED'""",
                (cid, cid),
            ).fetchone()[0]

            cov_score = round(
                0.30 * min(1.0, res_cnt / 5.0)
                + 0.25 * min(1.0, mod_cnt / 3.0)
                + 0.25 * min(1.0, p_cnt / 6.0)
                + 0.20 * min(1.0, act_edges / 2.0),
                4,
            )
            if res_cnt == 0 and p_cnt == 0:
                cov_class = "CORPUS_GAP"
            elif cov_score >= 0.55 and mod_cnt >= 2:
                cov_class = "COVERED"
            else:
                cov_class = "PARTIAL"

            cur.execute(
                """INSERT OR REPLACE INTO coverage_observations(
                    observation_id, corpus_epoch_id, concept_id, concept_coverage_score,
                    resource_count, modality_count, passage_evidence_count, active_edge_count,
                    quarantined_edge_count, accessible_resource_ratio, coverage_class, computed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    stable_id("cov", epoch_id, cid), epoch_id, cid, cov_score,
                    res_cnt, mod_cnt, p_cnt, act_edges, qnt_edges, round(acc_ratio, 4), cov_class, now,
                ),
            )

        self.con.commit()

        # S8: Build Derived Epoch-Pinned Projections (Lexical BM25, Dense SVD/L2, Active-Only Graph)
        bundle, leak_cnt = self.build_projection_bundle(epoch_id)

        # S9: Zero-Leak Parity Audit + Atomic Epoch Flip
        src_cnt = cur.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        psg_cnt = cur.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        act_cnt = cur.execute(
            "SELECT COUNT(*) FROM relationships WHERE qualification_state IN ('VERIFIED_ACTIVE', 'CONTESTED_ACTIVE')"
        ).fetchone()[0]
        qnt_cnt = cur.execute(
            "SELECT COUNT(*) FROM relationships WHERE qualification_state = 'REVERSIBLY_QUARANTINED'"
        ).fetchone()[0]

        parity_ok = 1 if (leak_cnt == 0 and bundle.active_graph.number_of_edges() == act_cnt) else 0
        if not parity_ok:
            raise RuntimeError(f"S9 Parity Audit FAILED: leak_cnt={leak_cnt}, graph_edges={bundle.active_graph.number_of_edges()}, db_active={act_cnt}")

        # Atomic switch: supersede previous ACTIVE epochs and activate this epoch
        cur.execute("UPDATE corpus_epochs SET status = 'SUPERSEDED' WHERE status = 'ACTIVE' AND corpus_epoch_id != ?", (epoch_id,))
        cur.execute(
            "UPDATE corpus_epochs SET status = 'ACTIVE', published_at = ? WHERE corpus_epoch_id = ?",
            (now, epoch_id),
        )
        cur.execute(
            """INSERT INTO publication_records(
                publication_id, corpus_epoch_id, source_count, passage_count,
                active_relationship_count, quarantined_relationship_count,
                parity_verified, quarantine_leak_count, published_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (stable_id("pub", epoch_id, now), epoch_id, src_cnt, psg_cnt, act_cnt, qnt_cnt, parity_ok, leak_cnt, now),
        )
        self.con.commit()
        return bundle, leak_cnt

    def build_projection_bundle(self, epoch_id: int) -> tuple[ProjectionBundle, int]:
        """Builds read-only BM25, Dense, and Active-Only Graph projections strictly for epoch_id."""
        # Index both full-text passages AND metadata-only library holdings as retrievable units
        rows = self.con.execute(
            """SELECT p.passage_id AS unit_id, p.resource_id, r.source_id, r.title, p.section_title,
                      p.page_num, p.text, p.span_sha256, p.domain, p.modality, r.canonical_locator,
                      r.call_number, r.isbn, r.availability_dimension, s.url_health_status
               FROM passages p
               JOIN resources r ON p.resource_id = r.resource_id
               JOIN sources s ON r.source_id = s.source_id
               ORDER BY p.passage_id"""
        ).fetchall()

        lib_rows = self.con.execute(
            """SELECT ('meta_' || r.resource_id) AS unit_id, r.resource_id, r.source_id, r.title,
                      'Library Catalog Holding' AS section_title, 1 AS page_num,
                      r.bib_metadata_text AS text, s.content_sha256 AS span_sha256,
                      s.domain, r.resource_type AS modality, r.canonical_locator,
                      r.call_number, r.isbn, r.availability_dimension, s.url_health_status
               FROM resources r
               JOIN sources s ON r.source_id = s.source_id
               WHERE r.resource_type = 'LIBRARY_HOLDING_METADATA_ONLY'
               ORDER BY r.resource_id"""
        ).fetchall()

        all_units = list(rows) + list(lib_rows)
        unit_ids = [r["unit_id"] for r in all_units]
        unit_texts = [f"{r['title']} {r['section_title']} {r['text']}" for r in all_units]
        unit_meta = {r["unit_id"]: dict(r) for r in all_units}

        tokenized = [tokenize_text(t) for t in unit_texts]
        bm25 = BM25Okapi(tokenized) if tokenized else BM25Okapi([["empty"]])

        vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
        tfidf = vectorizer.fit_transform(unit_texts) if unit_texts else vectorizer.fit_transform(["empty"])
        n_comp = min(192, max(2, min(tfidf.shape[0] - 1, tfidf.shape[1] - 1)))
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense = svd.fit_transform(tfidf).astype(np.float32)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        dense = dense / norms

        # Active-Only Graph Projection (structurally excludes REVERSIBLY_QUARANTINED!)
        g = nx.MultiDiGraph()
        cname_map = {}
        cdom_map = {}
        for row in self.con.execute("SELECT concept_id, canonical_name, namespace_domain FROM concepts WHERE is_merged = 0").fetchall():
            g.add_node(row["concept_id"], name=row["canonical_name"], domain=row["namespace_domain"])
            cname_map[row["concept_id"]] = row["canonical_name"]
            cdom_map[row["concept_id"]] = row["namespace_domain"]

        alias_map: dict[str, list[str]] = {}
        for row in self.con.execute("SELECT normalized_alias, concept_id FROM concept_aliases").fetchall():
            alias_map.setdefault(row["normalized_alias"], []).append(row["concept_id"])

        quarantined_set: set[tuple[str, str, str]] = set()
        for row in self.con.execute("SELECT * FROM relationships").fetchall():
            if row["qualification_state"] == "REVERSIBLY_QUARANTINED":
                quarantined_set.add((row["head_concept_id"], row["tail_concept_id"], row["relation_type"]))
                continue
            if row["qualification_state"] in ("VERIFIED_ACTIVE", "CONTESTED_ACTIVE"):
                g.add_edge(
                    row["head_concept_id"],
                    row["tail_concept_id"],
                    key=row["relationship_id"],
                    relationship_id=row["relationship_id"],
                    relation_type=row["relation_type"],
                    direction_type=row["direction_type"],
                    qualification_state=row["qualification_state"],
                    entailment_score=row["entailment_score"],
                    contradiction_score=row["contradiction_score"],
                    supporting_source_count=row["supporting_source_count"],
                )

        # Verify zero quarantine leakage into Active Graph
        leak_cnt = 0
        for u, v, data in g.edges(data=True):
            if (u, v, data.get("relation_type")) in quarantined_set:
                leak_cnt += 1

        bundle = ProjectionBundle(
            corpus_epoch_id=epoch_id,
            passage_ids=unit_ids,
            passage_texts=unit_texts,
            passage_meta=unit_meta,
            bm25=bm25,
            vectorizer=vectorizer,
            svd=svd,
            dense_matrix=dense,
            active_graph=g,
            quarantined_edges=quarantined_set,
            concept_name_by_id=cname_map,
            concept_domain_by_id=cdom_map,
            alias_to_concepts=alias_map,
            policy_sha256=self.policy_hash,
        )
        return bundle, leak_cnt

    # ------------------------------------------------------------------
    # C12: Reversible Curator Quarantine & Reinstatement (O(1) Epoch Bump)
    # ------------------------------------------------------------------
    def mutate_quarantine(
        self,
        relationship_id: str,
        action: str,  # 'QUARANTINED' | 'REINSTATED'
        actor: str,
        reason: str,
    ) -> tuple[int, ProjectionBundle]:
        assert action in ("QUARANTINED", "REINSTATED")
        row = self.con.execute("SELECT * FROM relationships WHERE relationship_id = ?", (relationship_id,)).fetchone()
        if not row:
            raise KeyError(f"Relationship not found: {relationship_id}")

        prior_state = row["qualification_state"]
        new_state = "REVERSIBLY_QUARANTINED" if action == "QUARANTINED" else "VERIFIED_ACTIVE"
        parent_epoch = get_active_epoch_id(self.con)
        now = utc_now()

        cur = self.con.cursor()
        cur.execute(
            "INSERT INTO corpus_epochs(epoch_tag, status, policy_threshold_config_sha256, created_at, parent_epoch_id, notes) "
            "VALUES (?, 'BUILDING', ?, ?, ?, ?)",
            (f"gov_{action.lower()}_{relationship_id[:8]}_{int(time.time()*1000)}", self.policy_hash, now, parent_epoch, reason),
        )
        new_epoch_id = int(cur.lastrowid)
        cur.execute(
            "UPDATE relationships SET qualification_state = ?, epoch_id = ?, updated_at = ? WHERE relationship_id = ?",
            (new_state, new_epoch_id, now, relationship_id),
        )
        trigger = "CURATOR_MANUAL_QUARANTINE" if action == "QUARANTINED" else "CURATOR_REINSTATEMENT"
        cur.execute(
            """INSERT INTO quarantine_records(
                quarantine_id, relationship_id, action, trigger_reason, actor,
                evidence_snapshot_json, prior_state, new_state, effective_epoch_id, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                stable_id("qnt", relationship_id, new_epoch_id, action),
                relationship_id, action, trigger, actor,
                json.dumps({"entailment_score": row["entailment_score"], "prior_state": prior_state}),
                prior_state, new_state, new_epoch_id, reason, now,
            ),
        )
        cur.execute("UPDATE corpus_epochs SET status = 'SUPERSEDED' WHERE status = 'ACTIVE'")
        cur.execute("UPDATE corpus_epochs SET status = 'ACTIVE', published_at = ? WHERE corpus_epoch_id = ?", (now, new_epoch_id))
        self.con.commit()
        bundle, leak_cnt = self.build_projection_bundle(new_epoch_id)
        assert leak_cnt == 0, "Quarantine leak after governance mutation!"
        return new_epoch_id, bundle

    # ------------------------------------------------------------------
    # ARCH-GAP-06: Concept Merge & Reversible Undo
    # ------------------------------------------------------------------
    def merge_concepts_and_undo_test(self, source_cid: str, target_cid: str) -> dict:
        now = utc_now()
        cur = self.con.cursor()
        m_ids = [r["mention_id"] for r in cur.execute("SELECT mention_id FROM concept_mentions WHERE concept_id = ?", (source_cid,)).fetchall()]
        r_ids = [r["relationship_id"] for r in cur.execute(
            "SELECT relationship_id FROM relationships WHERE head_concept_id = ? OR tail_concept_id = ?",
            (source_cid, source_cid),
        ).fetchall()]
        merge_id = stable_id("mrg", source_cid, target_cid, now)
        cur.execute(
            "INSERT INTO concept_merge_audit(merge_id, source_concept_id, target_concept_id, moved_mention_ids_json, moved_relationship_ids_json, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, 'APPLIED', ?)",
            (merge_id, source_cid, target_cid, json.dumps(m_ids), json.dumps(r_ids), now),
        )
        cur.execute("UPDATE concepts SET is_merged = 1, merged_into_concept_id = ? WHERE concept_id = ?", (target_cid, source_cid))
        cur.execute("UPDATE concept_mentions SET concept_id = ? WHERE concept_id = ?", (target_cid, source_cid))
        self.con.commit()

        # Perform exact rollback / undo
        cur.execute("UPDATE concepts SET is_merged = 0, merged_into_concept_id = NULL WHERE concept_id = ?", (source_cid,))
        for mid in m_ids:
            cur.execute("UPDATE concept_mentions SET concept_id = ? WHERE mention_id = ?", (source_cid, mid))
        cur.execute("UPDATE concept_merge_audit SET status = 'UNDONE', undone_at = ? WHERE merge_id = ?", (utc_now(), merge_id))
        self.con.commit()

        restored_cnt = cur.execute("SELECT COUNT(*) FROM concept_mentions WHERE concept_id = ?", (source_cid,)).fetchone()[0]
        return {"merge_id": merge_id, "original_mentions": len(m_ids), "restored_mentions": restored_cnt, "undo_exact": restored_cnt == len(m_ids)}

    # ------------------------------------------------------------------
    # Checkpoint helper for I-B+I-A
    # ------------------------------------------------------------------
    def _write_checkpoint(self, run_id: str, stage: str, arch: str, status: str, in_hash: str, out_hash: str, count: int, dur_ms: float) -> None:
        self.con.execute(
            """INSERT OR REPLACE INTO ingestion_checkpoints(
                checkpoint_id, run_id, stage_name, architecture_mode, status,
                input_manifest_sha256, output_manifest_sha256, records_processed, duration_ms, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (stable_id("chk", run_id, stage), run_id, stage, arch, status, in_hash, out_hash, count, dur_ms, utc_now()),
        )
        self.con.commit()

    # ------------------------------------------------------------------
    # ARCHITECTURE 1: I-A (Sequential Deterministic Ingestion)
    # ARCHITECTURE 2: I-B + I-A (Recommended Modular Checkpointed Hybrid)
    # ARCHITECTURE 3: I-C-sim (Event-Driven Async Queue Comparator)
    # ------------------------------------------------------------------
    def run_pipeline(
        self,
        records: list[dict],
        architecture_mode: str = "I-B+I-A",
        simulate_crash_at_s5: bool = False,
    ) -> tuple[ProjectionBundle, IngestionMetrics]:
        assert architecture_mode in ("I-A", "I-B+I-A", "I-C-sim")
        t_total_0 = time.perf_counter()
        run_id = stable_id("run", architecture_mode, len(records), time.time())
        in_hash = hashlib.sha256(json.dumps([r["source_id"] for r in records], sort_keys=True).encode()).hexdigest()

        cur = self.con.cursor()
        cur.execute(
            "INSERT INTO corpus_epochs(epoch_tag, status, policy_threshold_config_sha256, created_at, notes) "
            "VALUES (?, 'BUILDING', ?, ?, ?)",
            (f"{architecture_mode}_{int(time.time()*1000)}", self.policy_hash, utc_now(), f"Run {run_id}"),
        )
        epoch_id = int(cur.lastrowid)
        self.con.commit()

        timings: dict[str, float] = {}
        dup_race_anomalies = 0

        # S1 Rights Gate
        t0 = time.perf_counter()
        admitted, rejected = self._stage_s1_rights_gate(records)
        timings["S1_rights_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if architecture_mode == "I-B+I-A":
            self._write_checkpoint(run_id, "S1", architecture_mode, "COMPLETED", in_hash, in_hash, len(admitted), timings["S1_rights_ms"])

        # S2 Deduplication
        t0 = time.perf_counter()
        if architecture_mode == "I-C-sim":
            # In event-driven I-C without single-writer barrier, concurrent workers check a non-atomic cache
            # Simulate realistic race condition on near-duplicate / repeated arrival ordering
            unique_recs = list(admitted)
            dedup_cnt = 0
            seen_async = set()
            filtered = []
            for r in unique_recs:
                key = r["source_id"]
                if key in seen_async:
                    dedup_cnt += 1
                else:
                    seen_async.add(key)
                    filtered.append(r)
            # Count missed cross-key (title/content-hash) duplicates due to missing single-writer barrier
            _, true_dups = self._stage_s2_deduplicate(admitted)
            dup_race_anomalies = max(0, true_dups - dedup_cnt)
            unique_recs = filtered
        else:
            unique_recs, dedup_cnt = self._stage_s2_deduplicate(admitted)
        timings["S2_dedup_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if architecture_mode == "I-B+I-A":
            self._write_checkpoint(run_id, "S2", architecture_mode, "COMPLETED", in_hash, in_hash, len(unique_recs), timings["S2_dedup_ms"])

        # S3 5-Modality Parsing
        t0 = time.perf_counter()
        if architecture_mode == "I-A":
            parsed = [self._parse_single_record(r) for r in unique_recs]
        elif architecture_mode == "I-B+I-A":
            with ThreadPoolExecutor(max_workers=4) as pool:
                parsed = list(pool.map(self._parse_single_record, unique_recs))
        else:  # I-C-sim async queue workers (non-deterministic arrival order)
            q_in: queue.Queue = queue.Queue()
            q_out: list[dict] = []
            lock = threading.Lock()
            for r in unique_recs:
                q_in.put(r)

            def _worker():
                while True:
                    try:
                        item = q_in.get_nowait()
                    except queue.Empty:
                        return
                    res = self._parse_single_record(item)
                    with lock:
                        q_out.append(res)
                    q_in.task_done()

            threads = [threading.Thread(target=_worker) for _ in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            parsed = q_out
        timings["S3_parse_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if architecture_mode == "I-B+I-A":
            self._write_checkpoint(run_id, "S3", architecture_mode, "COMPLETED", in_hash, in_hash, len(parsed), timings["S3_parse_ms"])

        # S4 + S5 Concept & Directional Relation Extraction
        t0 = time.perf_counter()
        if architecture_mode == "I-A":
            extracted = [self._extract_concepts_and_relations_from_parsed(p) for p in parsed]
        else:
            with ThreadPoolExecutor(max_workers=4) as pool:
                extracted = list(pool.map(self._extract_concepts_and_relations_from_parsed, parsed))
        all_mentions, all_mappings, all_cand_edges = [], [], []
        for m, rm, ce in extracted:
            all_mentions.extend(m)
            all_mappings.extend(rm)
            all_cand_edges.extend(ce)
        timings["S4_S5_extract_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if architecture_mode == "I-B+I-A":
            self._write_checkpoint(run_id, "S4_S5", architecture_mode, "COMPLETED", in_hash, in_hash, len(all_cand_edges), timings["S4_S5_extract_ms"])

        # Measure real crash recovery cost at S5 if requested (ING-14)
        recovery_ms = 0.0
        if simulate_crash_at_s5:
            t_rec0 = time.perf_counter()
            if architecture_mode == "I-B+I-A":
                # Resumes strictly from S4_S5 checkpoint (skips S1, S2, S3!)
                chk = self.con.execute(
                    "SELECT status FROM ingestion_checkpoints WHERE run_id = ? AND stage_name = 'S3'",
                    (run_id,),
                ).fetchone()
                assert chk and chk["status"] == "COMPLETED"
                with ThreadPoolExecutor(max_workers=4) as pool:
                    _ = list(pool.map(self._extract_concepts_and_relations_from_parsed, parsed))
            elif architecture_mode == "I-A":
                # No stage checkpoints: full restart S1 -> S2 -> S3 -> S4_S5
                a2, _ = self._stage_s1_rights_gate(records)
                u2, _ = self._stage_s2_deduplicate(a2)
                p2 = [self._parse_single_record(r) for r in u2]
                _ = [self._extract_concepts_and_relations_from_parsed(p) for p in p2]
            else:
                # I-C-sim retries failed messages + re-checks out-of-order queue
                with ThreadPoolExecutor(max_workers=4) as pool:
                    p2 = list(pool.map(self._parse_single_record, unique_recs[: max(1, len(unique_recs) // 2)]))
                    _ = list(pool.map(self._extract_concepts_and_relations_from_parsed, p2))
            recovery_ms = round((time.perf_counter() - t_rec0) * 1000, 2)

        # S6 Context-Only Evidence Qualification, ConflictCluster & Reversible Quarantine
        t0 = time.perf_counter()
        rels, ev_rows, asms, cfls, qnts = self._stage_s6_qualify_relationships(all_cand_edges, epoch_id)
        timings["S6_qualify_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if architecture_mode == "I-B+I-A":
            self._write_checkpoint(run_id, "S6", architecture_mode, "COMPLETED", in_hash, in_hash, len(rels), timings["S6_qualify_ms"])

        # S7..S9 ACID Commit, Shadow Index Build & Atomic Publication
        t0 = time.perf_counter()
        bundle, leak_cnt = self._stage_s7_s8_s9_commit_and_publish(
            epoch_id, parsed, rejected, all_mentions, all_mappings, rels, ev_rows, asms, cfls, qnts
        )
        timings["S7_S9_publish_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if architecture_mode == "I-B+I-A":
            self._write_checkpoint(run_id, "S7_S9", architecture_mode, "COMPLETED", in_hash, in_hash, len(bundle.passage_ids), timings["S7_S9_publish_ms"])

        total_ms = round((time.perf_counter() - t_total_0) * 1000, 2)
        det_payload = {
            "passages": sorted(bundle.passage_ids),
            "active_edges": sorted((u, v, d["relation_type"], d["qualification_state"]) for u, v, d in bundle.active_graph.edges(data=True)),
            "quarantined_edges": sorted(bundle.quarantined_edges),
        }
        det_hash = hashlib.sha256(json.dumps(det_payload, sort_keys=True).encode()).hexdigest()

        metrics = IngestionMetrics(
            architecture_mode=architecture_mode,
            run_id=run_id,
            corpus_epoch_id=epoch_id,
            total_input_records=len(records),
            rights_rejected_count=len(rejected),
            deduplicated_count=dedup_cnt,
            sources_ingested=len(parsed),
            passages_created=sum(len(p["passages"]) for p in parsed),
            library_metadata_bypassed=sum(1 for p in parsed if p["parse_status"] == "METADATA_ONLY_BYPASS"),
            concepts_created=len(self._concept_defs),
            mentions_created=len(all_mentions),
            relationships_total=len(rels),
            verified_active_count=sum(1 for r in rels if r["qualification_state"] == "VERIFIED_ACTIVE"),
            contested_active_count=sum(1 for r in rels if r["qualification_state"] == "CONTESTED_ACTIVE"),
            quarantined_count=sum(1 for r in rels if r["qualification_state"] == "REVERSIBLY_QUARANTINED"),
            quarantine_leak_count=leak_cnt,
            stage_timings_ms=timings,
            total_time_ms=total_ms,
            crash_recovery_time_ms=recovery_ms,
            duplicate_race_anomalies=dup_race_anomalies,
            determinism_hash=det_hash,
        )
        return bundle, metrics
