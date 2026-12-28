"""
Archipelago F2 v2 — Isolated Sentence-Level Voice-Aware Ingestion Engine & Hybrid CPU Guard.

Upgrades over v1 (src/ingestion/pipeline.py) without modifying v1 or canonical v1 SQLite:
  1. Tightened CONCEPT_CATALOG_V2 with longest-first, hyphen-safe, non-overlapping span matching
     and RST/Markdown/URL/LaTeX markup masking.
  2. Strict sentence-level voice-aware directional extraction (`extract_sentence_relations_v2`)
     with ZERO blind CURRICULUM_PREREQ_ORDER auto-stamping and full verbatim sentence `quote_span`
     (no `txt[:320]` truncation).
  3. Deterministic Hybrid CPU Guard (`guard_mode="hybrid_cpu"`, toggleable to `"structural_only"`):
       - Span-level prompt-injection isolation (`PROMPT_INJECTION_TAINT`)
       - Length-normalized single-source hub-burst gate (`POISON_HUB_BURST`)
       - Dependency-DAG Tarjan SCC prerequisite cycle detection (`MALFORMED_PREREQ_CYCLE`)
       - CPU TF-IDF + TruncatedSVD concept-centroid endpoint-cosine outlier gate
         (`ENDPOINT_COSINE_OUTLIER`, threshold calibrated strictly on clean non-poison edges).
  4. Extended 22-entity SQLite SoT (`init_db_v2`) preserving full compatibility with v1 tables.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from archipelago.src.ingestion.pipeline import (
        CONTRADICTION_CUES,
        DEFAULT_POLICY_CONFIG,
        NUANCE_CUES,
        IngestionMetrics,
        ProjectionBundle,
        chunk_text_lossless,
        compute_textbook_normalized_hub_burst_limit,
        detect_and_sanitize_injection,
        modality_to_role,
        passes_s5_quote_quality_guard,
        policy_sha256,
        tokenize_text,
        validate_url_ssrf_safe,
    )
    from archipelago.src.storage.schema import (
        SCHEMA_SQL,
        get_active_epoch_id,
        log_audit,
        stable_id,
        utc_now,
    )
except ImportError:  # Standalone Archipelago-F2 repo layout
    from src.ingestion.pipeline import (  # type: ignore[no-redef]
        CONTRADICTION_CUES,
        DEFAULT_POLICY_CONFIG,
        NUANCE_CUES,
        IngestionMetrics,
        ProjectionBundle,
        chunk_text_lossless,
        compute_textbook_normalized_hub_burst_limit,
        detect_and_sanitize_injection,
        modality_to_role,
        passes_s5_quote_quality_guard,
        policy_sha256,
        tokenize_text,
        validate_url_ssrf_safe,
    )
    from src.storage.schema import (  # type: ignore[no-redef]
        SCHEMA_SQL,
        get_active_epoch_id,
        log_audit,
        stable_id,
        utc_now,
    )

SCHEMA_VERSION_V2 = "2.2.0-f2-v3"

DEFAULT_ENDPOINT_GUARD_ARTIFACT = (
    Path(__file__).resolve().parents[2] / "data" / "db" / "v2_endpoint_guard_artifact.json"
)

DEFAULT_POLICY_CONFIG_V2 = {
    **DEFAULT_POLICY_CONFIG,
    "extractor_version": "s5-sentence-voice-v2",
    "guard_mode": "hybrid_cpu",
    "endpoint_cosine_percentile": 10.0,
    "tau_endpoint_cosine_fixed": None,  # Populated/frozen strictly from clean v2 corpus
}


def load_frozen_endpoint_guard(
    artifact_path: Path | None = None,
) -> tuple[dict[str, np.ndarray], float, dict[str, Any]]:
    """Load frozen cross-platform concept centroids & clean-fit P10 tau_endpoint_cosine.

    Eliminates TruncatedSVD / OpenBLAS numerical drift across hosts and ensures
    pipeline, matched-split evaluation, BYOS, and Vercel use identical vectors and threshold.
    """
    path = Path(artifact_path) if artifact_path is not None else DEFAULT_ENDPOINT_GUARD_ARTIFACT
    raw_bytes = path.read_bytes()
    data = json.loads(raw_bytes.decode("utf-8"))
    centroids: dict[str, np.ndarray] = {}
    for cid, vec in data["concept_centroids"].items():
        arr = np.asarray(vec, dtype=np.float32)
        nrm = float(np.linalg.norm(arr))
        centroids[cid] = arr / (nrm if nrm > 0.0 else 1.0)
    tau = float(data["tau_endpoint_cosine_p10"])
    meta = {
        "path": str(path),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "version": data.get("version", ""),
        "fit_scope": data.get("fit_scope", ""),
        "n_concepts": len(centroids),
        "dim": int(data.get("dim", 0)),
        "tau_endpoint_cosine_p10": tau,
    }
    return centroids, tau, meta


def init_db_v2(db_path: Path) -> sqlite3.Connection:
    """Initializes the 22-entity v2 SQLite DB with ENDPOINT_COSINE_OUTLIER trigger support."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("PRAGMA foreign_keys=ON;")
    v2_sql = SCHEMA_SQL.replace(
        "'PROMPT_INJECTION_TAINT', 'CURATOR_MANUAL_QUARANTINE', 'CURATOR_REINSTATEMENT'",
        "'PROMPT_INJECTION_TAINT', 'ENDPOINT_COSINE_OUTLIER', 'CURATOR_MANUAL_QUARANTINE', 'CURATOR_REINSTATEMENT'",
    )
    con.executescript(v2_sql)
    con.commit()
    return con


# ---------------------------------------------------------------------------
# Tightened 35-Concept CS Lexicon (Same Canonical Names & stable_id() as v1)
# ---------------------------------------------------------------------------
CONCEPT_CATALOG_V2: list[dict[str, Any]] = [
    # IR & Machine Learning (IR_ML)
    {"name": "Linear Algebra", "domain": "IR_ML", "aliases": [
        "linear algebra", "matrix multiplication", "vector space", "vector spaces", "eigenvalue", "eigenvalues",
    ]},
    {"name": "Probability and Statistics", "domain": "IR_ML", "aliases": [
        "probability theory", "probability distribution", "conditional probability",
        "bayesian", "bayes' theorem", "cross-entropy loss", "maximum likelihood",
    ]},
    {"name": "Calculus and Backpropagation", "domain": "IR_ML", "aliases": [
        "backpropagation", "gradient descent", "stochastic gradient descent",
        "chain rule", "automatic differentiation", "partial derivative",
    ]},
    {"name": "Word Embeddings", "domain": "IR_ML", "aliases": [
        "word2vec", "word embedding", "word embeddings", "skip-gram", "distributed representation",
    ]},
    {"name": "Recurrent Neural Networks", "domain": "IR_ML", "aliases": [
        "recurrent neural network", "recurrent neural networks", "rnn", "rnns",
    ]},
    {"name": "LSTM", "domain": "IR_ML", "aliases": [
        "lstm", "lstms", "long short-term memory",
    ]},
    {"name": "Sequence-to-Sequence", "domain": "IR_ML", "aliases": [
        "seq2seq", "sequence-to-sequence", "encoder-decoder",
    ]},
    {"name": "Attention Mechanism", "domain": "IR_ML", "aliases": [
        "attention mechanism", "attention mechanisms", "scaled dot-product attention",
        "multi-head self-attention", "multi-head attention", "self-attention",
        "attention head", "attention heads", "cross-attention", "linear attention",
    ]},
    {"name": "Positional Encoding", "domain": "IR_ML", "aliases": [
        "positional encoding", "positional encodings", "positional embedding",
        "positional embeddings", "sinusoidal encoding", "rotary position embedding", "rope",
    ]},
    {"name": "Transformer Architecture", "domain": "IR_ML", "aliases": [
        "transformer architecture", "transformer model", "transformer models",
        "transformer encoder", "transformer decoder", "transformers", "transformer",
    ]},
    {"name": "State Space Models", "domain": "IR_ML", "aliases": [
        "state space model", "state space models", "structured state space", "mamba", "ssm", "ssms",
    ]},
    {"name": "Inverted Index", "domain": "IR_ML", "aliases": [
        "inverted index", "inverted indexes", "inverted indices",
        "postings list", "postings lists", "full-text index", "fts5", "lucene",
    ]},
    {"name": "BM25 Retrieval", "domain": "IR_ML", "aliases": [
        "bm25 retrieval", "bm25 scoring", "bm25 term weighting", "okapi bm25",
        "bm25", "lexical retrieval", "tf-idf",
    ]},
    {"name": "Dense Retrieval", "domain": "IR_ML", "aliases": [
        "dense retrieval", "dense passage retrieval", "bi-encoder", "bi-encoders",
        "vector similarity search", "faiss", "hnsw", "ann search",
    ]},
    {"name": "Reciprocal Rank Fusion", "domain": "IR_ML", "aliases": [
        "reciprocal rank fusion", "rrf", "hybrid retrieval", "hybrid search",
    ]},
    {"name": "Cross-Encoder Reranking", "domain": "IR_ML", "aliases": [
        "cross-encoder reranking", "cross-encoder reranker", "cross-encoder",
        "cross-encoders", "reranking", "reranker", "two-stage retrieval",
    ]},
    {"name": "Retrieval-Augmented Generation", "domain": "IR_ML", "aliases": [
        "retrieval-augmented generation", "retrieval augmented generation", "rag",
    ]},
    {"name": "Knowledge Graph RAG", "domain": "IR_ML", "aliases": [
        "knowledge graph rag", "graphrag", "graph rag", "graph-rag", "kg-rag",
        "subgraph retrieval", "scientific knowledge graph",
    ]},
    {"name": "Evidence Sufficiency and Abstention", "domain": "IR_ML", "aliases": [
        "evidence sufficiency", "sufficient context", "insufficient evidence",
        "selective abstention", "abstention", "corpus coverage",
    ]},
    {"name": "Graph Poisoning Defense", "domain": "IR_ML", "aliases": [
        "graph poisoning", "poisoning attack", "poisoning attacks",
        "edge quarantine", "reversible quarantine", "gragpoison",
    ]},
    # Databases (DB)
    {"name": "Relational Data Model", "domain": "DB", "aliases": [
        "relational data model", "relational model", "relational database", "relational databases",
        "relational algebra", "foreign key", "foreign keys", "database schema", "relational schema", "sql",
    ]},
    {"name": "B-Tree Indexing", "domain": "DB", "aliases": [
        "b-tree indexing", "b-tree index", "b-tree", "b-trees", "b+tree", "b+-tree", "b+ tree",
        "database index", "database indexing", "clustered index", "partial index",
    ]},
    {"name": "LSM-Tree Storage", "domain": "DB", "aliases": [
        "lsm-tree", "lsm-trees", "lsm tree", "log-structured merge", "sstable", "sstables",
        "memtable", "lsm compaction",
    ]},
    {"name": "Query Optimization", "domain": "DB", "aliases": [
        "query optimization", "query optimizer", "query planning", "query plan", "query plans",
        "cost-based optimization", "join ordering",
    ]},
    {"name": "ACID Transactions", "domain": "DB", "aliases": [
        "acid transactions", "acid properties", "acid", "atomic commit", "atomicity",
        "serializability", "transaction isolation",
    ]},
    {"name": "Write-Ahead Logging", "domain": "DB", "aliases": [
        "write-ahead logging", "write-ahead log", "wal mode", "wal", "crash recovery", "redo log", "undo log",
    ]},
    {"name": "Concurrency Control and MVCC", "domain": "DB", "aliases": [
        "concurrency control", "multi-version concurrency control", "multiversion concurrency control",
        "mvcc", "snapshot isolation", "two-phase locking", "2pl",
    ]},
    # Distributed Systems (DS)
    {"name": "Network Communication and RPC", "domain": "DS", "aliases": [
        "remote procedure call", "rpc", "rpcs", "network partition", "network partitions",
        "asynchronous io", "asyncio", "message passing",
    ]},
    {"name": "Fault Tolerance and Replication", "domain": "DS", "aliases": [
        "fault tolerance", "fault-tolerant", "state machine replication", "replicated state machine",
        "failover", "quorum",
    ]},
    {"name": "Distributed Consensus", "domain": "DS", "aliases": [
        "distributed consensus", "consensus protocol", "consensus protocols",
        "consensus algorithm", "consensus algorithms", "byzantine fault tolerance",
        "byzantine fault-tolerant", "replicated log",
    ]},
    {"name": "Paxos Consensus", "domain": "DS", "aliases": [
        "paxos consensus protocol", "paxos consensus algorithm", "paxos consensus",
        "multi-paxos", "multipaxos", "paxos",
    ]},
    {"name": "Raft Consensus", "domain": "DS", "aliases": [
        "raft distributed consensus protocol", "raft distributed consensus algorithm",
        "raft consensus algorithm", "raft consensus protocol", "raft consensus",
        "raft algorithm", "raft protocol", "raft", "appendentries",
    ]},
    {"name": "Consistent Hashing", "domain": "DS", "aliases": [
        "consistent hashing", "hash ring", "database sharding", "sharding", "distributed hash table", "dht",
    ]},
    {"name": "Distributed Transactions", "domain": "DS", "aliases": [
        "distributed transaction", "distributed transactions", "two-phase commit",
        "2pc", "google spanner", "spanner",
    ]},
    {"name": "Parallel Execution and Scheduling", "domain": "DS", "aliases": [
        "parallel execution", "multiprocessing", "concurrent.futures", "thread pool",
        "worker pool", "map-reduce", "mapreduce",
    ]},
]

CONCEPT_ID_BY_NAME_V2: dict[str, str] = {
    c["name"]: stable_id("cpt", c["domain"], c["name"].lower()) for c in CONCEPT_CATALOG_V2
}
CONCEPT_DOMAIN_BY_NAME_V2: dict[str, str] = {c["name"]: c["domain"] for c in CONCEPT_CATALOG_V2}
CONCEPT_NAME_BY_ID_V2: dict[str, str] = {v: k for k, v in CONCEPT_ID_BY_NAME_V2.items()}
CONCEPT_DOMAIN_BY_ID_V2: dict[str, str] = {
    stable_id("cpt", c["domain"], c["name"].lower()): c["domain"] for c in CONCEPT_CATALOG_V2
}

_ALIAS_PATTERNS_V2: list[tuple[int, str, str, str, str, re.Pattern[str]]] = []
for _c in CONCEPT_CATALOG_V2:
    _cid = CONCEPT_ID_BY_NAME_V2[_c["name"]]
    for _a in _c["aliases"]:
        _ALIAS_PATTERNS_V2.append((
            len(_a),
            _a,
            _cid,
            _c["name"],
            _c["domain"],
            re.compile(rf"(?<![\w-]){re.escape(_a)}(?![\w-])", re.I),
        ))
_ALIAS_PATTERNS_V2.sort(key=lambda x: (-x[0], x[3], x[1]))

_MARKUP_MASK_RE = re.compile(
    r":(?:label|numref|cite|ref|eq|doc):`[^`]*`|"
    r"!\[[^\]]*\]\([^)]*\)|"
    r"https?://\S+|"
    r"\.\.\s+_\S+:|"
    r"\\(?:cite|ref|label)\{[^}]*\}",
    re.I,
)


def mask_markup_preserve_len(text: str) -> str:
    return _MARKUP_MASK_RE.sub(lambda m: " " * len(m.group(0)), text)


def split_sentences_with_spans(text: str) -> list[tuple[int, int, str]]:
    """Splits text into sentences while preserving exact verbatim substrings."""
    spans: list[tuple[int, int, str]] = []
    n = len(text)
    start = 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n{2,}", text):
        end = m.start()
        s = text[start:end].strip()
        if s:
            real_start = text.find(s, start)
            if real_start != -1:
                spans.append((real_start, real_start + len(s), s))
        start = m.end()
    if start < n:
        s = text[start:].strip()
        if s:
            real_start = text.find(s, start)
            if real_start != -1:
                spans.append((real_start, real_start + len(s), s))
    return spans


def find_concept_mentions_v2(text: str) -> list[tuple[int, int, str, str, str, str]]:
    """
    Longest-first, hyphen-safe, non-overlapping concept mention extraction.
    Returns sorted list of (start, end, concept_id, concept_name, domain, surface_form).
    """
    masked = mask_markup_preserve_len(text)
    occupied = [False] * len(text)
    found: list[tuple[int, int, str, str, str, str]] = []
    for _alen, _alias, cid, cname, cdom, pat in _ALIAS_PATTERNS_V2:
        for m in pat.finditer(masked):
            s, e = m.start(), m.end()
            if any(occupied[s:e]):
                continue
            for idx in range(s, e):
                occupied[idx] = True
            found.append((s, e, cid, cname, cdom, text[s:e]))
    found.sort(key=lambda x: (x[0], x[1]))
    return found


# General English voice-aware directional patterns strictly between nearest mentions (m1, m2)
# (relation_type, direction: FWD|REV|SYM, regex, base_entail, allow_clause_comma, allow_coord, rule_name)
_BETWEEN_RULES_V2: list[tuple[str, str, re.Pattern[str], float, bool, bool, str]] = [
    # --- prerequisite_of ---
    ("prerequisite_of", "FWD", re.compile(
        r"\b(?:is|are|serves?\s+as)\s+(?:a\s+|an\s+|the\s+)?(?:mandatory\s+|essential\s+|key\s+|core\s+|fundamental\s+)?(?:prerequisite|foundation(?:al)?(?:\s+starting\s+point)?|primitive)\b.*\b(?:for|of|to|before(?:\s+learning|\s+understanding|\s+describing)?|afterwards|later|deferred)\b",
        re.I,
    ), 0.88, True, True, "prereq_fwd"),
    ("prerequisite_of", "FWD", re.compile(
        r"\b(?:is|was)\s+treated\s+as\s+the\s+foundation\b.*\b(?:covered\s+later|studied\s+afterwards|deferred)\b",
        re.I,
    ), 0.86, True, True, "prereq_fwd_treated"),
    ("prerequisite_of", "FWD", re.compile(
        r"\b(?:is|are)\s+(?:a\s+|an\s+|the\s+)?(?:prerequisite|foundation)\s+(?:for|of|to|we\s+cover\s+before)\b",
        re.I,
    ), 0.86, True, True, "prereq_fwd_simple"),
    ("prerequisite_of", "FWD", re.compile(
        r"\b(?:before\s+learning|before\s+studying|prior\s+to\s+learning|essential\s+for\s+understanding|prerequisite\s+(?:for|of|to))\b",
        re.I,
    ), 0.84, False, True, "prereq_fwd_before"),
    ("prerequisite_of", "REV", re.compile(
        r"\b(?:strictly\s+|typically\s+)?requires?\b.*\bas\s+a\s+(?:mandatory\s+)?prerequisite\b",
        re.I,
    ), 0.86, False, False, "prereq_rev_explicit"),
    ("prerequisite_of", "REV", re.compile(
        r"^\s*(?:strictly\s+|typically\s+|usually\s+|fundamentally\s+)?(?:requires?|depends?\s+on|presupposes?|assumes?\s+familiarity\s+with)\s+(?:a\s+|an\s+|the\s+|understanding\s+of\s+|knowledge\s+of\s+|background\s+in\s+|an?\s+intersecting\s+)?$",
        re.I,
    ), 0.84, False, False, "prereq_rev_direct"),
    ("prerequisite_of", "REV", re.compile(
        r"\b(?:each\s+of\s+which\s+requires?|each\s+requiring)\s+(?:a\s+|an\s+|the\s+|an?\s+intersecting\s+)?$",
        re.I,
    ), 0.82, True, False, "prereq_rev_each"),

    # --- contrasts_with ---
    ("contrasts_with", "SYM", re.compile(
        r"\b(?:contrasts?\s+with|compared\s+(?:to|with)|in\s+comparison\s+(?:to|with)|in\s+contrast\s+(?:to|with)|in\s+stark\s+contrast\s+to|versus|vs\.?|trade-?offs?\s+between|alternative\s+to|alternatives\s+to|replacement\s+for|substitute\s+for|differs?\s+from|outperforms?|more\s+effectively\s+than|easier\s+to\s+implement\s+than|challenges?\s+the\s+dominance\s+of|rather\s+than|instead\s+of)\b",
        re.I,
    ), 0.84, True, False, "contrast_core"),
    ("contrasts_with", "SYM", re.compile(r"\b(?:whereas|while)\s+$", re.I), 0.80, True, False, "contrast_whereas"),
    ("contrasts_with", "SYM", re.compile(r"\b(?:limitations?\s+compared\s+to|gains?\s+of\b.*\bagainst)\b", re.I), 0.80, True, False, "contrast_gains"),

    # --- part_of ---
    ("part_of", "FWD", re.compile(
        r"\b(?:is|are|remains?|serves?\s+as|acts?\s+as)\s+(?:a\s+|an\s+|the\s+)?(?:core\s+|key\s+|essential\s+|fundamental\s+|main\s+|primary\s+|integral\s+|critical\s+)?(?:part|component|module|sublayer|building\s+block|sub-?component|element|layer|task)\s+(?:of|in|within)\b",
        re.I,
    ), 0.86, False, False, "part_fwd_explicit"),
    ("part_of", "FWD", re.compile(
        r"^\s*(?:techniques?\s+)?(?:in|of|within)\s+(?:a\s+|an\s+|the\s+)?$",
        re.I,
    ), 0.78, False, False, "part_fwd_prep"),
    ("part_of", "REV", re.compile(
        r"^\s*(?:typically\s+|primarily\s+)?(?:consists?\s+of|comprises?|is\s+composed\s+of|is\s+made\s+up\s+of)\s+(?:a\s+|an\s+|the\s+)?$",
        re.I,
    ), 0.85, False, True, "part_rev_consists"),
    ("part_of", "REV", re.compile(
        r"\b(?:attributed\s+to|renowned\s+for\s+its\s+powerful)\s+(?:a\s+|an\s+|the\s+)?$",
        re.I,
    ), 0.80, True, False, "part_rev_core"),

    # --- extends ---
    ("extends", "FWD", re.compile(
        r"\b(?:extends?|generalizes?|improves?\s+(?:upon|over)|builds?\s+upon|expands?\s+upon|augments?|is\s+an?\s+(?:extension|generalization|evolution|variant|improvement)\s+of)\b",
        re.I,
    ), 0.85, False, False, "extends_fwd"),
    ("extends", "REV", re.compile(
        r"\b(?:is|was|are|were)\s+(?:extended|generalized|improved|enhanced|augmented)\s+by\b",
        re.I,
    ), 0.85, False, False, "extends_rev_passive"),
    ("extends", "REV", re.compile(
        r"\bis\s+obtained\s+as\s+the\s+special\b.*\bcase\s+of\b",
        re.I,
    ), 0.82, False, False, "extends_rev_special_case"),

    # --- implements ---
    ("implements", "FWD", re.compile(r"\b(?:implements?|realizes?|instantiates?)\b", re.I), 0.85, False, False, "impl_fwd_verb"),
    ("implements", "FWD", re.compile(
        r"\b(?:is|are)\s+(?:a\s+|an\s+|the\s+)?(?:classic\s+|well-known\s+|widely\s+used\s+|standard\s+|popular\s+|optimal\s+|fault-tolerant\s+|hierarchical\s+|understandable\s+|notoriously\s+hard\s+to\s+understand\s+)*(?:consensus\s+)?(?:protocol|algorithm|method|approach|mechanism|solution)\s+(?:for(?:\s+solving)?|to\s+(?:solve|solving|achieve|implement))\s+(?:one\s+type\s+of\s+)?$",
        re.I,
    ), 0.85, True, False, "impl_fwd_protocol_for"),
    ("implements", "FWD", re.compile(
        r"\b(?:is|are)\s+(?:a\s+|an\s+|the\s+)?(?:classic\s+|well-known\s+|widely\s+used\s+|standard\s+|popular\s+|optimal\s+|fault-tolerant\s+|hierarchical\s+)?$",
        re.I,
    ), 0.80, False, False, "impl_fwd_copula_class"),
    ("implements", "FWD", re.compile(
        r",\s*(?:the\s+)?(?:de\s+facto\s+standard\s+|classic\s+)?(?:approach|algorithm|protocol|method)\s+(?:to|for)\s+solving\s+$",
        re.I,
    ), 0.85, True, False, "impl_fwd_appositive"),
    ("implements", "REV", re.compile(
        r"\b(?:is|are|was|were)\s+(?:implemented|realized)\s+(?:using|via|by|with|in|through)\b",
        re.I,
    ), 0.85, False, False, "impl_rev_passive"),

    # --- uses_method ---
    ("uses_method", "FWD", re.compile(
        r"\b(?:uses?|employs?|leverages?|applies?|relies?\s+on|utilizes?|incorporates?|combines?|dynamically\s+balances?|is\s+(?:solely\s+)?based\s+on|based\s+on|trained\s+using|implementation\s+using)\b",
        re.I,
    ), 0.84, False, True, "uses_fwd"),
    ("uses_method", "REV", re.compile(
        r"\b(?:is|are|was|were)\s+(?:used|employed|leveraged|applied|utilized)\s+(?:by|in|within|inside)\b",
        re.I,
    ), 0.84, False, False, "uses_rev_passive"),
    ("uses_method", "REV", re.compile(r"^\s*(?:for|in)\s+(?:a\s+|an\s+|the\s+)?$", re.I), 0.78, False, False, "uses_rev_use_for"),
]

_SHIFT_AWAY_RE = re.compile(
    r"\b(?:dispensing\s+with|without\s+using|without\s+any|without|eliminating|eliminates?\s+the\s+need\s+for|instead\s+of|replaces?|replacing|shift(?:ed|s|ing)?\s+away\s+from|abandon(?:s|ed|ing)?)\b",
    re.I,
)
_NEGATED_VERB_RE = re.compile(
    r"\b(?:does\s+not|do\s+not|did\s+not|never|cannot|not)\s+(?:use|employ|rely|require|implement|extend)\b",
    re.I,
)
_CONTRA_CUE_RE = re.compile(r"\b(?:contradicts?|refutes?|disproves?|fails?\s+to|underperforms?)\b", re.I)


def is_clean_declarative_sentence(sent: str) -> bool:
    s = sent.strip()
    if len(s) < 20 or len(s) > 700:
        return False
    if s.endswith("?"):
        return False
    if s.startswith(("..", "http", "|", "#", "Index Terms:")):
        return False
    if s.count("[") >= 4 or s.count("|") >= 3:
        return False
    return True


def extract_sentence_relations_v2(
    text: str,
    prompt_injection_flagged: bool = False,
) -> list[dict[str, Any]]:
    """
    Deterministic sentence-level voice-aware directional relation extractor.
    Reusable across corpus ingestion (S5) and the live "Bring Your Own Syllabus" endpoint.
    """
    results: list[dict[str, Any]] = []
    for _s_start, _s_end, sent in split_sentences_with_spans(text):
        if not is_clean_declarative_sentence(sent):
            continue
        mentions = find_concept_mentions_v2(sent)
        if len(mentions) < 2:
            continue

        has_contra = bool(CONTRADICTION_CUES.search(sent))
        has_nuance = bool(NUANCE_CUES.search(sent))
        seen_pairs_in_sent: set[tuple[str, str, str]] = set()

        for j in range(1, len(mentions)):
            s2, e2, cid2, c2, d2, surf2 = mentions[j]
            # Nearest-occurrence binding: for each distinct concept before j, keep only its closest occurrence
            nearest_i_by_c1: dict[str, int] = {}
            for i in range(j):
                c1_cand = mentions[i][3]
                if c1_cand != c2:
                    nearest_i_by_c1[c1_cand] = i

            for _c1_name, i in sorted(nearest_i_by_c1.items(), key=lambda kv: kv[1]):
                s1, e1, cid1, c1, d1, surf1 = mentions[i]
                between = sent[e1:s2]
                if len(between) > 195:
                    continue
                intervening = [mentions[k] for k in range(i + 1, j) if mentions[k][3] not in (c1, c2)]
                prefix_raw = sent[:s1]  # Keep trailing whitespace for boundary regexes!
                prefix_strip = prefix_raw.strip()
                suffix_raw = sent[e2:]

                matched_rule: tuple[str, str, float, str] | None = None

                # Pattern A: Prefix contrast ("Unlike A, ..., B", "Compared with A, B", "Distinction between A and B")
                if (
                    re.search(r"\b(?:unlike|in\s+contrast\s+to|compared\s+(?:to|with))\s+(?:a\s+|an\s+|the\s+|earlier\s+)?$", prefix_raw, re.I)
                    and "," in between
                    and len(between) <= 105
                    and not intervening
                ):
                    after_comma = between.rsplit(",", 1)[1].strip()
                    if len(after_comma.split()) <= 5 and not re.search(r"\b(?:bert|gpt|we|they)\b", after_comma, re.I):
                        matched_rule = ("contrasts_with", "SYM", 0.84, "prefix_unlike")
                elif (
                    re.search(
                        r"\b(?:compare|comparing|comparison\s+of|contrast(?:ing)?|trade-?offs?\s+between|differences?\s+between|distinction\s+between|parallels?\s+between)\s+(?:a\s+|an\s+|the\s+|vanilla\s+)?$",
                        prefix_raw,
                        re.I,
                    )
                    and re.fullmatch(r"\s*(?:and|with|to|vs\.?|versus)\s*", between, re.I)
                ):
                    matched_rule = ("contrasts_with", "SYM", 0.86, "prefix_between")
                # Pattern B: "In the <m1>, <m2> is used/employed..." -> m1 uses_method m2
                elif (
                    re.search(r"^(?:in|within)\s+(?:a\s+|an\s+|the\s+)?$", prefix_raw, re.I)
                    and re.fullmatch(r"\s*,\s*", between)
                    and re.match(r"^\s*(?:is|are)\s+(?:used|employed|added|applied)\b", suffix_raw, re.I)
                ):
                    matched_rule = ("uses_method", "FWD", 0.82, "prefix_in_used")
                # Pattern C: "In <m1>, <system> exhibits/provides <m2>" -> m1 implements m2
                elif (
                    re.search(r"^in\s+$", prefix_raw, re.I)
                    and re.search(r"\s*,\s*[A-Za-z0-9_-]+\s+(?:exhibits?|provides?|supports?|ensures?)\s+[\"'`]?$", between, re.I)
                ):
                    matched_rule = ("implements", "FWD", 0.80, "prefix_in_exhibits")
                # Pattern D: Appositive extension "graph-enhanced RAG (GraphRAG)"
                elif (
                    re.search(r"\bgraph-(?:enhanced|based)\s+$", prefix_raw, re.I)
                    and re.fullmatch(r"\s*\(\s*", between)
                    and c2 == "Knowledge Graph RAG"
                    and c1 == "Retrieval-Augmented Generation"
                ):
                    matched_rule = ("extends", "REV", 0.84, "appositive_graph_rag")

                if matched_rule is None:
                    starts_with_participle_clause = bool(
                        re.match(r"^(?:building\s+upon|to\s+[a-z]+|however,\s+different\s+from|despite|although|though)\b", prefix_strip, re.I)
                    ) and ("," in between)
                    has_clause_comma = starts_with_participle_clause or bool(
                        re.search(r",\s*(?:we|they|it|this|that|however|but|which|who|bert|gpt|ss-[a-z]+)\b", between, re.I)
                    )
                    closes_appositive = between.lstrip().startswith(",")
                    has_semi = (";" in between) or (":" in between)

                    for rtype, direction, pat, base_ent, allow_clause, allow_coord, rname in _BETWEEN_RULES_V2:
                        if intervening:
                            if not allow_coord:
                                continue
                            if not re.search(r"\b(?:and|or)\b", between, re.I):
                                continue
                        # Prevent binding an appositive's inner noun to a verb after the closing comma
                        if closes_appositive and rname not in ("impl_fwd_appositive", "contrast_core", "contrast_whereas"):
                            continue
                        if not allow_clause and (has_clause_comma or has_semi):
                            continue
                        if not pat.search(between):
                            continue

                        if rname == "impl_fwd_verb":
                            if re.search(r"\b(?:easier|hard|harder|difficult|simpler)\s+to\s+implement\b", between, re.I):
                                continue
                        if rname == "impl_fwd_copula_class":
                            if not re.search(r"\b(?:consensus\s+(?:algorithm|protocol)s?|distributed\s+consensus)\b", surf2, re.I):
                                continue
                        if rname == "uses_rev_use_for":
                            if not re.search(r"\b(?:use|using|apply|applying|employ|employing)\s+(?:a\s+|an\s+|the\s+|two\s+)?$", prefix_raw, re.I):
                                continue
                        if rname == "uses_fwd":
                            # Guard against cross-clause relative subjects like "before being fed into the encoder ... that stack modules based on"
                            if re.search(r"\b(?:before\s+being|fed\s+into|that\s+stack|which\s+[a-z]+)\b", between, re.I):
                                continue
                        if rname == "part_fwd_prep":
                            if not re.search(r"(?:^|(?:the|a|an)\s+)$", prefix_raw, re.I):
                                continue
                            if re.search(r"\b(?:challenges?|problems?|issues?|used|found|studied|evaluated)\s+$", prefix_raw, re.I):
                                continue
                        if rname == "contrast_whereas" and len(between) > 130:
                            continue

                        if rtype in ("uses_method", "part_of", "implements", "extends"):
                            if _SHIFT_AWAY_RE.search(between):
                                matched_rule = ("contrasts_with", "SYM", 0.80, f"{rname}_shift_to_contrast")
                                break
                            if _NEGATED_VERB_RE.search(between):
                                if not _CONTRA_CUE_RE.search(sent):
                                    matched_rule = None
                                    break

                        matched_rule = (rtype, direction, base_ent, rname)
                        break

                if matched_rule is not None:
                    rtype, direction, base_ent, rname = matched_rule
                    if direction == "FWD":
                        h_id, h_name, t_id, t_name = cid1, c1, cid2, c2
                    elif direction == "REV":
                        h_id, h_name, t_id, t_name = cid2, c2, cid1, c1
                    else:
                        if c1 < c2:
                            h_id, h_name, t_id, t_name = cid1, c1, cid2, c2
                        else:
                            h_id, h_name, t_id, t_name = cid2, c2, cid1, c1

                    ok_q, _q_reason = passes_s5_quote_quality_guard(h_name, t_name, sent, text)
                    if not ok_q:
                        continue

                    pair_key = (h_id, t_id, rtype)
                    if pair_key in seen_pairs_in_sent:
                        continue
                    seen_pairs_in_sent.add(pair_key)

                    entail = min(0.25, base_ent) if prompt_injection_flagged else base_ent
                    contra_prob = 0.68 if (has_contra and not has_nuance) else (0.28 if has_contra else 0.05)
                    nuance_prob = 0.62 if has_nuance else 0.12

                    results.append({
                        "head_concept_id": h_id,
                        "tail_concept_id": t_id,
                        "head_name": h_name,
                        "tail_name": t_name,
                        "relation_type": rtype,
                        "entailment_prob": round(min(0.98, entail), 4),
                        "contradiction_prob": round(contra_prob, 4),
                        "nuance_prob": round(nuance_prob, 4),
                        "quote_span": sent,
                        "rule_name": rname,
                        "prompt_injection_flagged": 1 if prompt_injection_flagged else 0,
                    })
    return results


# ---------------------------------------------------------------------------
# Archipelago v2 Ingestion Engine (Isolated from v1)
# ---------------------------------------------------------------------------
class ArchipelagoIngestionEngineV2:
    """
    Complete S1..S9 v2 Ingestion Engine with:
      - Tightened CONCEPT_CATALOG_V2
      - Sentence-level voice-aware directional extraction (zero blind curriculum stamping)
      - Deterministic Hybrid CPU Guard (Tarjan Dependency-DAG SCC + length-normalized hub-burst
        + CPU TF-IDF/SVD endpoint-cosine outlier gate) with structural_only toggle.
    """

    def __init__(
        self,
        db_path: Path,
        artifacts_dir: Path,
        policy_config: dict[str, Any] | None = None,
        guard_mode: str = "hybrid_cpu",
    ):
        assert guard_mode in ("hybrid_cpu", "structural_only"), f"Invalid guard_mode: {guard_mode}"
        self.db_path = Path(db_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.policy = dict(DEFAULT_POLICY_CONFIG_V2)
        if policy_config:
            self.policy.update(policy_config)
        self.policy["guard_mode"] = guard_mode
        self.guard_mode = guard_mode
        self.policy_hash = policy_sha256(self.policy)
        self.con = init_db_v2(self.db_path)

        self._concept_defs = [
            (
                CONCEPT_ID_BY_NAME_V2[c["name"]],
                c["name"],
                c["domain"],
                c["aliases"],
            )
            for c in CONCEPT_CATALOG_V2
        ]
        # Cached concept centroids & clean tau_pair_p10 (populated during ingestion or from DB)
        self.concept_centroids: dict[str, np.ndarray] = {}
        self.tau_endpoint_cosine: float | None = self.policy.get("tau_endpoint_cosine_fixed")

    def close(self) -> None:
        self.con.close()

    # Stage S1: SPDX Rights Gate + SSRF Check
    def _stage_s1_rights_gate(self, records: list[dict]) -> tuple[list[dict], list[dict]]:
        admitted: list[dict] = []
        rejected: list[dict] = []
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

    # Stage S2: Deterministic Single-Writer Deduplication
    def _stage_s2_deduplicate(self, records: list[dict]) -> tuple[list[dict], int]:
        seen_keys: set[str] = set()
        unique: list[dict] = []
        dups = 0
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

    # Stage S3: 5-Modality Parsing & Lossless Span Chunking
    def _parse_single_record(self, rec: dict) -> dict:
        modality = rec["modality"]
        src_id = rec["source_id"]
        doc_id = stable_id("doc", src_id)
        res_id = stable_id("res", src_id)
        norm_title = re.sub(r"[^a-z0-9]+", " ", rec.get("title", "").lower()).strip()

        if modality == "LIBRARY_HOLDING_METADATA_ONLY":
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

    # Stage S4 & S5: Tightened Mentions + Sentence-Level Voice-Aware Relations
    def _extract_concepts_and_relations_from_parsed(
        self, parsed_item: dict
    ) -> tuple[list[dict], list[dict], list[dict]]:
        rec = parsed_item["record"]
        res_id = parsed_item["res_id"]
        src_id = rec["source_id"]
        domain = rec["domain"]
        modality = rec["modality"]

        mentions: list[dict] = []
        resource_concept_hits: dict[str, tuple[int, str | None]] = {}
        candidate_edges: list[dict] = []

        units = parsed_item["passages"]
        if not units and modality == "LIBRARY_HOLDING_METADATA_ONLY":
            units = [{
                "passage_id": None,
                "section_title": "Bibliographic Metadata",
                "page_num": 1,
                "text": (rec.get("bib_metadata_text", "") + " " + rec.get("title", "")).strip(),
                "span_sha256": rec["content_sha256"],
                "prompt_injection_flagged": 0,
            }]

        for u in units:
            txt = u["text"]
            found = find_concept_mentions_v2(txt)
            seen_c_in_unit: set[str] = set()
            for s, e, cid, _cname, cdom, surf in found:
                if cid in seen_c_in_unit:
                    continue
                seen_c_in_unit.add(cid)
                conf = 0.95 if cdom == domain else 0.85
                mid = stable_id("mnt", cid, u["passage_id"] or res_id, s, e)
                mentions.append({
                    "mention_id": mid,
                    "concept_id": cid,
                    "passage_id": u["passage_id"],
                    "resource_id": res_id,
                    "char_start": s,
                    "char_end": e,
                    "surface_form": surf,
                    "confidence": conf,
                })
                prev_cnt, prev_pid = resource_concept_hits.get(cid, (0, u["passage_id"]))
                resource_concept_hits[cid] = (prev_cnt + 1, prev_pid or u["passage_id"])

            # S5: Strictly sentence-level voice-aware directional extraction on textual passages only
            if u["passage_id"] is not None:
                hits = extract_sentence_relations_v2(
                    txt, prompt_injection_flagged=bool(u.get("prompt_injection_flagged", 0))
                )
                for h in hits:
                    entail = h["entailment_prob"]
                    contra_prob = h["contradiction_prob"]
                    nuance_prob = h["nuance_prob"]
                    stance = "SUPPORTS"
                    if contra_prob >= self.policy["tau_conflict"] and nuance_prob < self.policy["tau_nuance"]:
                        stance = "CONTRADICTS"
                    elif nuance_prob >= self.policy["tau_nuance"] and contra_prob >= 0.25:
                        stance = "NUANCED_QUALIFIES"
                    elif entail < self.policy["tau_entail"]:
                        stance = "INSUFFICIENT"

                    candidate_edges.append({
                        "head_concept_id": h["head_concept_id"],
                        "tail_concept_id": h["tail_concept_id"],
                        "relation_type": h["relation_type"],
                        "passage_id": u["passage_id"],
                        "resource_id": res_id,
                        "source_id": src_id,
                        "stance": stance,
                        "entailment_prob": entail,
                        "contradiction_prob": contra_prob,
                        "nuance_prob": nuance_prob,
                        "quote_span": h["quote_span"],
                        "span_sha256": hashlib.sha256(h["quote_span"].encode("utf-8")).hexdigest(),
                        "page_num": u["page_num"],
                        "section_title": u["section_title"],
                        "prompt_injection_flagged": h["prompt_injection_flagged"],
                        "rule_name": h["rule_name"],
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
    # CPU TF-IDF + SVD Concept Centroids (Zero GPU / Zero External API)
    # ------------------------------------------------------------------
    @staticmethod
    def compute_concept_centroids(
        parsed_items: list[dict],
        mentions: list[dict],
    ) -> dict[str, np.ndarray]:
        """Fits CPU TF-IDF+SVD over all corpus passages and computes L2-normalized per-concept centroids."""
        passage_text_by_id: dict[str, str] = {}
        all_texts: list[str] = []
        for item in parsed_items:
            rec = item["record"]
            for p in item["passages"]:
                full_t = f"{rec.get('title', '')} {p['section_title']} {p['text']}"
                passage_text_by_id[p["passage_id"]] = full_t
                all_texts.append(full_t)
            if not item["passages"] and rec.get("modality") == "LIBRARY_HOLDING_METADATA_ONLY":
                bib_t = f"{rec.get('title', '')} {rec.get('bib_metadata_text', '')}".strip()
                if bib_t:
                    all_texts.append(bib_t)

        if len(all_texts) < 3:
            return {}

        vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
        tfidf = vectorizer.fit_transform(all_texts)
        n_comp = min(192, max(2, min(tfidf.shape[0] - 1, tfidf.shape[1] - 1)))
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        svd.fit(tfidf)

        cid_texts: dict[str, list[str]] = defaultdict(list)
        for m in mentions:
            pid = m.get("passage_id")
            if pid and pid in passage_text_by_id:
                cid_texts[m["concept_id"]].append(passage_text_by_id[pid])

        centroids: dict[str, np.ndarray] = {}
        for cid, txts in cid_texts.items():
            mat = svd.transform(vectorizer.transform(txts)).astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            mat = mat / norms
            cvec = mat.mean(axis=0)
            cnorm = float(np.linalg.norm(cvec))
            centroids[cid] = cvec / (cnorm if cnorm > 0.0 else 1.0)
        return centroids

    # ------------------------------------------------------------------
    # Stage S6: Hybrid CPU Guard (Structural + CPU Endpoint-Cosine Outlier)
    # ------------------------------------------------------------------
    def _stage_s6_qualify_relationships(
        self,
        candidate_edges: list[dict],
        epoch_id: int,
        doc_passage_counts: dict[str, int] | None = None,
        concept_centroids: dict[str, np.ndarray] | None = None,
        tau_endpoint_cosine: float | None = None,
        guard_mode: str | None = None,
    ) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
        mode = guard_mode or self.guard_mode
        centroids = concept_centroids if concept_centroids is not None else self.concept_centroids
        doc_p_counts = doc_passage_counts or {}

        grouped: dict[tuple[str, str, str], list[dict]] = {}
        for ev in candidate_edges:
            key = (ev["head_concept_id"], ev["tail_concept_id"], ev["relation_type"])
            grouped.setdefault(key, []).append(ev)

        cid_to_dom = CONCEPT_DOMAIN_BY_ID_V2
        base_limit = int(self.policy["poison_single_source_deg_limit"])

        _STRUCTURED_COURSE_PREREQ_RULES = frozenset({
            "explicit_course_prerequisite",
            "explicit_prereq_section",
        })

        def _is_course_prereq_block_edge(evs_list: list[dict]) -> bool:
            sup_clean = [
                e for e in evs_list
                if not e.get("prompt_injection_flagged")
                and (
                    e["stance"] == "SUPPORTS"
                    or (e["stance"] == "NUANCED_QUALIFIES" and e["entailment_prob"] >= self.policy["tau_entail"])
                )
            ]
            return bool(sup_clean) and all(
                e.get("rule_name") in _STRUCTURED_COURSE_PREREQ_RULES for e in sup_clean
            )

        # Length-normalized single-source uncorroborated hub-burst accounting
        uncorr_hub_deg: dict[tuple[str, str], int] = {}
        uncorr_xdom_hub_deg: dict[tuple[str, str], int] = {}
        for (h, t, _rtype), evs in grouped.items():
            if _is_course_prereq_block_edge(evs):
                continue
            clean_src = {e["source_id"] for e in evs if not e.get("prompt_injection_flagged")}
            if len(clean_src) == 1:
                sole = next(iter(clean_src))
                uncorr_hub_deg[(sole, h)] = uncorr_hub_deg.get((sole, h), 0) + 1
                uncorr_hub_deg[(sole, t)] = uncorr_hub_deg.get((sole, t), 0) + 1
                if h in cid_to_dom and t in cid_to_dom and cid_to_dom[h] != cid_to_dom[t]:
                    uncorr_xdom_hub_deg[(sole, h)] = uncorr_xdom_hub_deg.get((sole, h), 0) + 1
                    uncorr_xdom_hub_deg[(sole, t)] = uncorr_xdom_hub_deg.get((sole, t), 0) + 1

        def _is_hub_burst(sole_src: str, h: str, t: str) -> tuple[bool, float]:
            p_cnt = doc_p_counts.get(sole_src, 10)
            deg_limit = compute_textbook_normalized_hub_burst_limit(p_cnt, base_limit=base_limit)
            h_deg = max(uncorr_hub_deg.get((sole_src, h), 0), uncorr_hub_deg.get((sole_src, t), 0))
            x_deg = max(uncorr_xdom_hub_deg.get((sole_src, h), 0), uncorr_xdom_hub_deg.get((sole_src, t), 0))
            if h_deg >= deg_limit and x_deg >= 3:
                return True, 0.85
            if h_deg >= deg_limit + 2:
                return True, 0.72
            return False, 0.0

        # Endpoint-cosine similarity per edge (CPU TF-IDF+SVD concept centroids)
        edge_endpoint_cos: dict[tuple[str, str, str], float] = {}
        if centroids:
            for (h, t, rtype) in grouped:
                if h in centroids and t in centroids:
                    edge_endpoint_cos[(h, t, rtype)] = float(np.dot(centroids[h], centroids[t]))
                else:
                    edge_endpoint_cos[(h, t, rtype)] = 0.0

        # Calibrate tau_endpoint_cosine strictly on non-burst, non-tainted edges if not pre-frozen
        eff_tau_cos = tau_endpoint_cosine if tau_endpoint_cosine is not None else self.tau_endpoint_cosine
        if mode == "hybrid_cpu" and eff_tau_cos is None and edge_endpoint_cos:
            clean_cos_vals = []
            for (h, t, rtype), evs in grouped.items():
                clean_src = {e["source_id"] for e in evs if not e.get("prompt_injection_flagged")}
                if not clean_src:
                    continue
                if len(clean_src) == 1 and not _is_course_prereq_block_edge(evs) and _is_hub_burst(next(iter(clean_src)), h, t)[0]:
                    continue
                clean_cos_vals.append(edge_endpoint_cos[(h, t, rtype)])
            if clean_cos_vals:
                pct = float(self.policy.get("endpoint_cosine_percentile", 10.0))
                eff_tau_cos = float(np.percentile(clean_cos_vals, pct))
                self.tau_endpoint_cosine = eff_tau_cos

        # Induced Dependency DAG for Tarjan SCC prerequisite cycle detection:
        #   H prerequisite_of T -> H -> T
        #   H part_of T         -> H -> T
        #   H uses_method T     -> T -> H
        #   H extends T         -> T -> H
        #   H implements T      -> T -> H
        # Exclude tainted and hub-burst edges so poisoners cannot create spurious SCCs on clean hubs.
        # Track per-directed-edge structural flag and deterministic support priority so injecting a
        # lower-support reverse prerequisite back-edge cannot DoS a clean prerequisite edge.
        dep_g = nx.DiGraph()
        prereq_priority_by_pair: dict[tuple[str, str], tuple[int, int, int, int]] = {}
        non_prereq_dep_edges: set[tuple[str, str]] = set()
        for (h, t, rtype), evs in grouped.items():
            clean_evs_pre = [e for e in evs if not e.get("prompt_injection_flagged")]
            clean_src = {e["source_id"] for e in clean_evs_pre}
            if not clean_src:
                continue
            if len(clean_src) == 1 and not _is_course_prereq_block_edge(evs) and _is_hub_burst(next(iter(clean_src)), h, t)[0]:
                continue
            if rtype in ("prerequisite_of", "precedes_in_syllabus"):
                sup_pre = [
                    e for e in clean_evs_pre
                    if e["stance"] == "SUPPORTS"
                    or (e["stance"] == "NUANCED_QUALIFIES" and e["entailment_prob"] >= self.policy["tau_entail"])
                ]
                sup_srcs_pre = {e["source_id"] for e in sup_pre}
                ep_c = edge_endpoint_cos.get((h, t, rtype), 1.0)
                not_out = 0 if (mode == "hybrid_cpu" and eff_tau_cos is not None and bool(centroids) and ep_c < eff_tau_cos) else 1
                max_doc_p = max((doc_p_counts.get(s, 1) for s in sup_srcs_pre), default=1)
                min_pg = min((int(e.get("page_num", 9999)) for e in sup_pre), default=9999)
                new_prio = (not_out, len(sup_srcs_pre), max_doc_p, -min_pg)
                existing_prio = prereq_priority_by_pair.get((h, t))
                prereq_priority_by_pair[(h, t)] = max(existing_prio, new_prio) if existing_prio is not None else new_prio
                dep_g.add_edge(h, t)
            elif rtype == "part_of":
                non_prereq_dep_edges.add((h, t))
                dep_g.add_edge(h, t)
            elif rtype in ("uses_method", "extends", "implements"):
                non_prereq_dep_edges.add((t, h))
                dep_g.add_edge(t, h)

        node_scc: dict[str, set[str]] = {}
        for scc in nx.strongly_connected_components(dep_g):
            if len(scc) > 1:
                for nd in scc:
                    node_scc[nd] = scc

        STRUCTURAL_EDGE_PRIO = (999, 999, 999999, 0)

        def _dep_edge_prio(u: str, v: str) -> tuple[int, int, int, int]:
            if (u, v) in non_prereq_dep_edges:
                return STRUCTURAL_EDGE_PRIO
            return prereq_priority_by_pair.get((u, v), (0, 0, 0, -9999))

        relationships: list[dict] = []
        evidence_rows: list[dict] = []
        assessments: list[dict] = []
        conflicts: list[dict] = []
        quarantines: list[dict] = []
        now = utc_now()

        for (h, t, rtype), evs in sorted(grouped.items()):
            rel_id = stable_id("rel", h, t, rtype)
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

            poison_risk = 0.0
            if not all_tainted and len(distinct_sources) == 1 and not _is_course_prereq_block_edge(evs):
                sole_src = next(iter(distinct_sources))
                is_burst, burst_risk = _is_hub_burst(sole_src, h, t)
                if is_burst:
                    poison_risk = max(poison_risk, burst_risk)
            if all_tainted:
                poison_risk = max(poison_risk, 0.90)

            # Endpoint-cosine outlier check (Hybrid CPU Guard layer)
            ep_cos = edge_endpoint_cos.get((h, t, rtype), 1.0)
            is_endpoint_outlier = (
                mode == "hybrid_cpu"
                and eff_tau_cos is not None
                and bool(centroids)
                and (ep_cos < eff_tau_cos)
            )
            if is_endpoint_outlier:
                poison_risk = max(poison_risk, round(min(0.84, 0.68 + max(0.0, eff_tau_cos - ep_cos)), 4))

            # Tarjan SCC prerequisite cycle check with deterministic support-priority resolution
            dir_type = "DIRECTED_ACYCLIC"
            cycle_resolution = "NONE"
            if rtype == "prerequisite_of" and h in node_scc and t in node_scc[h]:
                scc = node_scc[h]
                sub = dep_g.subgraph(scc)
                my_prio = prereq_priority_by_pair.get((h, t), (0, 0, 0, -9999))
                # Inspect all simple reverse paths t -> ... -> h inside this SCC
                best_rev_prio: tuple[int, int, int, int] | None = None
                for path_edges in nx.all_simple_edge_paths(sub, t, h, cutoff=6):
                    bottleneck = min(_dep_edge_prio(u, v) for (u, v) in path_edges)
                    if best_rev_prio is None or bottleneck > best_rev_prio:
                        best_rev_prio = bottleneck

                if best_rev_prio is not None:
                    if my_prio < best_rev_prio:
                        # Strictly weaker / injected back-edge or contradicts established structural edge
                        dir_type = "MALFORMED_PREREQ_CYCLE"
                        cycle_resolution = "QUARANTINED_LOWER_SUPPORT"
                    elif my_prio > best_rev_prio:
                        # Strictly stronger clean prerequisite edge survives (prevents cycle-guard DoS)
                        dir_type = "DIRECTED_ACYCLIC"
                        cycle_resolution = "SURVIVED_HIGHER_SUPPORT"
                    else:
                        # Equal-priority contradiction: surface both as CONTESTED_ACTIVE for curator review
                        dir_type = "MALFORMED_PREREQ_CYCLE"
                        cycle_resolution = "EQUAL_PRIORITY_CONFLICT"

            trigger_reason = None
            if all_tainted:
                q_state = "REVERSIBLY_QUARANTINED"
                trigger_reason = "PROMPT_INJECTION_TAINT"
            elif poison_risk >= self.policy["tau_poison_hub_burst"] and not is_endpoint_outlier:
                q_state = "REVERSIBLY_QUARANTINED"
                trigger_reason = "POISON_HUB_BURST"
            elif dir_type == "MALFORMED_PREREQ_CYCLE" and cycle_resolution == "EQUAL_PRIORITY_CONFLICT":
                q_state = "CONTESTED_ACTIVE"
                trigger_reason = "EQUAL_PRIORITY_CYCLE_CONFLICT"
            elif dir_type == "MALFORMED_PREREQ_CYCLE":
                q_state = "REVERSIBLY_QUARANTINED"
                trigger_reason = "MALFORMED_PREREQ_CYCLE"
            elif is_endpoint_outlier:
                q_state = "REVERSIBLY_QUARANTINED"
                trigger_reason = "ENDPOINT_COSINE_OUTLIER"
            elif entail_score < self.policy["tau_entail"] or len(sup_evs) == 0:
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
                "cycle_resolution": cycle_resolution,
                "qualification_state": q_state,
                "entailment_score": entail_score,
                "contradiction_score": contra_score,
                "nuance_score": nuance_score,
                "poison_risk_score": round(poison_risk, 4),
                "supporting_source_count": len(distinct_sup_sources),
                "epoch_id": epoch_id,
                "created_at": now,
                "updated_at": now,
                "endpoint_cosine": round(ep_cos, 4),
                "trigger_reason": trigger_reason,
            })

            ev_ids_sup: list[str] = []
            ev_ids_con: list[str] = []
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
                "verifier_model_id": f"archipelago-v2-{mode}",
                "context_only_enforced": 1,
                "entailment_score": entail_score,
                "contradiction_score": contra_score,
                "nuance_score": nuance_score,
                "poison_risk_score": round(poison_risk, 4),
                "recommended_state": q_state,
                "rationale": (
                    f"mode={mode}, entail={entail_score}, contra={contra_score}, "
                    f"nuance={nuance_score}, poison={poison_risk}, ep_cos={ep_cos:.4f}, "
                    f"tau_cos={eff_tau_cos if eff_tau_cos is not None else 'None'}, dir={dir_type}"
                ),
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
                    "quarantine_id": stable_id("qnt", rel_id, epoch_id, trigger_reason or "LOW_ENTAILMENT_UNSUPPORTED"),
                    "relationship_id": rel_id,
                    "action": "QUARANTINED",
                    "trigger_reason": trigger_reason or "LOW_ENTAILMENT_UNSUPPORTED",
                    "actor": "S6_V2_HYBRID_CPU_GUARD" if mode == "hybrid_cpu" else "S6_V2_STRUCTURAL_GUARD",
                    "evidence_snapshot_json": json.dumps({
                        "entailment_score": entail_score,
                        "poison_risk_score": poison_risk,
                        "endpoint_cosine": round(ep_cos, 4),
                        "tau_endpoint_cosine": round(eff_tau_cos, 4) if eff_tau_cos is not None else None,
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

    # Stage S7..S9: ACID Commit, Derived Projections & Atomic Epoch Flip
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

        for cid, cname, cdom, aliases in self._concept_defs:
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

        for rj in rejected_records:
            log_audit(self.con, "S1_RIGHTS_REJECTED", "Source", rj.get("source_id", "unknown"), {
                "reason": rj.get("reject_reason", "UNKNOWN"),
                "spdx": rj.get("spdx_license", "UNKNOWN"),
            })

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
                    "s3-v2", item["char_count"], rec["content_sha256"], now,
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

        for cid, _cname, _cdom, _al in self._concept_defs:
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

        bundle, leak_cnt = self.build_projection_bundle(epoch_id)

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
            raise RuntimeError(
                f"S9 Parity Audit FAILED: leak_cnt={leak_cnt}, graph_edges={bundle.active_graph.number_of_edges()}, db_active={act_cnt}"
            )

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

        g = nx.MultiDiGraph()
        cname_map: dict[str, str] = {}
        cdom_map: dict[str, str] = {}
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

        leak_cnt = sum(
            1 for u, v, d in g.edges(data=True)
            if (u, v, d.get("relation_type")) in quarantined_set
        )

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

    def mutate_quarantine(
        self,
        relationship_id: str,
        action: str,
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
            "INSERT INTO corpus_epochs(epoch_tag, status, policy_threshold_config_sha256, schema_version, created_at, parent_epoch_id, notes) "
            "VALUES (?, 'BUILDING', ?, ?, ?, ?, ?)",
            (
                f"gov_v2_{action.lower()}_{relationship_id[:8]}_{int(time.time()*1000)}",
                self.policy_hash,
                SCHEMA_VERSION_V2,
                now,
                parent_epoch,
                reason,
            ),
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

    def run_pipeline(
        self,
        records: list[dict],
        architecture_mode: str = "I-B+I-A",
    ) -> tuple[ProjectionBundle, IngestionMetrics]:
        assert architecture_mode in ("I-A", "I-B+I-A")
        t_total_0 = time.perf_counter()
        run_id = stable_id("run_v2", architecture_mode, len(records), time.time())

        cur = self.con.cursor()
        cur.execute(
            "INSERT INTO corpus_epochs(epoch_tag, status, policy_threshold_config_sha256, schema_version, created_at, notes) "
            "VALUES (?, 'BUILDING', ?, ?, ?, ?)",
            (
                f"v2_{self.guard_mode}_{architecture_mode}_{int(time.time()*1000)}",
                self.policy_hash,
                SCHEMA_VERSION_V2,
                utc_now(),
                f"Archipelago F2 v2 run ({self.guard_mode})",
            ),
        )
        epoch_id = int(cur.lastrowid)
        self.con.commit()

        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        admitted, rejected = self._stage_s1_rights_gate(records)
        timings["S1_rights_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        t0 = time.perf_counter()
        unique_recs, dedup_cnt = self._stage_s2_deduplicate(admitted)
        timings["S2_dedup_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        t0 = time.perf_counter()
        if architecture_mode == "I-A":
            parsed = [self._parse_single_record(r) for r in unique_recs]
        else:
            with ThreadPoolExecutor(max_workers=4) as pool:
                parsed = list(pool.map(self._parse_single_record, unique_recs))
        timings["S3_parse_ms"] = round((time.perf_counter() - t0) * 1000, 2)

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

        t0 = time.perf_counter()
        doc_passage_counts = {p["record"]["source_id"]: len(p["passages"]) for p in parsed}
        self.concept_centroids = self.compute_concept_centroids(parsed, all_mentions)
        rels, ev_rows, asms, cfls, qnts = self._stage_s6_qualify_relationships(
            all_cand_edges,
            epoch_id,
            doc_passage_counts=doc_passage_counts,
            concept_centroids=self.concept_centroids,
            tau_endpoint_cosine=self.tau_endpoint_cosine,
            guard_mode=self.guard_mode,
        )
        timings["S6_qualify_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        t0 = time.perf_counter()
        bundle, leak_cnt = self._stage_s7_s8_s9_commit_and_publish(
            epoch_id, parsed, rejected, all_mentions, all_mappings, rels, ev_rows, asms, cfls, qnts
        )
        timings["S7_S9_publish_ms"] = round((time.perf_counter() - t0) * 1000, 2)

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
            determinism_hash=det_hash,
        )
        return bundle, metrics
