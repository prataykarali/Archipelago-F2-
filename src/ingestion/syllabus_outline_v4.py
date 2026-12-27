"""
Archipelago F2 v4 — Structured Syllabus Outline Parser & Open-Concept Discovery (0 LLM Tokens).

Addresses two real-world generalization gaps exposed by the v3 unseen-syllabus audit:
  1. Week/Module/Lecture Syllabus Outlines (`SYLLABUS_SEQUENCE` channel):
     Parses structured university schedules (plain-text Week/Module/Unit/Lecture outlines,
     pipe-delimited HTML schedule tables, and multi-course PDF module tables) into ordered
     curriculum units and proposes adjacent progression links (`prerequisite_of`) explicitly
     tagged `evidence_channel="SYLLABUS_SEQUENCE"` and routed to `NEEDS_CURATOR_CHECK`
     (never `VERIFIED_ACTIVE`).
  2. Open-Vocabulary Concept Discovery (`OPEN_DISCOVERED` alongside 35 `INDEXED_REF` concepts):
     Retains canonical matching against the 35-concept CS taxonomy (`INDEXED_REF`, backed by
     frozen 192-D centroids) while discovering clean technical noun phrases outside the
     taxonomy (`OPEN_DISCOVERED`) so OS, ML, IR, DB, and general CS syllabi produce meaningful,
     auditable concept graphs without hallucinating links or requiring an LLM.
  3. Intra-Syllabus Order-Reversal Tracking (`CONFLICTS_WITH_SYLLABUS_ORDER`):
     Records each concept's earliest unit index per course block so explicit prose claims
     that reverse the syllabus's own module/week ordering are flagged for curator review
     even for open-discovered concepts outside the 13-edge curated snapshot.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from archipelago.src.ingestion.pipeline_v2 import (
        CONCEPT_DOMAIN_BY_ID_V2,
        CONCEPT_NAME_BY_ID_V2,
        find_concept_mentions_v2,
        mask_markup_preserve_len,
    )
    from archipelago.src.storage.schema import stable_id
except ImportError:  # Standalone Archipelago-F2 repo layout
    from src.ingestion.pipeline_v2 import (  # type: ignore[no-redef]
        CONCEPT_DOMAIN_BY_ID_V2,
        CONCEPT_NAME_BY_ID_V2,
        find_concept_mentions_v2,
        mask_markup_preserve_len,
    )
    from src.storage.schema import stable_id  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# Administrative / Non-Technical Filtering Rules
# ---------------------------------------------------------------------------
_ADMIN_LINE_RE = re.compile(
    r"\b(?:"
    r"spring\s+break|winter\s+break|fall\s+break|thanksgiving|labor\s+day|"
    r"president'?s\s+day|patriot'?s\s+day|memorial\s+day|veterans\s+day|mlk\s+day|"
    r"holiday|snow\s+day|hacking\s+day|no\s+lecture|no\s+class|classes?\s+canceled|"
    r"first\s+day\s+of\s+classes|last\s+day\s+of\s+classes|drop\s+deadline|"
    r"course\s+withdrawal|withdrawal\s+deadline|final\s+report\s+due|practice\s+final|"
    r"suggested\s+readings?\b|"
    r"midterm\s*(?:exam|review)?|final\s+exam|exam\s+prep|quiz\s+(?:due|release|released)|"
    r"office\s+hours|academic\s+integrity|course\s+policies|grading\s+policy|"
    r"late\s+policy|slip\s+minutes|anonymous\s+feedback|regrade|"
    r"hw\s*\d+\s+(?:due|released?)|pa\s*\d+\s+(?:due|released?)|ps\s*\d+\s+(?:due|released?)|"
    r"programming\s+assignment\s*#?\d*|problem\s+set\s*#?\d*|query\s+quiz|"
    r"project\s*\d+\s+(?:due|released?)|assignment\s*\d+\s+(?:due|released?)|"
    r"final\s+projects?|tutorial\s+session|review\s+session|q\s*&\s*a\s+lab|"
    r"discussion\s*\d+|vitamin\s*\d+|guest\s+lecture\s+by"
    r")\b",
    re.I,
)

_STOP_TOPIC_PHRASES = frozenset({
    "introduction", "intro", "course introduction", "introduction to the course",
    "overview", "course overview", "course logistics", "logistics", "syllabus",
    "review", "review session", "summary", "conclusion", "wrap-up", "wrap up",
    "guest lecture", "final projects", "final project", "project", "projects",
    "practical tips", "custom and default", "custom", "default", "tutorial", "tutorial session",
    "python review session", "pytorch tutorial session", "recitation",
    "homework", "assignment", "lab", "quiz", "exam", "midterm", "final",
    "readings", "suggested readings", "preparation", "notes", "slides", "videos",
    "events", "deadlines", "date", "week", "lecture", "module", "unit", "topic",
    "topics", "description", "course materials", "hours", "credits", "textbook",
    "references", "study material", "industry mapping", "course outcomes",
    "mapping", "pregame", "setup", "tba", "tbd", "none", "optional", "extra",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "monday schedule", "history of nlp", "what is an operating system",
    "four fundamental os concepts", "course format", "acknowledgements",
    "total", "contact hours", "detailed syllabus", "course structure",
    "case studies", "core concepts", "classic policies", "finished", "con't", "cont",
    "time", "location", "social", "language", "instructor", "speaker", "guest",
})

_STOP_TOPIC_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:suggested\s+)?readings?\s*:|"
    r"preparation\s*:|"
    r"assigned\s*:|"
    r"due\s*:|"
    r"slides?\s*:|"
    r"videos?\s*:|"
    r"notes?\s*:|"
    r"homework\s*\d*\s*:?|"
    r"project\s*\d*\s*:?|"
    r"lab\s*\d*\s*:?|"
    r"discussion\s*\d*\s*:?|"
    r"release\s+|"
    r"submit\s+|"
    r"read\s+|"
    r"watch\s+|"
    r"see\s+|"
    r"chapter\s*\d+|"
    r"ch\.?\s*\d+|"
    r"section\s*\d+|"
    r"iir\s+chapter\s*\d+|"
    r"a&d\s+ch\s*\d+|"
    r"time\s+\d|location\s+|"
    r"guest\s+lecture\s+by\s+|"
    r"lecture\s*\([^)]*\)\s*:?|"
    r"[A-Za-z]+(?:\s+[A-Za-z]+)?\s+\d+\s*(?:\([^)]{1,12}\))?\s*:\s*|"
    r"evolution\s+of\s+|"
    r"introduction\s+to\s+|"
    r"basics?\s+of\s+|"
    r"fundamentals?\s+of\s+|"
    r"overview\s+of\s+|"
    r"concepts?\s+of\s+|"
    r"principles?\s+of\s+|"
    r"advanced\s+topics?\s+in\s+|"
    r"basic\s+knowledge\s+of\s+"
    r")",
    re.I,
)

# Cut trailing metadata tails in course schedule cells (Readings, Slides, Assigned, Videos, etc.)
_TRAILING_META_RE = re.compile(
    r"(?:"
    r"\b(?:Suggested\s+Readings?|Readings?|Preparation|Assigned|Videos?|Slides?|Notes?|"
    r"Homework|Release\s+Homework|Release\s+Project|Lecture\s+Video|Discussion\s+\d+|"
    r"Course\s+Materials|Deadlines?|Time\s+\d|Location\s+|NOTE\s*:|IIR\s+chapter|"
    r"A&D\s+Ch|Industry\s+Mapping|Study\s+Material|Text\s*Books?|References?|"
    r"AICTE-prescribed|CO\d\b|PO\d\b)\b"
    r"|\[[^\]]*(?:slides|notes|pdf|pptx|colab|worksheet|solutions|video)[^\]]*\]"
    r"|https?://\S+"
    r").*$",
    re.I,
)

_DATE_TOKEN_RE = re.compile(
    r"\b(?:"
    r"\d{1,2}:\d{2}\s*(?:am|pm)(?:\s*[-–—]\s*\d{1,2}:\d{2}\s*(?:am|pm))?|"
    r"(?:mon|tue|tues|wed|thu|thurs|fri|sat|sun)\.?\s*"
    r"(?:\d{1,2}/\d{1,2}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s*\d{1,2})?"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+\d{1,2}\b"
    r"|\d{1,2}/\d{1,2}(?:/\d{2,4})?"
    r")\b",
    re.I,
)

_UNIT_HEADER_RE = re.compile(
    r"^(?P<kind>Week|Wk|Module|Unit|Lecture|LEC|Lec|Topic|Chapter|Part|Session)\s*"
    r"(?:No\.?\s*)?(?P<num>\d{1,2})(?:\s*[-–—]\s*\d{1,2})?"
    r"(?:\s*\((?P<paren>[^)]{1,60})\))?"
    r"\s*(?:[:.\-–—|]\s*|\s+)(?P<body>.+)$",
    re.I,
)

# Inline schedule cell markers such as "feb 3 LEC 1 (rtm): Introduction ..." or "1 | Thu 08/27 | 1 | What is..."
_INLINE_LEC_RE = re.compile(
    r"\b(?P<kind>LEC|Lecture|Module|Unit|Week)\s*(?P<num>\d{1,2})"
    r"(?:\s*\([^)]{1,45}\))?\s*[:\-–—]\s*(?P<body>.+)",
    re.I,
)

_NUMBERED_ITEM_RE = re.compile(r"^(?P<num>\d{1,2})[.)]\s+(?P<body>[A-Z].{4,})$")

_COURSE_BOUNDARY_RE = re.compile(
    r"(?:Course\s+(?:Code|Title|Name)\s*[-–—:]\s*(?P<cname>.+))",
    re.I,
)

_CONTRAST_IN_UNIT_RE = re.compile(r"\b(?:vs\.?|versus|compared\s+(?:to|with))\b", re.I)

_TECHNICAL_ACRONYMS = frozenset({
    "SQL", "NOSQL", "B+TREE", "BTREE", "LSM", "WAL", "MVCC", "ACID", "ARIES", "2PL", "2PC",
    "RPC", "GFS", "HDFS", "DHT", "BFT", "PBFT", "SUNDR", "FARM", "RAFT", "PAXOS", "OS", "CPU",
    "GPU", "RAM", "TLB", "MMU", "DMA", "IPC", "TCP", "UDP", "IP", "HTTP", "TLS", "SSL", "DNS",
    "NFS", "RAID", "IO", "I/O", "API", "NLP", "IR", "ML", "AI", "DL", "RL", "RLHF", "SFT", "DPO",
    "LLM", "LLMS", "RAG", "BM25", "BM25F", "TF-IDF", "VSM", "RNN", "RNNS", "LSTM", "LSTMS",
    "GRU", "CNN", "CNNS", "GAN", "VAE", "BERT", "GPT", "SSM", "SSMS", "HNSW", "FAISS", "RRF",
    "SVM", "KNN", "PCA", "SVD", "HMM", "CRF", "MDP", "FFT", "DFT", "LTl", "LTI", "DSP", "FIR",
    "IIR", "OOP", "DBMS", "RDBMS", "OLTP", "OLAP", "KV", "AWS", "MAPREDUCE", "ZOOKEEPER",
    "SPANNER", "MEMCACHED", "LAMBDA", "SHARDING", "CONCURRENCY", "DEADLOCK", "SCHEDULING",
    "VIRTUAL MEMORY", "PAGING", "CACHING", "THREADS", "PROCESSES", "FILE SYSTEMS",
    "SIGNALS", "SYSTEMS", "FOURIER", "LAPLACE", "Z-TRANSFORM", "Z-TRANSFORMS", "SAMPLING",
})

# Tokens that indicate a phrase is likely a real CS/engineering concept rather than generic prose
_GENERIC_NON_CONCEPT_WORDS = frozenset({
    "the", "and", "for", "with", "from", "into", "over", "under", "about", "that", "this",
    "these", "those", "their", "your", "our", "will", "have", "been", "being", "also", "such",
    "other", "more", "most", "some", "each", "only", "very", "just", "than", "then", "when",
    "where", "what", "which", "while", "how", "why", "who", "all", "any", "can", "may", "must",
    "should", "could", "would", "not", "but", "are", "was", "were", "has", "had", "does", "did",
    "part", "section", "chapter", "lecture", "week", "module", "unit", "course", "class",
    "student", "students", "instructor", "professor", "staff", "team", "group", "session",
    "video", "videos", "slide", "slides", "note", "notes", "paper", "papers", "reading",
    "readings", "book", "books", "page", "pages", "link", "links", "here", "there", "today",
    "tomorrow", "please", "thank", "welcome", "announcement", "announcements", "deadline",
    "deadlines", "released", "due", "assigned", "optional", "required", "recommended",
    "spring", "fall", "winter", "summer", "semester", "quarter", "year", "batch", "hour", "hours",
    "credit", "credits", "score", "count", "total", "table", "figure", "example", "examples",
    "problem", "problems", "exercise", "exercises", "solution", "solutions", "worksheet",
    "question", "questions", "faq", "faqs", "zoom", "auditorium", "building", "room",
})


@dataclass
class ConceptRef:
    concept_id: str
    canonical_name: str
    domain: str
    taxonomy_status: str  # "INDEXED_REF" | "OPEN_DISCOVERED"
    surface_form: str


@dataclass
class SyllabusUnit:
    course_block: int
    course_name: str
    order_idx: int
    unit_kind: str
    unit_num: int
    label: str
    raw_line: str
    clean_body: str
    concepts: list[ConceptRef] = field(default_factory=list)


def _split_outside_parens(text: str) -> list[str]:
    """Split a topic line on clause delimiters only outside parentheses."""
    # Replace parenthetical blocks with placeholders temporarily
    placeholders: list[str] = []
    def _hold(m: re.Match[str]) -> str:
        placeholders.append(m.group(0))
        return f"__PAREN_{len(placeholders)-1}__"

    masked = re.sub(r"\([^()]{1,60}\)", _hold, text)
    # Strip leading numbered lecture series labels like "Abstractions 1:" or "Synchronization 2:"
    masked = re.sub(r"\b[A-Za-z]+(?:\s+[A-Za-z]+)?\s+\d+\s*(?:__PAREN_\d+__)?\s*:\s*", "", masked)
    raw_segs = re.split(r"\s*(?:[;:|•]|\s+[—–-]\s+|\s+vs\.?\s+|\s+versus\s+|,\s+|\s+&\s+|\s+and\s+)\s*", masked)
    out: list[str] = []
    for seg in raw_segs:
        restored = re.sub(r"__PAREN_(\d+)__", lambda m: placeholders[int(m.group(1))], seg)
        if restored.strip():
            out.append(restored.strip())
    return out


def _normalize_open_concept_name(raw_phrase: str) -> str | None:
    """Clean and validate an open-vocabulary CS/technical topic phrase."""
    s = raw_phrase.strip()
    # Remove bracketed tags and non-technical parenthetical notes; drop unmatched parens
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(
        r"\(([^()]{1,36})\)",
        lambda m: f" ({m.group(1)})" if any(k in m.group(1).upper() for k in ("RLHF", "SFT", "DPO", "PEFT", "MVCC", "2PL", "2PC", "WAL", "LSM", "BFT", "SQL", "CNN", "RNN", "LSTM", "FFT")) else " ",
        s,
    )
    if s.count("(") != s.count(")"):
        s = s.replace("(", " ").replace(")", " ")
    s = _DATE_TOKEN_RE.sub(" ", s)
    s = re.sub(r"^[a-z]{2,4}\s*:\s*", "", s)
    s = _STOP_TOPIC_PREFIX_RE.sub("", s).strip()
    s = re.sub(r"^\d+(?:\.\d+)*\s*[:.\-–—]?\s*", "", s)
    s = re.sub(r"^[\s,:;.\-–—|/•*]+|[\s,:;.\-–—|/•*?!]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Repair PDF broken single-letter plural wraps (e.g. "Context Free Language s")
    s = re.sub(r"\b([A-Za-z]{4,})\s+([sS])\b", r"\1s", s)
    # Collapse consecutive duplicated words/phrases from PDF column-header echoes
    s = re.sub(r"\b([A-Za-z]+(?:\s+[A-Za-z]+)?)\s+\1\b", r"\1", s, flags=re.I)

    if len(s) < 3 or len(s) > 64:
        return None
    if len(s) <= 3 and s.upper() not in _TECHNICAL_ACRONYMS:
        return None
    if _ADMIN_LINE_RE.search(s):
        return None
    low = s.lower()
    if low in _STOP_TOPIC_PHRASES:
        return None
    # Reject sentences / verbose clauses (> 6 words) or pure numbers/codes
    words = re.findall(r"[A-Za-z0-9+#/-]+", s)
    if not words or len(words) > 6:
        return None
    if all(re.fullmatch(r"\d+(?:\.\d+)?", w) for w in words):
        return None
    if re.match(r"^(?:http|www\.|mailto:|cs\s*\d{2,3}[a-z]?\s+websites?)", low):
        return None
    # Must contain at least one alphabetic word of length >= 2 that is not a generic stopword
    content_words = [
        w for w in words
        if re.search(r"[A-Za-z]{2,}", w) and w.lower() not in _GENERIC_NON_CONCEPT_WORDS
    ]
    if not content_words:
        return None
    first_low = words[0].lower()
    if first_low in {
        "we", "you", "they", "it", "this", "that", "there", "please", "note", "see",
        "use", "using", "learn", "understand", "evaluate", "analyze", "design", "apply",
        "create", "build", "write", "read", "watch", "check", "find", "make", "take",
        "if", "when", "after", "before", "during", "for", "with", "without", "on", "in", "at", "by", "to", "of",
    }:
        return None

    out_words: list[str] = []
    for w in s.split():
        wu = w.upper().strip("(),")
        if wu in _TECHNICAL_ACRONYMS or any(c.isupper() for c in w[1:]):
            out_words.append(w)
        elif w.lower() in {"of", "and", "in", "on", "to", "for", "the", "a", "an", "via", "vs.", "vs"} and out_words:
            out_words.append(w.lower())
        else:
            out_words.append(w[0].upper() + w[1:] if len(w) > 1 else w.upper())
    norm = " ".join(out_words)
    if norm.lower() in _STOP_TOPIC_PHRASES:
        return None
    return norm


def extract_concepts_from_unit_text(
    unit_text: str,
    max_concepts: int = 3,
    allow_open_discovery: bool = True,
) -> list[ConceptRef]:
    """Extract canonical INDEXED_REF concepts first, then clean OPEN_DISCOVERED phrases."""
    masked = mask_markup_preserve_len(unit_text)
    core = _TRAILING_META_RE.sub("", masked).strip()
    if not core:
        core = masked.strip()

    found: list[ConceptRef] = []
    seen_ids: set[str] = set()

    # 1. Canonical 35-concept INDEXED_REF hits
    indexed_hits = find_concept_mentions_v2(core)
    if not indexed_hits and core != masked:
        indexed_hits = find_concept_mentions_v2(masked)
    for _s, _e, cid, cname, cdom, surf in indexed_hits:
        if cid not in seen_ids:
            seen_ids.add(cid)
            found.append(ConceptRef(
                concept_id=cid,
                canonical_name=cname,
                domain=cdom,
                taxonomy_status="INDEXED_REF",
                surface_form=surf,
            ))

    if not allow_open_discovery or len(found) >= max_concepts:
        return found[:max_concepts]

    # 2. Open-vocabulary concept discovery from topic segments (paren-safe)
    indexed_names_low = {c.canonical_name.lower() for c in found}
    indexed_surfs_low = {c.surface_form.lower() for c in found}

    for seg in _split_outside_parens(core):
        if len(found) >= max_concepts:
            break
        if find_concept_mentions_v2(seg):
            continue
        norm = _normalize_open_concept_name(seg)
        if not norm:
            continue
        nlow = norm.lower()
        if nlow in indexed_names_low or nlow in indexed_surfs_low:
            continue
        ocid = stable_id("open_cpt", nlow)
        if ocid in seen_ids:
            continue
        seen_ids.add(ocid)
        found.append(ConceptRef(
            concept_id=ocid,
            canonical_name=norm,
            domain="OPEN_DISCOVERED",
            taxonomy_status="OPEN_DISCOVERED",
            surface_form=seg.strip()[:64],
        ))

    return found[:max_concepts]


def _extract_schedule_entries_from_line(line: str) -> list[tuple[str, int, str, str]]:
    """
    Parse one text line (plain text or pipe-delimited table row) into 0+ (kind, num, body, raw_line).
    Handles:
      - 'Week 1: Relational Model and SQL'
      - 'Module 2 (Write-Optimized Storage): ...'
      - 'Week 1 | Tues. 4/2 | Lecture | Inverted Indices: ...'
      - 'feb 3 LEC 1 (rtm): Introduction | feb 5 LEC 2 (rtm): RPC and Threads'
      - '1 | Thu 08/27 | 1 | What is an Operating System?'
      - '3 Fourier, Laplace and z-Transforms ...' (PDF module tables)
    """
    raw = re.sub(r"\s+", " ", line).strip()
    if len(raw) < 6:
        return []

    # Case A: Pipe-delimited multi-cell table row (from HTML schedule tables)
    if " | " in raw:
        cells = [c.strip() for c in raw.split(" | ") if c.strip()]
        # Subcase A1: MIT-style weekly calendar row containing multiple "LEC N (inst): Topic" cells
        inline_entries: list[tuple[str, int, str, str]] = []
        for c in cells:
            m_lec = _INLINE_LEC_RE.search(c)
            if m_lec:
                kind = m_lec.group("kind").upper()
                if kind == "LEC":
                    kind = "Lecture"
                else:
                    kind = kind.title()
                num = int(m_lec.group("num"))
                body = m_lec.group("body").strip()
                if body and not _ADMIN_LINE_RE.search(body[:60]):
                    inline_entries.append((kind, num, body, c))
        if inline_entries:
            return inline_entries

        # Subcase A2: Stanford CS224N / CS276 / Berkeley CS162 row starting with Week N or lecture number
        # Find explicit Week/Module/Lecture in first 3 cells
        kind = ""
        num = -1
        topic_cells: list[str] = []
        for idx, c in enumerate(cells):
            m_wk = re.match(r"^(Week|Wk|Module|Unit|Lecture|Lec)\s*(\d{1,2})\b(.*)$", c, re.I)
            if m_wk and num == -1 and idx <= 2:
                kind = m_wk.group(1).title()
                if kind == "Wk":
                    kind = "Week"
                elif kind == "Lec":
                    kind = "Lecture"
                num = int(m_wk.group(2))
                rest = _DATE_TOKEN_RE.sub("", m_wk.group(3)).strip(" :|-–—")
                if len(rest) >= 4:
                    topic_cells.append(rest)
                continue
            # CS162 format: "Thu 08/27 | 3 | Abstractions 1: Threads and Processes | A&D Ch 4"
            if idx <= 2 and re.fullmatch(r"\d{1,2}", c):
                if num == -1:
                    kind = "Lecture"
                    num = int(c)
                continue
            if idx <= 2 and _DATE_TOKEN_RE.fullmatch(c.strip()):
                continue
            if re.fullmatch(r"Lecture(?:\s*\([^)]*\))?", c, re.I):
                continue
            topic_cells.append(c)

        if topic_cells:
            # Take primary topic cell (first non-admin cell)
            primary = ""
            for tc in topic_cells:
                tc_clean = _DATE_TOKEN_RE.sub("", tc).strip(" :|-–—")
                if len(tc_clean) >= 4 and not _ADMIN_LINE_RE.search(tc_clean[:80]):
                    primary = tc_clean
                    break
            if primary:
                if num == -1:
                    # Continuation lecture row under previous week (e.g. "Thu Jan 8 | Word Vectors | ...")
                    if _DATE_TOKEN_RE.search(cells[0]):
                        return [("Session", 0, primary, raw)]
                else:
                    return [(kind or "Unit", num, primary, raw)]
        return []

    # Case B: Standard plain-text header ("Week 1: ...", "Module 2 (Title): ...", "Lecture 3 - ...")
    m = _UNIT_HEADER_RE.match(raw)
    if m:
        kind = m.group("kind").title()
        if kind == "Wk":
            kind = "Week"
        elif kind in ("Lec", "LEC"):
            kind = "Lecture"
        num = int(m.group("num"))
        paren = (m.group("paren") or "").strip()
        body = m.group("body").strip()
        combined = f"{paren}: {body}" if paren else body
        if not _ADMIN_LINE_RE.search(combined[:80]):
            return [(kind, num, combined, raw)]
        return []

    # Case C: Inline LEC/Module marker inside a single non-pipe line
    m_in = _INLINE_LEC_RE.search(raw)
    if m_in:
        kind = "Lecture" if m_in.group("kind").upper() == "LEC" else m_in.group("kind").title()
        num = int(m_in.group("num"))
        body = m_in.group("body").strip()
        if body and not _ADMIN_LINE_RE.search(body[:80]):
            return [(kind, num, body, raw)]

    return []


def parse_syllabus_units(text: str, allow_open_discovery: bool = True) -> list[SyllabusUnit]:
    """Parse ordered curriculum units from plain text, table rows, or PDF module schedules."""
    # First split on single newlines; if text is a single long paragraph with inline "Week 1 ... Week 2 ...",
    # split before explicit unit markers so presets & pasted prose outlines also parse cleanly.
    raw_lines: list[str] = []
    for ln in text.splitlines():
        ln_s = ln.strip()
        if not ln_s:
            continue
        # Check if multiple Week/Module/Unit markers sit on one long line
        markers = list(re.finditer(
            r"(?<!^)(?=\b(?:Week|Module|Unit|Lecture|LEC)\s+\d{1,2}\s*(?:\([^)]{1,50}\))?\s*[:\-–—])",
            ln_s,
            re.I,
        ))
        if len(markers) >= 1 and " | " not in ln_s:
            prev = 0
            for mk in markers:
                seg = ln_s[prev:mk.start()].strip()
                if seg:
                    raw_lines.append(seg)
                prev = mk.start()
            tail = ln_s[prev:].strip()
            if tail:
                raw_lines.append(tail)
        else:
            raw_lines.append(ln_s)

    units: list[SyllabusUnit] = []
    course_block = 0
    course_name = "Primary Course"
    seen_numbered_fallback: list[tuple[int, str, str]] = []
    order_counter_by_block: dict[int, int] = {0: 0}
    last_week_num_in_block = 0

    for ln in raw_lines:
        # Reset block on multi-course PDF boundaries (e.g. UEM/IEM syllabus PDF)
        m_cb = _COURSE_BOUNDARY_RE.search(ln)
        if m_cb and len(ln) < 160:
            cname_cand = m_cb.group("cname").strip()
            if cname_cand and cname_cand.lower() != course_name.lower():
                course_block += 1
                course_name = cname_cand[:80]
                order_counter_by_block[course_block] = 0
                last_week_num_in_block = 0
                continue

        entries = _extract_schedule_entries_from_line(ln)
        if entries:
            for kind, num, body, raw_src in entries:
                if kind == "Week" and num > 0:
                    last_week_num_in_block = num
                elif kind == "Session" and num == 0:
                    # Continuation session only accepted if we are already inside a weekly schedule
                    if last_week_num_in_block == 0:
                        continue
                    kind = "Week"
                    num = last_week_num_in_block

                concepts = extract_concepts_from_unit_text(
                    body, max_concepts=3, allow_open_discovery=allow_open_discovery
                )
                if not concepts:
                    continue
                order_counter_by_block[course_block] = order_counter_by_block.get(course_block, 0) + 1
                ord_idx = order_counter_by_block[course_block]
                label = f"{kind} {num}" if num > 0 else f"{kind} {ord_idx}"
                units.append(SyllabusUnit(
                    course_block=course_block,
                    course_name=course_name,
                    order_idx=ord_idx,
                    unit_kind=kind,
                    unit_num=num if num > 0 else ord_idx,
                    label=label,
                    raw_line=raw_src[:260],
                    clean_body=body[:260],
                    concepts=concepts,
                ))
        else:
            # Track numbered list fallback ("1. Relational Model", "2. B-Trees", ...)
            m_num = _NUMBERED_ITEM_RE.match(ln)
            if m_num:
                n_val = int(m_num.group("num"))
                body = m_num.group("body").strip()
                if 1 <= n_val <= 30 and not _ADMIN_LINE_RE.search(body[:80]):
                    seen_numbered_fallback.append((n_val, body, ln))

    # Fallback 1: If no explicit Week/Module/Lecture units were parsed, accept >= 3 sequential numbered items
    if not units and len(seen_numbered_fallback) >= 3:
        nums = [x[0] for x in seen_numbered_fallback]
        if nums[0] == 1 and any(nums[i] == nums[i - 1] + 1 for i in range(1, len(nums))):
            ord_idx = 0
            for n_val, body, raw_src in seen_numbered_fallback:
                concepts = extract_concepts_from_unit_text(
                    body, max_concepts=3, allow_open_discovery=allow_open_discovery
                )
                if not concepts:
                    continue
                ord_idx += 1
                units.append(SyllabusUnit(
                    course_block=0,
                    course_name=course_name,
                    order_idx=ord_idx,
                    unit_kind="Topic",
                    unit_num=n_val,
                    label=f"Topic {n_val}",
                    raw_line=raw_src[:260],
                    clean_body=body[:260],
                    concepts=concepts,
                ))

    return units


# Explicit course-code prerequisite pattern (handles policy-only syllabi such as Berkeley CS186)
_COURSE_CODE_RE = re.compile(r"\b([A-Z]{2,5}\s?\d{2,3}[A-Z]?)\b")
_COURSE_PREREQ_SENT_RE = re.compile(
    r"\b(?:enforced\s+as\s+a\s+prerequisite|prerequisites?\s*(?:include|are|is|:)|"
    r"expect\s+students\s+to\s+have\s+taken)\b",
    re.I,
)


def _canon_course_code(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.upper()).strip()
    m = re.match(r"^([A-Z]{2,5})\s*(\d{2,3}[A-Z]?)$", s)
    return f"{m.group(1)} {m.group(2)}" if m else s


def extract_course_prereq_edges(
    text: str,
    doc_title: str = "",
) -> tuple[list[ConceptRef], list[dict[str, Any]]]:
    """Extract explicit course-level prerequisite statements (e.g., 'CS 61A, CS 61B ... prerequisite')."""
    # Infer target course code from title or header if available
    target_code = None
    m_t = _COURSE_CODE_RE.search(doc_title.upper().replace("_", " "))
    if m_t:
        target_code = _canon_course_code(m_t.group(1))
    if not target_code:
        m_h = _COURSE_CODE_RE.search(text[:400].upper())
        if m_h:
            target_code = _canon_course_code(m_h.group(1))

    if not target_code:
        return [], []

    target_norm = f"{target_code} Course"
    target_cid = stable_id("open_cpt", target_norm.lower())
    concepts_out: list[ConceptRef] = []
    edges_out: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = sent.strip()
        if len(s) < 20 or len(s) > 360:
            continue
        if not _COURSE_PREREQ_SENT_RE.search(s):
            continue
        # Ignore negated clauses ("no longer an enforced prerequisite")
        if re.search(r"\bno\s+longer\s+an?\s+(?:enforced\s+)?prerequisite\b", s, re.I):
            continue
        codes = []
        for m in _COURSE_CODE_RE.finditer(s.upper()):
            code = _canon_course_code(m.group(1))
            if code != target_code and code not in codes:
                codes.append(code)
        for code in codes[:4]:
            h_norm = f"{code} Course"
            h_cid = stable_id("open_cpt", h_norm.lower())
            if (h_cid, target_cid) in seen_pairs:
                continue
            seen_pairs.add((h_cid, target_cid))
            concepts_out.append(ConceptRef(h_cid, h_norm, "OPEN_DISCOVERED", "OPEN_DISCOVERED", code))
            concepts_out.append(ConceptRef(target_cid, target_norm, "OPEN_DISCOVERED", "OPEN_DISCOVERED", target_code))
            edges_out.append({
                "head_concept_id": h_cid,
                "head_name": h_norm,
                "head_domain": "OPEN_DISCOVERED",
                "head_taxonomy_status": "OPEN_DISCOVERED",
                "tail_concept_id": target_cid,
                "tail_name": target_norm,
                "tail_domain": "OPEN_DISCOVERED",
                "tail_taxonomy_status": "OPEN_DISCOVERED",
                "relation_type": "prerequisite_of",
                "evidence_channel": "EXPLICIT_PROSE",
                "entailment_prob": 0.84,
                "contradiction_prob": 0.02,
                "nuance_prob": 0.05,
                "quote_span": s,
                "rule_name": "explicit_course_prerequisite",
            })
    return concepts_out, edges_out


def extract_syllabus_outline_graph(
    text: str,
    doc_title: str = "",
    allow_open_discovery: bool = True,
    max_edges_per_block: int = 30,
) -> dict[str, Any]:
    """
    Parse structured syllabus units and emit:
      - `units`: list of SyllabusUnit metadata dicts
      - `concepts`: deduplicated list of ConceptRef dicts (INDEXED_REF + OPEN_DISCOVERED)
      - `candidates`: list of candidate edges (SYLLABUS_SEQUENCE progressions + within-unit contrasts + course prereqs)
      - `concept_first_order`: dict[concept_id -> {course_block, order_idx, label, name}] for order-reversal conflict detection
    """
    units = parse_syllabus_units(text, allow_open_discovery=allow_open_discovery)

    concepts_by_id: dict[str, ConceptRef] = {}
    concept_first_order: dict[str, dict[str, Any]] = {}
    candidates: list[dict[str, Any]] = []
    seen_triples: set[tuple[str, str, str]] = set()

    # Group units by course_block
    by_block: dict[int, list[SyllabusUnit]] = {}
    for u in units:
        by_block.setdefault(u.course_block, []).append(u)
        for c in u.concepts:
            concepts_by_id.setdefault(c.concept_id, c)
            if c.concept_id not in concept_first_order:
                concept_first_order[c.concept_id] = {
                    "course_block": u.course_block,
                    "course_name": u.course_name,
                    "order_idx": u.order_idx,
                    "unit_num": u.unit_num,
                    "label": u.label,
                    "name": c.canonical_name,
                }

    for blk, blk_units in sorted(by_block.items()):
        block_edge_count = 0
        # 1. Within-unit explicit contrast ("B-Trees vs. LSM-Trees")
        for u in blk_units:
            if len(u.concepts) >= 2 and _CONTRAST_IN_UNIT_RE.search(u.clean_body):
                c1, c2 = u.concepts[0], u.concepts[1]
                if c1.concept_id != c2.concept_id:
                    a, b = sorted([(c1.concept_id, c1), (c2.concept_id, c2)], key=lambda x: x[0])
                    key = (a[0], b[0], "contrasts_with")
                    if key not in seen_triples:
                        seen_triples.add(key)
                        candidates.append({
                            "head_concept_id": a[1].concept_id,
                            "head_name": a[1].canonical_name,
                            "head_domain": a[1].domain,
                            "head_taxonomy_status": a[1].taxonomy_status,
                            "tail_concept_id": b[1].concept_id,
                            "tail_name": b[1].canonical_name,
                            "tail_domain": b[1].domain,
                            "tail_taxonomy_status": b[1].taxonomy_status,
                            "relation_type": "contrasts_with",
                            "evidence_channel": "EXPLICIT_PROSE",
                            "entailment_prob": 0.84,
                            "contradiction_prob": 0.02,
                            "nuance_prob": 0.05,
                            "quote_span": f"[{u.label}] {u.raw_line}",
                            "rule_name": "syllabus_unit_contrast",
                            "unit_order_head": u.order_idx,
                            "unit_order_tail": u.order_idx,
                        })
                        block_edge_count += 1

        # 2. Adjacent-unit curriculum progression links (SYLLABUS_SEQUENCE)
        # Connect each unit's primary concept to the next unit's first newly introduced concept,
        # strictly respecting first-appearance ordering so sequence edges always form a clean DAG.
        prev_unit: SyllabusUnit | None = None
        prev_primary: ConceptRef | None = None
        for u in blk_units:
            if block_edge_count >= max_edges_per_block:
                break
            # Pick first concept in this unit whose earliest appearance is >= previous primary's order
            curr_primary: ConceptRef | None = None
            for c in u.concepts:
                if prev_primary is not None and c.concept_id == prev_primary.concept_id:
                    continue
                curr_primary = c
                break
            if curr_primary is None:
                continue

            if prev_unit is not None and prev_primary is not None:
                h_ord = concept_first_order[prev_primary.concept_id]["order_idx"]
                t_ord = concept_first_order[curr_primary.concept_id]["order_idx"]
                if prev_primary.concept_id != curr_primary.concept_id and h_ord < t_ord:
                    key = (prev_primary.concept_id, curr_primary.concept_id, "prerequisite_of")
                    if key not in seen_triples:
                        seen_triples.add(key)
                        candidates.append({
                            "head_concept_id": prev_primary.concept_id,
                            "head_name": prev_primary.canonical_name,
                            "head_domain": prev_primary.domain,
                            "head_taxonomy_status": prev_primary.taxonomy_status,
                            "tail_concept_id": curr_primary.concept_id,
                            "tail_name": curr_primary.canonical_name,
                            "tail_domain": curr_primary.domain,
                            "tail_taxonomy_status": curr_primary.taxonomy_status,
                            "relation_type": "prerequisite_of",
                            "evidence_channel": "SYLLABUS_SEQUENCE",
                            "entailment_prob": 0.78,
                            "contradiction_prob": 0.02,
                            "nuance_prob": 0.12,
                            "quote_span": f"[{prev_unit.label}] {prev_unit.clean_body}  -->  [{u.label}] {u.clean_body}",
                            "rule_name": "syllabus_outline_progression",
                            "unit_order_head": prev_unit.order_idx,
                            "unit_order_tail": u.order_idx,
                        })
                        block_edge_count += 1

            prev_unit = u
            prev_primary = curr_primary

    # 3. Course-level explicit prerequisite declarations (fallback/supplement for policy-only syllabi)
    if allow_open_discovery:
        c_refs, c_edges = extract_course_prereq_edges(text, doc_title=doc_title)
        for cr in c_refs:
            concepts_by_id.setdefault(cr.concept_id, cr)
        for ce in c_edges:
            key = (ce["head_concept_id"], ce["tail_concept_id"], ce["relation_type"])
            if key not in seen_triples:
                seen_triples.add(key)
                candidates.append(ce)

    return {
        "units": [
            {
                "course_block": u.course_block,
                "course_name": u.course_name,
                "order_idx": u.order_idx,
                "label": u.label,
                "raw_line": u.raw_line,
                "concepts": [
                    {
                        "concept_id": c.concept_id,
                        "canonical_name": c.canonical_name,
                        "domain": c.domain,
                        "taxonomy_status": c.taxonomy_status,
                    }
                    for c in u.concepts
                ],
            }
            for u in units
        ],
        "concepts": [
            {
                "concept_id": c.concept_id,
                "canonical_name": c.canonical_name,
                "domain": c.domain,
                "taxonomy_status": c.taxonomy_status,
                "surface_form": c.surface_form,
            }
            for c in concepts_by_id.values()
        ],
        "candidates": candidates,
        "concept_first_order": concept_first_order,
    }


_OPEN_PROSE_RULES: list[tuple[str, str, re.Pattern[str], str]] = [
    ("prerequisite_of", "FWD", re.compile(
        r"\b(?:is|are)\s+(?:a\s+|an\s+|the\s+)?(?:mandatory\s+|core\s+|key\s+)?(?:prerequisite|foundation)\s+(?:for|of|to)\b",
        re.I,
    ), "open_prose_prereq_fwd"),
    ("prerequisite_of", "REV", re.compile(
        r"\b(?:strictly\s+|typically\s+)?requires?\b.*\bas\s+a\s+(?:mandatory\s+)?prerequisite\b",
        re.I,
    ), "open_prose_prereq_rev"),
    ("contrasts_with", "SYM", re.compile(
        r"\b(?:contrasts?\s+with|compared\s+(?:to|with)|versus|vs\.?|alternative\s+to|differs?\s+from)\b",
        re.I,
    ), "open_prose_contrast"),
]


def extract_open_prose_relations(
    paragraph: str,
    known_concepts: list[dict[str, Any]],
    prompt_injection_flagged: bool = False,
) -> list[dict[str, Any]]:
    """Extract explicit prose relations involving OPEN_DISCOVERED syllabus concepts (0 LLM tokens)."""
    if not known_concepts or len(paragraph) < 20:
        return []
    # Build longest-first matchers over all known concepts (INDEXED_REF + OPEN_DISCOVERED)
    patterns: list[tuple[int, dict[str, Any], re.Pattern[str]]] = []
    seen_names: set[str] = set()
    for c in known_concepts:
        cname = c["canonical_name"]
        low = cname.lower()
        if len(cname) < 3 or low in seen_names:
            continue
        seen_names.add(low)
        patterns.append((len(cname), c, re.compile(rf"(?<![\w-]){re.escape(cname)}(?![\w-])", re.I)))
    patterns.sort(key=lambda x: -x[0])

    hits: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for sent in re.split(r"(?<=[.!?])\s+|\n+", paragraph):
        s = sent.strip()
        if len(s) < 20 or s.endswith("?"):
            continue
        occupied = [False] * len(s)
        mentions: list[tuple[int, int, dict[str, Any]]] = []
        for _ln, cinfo, pat in patterns:
            for m in pat.finditer(s):
                st, en = m.start(), m.end()
                if any(occupied[st:en]):
                    continue
                for k in range(st, en):
                    occupied[k] = True
                mentions.append((st, en, cinfo))
        mentions.sort(key=lambda x: x[0])
        if len(mentions) < 2:
            continue
        for i in range(len(mentions) - 1):
            s1, e1, c1 = mentions[i]
            s2, e2, c2 = mentions[i + 1]
            if c1["concept_id"] == c2["concept_id"]:
                continue
            # Only emit here when at least one endpoint is OPEN_DISCOVERED (INDEXED_REF pairs are handled by v2 extractor)
            if c1["taxonomy_status"] == "INDEXED_REF" and c2["taxonomy_status"] == "INDEXED_REF":
                continue
            between = s[e1:s2]
            if len(between) > 120:
                continue
            for rel_type, direction, rpat, rname in _OPEN_PROSE_RULES:
                if rpat.search(between):
                    if direction == "FWD":
                        hc, tc = c1, c2
                    elif direction == "REV":
                        hc, tc = c2, c1
                    else:
                        hc, tc = sorted([c1, c2], key=lambda x: x["concept_id"])
                    key = (hc["concept_id"], tc["concept_id"], rel_type)
                    if key in seen_keys:
                        break
                    seen_keys.add(key)
                    hits.append({
                        "head_concept_id": hc["concept_id"],
                        "head_name": hc["canonical_name"],
                        "head_domain": hc["domain"],
                        "head_taxonomy_status": hc["taxonomy_status"],
                        "tail_concept_id": tc["concept_id"],
                        "tail_name": tc["canonical_name"],
                        "tail_domain": tc["domain"],
                        "tail_taxonomy_status": tc["taxonomy_status"],
                        "relation_type": rel_type,
                        "evidence_channel": "EXPLICIT_PROSE",
                        "entailment_prob": 0.85,
                        "contradiction_prob": 0.02,
                        "nuance_prob": 0.05,
                        "quote_span": s,
                        "prompt_injection_flagged": 1 if prompt_injection_flagged else 0,
                        "rule_name": rname,
                    })
                    break
    return hits


def extract_structured_text_from_html(path: Path) -> str:
    """Extract row-preserving syllabus text from HTML (keeps <tr> schedule rows intact with ' | ')."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    lines: list[str] = []
    seen: set[str] = set()

    # Keep table rows intact as pipe-separated lines so Week | Date | Lecture Topic stay aligned
    for tr in soup.find_all("tr"):
        cells = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"])]
        cells = [c for c in cells if c]
        if cells:
            row_txt = " | ".join(cells)
            if len(row_txt) >= 12 and row_txt not in seen:
                seen.add(row_txt)
                lines.append(row_txt)

    # Also capture non-table headings, paragraphs, and list items
    for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "dd"]):
        if elem.find_parent("tr") is not None:
            continue
        txt = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
        if len(txt) < 15:
            continue
        if txt not in seen:
            seen.add(txt)
            lines.append(txt)

    return "\n".join(lines)


def extract_structured_text_from_pdf(path: Path) -> str:
    """Extract line-preserving syllabus text from multi-course PDFs (reconstructs Module rows cleanly)."""
    import subprocess

    raw = ""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = [pg.extract_text() or "" for pg in reader.pages]
        raw = "\n\n".join(pages)
    except Exception:
        pass
    if not raw.strip():
        for flags in (["-layout"], []):
            try:
                res = subprocess.run(["pdftotext", *flags, str(path), "-"], capture_output=True, text=True)
                if res.returncode == 0 and res.stdout.strip():
                    raw = res.stdout
                    break
            except FileNotFoundError:
                continue
    if not raw.strip():
        raise RuntimeError(f"Could not extract text from PDF {path}")

    # Normalize vertical PDF module tables ("Module\nNo.\n1\nTitle...") into clean Module N: lines
    out_lines: list[str] = []
    raw_lines = [re.sub(r"\s+", " ", l).strip() for l in raw.splitlines()]
    i = 0
    in_module_table = False
    while i < len(raw_lines):
        ln = raw_lines[i]
        if not ln:
            i += 1
            continue
        if re.search(r"Course\s+(?:Code|Title)\s*[-–—:]", ln, re.I):
            in_module_table = False
            out_lines.append(ln)
            i += 1
            continue
        if re.fullmatch(r"Module(?:\s+No\.?)?", ln, re.I):
            in_module_table = True
            i += 1
            continue
        if re.search(r"^(?:Text\s*Books?|References?)\s*:|^(?:Course\s+Outcomes|Study\s+Material)\b", ln, re.I):
            in_module_table = False
        if in_module_table:
            m_mod = re.match(r"^(?P<num>[1-6])\s+(?P<rest>[A-Z][A-Za-z0-9 ,&/()\-]+)$", ln)
            if m_mod and len(m_mod.group("rest")) >= 4:
                body_parts = [m_mod.group("rest").strip()]
                j = i + 1
                while j < min(i + 4, len(raw_lines)):
                    nxt = raw_lines[j]
                    if not nxt or re.match(r"^[1-6]\s+[A-Z]", nxt) or re.search(r"https?://|AICTE|Industry\s+Mapping|Course\s+Code|International\s+Academia", nxt, re.I):
                        break
                    if len(nxt) <= 45 and not nxt.endswith("."):
                        body_parts.append(nxt)
                        j += 1
                    else:
                        break
                joined = re.sub(r"-\s+", "-", " ".join(body_parts))
                out_lines.append(f"Module {m_mod.group('num')}: {joined}")
                i = j
                continue
        out_lines.append(ln)
        i += 1

    return "\n".join(out_lines)
