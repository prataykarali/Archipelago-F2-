"""
Archipelago F2 v6.8 — Precision-First, Abstention-Aware Syllabus Outline Parser (0 LLM Tokens).

Builds on v6.7 with six additional generalizable precision upgrades validated across Dev-46:
  1. Multi-Line Prerequisite Section-Boundary & Negation Hardening: Immediately abstains on
     adjective-modified prerequisite negations (`No official prerequisites`, `No formal prerequisites`)
     and terminates multi-line `Prerequisites` scanning at syllabus template/logistics headers
     (`Units earned`, `Course Details`, `[Enter credits ...]`, `● Lecture on ...`, `● Location:`).
  2. Trailing Inline Deadline Stripping: Strips trailing `Due - ...` / `Due on ...` / `Due by ...`
     submission clauses from schedule cells before classification and concept extraction.
  3. Textbook Chapter Citation Stripping: Expands trailing reference stripping to `Chap.` / `Chaps.`
     and author-initial prefixes (`J&M Chap 3`, `CLRS Ch. 4`, `J&M Chap 5 & 7`).
  4. Project Proposal / Milestone Admin Filtering: Filters `Project Proposal`, `Project Milestone`,
     and `Proposal` as non-topic administrative slots and prevents `Project ` prefix stripping from
     stranding bare `Proposal`.
  5. Duplicate Schedule Pass Deduplication: Suppresses secondary repeated schedule passes (e.g.,
     summary `Week 1..13` followed by detailed `## Week 1..13` in the same course block) without
     affecting legitimate multi-lecture weeks.
  6. Double-Ampersand Splitting & Contrast Symmetry Guard: Splits `&&` typos cleanly alongside `&`,
     and guards inline `vs.` contrast extraction against PDF-merged asymmetric run-on tails
     (`Bias vs. Variance Polynomial Regression`).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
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


def _normalize_unicode_text(text: str) -> str:
    """Normalize Unicode ligatures (e.g. 'ﬂows' -> 'flows'), NBSP, and compatibility forms."""
    s = unicodedata.normalize("NFKC", text)
    s = s.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "").replace("\u00b6", " ")
    # Normalize curly dashes/quotes to consistent punctuation while keeping hyphen semantics clear
    s = s.replace("\u2013", "-").replace("\u2014", " — ")
    # Unwrap simple inline MathJax/LaTeX math delimiters (e.g. "\(k\) -NNs" -> "k-NNs", "$O(n)$" -> "O(n)")
    s = re.sub(r"\\\(([A-Za-z0-9_^{} +\-*/=.,()]{1,24})\\\)", r"\1", s)
    s = re.sub(r"\$([A-Za-z0-9_^{} +\-*/=.,()]{1,24})\$", r"\1", s)
    s = re.sub(r"\b([A-Za-z])\s+-([A-Za-z]{2,})\b", r"\1-\2", s)
    # Separate PDF table-glued M/D numeric dates from immediately following capitalized topic text (e.g. "8/23Why" -> "8/23 Why")
    s = re.sub(r"(?<![A-Za-z0-9/])((?:1[0-2]|[1-9])/(?:[12]\d|3[01]|[1-9]))(?=[A-Z!][A-Za-z-])", r"\1 ", s)
    return s


# ---------------------------------------------------------------------------
# Administrative / Break / Exam / Presentation / Speaker Filtering Rules
# ---------------------------------------------------------------------------
_BENIGN_EXAM_BOUNDARY_NOTE_RE = re.compile(
    r"\(\s*(?:"
    r"(?:last|first|final)\s+lecture\s+(?:on|before|for|covered\s+on)\s+(?:the\s+)?(?:midterm|final|exam|quiz)\s*\d*|"
    r"(?:(?:will\s+)?not\s+be\s+(?:part\s+of|on|covered\s+(?:on|in))|(?:not\s+)?(?:on|covered\s+(?:on|in)))\s+(?:the\s+)?(?:midterm|final|exam|quiz)\s*\d*|"
    r"time\s+permitting|if\s+time\s+permits|tentative|optional|subject\s+to\s+change|"
    r"(?:html|pdf|class|blank|lecture)\s+notes?|"
    r"same\s+notes\s+as\s+[^)]{1,40}|"
    r"reading\s*\d*(?:\s*,\s*reading\s*\d*)*"
    r")\s*\)",
    re.I,
)

# Bracketed resource/link tags such as "[Blank: ]", "[ Class Notes ]", "[Slides]", "[PDF]"
_BRACKET_RESOURCE_TAG_RE = re.compile(
    r"\[\s*(?:"
    r"(?:blank|class\s+notes?|lecture\s+notes?|notes?|slides?|pdf|pptx?|video|videos?|"
    r"recording|recordings?|handout|handouts?|reading|readings?|solutions?|code|demo|"
    r"annotated|inked|optional|zoom|panopto|youtube|transcript|worksheet|colab)"
    r"(?:\s*[:/|;,-]\s*[^\]]*)?"
    r"|[:/|;,-]*"
    r")\s*\]",
    re.I,
)

# Trailing inline exam/test/quiz clause appended to a substantive lecture topic (e.g. "Main Memory. Test 1.")
_TRAILING_INLINE_EXAM_RE = re.compile(
    r"(?:[.;,|]\s+)(?:(?:test|exam|midterm|quiz)\s*\d+|final\s+exam|midterm\s+exam)\.?\s*$",
    re.I,
)


def _strip_benign_schedule_notes(text: str) -> str:
    """Remove harmless parenthetical annotations, bracketed resource tags, and inline quiz/test/remark notices."""
    s = _BRACKET_RESOURCE_TAG_RE.sub(" ", text)
    s = _BENIGN_EXAM_BOUNDARY_NOTE_RE.sub(" ", s)
    # Strip inline quiz-with-clock-time notices (e.g. "Quiz 1 , from 3 to 4 PM. Disjoint sets.")
    # ONLY when substantive topic text remains afterward.
    m_qz = re.search(
        r"\bquiz\s*#?\d*\s*(?:[,:-]\s*)?(?:from\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s*(?:to|-|–|—)\s*\d{1,2}(?::\d{2})?\s*(?:am|pm)?\.?\s*",
        s,
        re.I,
    )
    if m_qz:
        candidate = (s[:m_qz.start()] + " " + s[m_qz.end():]).strip(" .,:;-–—|")
        if len(candidate) >= 4:
            s = candidate
    # Strip trailing non-observed holiday remarks or competition/exam remarks after a substantive topic
    m_rem = re.search(
        r"\b(?:(?:labor|memorial|veterans?|mlk|president'?s|columbus|indigenous\s+peoples'?)\s+day\s+not\s+observed"
        r"|in-?class\s+ctf(?:[\s,;]+written\s+final)?)\b.*$",
        s,
        re.I,
    )
    if m_rem and len(s[:m_rem.start()].strip(" .,:;-–—|")) >= 4:
        s = s[:m_rem.start()]
    # Strip trailing inline "Main Memory. Test 1." ONLY when a substantive topic precedes it
    m_tr = _TRAILING_INLINE_EXAM_RE.search(s)
    if m_tr and len(s[:m_tr.start()].strip(" .,:;-–—|")) >= 4:
        s = s[:m_tr.start()]
    # Strip leading "Review Homework #N & begin ..." / "Review HW #N; ..." housekeeping prefixes when a substantive topic follows
    m_rhw = re.match(
        r"^(?:review\s+(?:homework|hw|assignment|problem\s+set|ps|pa|lab|quiz|exam)\s*#?\d*\s*"
        r"(?:[;&,]\s*(?:(?:begin|start)\s+)?|\band\s+(?:(?:begin|start)\s+)?))(.+)$",
        s,
        re.I,
    )
    if m_rhw and len(m_rhw.group(1).strip(" .,:;-–—|")) >= 4:
        s = m_rhw.group(1).strip()
    # Strip leading "No Monday lecture — Patriots' Day; Distributed systems" prefix when a substantive topic follows
    m_nwl = re.match(
        r"^(?:[^;:]{1,30}:\s*)?no\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+(?:lecture|class)(?:es)?\s*"
        r"(?:[—\-–:,]\s*[^;]{0,50})?;\s*(.+)$",
        s,
        re.I,
    )
    if m_nwl and len(m_nwl.group(1).strip(" .,:;-–—|")) >= 4:
        s = m_nwl.group(1).strip()
    # Strip trailing "; AAG Week: No Thursday class" / "; No Friday lecture" notice when a substantive topic precedes it
    m_twl = re.search(
        r";\s*(?:[^;:]{1,30}:\s*)?no\s+(?:(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+)?(?:lecture|class)(?:es)?\b.*$",
        s,
        re.I,
    )
    if m_twl and len(s[:m_twl.start()].strip(" .,:;-–—|")) >= 4:
        s = s[:m_twl.start()].strip()
    # Strip trailing standalone TA / "; TA;" markers from lecture lines (e.g. "Debate (in class) TA", "HTML Basics; TA; ...")
    s = re.sub(r";\s*TA\b\s*(?:;|$)", "; ", s)
    s = re.sub(r"\s+\bTA\b\s*$", "", s)
    # Strip trailing inline slide-link echoes (e.g. "Return-oriented programming L13 Return-oriented Programming Hw")
    m_sl = re.search(r"\s+L0?\d{1,2}\s+[A-Z].*$", s)
    if m_sl and len(s[:m_sl.start()].strip(" .,:;-–—|")) >= 6:
        s = s[:m_sl.start()].strip()
    # Strip trailing tabular homework/assignment/quiz column markers appended to a topic (e.g. "External Data: JSON HW 5: Getting Data" or bare "Hw" / "Hw12 Hw13")
    m_thw = re.search(
        r"\s+(?:(?:quiz|project\s+update\s*\d*)\s+)?(?:hw|homework|pset|problem\s+set|assignment)\s*#?\d+(?:\s*:.*)?$",
        s,
        re.I,
    )
    if m_thw and len(s[:m_thw.start()].strip(" .,:;-–—|")) >= 4:
        s = s[:m_thw.start()].strip()
    m_bhw = re.search(r"(?:\s+\bhw\d*\b)+\s*$", s, re.I)
    if m_bhw and len(s[:m_bhw.start()].strip(" .,:;-–—|")) >= 4:
        s = s[:m_bhw.start()].strip()
    # Strip trailing tabular "Read 1, Ex. 1.1 ..." assignment columns
    m_rd = re.search(r"\s+Read\s+\d+(?:,\s*.*)?$", s)
    if m_rd and len(s[:m_rd.start()].strip(" .,:;-–—|")) >= 4:
        s = s[:m_rd.start()].strip()
    # Strip trailing assignment/paper/essay/proposal due-date suffixes (", Paper 3 due Thursday", ", Creative Project Proposal Due Thursday")
    m_due = re.search(
        r"(?:,\s*|;\s*|\s+)(?:(?:creative\s+)?project\s+(?:proposal|report|presentation|paper)|paper|essay|report|proposal|milestone|deliverable|lab|quiz|exam)\s*#?\d*\s+(?:is\s+)?(?:due|out|released?|assigned|posted)\b.*$",
        s,
        re.I,
    )
    if m_due and len(s[:m_due.start()].strip(" .,:;-–—|")) >= 4:
        s = s[:m_due.start()].strip()
    return re.sub(r"\s+", " ", s).strip(" ;")


# Explicit holiday / break / exam / no-lecture slots (strictly bridgeable under continuity gate)
_BRIDGEABLE_BREAK_OR_EXAM_RE = re.compile(
    r"(?:^(?:break|recess|cancel(?:l)?ed|finals?)\s*$|"
    r"\*{2,}\s*(?:final|midterm)\b|"
    r"\b(?:"
    r"(?:spring|winter|fall|autumn|february|october|mid-?semester|reading|study|academic|thanksgiving|easter)\s+(?:break|recess)|"
    r"(?:one|two|three|1|2|3)[-\s]+week\s+(?:break|recess)|"
    r"(?:reading|study|wellness|hacking|election)\s+(?:day|period)|thanksgiving(?:\s+(?:day|holiday|recess))?|labor\s+day|labour\s+day|"
    r"good\s+friday|easter\s+(?:monday|friday|sunday|holiday|week)|ascension(?:\s+day)?|pentecost|whit\s+monday|king'?s\s+day|boxing\s+day|"
    r"president'?s\s+day|patriot'?s\s+day|memorial\s+day|veterans?\s+day|mlk\s+day|"
    r"martin\s+luther\s+king(?:\s+jr\.?)?\s+day|indigenous\s+peoples'?\s+day|columbus\s+day|"
    r"juneteenth|independence\s+day|university\s+holiday|national\s+holiday|academic\s+holiday|"
    r"holiday|snow\s+day|no\s+(?:(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+)?(?:lecture|class|exercise|tutorial|recitation|seminar|lab)(?:e?s)?|"
    r"class(?:es)?\s+cancel(?:l)?ed|lecture(?:s)?\s+cancel(?:l)?ed|"
    r"mid-?term(?:\s*\d+)?(?:\s*(?:exam|examination|test|review|ctf))?|"
    r"written\s+(?:mid-?term|final)|finals?\s+week|final\s*ctf|"
    r"final\s+(?:exams?|examinations?|review)|exam\s*(?:\d+|week|day|prep|review)|"
    r"(?:mock|practice|sample)\s+(?:exam|midterm|final|test)|"
    r"test\s*\d+\b|in-?class\s+exam|practice\s+final|"
    r"make-?up\s+(?:session|day|class|lecture)|review\s+(?:session|day|class|lecture)|"
    r"(?:^|\b)revision(?:\s+(?:session|day|class|lecture|week))?|q\s*&\s*a|"
    r"examples?\s*(?:\+|and|&)\s*recitation"
    r")\b|^(?:examples?\s*(?:\+|and|&)\s*)?recitation(?:\s*(?:session|day|class|\d+))?\s*$)",
    re.I,
)

# Non-topic presentation / guest-speaker-only / event slots (NOT bridgeable as holidays/exams)
_NON_TOPIC_PRESENTATION_RE = re.compile(
    r"(?:^(?:recap|presentations?|debate|revision)\s*$|"
    r"\b(?:"
    r"(?:final\s+|student\s+|team\s+|group\s+|class\s+|course\s+)?project\s+"
    r"(?:presentations?|proposals?|milestones?|check-?ins?|pitches?|updates?|reports?|abstracts?|work(?:\s+time)?|meetings?|match\s+day|selection|"
    r"(?:(?:topic|idea|proposal|report|paper|deliverable|checkpoint|milestone)\s+)?(?:due|released?|assigned|out|posted|submissions?))|"
    r"(?:proposal|eda|group|team)\s+meetings?|"
    r"in-?class\s+(?:exercise|exercises|activity|activities|debate|debates|workshop)|"
    r"begin\s+in\s+class\b|debate\s*\(\s*in\s+class\s*\)|"
    r"final\s+(?:presentations?|reports?|papers?(?:\s+due)?)|written\s+reports?|student\s+presentations?|poster\s+(?:session|presentations?|day)|"
    r"current\s+research\s+talks?|student\s+talks?|invited\s+talks?|lightning\s+talks?|"
    r"seminar\s+by\b|guest\s+lecture(?:\s+(?:[ivx]+|\d+))?\s*$|"
    r"(?:review|preview)\s+of\s+(?:[a-z]{2,5}\s*)?\d{3,4}[a-z]?\b|course\s+(?:review|recap|summary)\b|final\s+recap\b|"
    r"flexible\s+slots?\b|bringing\s+it\s+all\s+together\b|\btbd\b|\btba\b|"
    r"attendance\s+optional|optional\s+attendance|special\s+topic(?:\s+or\s+slack)?|"
    r"(?:slack|catch-?up|buffer|overflow)\s+(?:day|lecture|week|session|time)|finish\s+previous\s+topics?|"
    r"wrapping\s+up\s*/\s*project\s+work(?:\s+time)?|"
    r"project\s+demos?|demo\s+day|final\s+projects?|course\s+wrap-?up|class\s+wrap-?up|project\s+help"
    r")\b)",
    re.I,
)

_ADMIN_LINE_RE = re.compile(
    r"\b(?:"
    r"(?:spring|winter|fall|autumn|february|october|mid-?semester|reading|study|academic|thanksgiving|easter)\s+(?:break|recess)|"
    r"(?:one|two|three|1|2|3)[-\s]+week\s+(?:break|recess)|"
    r"(?:reading|study|wellness|hacking)\s+(?:day|period)|thanksgiving|labor\s+day|labour\s+day|"
    r"good\s+friday|easter\s+(?:monday|friday|sunday|holiday|week)|ascension(?:\s+day)?|pentecost|whit\s+monday|king'?s\s+day|boxing\s+day|"
    r"president'?s\s+day|patriot'?s\s+day|memorial\s+day|veterans?\s+day|mlk\s+day|"
    r"holiday|snow\s+day|no\s+(?:(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\s+)?(?:lecture|class|exercise|tutorial|recitation|seminar|lab)(?:e?s)?|"
    r"class(?:es)?\s+cancel(?:l)?ed|lecture(?:s)?\s+cancel(?:l)?ed|"
    r"(?:first|last)\s+day\s+of\s+(?:regular\s+)?classes|drop\s+deadline|"
    r"course\s+withdrawal|withdrawal\s+deadline|final\s+(?:report|paper)\s+due|practice\s+final|"
    r"suggested\s+readings?\b|"
    r"midterm\s*\d*\s*(?:exam|review|ctf)?|final\s*(?:exams?|review|ctf)|finals?\s+week|exam\s+prep|test\s*\d+\b|"
    r"quiz\s*\d*\s+(?:due|released?|out|posted|available|handout|assigned|submission)|"
    r"office\s+hours|academic\s+integrity|course\s+policies|grading\s+policy|"
    r"late\s+policy|slip\s+minutes|anonymous\s+feedback|regrade|"
    r"hw\s*#?\d+\s+(?:due|released?|out|posted|available|handout|assigned|submission)|"
    r"pa\s*#?\d+\s+(?:due|released?|out|posted|available|handout|assigned|submission)|"
    r"ps\s*#?\d+\s+(?:due|released?|out|posted|available|handout|assigned|submission)|"
    r"(?:paper|essay)\s*#?\d+\s+(?:due|released?|out|posted|available|handout|assigned|submission)|"
    r"(?:review|preview)\s+of\s+(?:hw|pa|ps|homework|assignment|problem\s+set|project|lab|exam|midterm|quiz)\s*#?\d*|"
    r"(?:review|preview)\s+of\s+(?:[a-z]{2,5}\s*)?\d{3,4}[a-z]?\b|course\s+(?:review|summary)\b|"
    r"attendance\s+optional|optional\s+attendance|special\s+topic(?:\s+or\s+slack)?|"
    r"(?:slack|catch-?up|buffer|overflow)\s+(?:day|lecture|week|session|time)|finish\s+previous\s+topics?|"
    r"programming\s+assignment\s*#?\d*|problem\s+set\s*#?\d*|query\s+quiz|"
    r"(?:module|unit|lab|week)\s*\d+(?:/\d+)?\s+assignment\b|assignment\s*(?:\(#?\d+\))?\s+due\b|"
    r"project\s*\d+\s+(?:due|released?|out|posted|available|handout|assigned|submission)|"
    r"assignment\s*\d+\s+(?:due|released?|out|posted|available|handout|assigned|submission)|"
    r"(?:final\s+|student\s+|team\s+|group\s+|class\s+|course\s+)?project\s+"
    r"(?:presentations?|proposals?|milestones?|check-?ins?|pitches?|updates?|reports?|abstracts?|work(?:\s+time)?|meetings?|match\s+day|selection|"
    r"(?:(?:topic|idea|proposal|report|paper|deliverable|checkpoint|milestone)\s+)?(?:due|released?|assigned|out|posted|submissions?))|"
    r"(?:proposal|eda|group|team)\s+meetings?|"
    r"final\s+(?:presentations?|reports?|papers?)|written\s+reports?|student\s+presentations?|poster\s+(?:session|presentations?)|"
    r"current\s+research\s+talks?|student\s+talks?|invited\s+talks?|lightning\s+talks?|seminar\s+by\b|"
    r"final\s+projects?|tutorial\s+session|review\s+session|q\s*&\s*a(?:\s+lab)?|"
    r"examples?\s*(?:\+|and|&)\s*recitation|"
    r"review\s*(?:\+|and|&|/)\s*examples?|"
    r"(?:work|project\s+work|lab\s+work|coding)\s+day|"
    r"(?:live|interactive|full\s+workflow|in-?class|code)\s+(?:demos?|examples?|walkthroughs?)|"
    r"(?:guided|in-?class|hands-?on)\s+walkthrough\b|"
    r"make-?up\s+(?:session|day|class|lecture)|"
    r"discussion\s*\d+|vitamin\s*\d+"
    r")\b",
    re.I,
)

_STOP_TOPIC_PHRASES = frozenset({
    "introduction", "intro", "introductions", "course intro", "course introduction", "introduction to the course",
    "course info", "course information", "course welcome", "welcome",
    "introduction/fundamentals", "introduction/fundamentals 1", "fundamentals 1", "fundamentals 2",
    "class intro", "class introduction", "class overview", "class logistics", "class policies",
    "course tools", "setting up at home", "syllabus & introductions", "overview and background knowledge",
    "class overview and background knowledge", "background knowledge", "motivation",
    "installation guide", "installation guides",
    "overview", "course overview", "course logistics", "logistics", "syllabus",
    "review", "review session", "final review", "midterm review", "exam review", "revision",
    "recap", "course recap", "final recap", "break", "recess", "fall recess", "spring recess",
    "good friday", "easter monday", "two week break", "one week break", "no exercise", "no tutorial",
    "canceled", "cancelled", "finals", "final exam", "final exams", "finals week", "final week", "course summary",
    "flexible slots", "flexible slots / tbd", "bringing it all together",
    "last day of classes", "last day of regular classes", "first day of classes",
    "summary", "conclusion", "wrap-up", "wrap up", "wrapup", "course wrapup",
    "work day", "live demo", "interactive example", "full workflow demo", "review + example", "demo", "walkthrough",
    "wrapping up/project work time", "project work time",
    "in-class exercise", "in-class exercises", "in class exercise", "begin in class",
    "debate", "debate (in class)", "debate ta", "project match day", "crcd tutorial",
    "guest lecture", "guest lecturer", "guest speaker", "guest talk",
    "current research talks", "student talks", "invited talks", "lightning talks", "seminar",
    "attendance optional", "optional attendance", "special topic", "special topics",
    "advanced topic", "advanced topics", "additional topics", "selected topics",
    "special topic or slack", "slack", "slack day", "finish previous topics", "catch up", "catch-up",
    "buffer", "buffer day", "overflow", "representative problems",
    "project presentation", "project presentations", "final presentation", "final presentations",
    "presentation", "presentations", "mini-presentation", "mini-presentations", "mini presentation", "mini presentations",
    "final report", "written report", "final paper", "final paper due",
    "proposal meeting", "eda meeting", "project meeting", "group meeting", "team meeting",
    "project proposal", "project proposals", "proposal", "proposals",
    "project milestone", "project milestones", "project pitch", "project report", "project work",
    "project released", "project due", "project topic due",
    "student presentation", "student presentations", "poster session", "demo day",
    "final projects", "final project", "project", "projects", "project help",
    "practical tips", "custom and default", "custom", "default", "tutorial", "tutorial session",
    "python review session", "pytorch tutorial session", "recitation",
    "homework", "assignment", "lab", "quiz", "exam", "exams", "midterm", "final", "test",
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
    "continued", "time", "location", "social", "language", "instructor", "speaker", "guest",
    "miscellaneous", "recording", "slides / recording", "no lecture", "no class",
    "class canceled", "class cancelled", "lecture canceled", "lecture cancelled",
    "lecture notes", "handwritten", "solutions", "worksheet", "study day", "q&a", "q & a",
    "makeup session", "make-up session", "getting to know each other", "looking to the future",
    # Bare generic fragments that should never stand alone as concepts
    "divide", "conquer", "analysis", "more", "part", "part 1", "part 2", "part 3", "part i", "part ii",
    "basics", "fundamentals", "advanced",
    "problem-solving", "problem solving", "concepts", "motivating examples", "examples",
    "applications", "practice", "exercises",
})

_STOP_TOPIC_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:suggested\s+)?readings?\s*:|"
    r"class\s+policies\s*:|"
    r"course\s+policies\s*:|"
    r"preparation\s*:|"
    r"assigned\s*:|"
    r"due\s*:|"
    r"slides?\s*:|"
    r"videos?\s*:|"
    r"notes?\s*:|"
    r"homework\s+\d+\s*:?\s*|homework\s*:\s*|"
    r"assignment\s+\d+\s*:?\s*|assignment\s*:\s*|"
    r"project\s+\d+\s*:?\s*|"
    r"project\s*:\s*|"
    r"lab\s+\d+\s*:?\s*|lab\s*:\s*|"
    r"discussion\s+\d+\s*:?\s*|discussion\s*:\s*|"
    r"part\s+(?:\d+|[ivx]+)\s*[.:,-]\s*|"
    r"\(\s*more\s*\)\s*|"
    r"course\s+info(?:rmation)?\s*[+&/]\s*|"
    r"start(?:ing)?\s+(?:on|with)\s+|"
    r"begin(?:ning)?\s+(?:on|with)\s+|"
    r"finish(?:ing)?\s+up\s+|"
    r"wrap(?:ping)?\s+up\s+|"
    r"continu(?:e|ing)\s+(?:with|on)\s+|"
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
    r"evolution\s+of\s+|"
    r"(?:introduction|intro\.?)\s+to\s+|"
    r"(?:introduction|intro\.?|overview)\s*[+&/]\s*|"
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

# Cut trailing metadata tails in course schedule cells (Readings, Slides, Assigned, Videos, Due -, Chap/Ch X, etc.)
_TRAILING_META_RE = re.compile(
    r"(?:"
    r"\b(?:Suggested\s+Readings?|Readings?|Preparation|Assigned|"
    r"Homework|Release\s+Homework|Release\s+Project|Lecture\s+Video|Discussion\s+\d+|"
    r"(?:Excel\s+|Python\s+|R\s+|Lab\s+)?(?:Assgnmts?|Assgmts?|Asgns?|Assmts?)|"
    r"Course\s+Materials|Deadlines?|Time\s+\d|Location\s+|NOTE\s*:|IIR\s+chapter|"
    r"A&D\s+Ch|Industry\s+Mapping|Study\s+Material|Text\s*Books?|(?<!-)References(?:\s*:|\s*$)|"
    r"AICTE-prescribed|CO\d\b|PO\d\b)\b"
    r"|\bDue\s*(?:[-–—:]|\bon\b|\bby\b|\bat\b|\()"
    r"|(?:[.,;|]\s*|\s+)(?:[A-Z]{1,4}(?:\s*&\s*[A-Z]{1,4})?\s+)?\b(?:Sections?|Secs?\.?|Chapters?|Chaps?\.?|Chs?\.?)\s+\d+(?:\.\d+)*\b"
    r"|\b(?:Videos?|Slides?|Notes?)\s*(?:[:\[(]|/|\|)"
    r"|\b(?:Videos?|Slides?|Notes?)\s+(?:[A-Z]{2,5}\s*(?::|\()|Act\s+\d+|PDF\b|PPTX?\b|(?:Lecture|Lec|Week|Module)\s+\d+)"
    r"|[,;|–—]\s*(?:Videos?|Slides?|Notes?)\b"
    r"|\b(?:Lecture\s+)?(?:Slides?|Notes?)\s*$"
    r"|\[[^\]]*(?:slides|notes|pdf|pptx|colab|worksheet|solutions|video)[^\]]*\]"
    r"|https?://\S+"
    r").*$",
    re.I,
)

_MONTH_PATTERN = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\.?"
)

_DATE_TOKEN_RE = re.compile(
    r"\b(?:"
    r"\d{1,2}:\d{2}(?:\s*(?:am|pm))?(?:\s*[-–—]\s*\d{1,2}:\d{2}(?:\s*(?:am|pm))?)?|"
    r"(?:mon|tue|tues|wed|thu|thurs|fri|sat|sun)\.?\s*"
    rf"(?:\d{{1,2}}/\d{{1,2}}|{_MONTH_PATTERN}\s*\d{{1,2}}(?:st|nd|rd|th)?(?:\s*[-–—]\s*\d{{1,2}})?)?|"
    rf"{_MONTH_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s*[-–—]\s*(?:{_MONTH_PATTERN}\s+)?\d{{1,2}}(?:st|nd|rd|th)?)?(?:,?\s*\d{{4}})?|"
    rf"\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_PATTERN}(?:,?\s*\d{{4}})?|"
    r"\d{1,2}/\d{1,2}(?:/\d{2,4})?"
    r")\b",
    re.I,
)

_PURE_DATE_PHRASE_RE = re.compile(
    rf"^(?:{_MONTH_PATTERN}|\d{{1,2}}(?:st|nd|rd|th)?|\d{{4}}|mon|tue|tues|wed|thu|thurs|fri|sat|sun|[\s,./–—-])+$",
    re.I,
)

_UNIT_HEADER_RE = re.compile(
    r"^(?:[•●▪◦\-*]\s*)?(?P<kind>Weeks?|Wk|Module|Unit|Lecture|LEC|Lec|Topic|Chapter|Part|Session)"
    r"(?:\s*[-–—]\s*|\s*)(?:No\.?\s*)?(?P<num>\d{1,2})(?:\s*(?:[-–—]|to|and|&)\s*(?P<num_end>\d{1,2}))?"
    r"(?:\s*\((?P<paren>[^)]{1,60})\))?"
    r"(?:"
    r",\s*(?:\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?(?:\s+\d{4})?"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:,?\s+\d{4})?"
    r"|\d{1,2}/\d{1,2}(?:/\d{2,4})?)"
    r"(?:\s*(?:&|and|-|–|—|to|,)\s*(?:\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?(?:\s+\d{4})?"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:,?\s+\d{4})?"
    r"|\d{1,2}/\d{1,2}(?:/\d{2,4})?))?"
    r"\s*(?:[:|]|[-–—]+)\s*"
    r"|\s*(?:(?:[:.|]|[-–—]+)\s*|\s+)"
    r")(?P<body>.+)$",
    re.I,
)

# Inline schedule cell markers such as "feb 3 LEC 1 (rtm): Introduction ..." or "April 7 Lecture 1. Groups"
_INLINE_LEC_RE = re.compile(
    r"\b(?P<kind>LEC|Lecture|Module|Unit|Week)\s*(?P<num>\d{1,2})"
    r"(?:\s*\([^)]{1,45}\))?\s*(?:[:.]|[-–—]+)\s*(?P<body>.+)",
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
    "RPC", "RPCS", "GFS", "HDFS", "DHT", "BFT", "PBFT", "SUNDR", "FARM", "RAFT", "PAXOS",
    "OS", "CPU", "CPUS", "GPU", "GPUS", "RAM", "TLB", "TLBS", "MMU", "DMA", "IPC",
    "TCP", "UDP", "IP", "IPV4", "IPV6", "HTTP", "HTTPS", "TLS", "SSL", "DNS", "BGP", "PKI",
    "NAT", "DHCP", "ARP", "CIDR", "ICMP", "QUIC", "SSH", "VLAN", "IPOAC",
    "NFS", "VFS", "RAID", "IO", "I/O", "API", "APIS", "DAC", "MAC", "IOS",
    "NLP", "IR", "ML", "AI", "DL", "RL", "RLHF", "RLVR", "SFT", "DPO",
    "LLM", "LLMS", "RAG", "BM25", "BM25F", "TF-IDF", "VSM", "RNN", "RNNS", "LSTM", "LSTMS",
    "GRU", "CNN", "CNNS", "GNN", "GNNS", "GAN", "VAE", "BERT", "GPT", "SSM", "SSMS",
    "MOE", "ROPE", "HNSW", "FAISS", "RRF", "SVM", "KNN", "PCA", "SVD", "SGD", "MCMC",
    "HMM", "CRF", "MDP", "FFT", "DFT", "LTI", "DSP", "FIR", "IIR",
    "OOP", "DBMS", "RDBMS", "OLTP", "OLAP", "KV", "AWS", "MAPREDUCE", "ZOOKEEPER",
    "SPANNER", "MEMCACHED", "LAMBDA", "SHARDING", "CONCURRENCY", "DEADLOCK", "SCHEDULING",
    "VIRTUAL MEMORY", "PAGING", "CACHING", "THREADS", "PROCESSES", "FILE SYSTEMS",
    "SIGNALS", "SYSTEMS", "FOURIER", "LAPLACE", "Z-TRANSFORM", "Z-TRANSFORMS", "SAMPLING",
    "BST", "BSTS", "AVL", "ADT", "ADTS", "DAG", "DAGS", "DFS", "BFS", "MST", "LSH", "REST",
    "LRU", "FIFO", "ELF", "ISA", "ALU", "SSD", "HDD", "NVME", "MPI", "CUDA", "TPU",
    "SAT", "SMT", "CFG", "DFA", "NFA", "PDA", "SSA", "AST", "JIT", "JVM", "WASM",
    "ACL", "RBAC", "AES", "RSA", "SHA", "HMAC", "XSS", "CSRF", "VMS", "DOM", "CSS",
    "XML", "HTML", "JSON", "C++", "C#",
    "GIS", "GPS", "DNA", "RNA", "PCR", "MRI", "EEG", "NMR", "CAD", "FEM",
    "ODE", "PDE", "OLS", "GLS", "GLM", "SEM", "EDA",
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
    raw_slot_idx: int = 0
    is_continuation: bool = False
    unit_end_num: int = 0


_NON_SPEAKER_TOPIC_WORDS = frozenset({
    "system", "systems", "network", "networks", "model", "models", "graph", "graphs",
    "tree", "trees", "memory", "storage", "query", "queries", "index", "indexing", "design", "theory",
    "learning", "search", "data", "language", "languages", "algorithm", "algorithms",
    "protocol", "protocols", "database", "databases", "security", "kernel", "kernels", "compiler",
    "compilers", "lecture", "module", "unit", "week", "part", "section", "topic", "overview", "intro",
    "introduction", "linear", "algebra", "calculus", "probability", "statistics", "machine",
    "deep", "neural", "natural", "distributed", "operating", "virtual", "parallel",
    "concurrent", "concurrency", "relational", "transaction", "transactions", "consensus",
    "replication", "fault", "tolerance", "vector", "vectors", "information", "retrieval",
    "software", "engineering", "quantum", "computing", "computer", "architecture", "formal",
    "verification", "cache", "caching", "consistency", "process", "processes", "management", "thread",
    "threads", "socket", "sockets", "file", "files", "scheduling", "deadlock", "synchronization",
    "encryption", "cryptography", "attention", "transformer", "transformers", "recurrent", "reinforcement",
    "self", "supervised", "unsupervised", "pretraining", "fine", "tuning", "tokenization",
    "interpretability", "multimodality", "final", "project", "projects", "guest", "special",
    "topics", "sort", "sorts", "sorting", "topo", "hashing", "heaps", "heap", "queues", "queue",
    "stacks", "stack", "paths", "path", "flows", "flow", "cuts", "cut", "greedy", "dynamic",
    "programming", "divide", "conquer", "reductions", "approximation", "randomized",
    "randomness", "bandits", "clustering", "classification", "regression", "decision",
    "boosting", "bagging", "ensembles", "regularization", "optimization", "submodular",
    "recommender", "advertising", "blockchain", "web", "page", "pages", "static", "scaling",
    "asynchronous", "client", "clients", "server", "servers", "sessions", "networking", "parallelism",
    "prefix", "mutual", "exclusion", "race", "conditions", "binary", "balanced", "priority",
    "symbol", "tables", "table", "hash", "elementary", "geometric", "applications", "multiplicative",
    "weights", "string", "strings", "trie", "tries", "compression", "streaming", "streams",
    "embeddings", "embedding", "markov", "hidden", "support", "backpropagation", "gradient", "descent",
    "combinatorics", "complexity", "automata", "grammars", "logic", "proofs", "java",
    "python", "rust", "linux", "cloud", "serverless", "containers", "microservices",
    "ethics", "fairness", "privacy", "safety", "alignment", "evaluation", "benchmarks",
    "graphics", "vision", "robotics", "speech", "audio", "multimodal", "agents", "planning",
    "inference", "sampling", "bayesian", "bayes", "naive", "graphical", "causal", "federated",
    "adversarial", "differential", "convex", "stochastic", "spectral", "dimensionality", "reduction",
    "community", "detection", "frequent", "itemsets", "mining", "locality", "sensitive",
    "digraphs", "spanning", "topological", "shortest", "maxflow", "maxflows", "mincut",
    "mincuts", "quicksort", "mergesort", "heapsort", "radix", "bloom", "filter", "filters", "sketch",
    "sketches", "b-trees", "avl", "red-black", "kd-trees", "quadtrees", "skip", "list", "lists",
    "linked", "array", "arrays", "pointer", "pointers", "recursion", "asymptotics", "amortized",
    "recurrences", "shapley", "gale", "dijkstra", "bellman", "ford", "kruskal", "prim", "floyd",
    "warshall", "selinger", "paxos", "raft", "mapreduce", "spark", "pagerank", "word2vec", "bert",
    "dark", "auctions", "ads", "rest", "apis", "flask", "react", "html", "css", "javascript",
    "join", "joins", "lock", "locks", "buffer", "pool", "log", "logging", "recovery", "packet",
    "routing", "congestion", "cipher", "matrix", "matrices", "tensor", "layer", "layers", "loss",
    "edge", "edges", "node", "nodes", "vertex", "vertices", "cycle", "cycles", "set", "sets",
    "map", "maps", "clock", "clocks", "lamport", "quorum", "shard", "sharding", "replica", "gossip",
})

_SPEAKER_PREFIX_RE = re.compile(
    r"^(?P<name>[A-Z][a-z]{2,18}(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]{2,18})\s*:\s*(?P<rest>[A-Za-z]{3,}.*)$"
)

# Person name followed by organization/affiliation: "Ruiyang Wang, Anthropic" or "Jane Doe (OpenAI)"
_SPEAKER_AFFIL_RE = re.compile(
    r"^(?P<name>[A-Z][a-z]{1,18}(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]{1,18})"
    r"(?:\s*,\s*(?P<org>[A-Z][A-Za-z0-9&.\- ]{1,40})|\s*\((?P<porg>[A-Z][A-Za-z0-9&.\- ]{1,40})\))\s*$"
)

_BY_SPEAKER_PAREN_RE = re.compile(
    r"\(\s*by\s+[A-Z][a-zA-Z.'-]+(?:\s+[A-Z][a-zA-Z.'-]+){0,3}\s*\)"
)

_GUEST_LECTURER_NAME_RE = re.compile(
    r"\bGuest\s+Lectur(?:e|er)\s*(?:[:\-–—]|,?\s*by)\s*(?:(?:Dr|Prof|Professor)\.?\s+)?"
    r"[A-Z][a-zA-Z.'-]{1,18}(?:\s+[A-Z][a-zA-Z.'-]{0,18}){1,3}"
    r"(?:\s*,\s*[A-Z][A-Za-z0-9&.\- ]{1,36})?",
    re.I,
)


def _is_likely_speaker_name(candidate: str) -> bool:
    """Return True if candidate looks like a 2-3 word capitalized person name (not a technical topic)."""
    cleaned = re.sub(r"\[[^\]]*\]", " ", candidate).strip(" ,;:-–—|")
    if re.fullmatch(r"[a-z]{2,4}", cleaned):
        return True
    if re.fullmatch(r"guest\s+lectur(?:e|er|es|ers)?", cleaned, re.I):
        return True
    m = re.fullmatch(r"[A-Z][a-z]{1,18}(?:\s+[A-Z](?:\.|[a-z]{1,18}))?\s+[A-Z][a-z]{1,18}", cleaned)
    if not m:
        return False
    tokens = [tok.lower().rstrip(".") for tok in cleaned.split() if len(tok.rstrip(".")) > 1]
    return bool(tokens) and not any(tok in _NON_SPEAKER_TOPIC_WORDS for tok in tokens)


def _is_speaker_only_slot(text: str) -> bool:
    """Return True if the entire schedule entry is a guest lecture / speaker attribution without a technical topic."""
    s = re.sub(r"\[[^\]]*\]", " ", _normalize_unicode_text(text)).strip(" ,;:-–—|")
    if not s:
        return False
    # Bare lowercase 2-4 letter instructor initials (e.g. 'rtm', 'rjm')
    if re.fullmatch(r"[a-z]{2,4}", s):
        return True
    if re.fullmatch(r"guest\s+lectur(?:e|er|es|ers)?(?:\s*(?:[ivx]+|\d+))?(?:\s*\([^)]*\))?", s, re.I):
        return True
    if re.search(
        r"\b(?:seminar\s+by\b|(?:current\s+research|student|lightning|invited|guest)\s+talks?\b|guest\s+speaker\b)\b|\(\s*chair\s*:",
        s,
        re.I,
    ):
        return True
    # Strip leading "Guest Lecture:" / "Guest Lecture, by" / "Guest Speaker:" prefix and inspect remainder
    m_gl = re.match(
        r"^(?:guest\s+lectur(?:e|er)|guest\s+speaker|guest\s+talk|guest)\s*(?:[:\-–—]|,?\s*by)\s*(.+)$",
        s,
        re.I,
    )
    if m_gl:
        rem = m_gl.group(1).strip(" ,;:-–—|")
        if not rem:
            return True
        if _is_likely_speaker_name(rem):
            return True
        m_af = _SPEAKER_AFFIL_RE.match(rem)
        if m_af and _is_likely_speaker_name(m_af.group("name")):
            return True
        # Also catch "Guest Lecture: Dr. First Last (Org)" or "Guest Lecture by First Last"
        rem_nodr = re.sub(r"^(?:by\s+)?(?:dr\.?|prof\.?|professor)\s+", "", rem, flags=re.I).strip()
        if _is_likely_speaker_name(rem_nodr):
            return True
        m_af2 = _SPEAKER_AFFIL_RE.match(rem_nodr)
        if m_af2 and _is_likely_speaker_name(m_af2.group("name")):
            return True
        return False
    # Explicit academic title + person name ("Dr. Jane Doe", "Prof. Alan Turing")
    m_title = re.match(r"^(?:dr\.?|prof\.?|professor)\s+(.+)$", s, re.I)
    if m_title:
        rem = m_title.group(1).strip(" ,;:-–—|")
        if _is_likely_speaker_name(rem):
            return True
        m_af_t = _SPEAKER_AFFIL_RE.match(rem)
        if m_af_t and _is_likely_speaker_name(m_af_t.group("name")):
            return True
    # Bare "First Last, Organization" (comma-separated affiliation only when no Guest/Dr./Prof. cue,
    # so "Topic Name (Instructor)" patterns like "Constraint Satisfaction (Michael)" are never dropped)
    m_af = _SPEAKER_AFFIL_RE.match(s)
    if m_af and m_af.group("org") and _is_likely_speaker_name(m_af.group("name")):
        org = m_af.group("org").strip().lower()
        org_tokens = [tok for tok in re.findall(r"[a-z]+", org) if len(tok) > 1]
        if org and not re.match(r"^(?:part\s*\d+|cont\.?|continued|intro|review|optional)$", org):
            if not (org_tokens and all(tok in _NON_SPEAKER_TOPIC_WORDS for tok in org_tokens)):
                return True
    return False


def _strip_speaker_attribution(text: str) -> str:
    """Remove leading speaker initials/names and inline/trailing guest-lecturer attribution fragments."""
    s = text.strip()
    s = _BY_SPEAKER_PAREN_RE.sub(" ", s)
    if _is_speaker_only_slot(s):
        return ""
    s = _GUEST_LECTURER_NAME_RE.sub(" ", s)
    # Strip trailing ", First Last (guest lecture)" / "; First Last (guest lecturer)" when preceded by a topic title
    m_tr_gl = re.search(
        r"\s*[,;:\-–—]\s*(?:(?:Dr|Prof|Professor)\.?\s+)?"
        r"(?P<name>[A-Z][a-zA-Z.'-]{1,18}(?:\s+[A-Z]\.?)?\s+[A-Z][a-zA-Z.'-]{1,18})"
        r"\s*\(\s*guest\s+lectur(?:e|er)\s*\)\s*$",
        s,
        re.I,
    )
    if m_tr_gl and len(s[:m_tr_gl.start()].strip(" ,;:-–—|")) >= 4:
        s = s[:m_tr_gl.start()].strip(" ,;:-–—|")
    # Strip trailing "; First Last" speaker attribution when preceded by a topic title
    m_tr_sp = re.search(
        r"\s*;\s*(?:(?:Dr|Prof|Professor)\.?\s+)?"
        r"(?P<name>[A-Z][a-z]{1,18}(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]{1,18})\s*$",
        s,
    )
    if m_tr_sp and _is_likely_speaker_name(m_tr_sp.group("name")) and len(s[:m_tr_sp.start()].strip(" ,;:-–—|")) >= 4:
        s = s[:m_tr_sp.start()].strip(" ,;:-–—|")
    s = re.sub(r"^\s*Guest\s+Lectur(?:e|er)\s*\([^)]{1,45}\)\s*[:\-–—]\s*", "", s, flags=re.I)
    s = re.sub(r"^\s*Guest\s+Lectur(?:e|er)\s*(?:[:\-–—]|,?\s*by)\s*", "", s, flags=re.I)
    s = re.sub(r"^\s*[a-z]{2,4}\s*:\s*", "", s)
    m = _SPEAKER_PREFIX_RE.match(s)
    if m:
        name = m.group("name").strip()
        rest = m.group("rest").strip()
        if _is_likely_speaker_name(name) and (len(rest.split()) >= 2 or len(rest) >= 8):
            s = rest
    return re.sub(r"\s+", " ", s).strip()


# Surface-faithfulness constraints for canonical INDEXED_REF aliases in syllabus headings (v6.4):
# Each canonical concept maps to a tuple of stem-groups (conjunctive: EVERY stem-group must have
# at least one matching stem in the syllabus unit text). This prevents short/narrow syllabus headings
# ("Transformers", "APIs and RPCs", "MapReduce and Spark", "B-Trees") from being paraphrased into
# unsupported longer canonical labels ("Transformer Architecture", "Network Communication and RPC",
# "Parallel Execution and Scheduling", "B-Tree Indexing").
_CANONICAL_SURFACE_REQUIRED_STEM_GROUPS: dict[str, tuple[tuple[str, ...], ...]] = {
    "Transformer Architecture": (("transformer",), ("architect",)),
    "Attention Mechanism": (("attention",), ("mechanism", "self-attention", "multi-head")),
    "Parallel Execution and Scheduling": (("parallel",), ("schedul", "execut")),
    "B-Tree Indexing": (("b-tree", "btree", "b+tree", "b+ tree"), ("index",)),
    "Calculus and Backpropagation": (("calculus",), ("backprop",)),
    "Relational Data Model": (("relational",), ("model", "database", "algebra")),
    "BM25 Retrieval": (("bm25",), ("retriev", "rank", "scor")),
    "Consistent Hashing": (("consistent hash", "hash ring"),),
    "Distributed Transactions": (("distributed transaction",),),
    "Concurrency Control and MVCC": (("concurrency control",), ("mvcc", "multi-version", "multiversion")),
    "Network Communication and RPC": (("network",), ("rpc", "remote procedure")),
    "Fault Tolerance and Replication": (("fault",), ("replicat",)),
    "Probability and Statistics": (("probabilit",), ("statist",)),
    "Linear Algebra": (("linear algebra",),),
    "LSM-Tree Storage": (("lsm", "log-structured merge"), ("storage", "tree", "lsm")),
    "Write-Ahead Logging": (("write-ahead", "wal"),),
    "ACID Transactions": (("acid",),),
    "Dense Retrieval": (("dense", "bi-encoder", "vector similarity"), ("retriev", "search", "index", "ann")),
    "Recurrent Neural Networks": (("recurrent", "rnn"), ("neural", "network", "rnn")),
    "Word Embeddings": (("word",), ("embed", "vector")),
}

_CANONICAL_STOPWORDS = frozenset({
    "and", "or", "of", "in", "on", "to", "for", "with", "the", "a", "an", "by", "from", "via", "vs",
})

# Standard CS/ML acronym expansions that remain surface-faithful when the acronym appears in the heading
_CANONICAL_ACRONYM_HINTS: dict[str, tuple[str, ...]] = {
    "Depth-First Search": ("dfs",),
    "Breadth-First Search": ("bfs",),
    "Convolutional Neural Networks": ("cnn", "cnns", "convnet", "convnets"),
    "Convolutional Neural Network": ("cnn", "cnns", "convnet", "convnets"),
    "Dynamic Programming": ("dp",),
    "Minimum Spanning Tree": ("mst", "msts"),
    "Binary Search Trees": ("bst", "bsts"),
    "Binary Search Tree": ("bst", "bsts"),
    "Support Vector Machines": ("svm", "svms"),
    "Support Vector Machine": ("svm", "svms"),
    "Principal Component Analysis": ("pca",),
    "Stochastic Gradient Descent": ("sgd",),
    "Reinforcement Learning": ("rl",),
    "Natural Language Processing": ("nlp",),
    "Large Language Models": ("llm", "llms"),
    "Generative Adversarial Networks": ("gan", "gans"),
    "Variational Autoencoders": ("vae", "vaes"),
    "Graph Neural Networks": ("gnn", "gnns"),
    "Markov Decision Processes": ("mdp", "mdps"),
    "Hidden Markov Models": ("hmm", "hmms"),
    "Transport Layer Security": ("tls",),
    "Domain Name System": ("dns",),
    "Virtual Memory": ("vm",),
    "File Systems": ("fs", "vfs"),
    "Directed Acyclic Graphs": ("dag", "dags"),
    "Fast Fourier Transform": ("fft",),
}


def _is_surface_faithful_indexed_match(canonical_name: str, unit_text: str) -> bool:
    """Return True iff a single clause of unit_text supports every qualifier group in canonical_name."""
    low = unit_text.lower()
    split_pat = r"\s*[;,&/|]\s*" if " and " in canonical_name.lower() else r"\s*(?:[;,&/|]|\band\b)\s*"
    clauses = [c.strip() for c in re.split(split_pat, low) if c.strip()]
    if not clauses:
        clauses = [low]

    groups = _CANONICAL_SURFACE_REQUIRED_STEM_GROUPS.get(canonical_name)
    if groups:
        return any(
            all(any(stem in clause for stem in grp) for grp in groups)
            for clause in clauses
        )

    # General non-hallucination guard for all other canonical catalog concepts:
    # allow explicit standard acronym matches, otherwise require every substantive content
    # token of canonical_name to have a surface stem match in the same clause.
    acronyms = _CANONICAL_ACRONYM_HINTS.get(canonical_name, ())
    if acronyms and any(re.search(rf"\b{re.escape(acr)}\b", low) for acr in acronyms):
        return True

    tokens = [
        tok for tok in re.findall(r"[a-z0-9]+", canonical_name.lower())
        if tok not in _CANONICAL_STOPWORDS and len(tok) >= 2
    ]
    if not tokens:
        return True

    def _tok_in_clause(tok: str, clause: str) -> bool:
        if len(tok) <= 3:
            return bool(re.search(rf"\b{re.escape(tok)}\b", clause))
        stem = tok[: min(5, len(tok))] if len(tok) >= 6 else tok[:4]
        return stem in clause

    return any(all(_tok_in_clause(tok, clause) for tok in tokens) for clause in clauses)


def _strip_example_parentheticals(text: str) -> str:
    """Strip parenthetical example lists (containing ',' or 'etc.') and any unclosed trailing '('."""
    def _repl(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if "," in inner or re.search(r"\b(?:etc\.?|e\.g\.?|i\.e\.?|and\s+more)\b", inner, re.I):
            return " "
        if len(inner) > 24:
            return " "
        return m.group(0)

    s = re.sub(r"\(([^()]+)\)", _repl, text)
    # Trim unclosed trailing parenthetical list cleanly (e.g. "Deep learning mini-topics (ensembles, ...")
    if "(" in s and s.count("(") > s.count(")"):
        open_idx = s.rfind("(")
        prefix = s[:open_idx].strip()
        if len(prefix) >= 4:
            s = prefix
        else:
            s = s.replace("(", " ").replace(")", " ")
    elif ")" in s and s.count(")") > s.count("("):
        s = s.replace(")", " ")
    return re.sub(r"\s+", " ", s).strip()


def _strip_bracket_tags_cleanly(text: str) -> str:
    """Strip bracketed resource tags '[...]' and any unclosed trailing '[' before delimiter splitting."""
    s = re.sub(r"\[[^\]]*\]", " ", text)
    if "[" in s:
        open_idx = s.rfind("[")
        prefix = s[:open_idx].strip()
        s = prefix if len(prefix) >= 3 else s.replace("[", " ")
    if "]" in s:
        s = s.replace("]", " ")
    return re.sub(r"\s+", " ", s).strip()


# Numbered lecture series prefix: e.g. "Priority Queues 1: ADT", "Divide and Conquer 1: Merge Sort", "Graph Algorithms 1.5: DFS"
_SERIES_PREFIX_RE = re.compile(
    r"^(?P<stem>(?:More\s+)?[A-Za-z]+(?:\s+[A-Za-z]+){0,2})\s+\d{1,2}(?:\.\d+)?\s*(?:\([^)]{1,12}\))?\s*:\s*(?P<tail>.*)$"
)
_GENERIC_SERIES_TAILS = frozenset({
    "intro", "introduction", "overview", "basics", "fundamentals", "review",
    "adt", "adts", "part 1", "part 2", "continued", "cont", "cont.",
})


def _resolve_series_prefix(text: str) -> str:
    """Handle numbered series prefixes cleanly without losing the topic stem when the tail is generic."""
    m = _SERIES_PREFIX_RE.match(text.strip())
    if not m:
        return text
    stem = re.sub(r"^More\s+", "", m.group("stem").strip(), flags=re.I).strip()
    tail = m.group("tail").strip()
    tail_low = re.sub(r"\s+", " ", tail).strip(" .,:;-–—").lower()
    if not tail or tail_low in _GENERIC_SERIES_TAILS:
        return stem
    if tail_low == "analysis":
        return f"{stem} Analysis"
    return tail


_INTRO_AND_SPLIT_PREFIXES = frozenset({
    "intro", "introduction", "course intro", "course introduction", "overview",
    "class intro", "class introduction", "class overview", "class logistics",
    "course overview", "logistics", "course logistics", "admin", "administrivia",
    "syllabus", "welcome", "review",
})

_CARRYOVER_CLAUSE_RE = re.compile(
    r"^(?:finish(?:ing)?(?:\s+up)?|wrap(?:ping)?(?:\s+up)?|continu(?:e|ing)(?:\s+(?:with|on|of))?|recap(?:\s+of)?)\s+",
    re.I,
)


_PAIRED_MODIFIER_HEADS = frozenset({
    "train", "test", "read", "write", "send", "receive", "encode", "decode",
    "encrypt", "decrypt", "input", "output", "push", "pull", "load", "store",
    "local", "global", "static", "dynamic", "public", "private", "client", "server",
    "source", "sink", "row", "column", "open", "closed", "true", "false",
    "min", "max", "short", "long", "high", "low", "fast", "slow", "pre", "post",
    "linear", "nonlinear", "convex", "nonconvex", "discrete", "continuous",
    "supervised", "unsupervised",
})


def _split_and_carefully(seg: str) -> list[str]:
    """Split on 'and'/'&' for multi-topic pairings (e.g. 'Lock Implementation and Semaphores') while
    preserving cohesive CS compounds ('Divide and Conquer', 'Flows and Cuts', 'Stacks and Queues',
    'MapReduce and Spark', 'Graphs and Digraphs I', 'Bias and Variance Tradeoff',
    'Train and Test Splits', 'Evaluating & Tuning a model',
    'Necessary and Sufficient Conditions for Local Minimum',
    'Constrained Optimization with Equality and Inequality Constraints')."""
    parts = re.split(r"\s+(?:and|&+)\s+(?!(?:I{1,3}|IV|V|VI|\d)\b)", seg, flags=re.I)
    if len(parts) <= 1:
        return [seg]
    # If the first part is purely an intro/admin word (e.g. "intro and Gale-Shapley"), split it off
    if parts[0].strip().lower() in _INTRO_AND_SPLIT_PREFIXES:
        return [p.strip() for p in parts[1:] if p.strip()]
    seg_no_part = re.sub(r"(?:,?\s+[Pp]art)?\s+(?:I{1,3}|IV|V|VI|\d+)$", "", re.sub(r"__PAREN_\d+__", "", seg).strip())
    total_words = len(re.findall(r"[A-Za-z0-9+#/-]+", seg_no_part))
    if len(parts) == 2:
        p0_clean = re.sub(r"__PAREN_\d+__", "", parts[0]).strip()
        p1_clean = re.sub(r"__PAREN_\d+__", "", parts[1]).strip()
        w0 = len(re.findall(r"[A-Za-z0-9+#/-]+", p0_clean))
        p1_no_roman = re.sub(r"(?:,?\s+[Pp]art)?\s+(?:I{1,3}|IV|V|VI|\d+)$", "", p1_clean)
        w1 = len(re.findall(r"[A-Za-z0-9+#/-]+", p1_no_roman))
        # Cohesive 1+1 compounds: "Divide and Conquer", "Flows and Cuts", "MapReduce and Spark",
        # "Graphs and Digraphs I", "Stacks and Queues", "Ads and Auctions", "OS and Parallelism"
        if w0 == 1 and w1 == 1:
            return [seg]
        # Shared head-noun modifier: "Bias and Variance Tradeoff", "Classification and Regression Trees",
        # or adjective-modified compounds like "Necessary and Sufficient Conditions for Local Minimum"
        if w0 == 1 and w1 == 2:
            return [seg]
        if w0 == 1 and total_words <= 7 and p0_clean.lower() in _PAIRED_MODIFIER_HEADS:
            return [seg]
        if w0 == 1 and total_words <= 8 and re.search(r"(?:al|ic|ive|ary|ed|ing|ous|ar|ct|te|le|id|er)$", p0_clean, re.I):
            return [seg]
        # Hyphenated numeric adjective coordination: "2-universal and pairwise independent hashing"
        if w0 == 1 and w1 <= 3 and re.match(r"^\d+-[A-Za-z]", p0_clean):
            return [seg]
        # Coordinated ordinal/directional modifiers sharing a head noun (e.g. "The first and second fundamental forms")
        if total_words <= 7 and re.fullmatch(
            r"(?:the\s+)?(?:first|second|third|1st|2nd|3rd|one|two|single|double|primary|secondary|upper|lower|left|right|inner|outer|forward|backward)",
            p0_clean,
            re.I,
        ):
            return [seg]
        # Cohesive gerund-pair phrase: "Visualizing and Understanding Neural Nets", "Evaluating & Tuning a model"
        if w0 == 1 and p0_clean.lower().endswith("ing") and total_words <= 7:
            return [seg]
        # Prepositional compound tail: "Extensions of PageRank to Recommendations and Spam",
        # or coordinated prepositional object: "Constrained Optimization with Equality and Inequality Constraints"
        if w1 == 1 and total_words <= 8 and re.search(r"\b(?:of|to|for|in|on|with)\b", parts[0], re.I):
            return [seg]
        if (
            w0 >= 3
            and total_words <= 9
            and not re.match(r"^(?:start|begin|continue|focus|work|intro|introduction|overview)\b", p0_clean, re.I)
            and re.search(r"\b(?:with|of|for|in|on|under|to|by|from)\s+[A-Za-z0-9-]+$", p0_clean, re.I)
        ):
            return [seg]
        # Generic modifier head + 'and' + domain-qualified prepositional tail (e.g. "Other Issues and Developments in the Sovereign Debt literature")
        if (
            w0 == 2
            and total_words <= 10
            and re.match(r"^(?:other|additional|further|recent|new|open|current|selected|special|advanced|modern|related|various)\b", p0_clean, re.I)
            and re.search(r"\b(?:in|of|on|for|to)\b", p1_clean, re.I)
        ):
            return [seg]
        # Shared post-nominal prepositional phrase where a 1-word generic head noun is coordinated
        # (e.g. "Variants and Applications of Generative Models in Vision", "Theory and Methods of Inference")
        if (
            w0 == 1
            and total_words <= 10
            and re.fullmatch(
                r"(?:variants?|applications?|extensions?|theory|theories|methods?|models?|algorithms?|techniques?|"
                r"principles?|foundations?|basics?|concepts?|properties|types|classes|forms|issues|challenges|"
                r"trends|design|analysis|structure|structures|dynamics|mechanics|origins|history|"
                r"introduction|overview|review|survey|examples?|problems?|solutions?|limits|bounds|representations?)",
                p0_clean,
                re.I,
            )
            and re.search(r"\b(?:of|in|for|to|on)\b", p1_clean, re.I)
        ):
            return [seg]
    return [p.strip() for p in parts if p.strip()]


# Compact 3-item acronym/short-token list (e.g. "DAC, MAC, and iOS") kept verbatim
_COMPACT_ACRONYM_LIST_RE = re.compile(
    r"^[A-Za-z0-9-]{2,8},\s+[A-Za-z0-9-]{2,8},?\s+(?:and|&)\s+[A-Za-z0-9-]{2,8}$"
)

# Parallel single-word adjectival modifiers sharing a final head noun (e.g. "Local, Focal, Zonal Operations")
_PARALLEL_MODIFIER_NOUN_RE = re.compile(
    r"^[A-Za-z-]+(?:al|ic|ive|ar|ous|ed|ing|er|ry|nt|st)"
    r"(?:,\s+[A-Za-z-]+){1,3}"
    r"(?:,?\s+(?:and|or|&)\s+[A-Za-z-]+)?\s+[A-Za-z-]{3,}$",
    re.I,
)


def _is_carryover_clause(seg: str) -> bool:
    """Return True if a clause is a carry-over continuation ('Finish up X', 'Spanning trees (cont.)')."""
    st = seg.strip()
    if _CARRYOVER_CLAUSE_RE.match(st):
        return True
    return bool(re.search(r"\(\s*(?:cont\.?|continued|con't)\s*\)\.?\s*$", st, re.I))


def _split_outside_parens(text: str) -> list[str]:
    """Split a topic line on clause delimiters only outside parentheses, after stripping bracket tags."""
    text = _normalize_unicode_text(text)
    text = _strip_benign_schedule_notes(text)
    text = _strip_bracket_tags_cleanly(text)
    if _is_speaker_only_slot(text):
        return []
    text = _strip_speaker_attribution(text)
    if not text:
        return []
    text = _strip_example_parentheticals(text)
    text = _resolve_series_prefix(text)
    # Split mid-line "(cont.) New Topic" boundaries so carried-over topics never concatenate with new topics
    text = re.sub(
        r"(\(\s*(?:cont\.?|continued|con't)\s*\)\.?)\s+(?=[A-Z0-9])",
        r"\1 ; ",
        text,
        flags=re.I,
    )

    # Preserve compact 3-item acronym lists ("DAC, MAC, and iOS") and parallel-modifier noun phrases ("Local, Focal, Zonal Operations") verbatim
    if _COMPACT_ACRONYM_LIST_RE.fullmatch(text.strip()) or _PARALLEL_MODIFIER_NOUN_RE.fullmatch(text.strip()):
        return [text.strip()]

    # Replace remaining short parenthetical blocks with placeholders temporarily
    placeholders: list[str] = []

    def _hold(m: re.Match[str]) -> str:
        placeholders.append(m.group(0))
        return f"__PAREN_{len(placeholders)-1}__"

    masked = re.sub(r"\([^()]{1,60}\)", _hold, text)
    # Handle any secondary inline numbered series prefix ONLY at start-of-string or clause boundary
    # so 3-word stems ("Divide and Conquer 1:") are stripped cleanly without stranding "Divide".
    masked = re.sub(
        r"(?:^|(?<=[;|]))\s*(?:More\s+)?[A-Za-z]+(?:\s+[A-Za-z]+){0,2}\s+\d{1,2}(?:\.\d+)?\s*(?:__PAREN_\d+__)?\s*:\s*",
        "",
        masked,
    )
    # Split Oxford-comma clauses and multi-sentence period boundaries cleanly (e.g.
    # "Introduction. The Stable Matching Problem" or "Divide and Conquer 2. Randomized Quick-Select"),
    # without breaking abbreviations, middle initials, or part numerals like "Mining Data Streams I & II".
    masked = re.sub(
        r"(?<!\b[A-Z])(?<!\bvs)(?<!\be\.g)(?<!\bi\.e)(?<!\bDr)(?<!\bProf)(?<!\bCh)(?<!\bSec)(?<!\bFig)(?<!\bNo)(?<!\betc)(?<!\bal)(?<!\bFund)(?<!\bThm)(?<!\bDef)(?<!\bProp)(?<!\bEq)(?<!\bAlg)(?<!\bIntro)\.\s+(?=[A-Z]|\d+-[A-Za-z])",
        " ; ",
        masked,
    )
    # Split on major clause delimiters first so prefixed items like "w16: Local, Focal, Zonal Operations"
    # or "Topic: DAC, MAC, and iOS" still hit compact-list / parallel-modifier preservation before comma splits.
    major_segs = re.split(
        r"\s*(?:[;:|•]|\s+[—–-]\s+|\s+vs\.?\s+|\s+versus\s+)\s*",
        masked,
        flags=re.I,
    )
    raw_segs: list[str] = []
    for mseg in major_segs:
        mseg_s = mseg.strip()
        if not mseg_s:
            continue
        mseg_unmasked = re.sub(r"__PAREN_(\d+)__", lambda m: placeholders[int(m.group(1))], mseg_s).strip()
        if _COMPACT_ACRONYM_LIST_RE.fullmatch(mseg_unmasked) or _PARALLEL_MODIFIER_NOUN_RE.fullmatch(mseg_unmasked):
            raw_segs.append(mseg_s)
        else:
            raw_segs.extend(re.split(r"\s*(?:,\s+(?:and|or)\s+|,\s+)\s*", mseg_s, flags=re.I))
    out: list[str] = []
    for seg in raw_segs:
        for sub_seg in _split_and_carefully(seg):
            restored = re.sub(r"__PAREN_(\d+)__", lambda m: placeholders[int(m.group(1))], sub_seg)
            restored = _strip_speaker_attribution(restored)
            if restored.strip():
                out.append(restored.strip())
    # If a lecture opens with a carry-over wrap-up clause ("Finish up Bloom Filters. Min-Hashing..."
    # or "Spanning trees (cont.) Network flow.") and introduces a new substantive topic afterward,
    # drop carry-over clauses so the new topic leads.
    if len(out) >= 2 and _is_carryover_clause(out[0]):
        non_carry = [seg for seg in out if not _is_carryover_clause(seg)]
        if non_carry:
            out = non_carry
    return out


def _normalize_open_concept_name(raw_phrase: str) -> str | None:
    """Clean and validate an open-vocabulary CS/technical topic phrase."""
    s = _normalize_unicode_text(raw_phrase)
    s = _strip_benign_schedule_notes(s)
    s = _strip_bracket_tags_cleanly(s)
    if _is_speaker_only_slot(s):
        return None
    s = _strip_speaker_attribution(s)
    if not s:
        return None
    if _PURE_DATE_PHRASE_RE.fullmatch(s.strip()):
        return None
    if re.fullmatch(r"(?:from\s+)?\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s*(?:to|-|–|—)\s*\d{1,2}(?::\d{2})?\s*(?:am|pm)", s.strip(), re.I):
        return None
    # Remove non-technical / example-list parenthetical notes; trim unmatched '('
    s = _strip_example_parentheticals(s)
    s = re.sub(
        r"\(([^()]{1,36})\)",
        lambda m: f" ({m.group(1)})"
        if any(
            k in m.group(1).upper()
            for k in ("RLHF", "SFT", "DPO", "PEFT", "MVCC", "2PL", "2PC", "WAL", "LSM", "BFT", "SQL", "CNN", "RNN", "LSTM", "FFT")
        )
        and "," not in m.group(1)
        else " ",
        s,
    )
    if s.count("(") != s.count(")"):
        s = s.replace("(", " ").replace(")", " ")
    s = _DATE_TOKEN_RE.sub(" ", s)
    s = _strip_speaker_attribution(s)
    s = _STOP_TOPIC_PREFIX_RE.sub("", s).strip()
    # Strip leading bullet numbering ("1. ", "2) ", "3 - ") without stripping hyphenated compounds ("2-universal", "3-SAT")
    if not re.match(r"^\d+-[A-Za-z]", s):
        s = re.sub(r"^\d+(?:\.\d+)*\s*(?:[:.)]\s+|\s+[-–—]\s+|\s+(?=[A-Za-z]))", "", s)
    # Strip leading lecture-code prefixes like "L01 " or "L13 " if they survived
    s = re.sub(r"^L0?\d{1,2}\s+", "", s)
    # Strip dangling leading/trailing conjunctions or prepositions (e.g. "and iOS", "Action Recognition and")
    s = re.sub(r"^(?:and|or|&)\s+", "", s, flags=re.I)
    s = re.sub(r"\s+(?:and|or|&|of|for|with|in|on|to|by|from|the|a|an)$", "", s, flags=re.I)
    is_question_phrase = s.strip().endswith("?")
    s = re.sub(r"(?:,?\s*\bpart[\s\-]+(?:\d+|I{1,3}|IV|V|VI{0,3}|IX|X)|\b(?:continued|cont\.?))\s*$", "", s, flags=re.I)
    s = re.sub(r"\s+\bintro\.?$", "", s, flags=re.I)
    s = re.sub(r"(\s[A-Za-z][a-z]{3,})-[1-9]\s*$", r"\1", s)
    # Reject dangling trailing-hyphen truncated PDF fragments (e.g. "data struc-", "dynamic pro-")
    if re.search(r"[A-Za-z]-$", s.strip()):
        return None
    s = re.sub(r"^[\s,:;.\-–—|/•*]+|[\s,:;.\-–—|/•*?!]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Repair PDF broken single-letter plural wraps (e.g. "Context Free Language s")
    s = re.sub(r"\b([A-Za-z]{4,})\s+([sS])\b", r"\1s", s)
    # Collapse consecutive duplicated words/phrases from PDF column-header echoes
    s = re.sub(r"\b([A-Za-z]+(?:\s+[A-Za-z]+)?)\s+\1\b", r"\1", s, flags=re.I)

    if len(s) < 3 or len(s) > 64 or "\\" in s:
        return None
    # Reject broken PDF ToUnicode CMap ligature garbling (e.g. "EvoluBon", "organizaBon", "PresentaBons", "socieBes")
    if re.search(r"[a-z]{2,}[A-Z](?:on|ons|onal|ng|es|ve|sm|ty|ties|cal|cally|zing|zed|cing|ced|vism|vist)\b", s):
        return None
    if len(s) <= 3 and s.upper() not in _TECHNICAL_ACRONYMS:
        return None
    if _ADMIN_LINE_RE.search(s) or _NON_TOPIC_PRESENTATION_RE.search(s) or _BRIDGEABLE_BREAK_OR_EXAM_RE.search(s):
        return None
    if _is_speaker_only_slot(s):
        return None
    low = s.lower()
    if low in _STOP_TOPIC_PHRASES:
        return None
    if re.match(r"^(?:assignment|homework|hw|ps|pa|lab|quiz|project|test)\s*#?\d+\b", low):
        return None
    if re.match(
        r"^(?:week\s+\d{1,2}\s+)?(?:computing|coding|programming|data\s+analysis\s+lab|lab\s+exercises?)\s+"
        r"(?:in|with|using)\s+(?:r|python|matlab|stata|julia|sql|c\+\+|java|sas|spss|excel)\b",
        low,
    ):
        return None
    if re.fullmatch(r"(?:day|session|class|meeting|week|lecture|module|unit|section|part)\s*#?\d+[a-z]?", low):
        return None
    if re.search(r"\b(?:assgnmts?|assgmts?|asgns?|assmts?)\b", low):
        return None
    # Reject sentences / verbose clauses (> 7 words) or pure numbers/codes
    words = re.findall(r"[A-Za-z0-9+#/-]+", s)
    if not words or len(words) > 7:
        return None
    if is_question_phrase and words[0].lower() in {"why", "what", "who", "where", "when", "should", "would", "could", "can", "do", "does"}:
        return None
    if all(re.fullmatch(r"\d+(?:\.\d+)?", w) for w in words):
        return None
    if re.match(r"^(?:http|www\.|mailto:|cs\s*\d{2,3}[a-z]?\s+websites?)", low):
        return None
    # Must contain at least one alphabetic word of length >= 2 (or technical acronym like C++/C#) not in stopwords/logistics codes
    _logistics_code_re = re.compile(
        r"^(?:ps|hw|pa|ex|lec|wk|lab|tut|rec|sec|ch|chap|mod|pt|q|quiz|test|exam)\d+[a-z]?$",
        re.I,
    )
    _extra_logistics_words = {
        "no", "lec", "tut", "tutorial", "tutorials", "recitation", "recitations",
        "homework", "assignment", "assignments", "pset", "psets", "quiz", "quizzes",
        "exam", "exams", "midterm", "final", "lab", "labs", "online", "tbd", "tba",
    }
    content_words = [
        w for w in words
        if (re.search(r"[A-Za-z]{2,}", w) or w.upper() in _TECHNICAL_ACRONYMS)
        and w.lower() not in _GENERIC_NON_CONCEPT_WORDS
        and w.lower() not in _extra_logistics_words
        and not _logistics_code_re.fullmatch(w)
    ]
    if not content_words:
        return None
    first_low = words[0].lower()
    if first_low in {
        "we", "you", "they", "it", "this", "that", "there", "please", "note", "see", "some",
        "use", "using", "learn", "understand", "evaluate", "analyze", "design", "apply",
        "create", "build", "write", "read", "watch", "check", "find", "make", "take",
        "ensure", "install", "enable", "download", "bring", "complete", "submit", "attend",
        "if", "when", "after", "before", "during", "for", "from", "with", "without", "on", "in", "at", "by", "to", "of",
        "and", "or", "nor", "but", "yet", "so", "below", "above", "although", "however",
    }:
        return None

    out_words: list[str] = []
    for w in s.split():
        wu = w.upper().strip("(),")
        if (w.isupper() and wu in _TECHNICAL_ACRONYMS) or any(c.isupper() for c in w[1:]) or re.match(r"^x86", w):
            out_words.append(w)
        elif w.lower() in {"of", "and", "in", "on", "to", "for", "the", "a", "an", "via", "vs.", "vs"} and out_words:
            out_words.append(w.lower())
        else:
            out_words.append(w[0].upper() + w[1:] if len(w) > 1 else w.upper())
    norm = " ".join(out_words)
    if norm.lower() in _STOP_TOPIC_PHRASES or _is_speaker_only_slot(norm):
        return None
    return norm


def extract_concepts_from_unit_text(
    unit_text: str,
    max_concepts: int = 3,
    allow_open_discovery: bool = True,
    preserve_list_order: bool = False,
) -> list[ConceptRef]:
    """Extract surface-faithful canonical INDEXED_REF concepts first, then clean OPEN_DISCOVERED phrases."""
    norm_text = _normalize_unicode_text(unit_text)
    norm_text = _strip_benign_schedule_notes(norm_text)
    if _is_speaker_only_slot(norm_text):
        return []
    masked = mask_markup_preserve_len(norm_text)
    core = _TRAILING_META_RE.sub("", masked).strip()
    if not core:
        core = masked.strip()
    # Strip trailing/truncated example parentheticals BEFORE canonical matching so parenthetical
    # examples like "(LSTM, GAN, RBM, GNN, etc.)" do not hijack a general lecture heading.
    core_for_match = _strip_example_parentheticals(core)
    if not core_for_match:
        core_for_match = core
    # Split mid-line "(cont.) New Topic" before carry-over pruning so carried-over canonical concepts
    # do not hijack a lecture introducing a new topic.
    core_for_match = re.sub(
        r"(\(\s*(?:cont\.?|continued|con't)\s*\)\.?)\s+(?=[A-Z0-9])",
        r"\1 ; ",
        core_for_match,
        flags=re.I,
    )
    # If a lecture opens with a carry-over sentence ("Finish up X. <New Topic>" or "X (cont.) ; <New Topic>"),
    # prune it before canonical INDEXED_REF matching as well so the new topic leads instead of repeating the prior unit.
    sent_parts = re.split(
        r"(?:(?<!\b[A-Z])(?<!\bFund)(?<!\bThm)(?<!\bDef)(?<!\bProp)(?<!\bEq)(?<!\bAlg)(?<!\bCh)(?<!\bSec)(?<!\bIntro)\.\s+(?=[A-Z]|\d+-[A-Za-z])|\s*;\s*)",
        core_for_match,
    )
    if len(sent_parts) >= 2 and _is_carryover_clause(sent_parts[0]):
        non_carry_sents = [sp.strip() for sp in sent_parts if sp.strip() and not _is_carryover_clause(sp.strip())]
        if non_carry_sents:
            core_for_match = "; ".join(non_carry_sents)

    found: list[ConceptRef] = []
    seen_ids: set[str] = set()

    # v9.0 M4: When a Module/Unit header explicitly enumerates multiple comma-separated subtopics
    # (e.g., "Module 1: Processes, Threads, System Calls" or "Module 3: Memory Management, Paging, Virtual Memory"),
    # resolve each segment in exact left-to-right textual order so canonical hits do not jump ahead.
    body_no_parens_chk = re.sub(r"\([^()]*\)", " ", core_for_match)
    is_comma_list = preserve_list_order and ("," in body_no_parens_chk) and not _CONTRAST_IN_UNIT_RE.search(core_for_match)
    if is_comma_list and allow_open_discovery:
        for seg in _split_outside_parens(core_for_match):
            if len(found) >= max_concepts:
                break
            seg_idx = [
                h for h in find_concept_mentions_v2(seg)
                if _is_surface_faithful_indexed_match(h[3], core_for_match)
            ]
            if seg_idx:
                for _s, _e, cid, cname, cdom, surf in seg_idx:
                    if cid not in seen_ids and len(found) < max_concepts:
                        seen_ids.add(cid)
                        found.append(ConceptRef(
                            concept_id=cid,
                            canonical_name=cname,
                            domain=cdom,
                            taxonomy_status="INDEXED_REF",
                            surface_form=surf,
                        ))
                continue
            norm = _normalize_open_concept_name(seg)
            if not norm:
                continue
            ocid = stable_id("open_cpt", norm.lower())
            if ocid not in seen_ids:
                seen_ids.add(ocid)
                found.append(ConceptRef(
                    concept_id=ocid,
                    canonical_name=norm,
                    domain="OPEN_DISCOVERED",
                    taxonomy_status="OPEN_DISCOVERED",
                    surface_form=seg.strip()[:64],
                ))
        if found:
            return found[:max_concepts]

    # 1. Surface-faithful canonical 35-concept INDEXED_REF hits
    indexed_hits = find_concept_mentions_v2(core_for_match)
    if not indexed_hits and core_for_match != masked:
        masked_no_ex = _strip_example_parentheticals(masked)
        indexed_hits = find_concept_mentions_v2(masked_no_ex)
    for _s, _e, cid, cname, cdom, surf in indexed_hits:
        if not _is_surface_faithful_indexed_match(cname, core_for_match):
            continue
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

    # 2. Open-vocabulary concept discovery from topic segments (paren-safe & surface-faithful)
    indexed_names_low = {c.canonical_name.lower() for c in found}
    indexed_surfs_low = {c.surface_form.lower() for c in found}

    for seg in _split_outside_parens(core_for_match):
        if len(found) >= max_concepts:
            break
        # Skip segment only if it already produced a surface-faithful INDEXED_REF hit above
        seg_idx_hits = [
            h for h in find_concept_mentions_v2(seg)
            if _is_surface_faithful_indexed_match(h[3], core_for_match)
        ]
        if seg_idx_hits:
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


_BRIDGE_MARKER_RE = re.compile(
    r"^__BRIDGE_SLOT__\s*(?:\[(?P<tag>[^\]]+)\]\s*)?(?:(?P<kind>Week|Module|Unit|Lecture)\s+(?P<num>\d{1,2})\s*:\s*)?(?P<body>.*)$",
    re.I,
)
_NON_TOPIC_MARKER_RE = re.compile(
    r"^__NON_TOPIC_SLOT__\s*(?:\[(?P<tag>[^\]]+)\]\s*)?(?:(?P<kind>Week|Module|Unit|Lecture)\s+(?P<num>\d{1,2})\s*:\s*)?(?P<body>.*)$",
    re.I,
)
# v9.0 M2: Recurring lab, tutorial, recitation, or tool-computing practical rows (e.g. "Week 3 computing in R",
# "Computing in R", "Lab 4: ...", "Practical 2") are non-lecture practicals bridged over rather than emitted as topics.
_LAB_OR_PRACTICAL_SLOT_RE = re.compile(
    r"^(?:"
    r"(?:week\s+\d{1,2}\s+)?(?:computing|coding|programming|data\s+analysis\s+lab|lab\s+exercises?)\s+"
    r"(?:in|with|using)\s+(?:r|python|matlab|stata|julia|sql|c\+\+|java|sas|spss|excel)\b|"
    r"(?:computer\s+|coding\s+|programming\s+|r\s+|python\s+|data\s+)?(?:lab|laboratory|practical|tutorial|"
    r"recitation|workshop|studio|exercise\s+sheet|problem\s+session|drill)\s*(?:#?\d{1,2}\b(?:\s*[:.\-–—]|$)|$)"
    r")",
    re.I,
)


def _classify_slot_body(body: str) -> str:
    """Classify a schedule slot's body text as PARSED, BRIDGE_BREAK_OR_EXAM, BRIDGE_LAB_OR_PRACTICAL, NON_TOPIC_SPEAKER, or NON_TOPIC_ADMIN."""
    cleaned = _strip_benign_schedule_notes(_normalize_unicode_text(body)).strip()
    if not cleaned:
        return "UNPARSED_SUBSTANTIVE"
    if _LAB_OR_PRACTICAL_SLOT_RE.search(cleaned[:90]):
        return "BRIDGE_LAB_OR_PRACTICAL"
    if re.match(
        r"^(?:(?:assignment|homework|problem\s+set)\s*(?:#?\d+\b|\b(?:due|out|released?)\b)|"
        r"(?:hw|ps|pa)\s*#?\d+(?:\s+(?:due|out|released?|assigned))?\s*$|"
        r"project\s+(?:github\s+)?repository\b|"
        r"course\s+tools\b|setting\s+up\s+at\s+home\b)",
        cleaned,
        re.I,
    ):
        return "NON_TOPIC_ADMIN"
    if _BRIDGEABLE_BREAK_OR_EXAM_RE.search(cleaned[:90]):
        return "BRIDGE_BREAK_OR_EXAM"
    if _NON_TOPIC_PRESENTATION_RE.search(cleaned[:90]) or _is_speaker_only_slot(cleaned):
        return "NON_TOPIC_SPEAKER"
    if _ADMIN_LINE_RE.search(cleaned[:90]):
        return "NON_TOPIC_ADMIN"
    return "PARSED"


def _extract_schedule_entries_from_line(line: str) -> list[tuple[str, int, str, str, str]]:
    """
    Parse one text line (plain text, structured HTML/PDF marker, or pipe-delimited table row)
    into 0+ (kind, num, body, raw_line, slot_status).
    `slot_status` is one of: 'PARSED', 'BRIDGE_BREAK_OR_EXAM', 'BRIDGE_LAB_OR_PRACTICAL', 'NON_TOPIC_SPEAKER', 'NON_TOPIC_ADMIN'.
    """
    raw = re.sub(r"\s+", " ", _normalize_unicode_text(line)).strip()
    if len(raw) < 4:
        return []

    # Explicit structured markers emitted by HTML/PDF schedule extractors
    m_br = _BRIDGE_MARKER_RE.match(raw)
    if m_br:
        kind = (m_br.group("kind") or "Slot").title()
        num = int(m_br.group("num")) if m_br.group("num") else 0
        return [(kind, num, (m_br.group("body") or "").strip(), raw, "BRIDGE_BREAK_OR_EXAM")]

    m_nt = _NON_TOPIC_MARKER_RE.match(raw)
    if m_nt:
        kind = (m_nt.group("kind") or "Slot").title()
        num = int(m_nt.group("num")) if m_nt.group("num") else 0
        return [(kind, num, (m_nt.group("body") or "").strip(), raw, "NON_TOPIC_SPEAKER")]

    if len(raw) < 6:
        return []

    # Case A: Pipe-delimited multi-cell table row (from HTML schedule tables)
    if " | " in raw:
        cells = [c.strip() for c in raw.split(" | ") if c.strip()]
        # Subcase A1: MIT-style weekly calendar row containing multiple "LEC N (inst): Topic" cells
        inline_entries: list[tuple[str, int, str, str, str]] = []
        for c in cells:
            m_lec = _INLINE_LEC_RE.search(c)
            if m_lec:
                kind = m_lec.group("kind").upper()
                kind = "Lecture" if kind == "LEC" else kind.title()
                num = int(m_lec.group("num"))
                raw_body = _strip_benign_schedule_notes(m_lec.group("body").strip())
                status = _classify_slot_body(raw_body)
                if status != "PARSED":
                    inline_entries.append((kind, num, raw_body, c, status))
                else:
                    body = _strip_speaker_attribution(raw_body)
                    if body:
                        inline_entries.append((kind, num, body, c, "PARSED"))
                    else:
                        inline_entries.append((kind, num, raw_body, c, "NON_TOPIC_SPEAKER"))
            elif _BRIDGEABLE_BREAK_OR_EXAM_RE.search(c[:80]) and not _ADMIN_LINE_RE.search(
                re.sub(_BRIDGEABLE_BREAK_OR_EXAM_RE, "", c[:80])
            ):
                inline_entries.append(("Slot", 0, c, c, "BRIDGE_BREAK_OR_EXAM"))
        if inline_entries:
            return inline_entries

        # Subcase A2: Stanford CS224N / CS276 / Berkeley CS162 / UDel MATH 829 row starting with Week N or lecture number
        kind = ""
        num = -1
        topic_cells: list[str] = []
        for idx, c in enumerate(cells):
            m_wk = re.match(r"^(Weeks?|Wk|Module|Unit|Lecture|Lec)\s*[-]?\s*(\d{1,2})(?:\s*[-–—]\s*\d{1,2})?\b(.*)$", c, re.I)
            if m_wk and idx <= 2 and (num == -1 or (kind == "Week" and m_wk.group(1).lower() in ("lecture", "lec"))):
                new_kind = m_wk.group(1).title()
                if new_kind in ("Wk", "Weeks"):
                    new_kind = "Week"
                elif new_kind == "Lec":
                    new_kind = "Lecture"
                kind = new_kind
                num = int(m_wk.group(2))
                rest = _DATE_TOKEN_RE.sub("", m_wk.group(3)).strip(" :|-–—")
                if len(rest) >= 4:
                    topic_cells.append(rest)
                continue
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
            primary = ""
            fallback_status = ""
            fallback_body = ""
            for tc_idx, tc in enumerate(topic_cells):
                tc_clean = _strip_benign_schedule_notes(_DATE_TOKEN_RE.sub("", tc)).strip(" :|-–—")
                if len(tc_clean) < 3:
                    continue
                st = _classify_slot_body(tc_clean)
                if st == "PARSED" and len(tc_clean) >= 4:
                    primary = tc_clean
                    break
                if not fallback_status:
                    fallback_status = st
                    fallback_body = tc_clean
                if tc_idx == 0 and st in ("NON_TOPIC_ADMIN", "BRIDGE_BREAK_OR_EXAM", "BRIDGE_LAB_OR_PRACTICAL"):
                    break
            if primary:
                if num == -1:
                    if _DATE_TOKEN_RE.search(cells[0]):
                        return [("Session", 0, primary, raw, "PARSED")]
                else:
                    return [(kind or "Unit", num, primary, raw, "PARSED")]
            elif fallback_status in ("BRIDGE_BREAK_OR_EXAM", "BRIDGE_LAB_OR_PRACTICAL", "NON_TOPIC_SPEAKER", "NON_TOPIC_ADMIN"):
                if num != -1:
                    return [(kind or "Unit", num, fallback_body, raw, fallback_status)]
                if _DATE_TOKEN_RE.search(cells[0]):
                    return [("Session", 0, fallback_body, raw, fallback_status)]
        return []

    # Case B: Standard plain-text header ("Week 1: ...", "Week-1 8/31 ...", "Module 2 (Title): ...", "Lecture 3 - ...")
    m = _UNIT_HEADER_RE.match(raw)
    if m:
        kind = m.group("kind").title()
        if kind in ("Wk", "Weeks"):
            kind = "Week"
        elif kind in ("Lec", "LEC"):
            kind = "Lecture"
        num = int(m.group("num"))
        paren = (m.group("paren") or "").strip()
        raw_body = m.group("body").strip()
        # Reject narrative prose sentences using "Week N" as subject without a schedule delimiter
        # (e.g. "Week 1 will introduce participants...", "Week 2 will feature pitch sessions...")
        between_hdr_and_body = raw[m.end("num"):m.start("body")]
        if (
            not re.search(r"[:.|/\-–—]", between_hdr_and_body)
            and re.match(
                r"^(?:will|shall|is|are|was|were|has|have|had|can|may|might|should|must|would|could|"
                r"covers?|focuses?|introduces?|begins?|starts?|continues?|consists?|includes?|deals?|"
                r"features?|presents?|explores?|examines?)\b",
                raw_body,
            )
        ):
            return []
        # Strip leading date token (e.g. "8/31 Class overview..." -> "Class overview...")
        m_lead_dt = _DATE_TOKEN_RE.match(raw_body)
        if m_lead_dt and len(raw_body[m_lead_dt.end():].strip(" :|-–—")) >= 3:
            raw_body = raw_body[m_lead_dt.end():].strip(" :|-–—")
        raw_body = _strip_benign_schedule_notes(raw_body)
        status = _classify_slot_body(raw_body)
        if status != "PARSED":
            return [(kind, num, raw_body, raw, status)]
        body = _strip_speaker_attribution(raw_body)
        if not body:
            return [(kind, num, raw_body, raw, "NON_TOPIC_SPEAKER")]
        combined = f"{paren}: {body}" if (paren and not _is_likely_speaker_name(paren)) else body
        return [(kind, num, combined, raw, "PARSED")]

    # Case B2: Date-prefixed parenthesized unit ("Jan 31 (week 2): Linear Classifier, ...")
    m_dp = re.match(
        rf"^(?:[•●▪◦\-*]\s*)?{_MONTH_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?\s*\(\s*"
        r"(?P<kind>weeks?|wk|module|unit|lecture|lec)\s*(?P<num>\d{1,2})\s*\)\s*[:\-–—]\s*(?P<body>.+)$",
        raw,
        re.I,
    )
    if m_dp:
        kind = m_dp.group("kind").title()
        if kind in ("Wk", "Weeks"):
            kind = "Week"
        elif kind == "Lec":
            kind = "Lecture"
        num = int(m_dp.group("num"))
        raw_body = _strip_benign_schedule_notes(m_dp.group("body").strip())
        status = _classify_slot_body(raw_body)
        if status != "PARSED":
            return [(kind, num, raw_body, raw, status)]
        body = _strip_speaker_attribution(raw_body)
        if body:
            return [(kind, num, body, raw, "PARSED")]
        return [(kind, num, raw_body, raw, "NON_TOPIC_SPEAKER")]

    # Case C: Inline LEC/Module marker inside a single non-pipe line
    m_in = _INLINE_LEC_RE.search(raw)
    if m_in:
        kind = "Lecture" if m_in.group("kind").upper() == "LEC" else m_in.group("kind").title()
        num = int(m_in.group("num"))
        raw_body = _strip_benign_schedule_notes(m_in.group("body").strip())
        status = _classify_slot_body(raw_body)
        if status != "PARSED":
            return [(kind, num, raw_body, raw, status)]
        body = _strip_speaker_attribution(raw_body)
        if body:
            return [(kind, num, body, raw, "PARSED")]
        return [(kind, num, raw_body, raw, "NON_TOPIC_SPEAKER")]

    return []


_ROMAN_PART_RE_STR = r"(?:XX|XIX|XVIII|XVII|XVI|XV|XIV|XIII|XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)"
_ARABIC_PART_RE_STR = r"(?:1\d|20|[1-9])(?:\.\d+)?"


def _norm_unit_stem(s: str) -> str:
    """Normalize a topic body to its core stem for detecting same-topic '(cont.)' / 'continued' / '(1/2)' / 'Part I..XX' units."""
    t = _normalize_unicode_text(s)
    t = _strip_benign_schedule_notes(t)
    t = _TRAILING_META_RE.sub("", t)
    # When a lecture title is followed by a long description after ';' (or ends with a part numeral before ';'),
    # compare the title stem so "Deep Learning I ; ..." and "Deep Learning II ; ..." merge cleanly.
    if ";" in t:
        head_seg, rest_seg = t.split(";", 1)
        if len(rest_seg.strip()) > 60 or re.search(
            rf"(?:\(\s*\d+\s*/\s*\d+\s*\)|\b(?:{_ROMAN_PART_RE_STR}|(?:1\d|20|[1-9])|cont\.?|continued)|\s[A-Za-z][a-z]{{3,}}-[1-9])\s*$",
            head_seg.strip(),
            re.I,
        ):
            t = head_seg.strip()
    t = _strip_example_parentheticals(t)
    t = _resolve_series_prefix(t)
    t = re.sub(r"^\s*\(\s*more\s*\)\s*", "", t, flags=re.I)
    t = re.sub(r"\(\s*(?:\d+\s*/\s*\d+|cont\.?|continued|part\s+(?:\d+(?:\.\d+)?|[ivx]+))\s*\)", "", t, flags=re.I)
    t = re.sub(r"\b(?:cont\.?|continued|part\s+(?:\d+(?:\.\d+)?|[ivx]+))\b", "", t, flags=re.I)
    t = re.sub(rf"\s+(?:{_ROMAN_PART_RE_STR}|{_ARABIC_PART_RE_STR})\s*$", "", t)
    t = re.sub(r"(\s[A-Za-z][a-z]{3,})-\s*[1-9]\s*$", r"\1", t)
    t = re.sub(r"^\s*(?:more\s+(?:on\s+)?|finish(?:ing)?\s+up\s+|wrap(?:ping)?\s+up\s+|start(?:ing)?\s+(?:on|with)\s+|continu(?:e|ing)\s+(?:with|on)\s+)", "", t, flags=re.I)
    t = re.sub(r"^[\s,:;.\-–—|/•*]+|[\s,:;.\-–—|/•*?!]+$", "", t)
    return re.sub(r"\s+", " ", t).strip().lower()


def _is_explicit_continuation_text(s: str) -> bool:
    """Return True if a lecture/week body explicitly marks itself as a continuation ('(cont.)', 'continued', '(2/2)', '(MORE)', 'More <topic>')."""
    if re.search(r"(?:\(\s*cont\.?\s*\)|\(\s*continued\s*\)|\bcontinued\b|\bcont\.\s*$|\(\s*[2-9]\s*/\s*[2-9]\s*\)|^\s*\(\s*more\s*\)\s+)", s, re.I):
        return True
    resolved = _resolve_series_prefix(_normalize_unicode_text(s))
    return bool(re.match(r"^more\s+[a-z]", resolved.strip(), re.I))


def parse_syllabus_units_with_ledger(
    text: str,
    allow_open_discovery: bool = True,
) -> tuple[list[SyllabusUnit], dict[int, set[int]], dict[tuple[int, str], set[int]]]:
    """
    Parse ordered curriculum units alongside a strict slot-continuity ledger:
      - `units`: list of parsed SyllabusUnit objects with exact `raw_slot_idx`
      - `bridgeable_slots_by_block`: raw_slot_idx values that are explicitly bridgeable
        (holidays, breaks, exams, no-lecture days, or same-topic '(cont.)' entries)
      - `bridgeable_nums_by_block_kind`: explicit unit numbers (e.g. Week 7, Lecture 10)
        accounted for by bridgeable slots, so the continuity gate can verify every num gap.
    """
    text = _normalize_unicode_text(text)
    raw_nonempty_src = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Split inline multi-bullet outline lines (e.g. "• Ch.4: Channel Capacity (∼ week 5-7) • Ch.5: Gaussian Channels (∼ week 7-8)")
    nonempty_src: list[str] = []
    for raw_ln in raw_nonempty_src:
        parts_bul = re.split(
            r"\s+(?=[•●▪◦]\s*(?:Ch\.?|Chapter|Week|Lecture|Module|Unit)\s*\d{1,2}\s*[:\-–—])",
            raw_ln,
            flags=re.I,
        )
        for p_b in parts_bul:
            p_b = p_b.strip()
            if p_b:
                nonempty_src.append(p_b)

    # Pre-pass: pair standalone heading weeks ("## Week 7" + "## Topic") and bulleted
    # nested week/lecture schedules ("• Week 1" -> "o Lecture: Topic") into standard unit lines.
    normalized_src: list[str] = []
    bullet_week_active = False
    bullet_lec_seq = 0
    in_prepass_readings = False
    idx_src = 0
    while idx_src < len(nonempty_src):
        ln_s = nonempty_src[idx_src]
        if re.match(r"^(?:#{1,4}\s*)?(?:\d+\.?\s+)?(?:readings?|textbooks?|recommended\s+readings?|required\s+readings?|references?)\s*:?$", ln_s, re.I):
            in_prepass_readings = True
        elif re.match(r"^(?:#{1,4}\s*)?(?:\d+\.?\s+)?(?:(?:course\s+)?(?:outline|schedule|calendar|syllabus|topics?)|tentative\s+schedule|outline\s+and\s+(?:tentative\s+)?schedule)\b", ln_s, re.I):
            in_prepass_readings = False
        # Normalize abbreviated outline chapter headers ("• Ch.0: Mathematical Preliminaries") outside Readings sections
        if not in_prepass_readings:
            m_ch_abbr = re.match(r"^(?:[•●▪◦\-*]\s*)?Ch\.?\s*(\d{1,2})\s*:\s*(.+)$", ln_s)
            if m_ch_abbr:
                ln_s = f"Chapter {m_ch_abbr.group(1)}: {m_ch_abbr.group(2).strip()}"
        # 1. Markdown heading pair: "## Week 7" followed by "## <Topic>" or "<date> Lecture(s)?: <Topic> Lab ..."
        m_md_wk = re.match(r"^#{1,4}\s*Week[\s-]+(\d{1,2})\s*[:.]?\s*$", ln_s, re.I)
        if m_md_wk:
            wk_n = int(m_md_wk.group(1))
            if idx_src + 1 < len(nonempty_src):
                nxt = nonempty_src[idx_src + 1]
                m_nxt_h = re.match(r"^#{1,4}\s+(.+)$", nxt)
                if m_nxt_h and not re.match(r"^Week[\s-]+\d{1,2}\b", m_nxt_h.group(1).strip(), re.I):
                    normalized_src.append(f"Week {wk_n}: {m_nxt_h.group(1).strip()}")
                    idx_src += 2
                    continue
                m_nxt_lec = re.match(
                    r"^(?:\d{1,2}/\d{1,2}(?:/\d{2,4})?\s+)?Lectures?(?:/Lab)?\s*:\s*(.+)$",
                    nxt,
                    re.I,
                )
                if m_nxt_lec:
                    lec_body = re.split(
                        r"\s+(?:Lab\s+Topic|Lab\s+Data|Lab|Data|Readings?|Optional\s+Readings?|Additional\s+Readings?|Further\s+Exploration|Packages(?:\s+(?:used|for)\s+(?:this|the)\s+Week)?|Cheat\s+Sheets?|Etherpad|Homework|Project\s+Proposal)\s*:",
                        m_nxt_lec.group(1),
                        maxsplit=1,
                        flags=re.I,
                    )[0].strip(" .,:;-–—")
                    if lec_body:
                        normalized_src.append(f"Week {wk_n}: {lec_body}")
                        idx_src += 2
                        continue
            normalized_src.append(f"__NON_TOPIC_SLOT__ Week {wk_n}: empty")
            idx_src += 1
            continue

        # 1b. Standalone dated or colon-terminated week header ("Week 2 (9/10)" or "WEEK 2:") followed by a single-line topic/exam on the next line
        m_dt_wk = re.match(
            r"^Week[\s-]+(\d{1,2})(?:\s*\([^)]{1,30}\)\s*:?|\s*:)\s*$",
            ln_s,
            re.I,
        )
        if m_dt_wk:
            wk_n = int(m_dt_wk.group(1))
            has_paren_date = "(" in ln_s
            if idx_src + 1 < len(nonempty_src):
                nxt = nonempty_src[idx_src + 1]
                is_date_range = bool(
                    _PURE_DATE_PHRASE_RE.match(nxt)
                    or re.match(
                        rf"^(?:{_MONTH_PATTERN})\.?\s+\d{{1,2}}\s+(?:to|[-–—])\s+(?:(?:{_MONTH_PATTERN})\.?\s+)?\d{{1,2}}\b",
                        nxt,
                        re.I,
                    )
                )
                if (
                    len(nxt) <= 140
                    and not is_date_range
                    and not re.match(r"^(?:Week|Lecture|Module|Unit|Chapter|Part)\s+\d{1,2}\b", nxt, re.I)
                    and not re.match(r"^(?:#{1,4}\s+|[-•●▪◦*]\s+)", nxt, re.I)
                ):
                    nxt_clean = re.sub(
                        r"^(?:Mon|Tue|Tues|Wed|Thu|Thurs|Fri|Sat|Sun)\.?,?\s*\d{1,2}\s+[A-Za-z]{3,9}\.?\s*:\s*",
                        "",
                        nxt,
                        flags=re.I,
                    ).strip()
                    normalized_src.append(f"Week {wk_n}: {nxt_clean}")
                    idx_src += 2
                    continue
            if has_paren_date:
                normalized_src.append(f"__NON_TOPIC_SLOT__ Week {wk_n}: empty")
                idx_src += 1
                continue

        # 2. Standalone bulleted week header ("• Week 1") activating nested "o Lecture: ..." items
        m_bul_wk = re.match(r"^[•●▪◦\-*]\s*Week[\s-]+(\d{1,2})\s*:?\s*$", ln_s, re.I)
        if m_bul_wk:
            bullet_week_active = True
            idx_src += 1
            continue

        if bullet_week_active:
            m_bul_lec = re.match(r"^[•●▪◦o\-*]\s*Lecture\s*:\s*(.+)$", ln_s, re.I)
            if m_bul_lec:
                bullet_lec_seq += 1
                normalized_src.append(f"Lecture {bullet_lec_seq}: {m_bul_lec.group(1).strip()}")
                idx_src += 1
                continue
            # Exit nested bullet-week mode on clear non-schedule section headers
            if re.match(r"^(?:Policies|Grading|Exams|Course\s+Policies|Academic\s+Integrity|Attendance)\b", ln_s, re.I):
                bullet_week_active = False

        normalized_src.append(ln_s)
        idx_src += 1

    # Pre-pass 2: Numeric M/D: schedule lines (e.g. "1/10: Introduction to Network Analysis")
    # Activated only when >= 4 chronologically increasing M/D: lines exist and no explicit Week/Lecture/Chapter
    # schedule dominates. Deduplicates any trailing wrap-around summary calendar pass.
    explicit_unit_hits = sum(1 for ln_s in normalized_src if _UNIT_HEADER_RE.match(ln_s))
    md_re = re.compile(r"^(?:[•●▪◦\-*]\s*)?(?P<mo>\d{1,2})/(?P<dy>\d{1,2})(?:/\d{2,4})?\s*[:\-–—]\s*(?P<body>[A-Za-z(].{3,})$")
    md_matches: list[tuple[int, int, str]] = []
    for i_s, ln_s in enumerate(normalized_src):
        if " | " in ln_s:
            continue
        m_md = md_re.match(ln_s)
        if m_md:
            mo, dy = int(m_md.group("mo")), int(m_md.group("dy"))
            if 1 <= mo <= 12 and 1 <= dy <= 31:
                md_matches.append((i_s, mo * 100 + dy, m_md.group("body").strip()))
    if explicit_unit_hits < 3 and len(md_matches) >= 4:
        # Keep only the first chronological pass (stop when calendar date wraps sharply backwards to an already-seen date)
        first_pass: list[tuple[int, str]] = []
        seen_md_keys: set[int] = set()
        prev_md_key = -1
        wrapped = False
        for i_s, md_key, body in md_matches:
            if wrapped:
                break
            if prev_md_key != -1 and md_key < prev_md_key and md_key in seen_md_keys and len(first_pass) >= 4:
                wrapped = True
                break
            seen_md_keys.add(md_key)
            prev_md_key = md_key
            first_pass.append((i_s, body))
        if len(first_pass) >= 4:
            for seq_n, (i_s, body) in enumerate(first_pass, 1):
                normalized_src[i_s] = f"Lecture {seq_n}: {body}"

    # Reverse strictly descending single-block weekly schedules (e.g. Week 8 -> Week 1 course blogs)
    wk_entries = [
        (i, int(m.group(1)))
        for i, ln_s in enumerate(normalized_src)
        for m in [re.match(r"^(?:__NON_TOPIC_SLOT__\s+)?Week\s+(\d{1,2})\s*:", ln_s, re.I)]
        if m
    ]
    if len(wk_entries) >= 4:
        wk_nums = [n for _, n in wk_entries]
        if len(set(wk_nums)) == len(wk_nums) and wk_nums == sorted(wk_nums, reverse=True) and wk_nums[0] > wk_nums[-1]:
            rev_lines = [normalized_src[i] for i, _ in reversed(wk_entries)]
            for (orig_i, _), new_ln in zip(wk_entries, rev_lines):
                normalized_src[orig_i] = new_ln

    raw_lines: list[str] = []
    for ln_s in normalized_src:
        if not ln_s:
            continue
        if ln_s.startswith(("__BRIDGE_SLOT__", "__NON_TOPIC_SLOT__")):
            raw_lines.append(ln_s)
            continue
        # Split inline "Week 1: ... Week 2: ..." schedules onto separate logical lines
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
    bridgeable_slots_by_block: dict[int, set[int]] = {0: set()}
    bridgeable_nums_by_block_kind: dict[tuple[int, str], set[int]] = {}
    course_block = 0
    course_name = "Primary Course"
    seen_numbered_fallback: list[tuple[int, str, str]] = []
    order_counter_by_block: dict[int, int] = {0: 0}
    slot_counter_by_block: dict[int, int] = {0: 0}
    last_week_num_in_block = 0
    last_unit_in_block: dict[int, SyllabusUnit | None] = {0: None}
    seen_nums_by_block_kind: dict[tuple[int, str], set[int]] = {}
    max_num_by_block_kind: dict[tuple[int, str], int] = {}
    in_dup_schedule_pass: set[tuple[int, str]] = set()
    in_policy_section = False
    in_readings_section = False

    for ln in raw_lines:
        # Track standalone Readings / Textbooks sections so weekly book-list bullets do not collide
        # with the real Course Outline / Schedule section.
        ln_sec = re.sub(r"^#{1,4}\s*", "", ln).strip()
        is_md_heading = ln.lstrip().startswith("#")
        if len(ln_sec) <= 75:
            if re.fullmatch(
                r"(?:required\s+|recommended\s+|suggested\s+|other\s+|course\s+)?(?:readings?|textbooks?|books?|references?|reference\s+materials?|bibliography)\s*:?",
                ln_sec,
                re.I,
            ):
                in_readings_section = True
                continue
            if is_md_heading and in_readings_section:
                in_readings_section = False
            if re.match(
                r"^(?:(?:course|weekly|tentative|lecture|class|semester)\s+)?"
                r"(?:outline|schedule|calendar|syllabus|topics(?:\s+schedule)?|plan|lesson\s+plan|content|"
                r"modules?|assignments?|grading|software|policies|course\s+policies|"
                r"pre-?requisites?|description|objectives?|outcomes?|assessment|evaluation|attendance|homework)\b",
                ln_sec,
                re.I,
            ) or re.match(r"^below\s+is\s+a\s+(?:tentative\s+)?schedule\b", ln_sec, re.I):
                in_readings_section = False
        if in_readings_section and re.match(r"^(?:Lecture|Module|Unit|Chapter)\s+\d{1,2}\s*:", ln_sec, re.I):
            in_readings_section = False

        # Reset block on multi-course PDF boundaries (e.g. UEM/IEM syllabus PDF)
        m_cb = _COURSE_BOUNDARY_RE.search(ln)
        if m_cb and len(ln) < 160:
            cname_cand = m_cb.group("cname").strip()
            if cname_cand and cname_cand.lower() != course_name.lower():
                course_block += 1
                course_name = cname_cand[:80]
                order_counter_by_block[course_block] = 0
                slot_counter_by_block[course_block] = 0
                bridgeable_slots_by_block[course_block] = set()
                last_week_num_in_block = 0
                last_unit_in_block[course_block] = None
                in_readings_section = False
                continue

        if in_readings_section:
            continue

        entries = _extract_schedule_entries_from_line(ln)
        if entries:
            m_rng = _UNIT_HEADER_RE.match(re.sub(r"\s+", " ", ln).strip())
            parsed_end_num = int(m_rng.group("num_end")) if (m_rng and m_rng.group("num_end")) else 0
            for kind, num, body, raw_src, slot_status in entries:
                # Skip textbook bibliographic bullets masquerading as week lines (e.g. "Week 1: <Book> by <Author>. Free from website.")
                if re.search(
                    r"\b(?:by\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b.{0,80}\b(?:free\s+from|available\s+for\s+free|edition|solo|isbn|press|publisher)|"
                    r"\d+(?:st|nd|rd|th)\s+edition\s+by\b)",
                    body,
                    re.I,
                ):
                    continue
                if kind == "Week" and num > 0:
                    last_week_num_in_block = max(num, parsed_end_num)
                elif kind == "Session" and num == 0:
                    if last_week_num_in_block == 0:
                        continue
                    kind = "Week"
                    num = last_week_num_in_block

                # Suppress secondary repeated schedule passes (e.g. summary Week 1..13 followed by
                # detailed '## Week 1..13' in the same course block) while preserving multi-lecture weeks.
                if num > 0 and kind in ("Week", "Module", "Unit", "Lecture", "Chapter"):
                    bk_key = (course_block, kind)
                    seen_set = seen_nums_by_block_kind.setdefault(bk_key, set())
                    max_seen = max_num_by_block_kind.get(bk_key, 0)
                    if bk_key in in_dup_schedule_pass and num in seen_set:
                        continue
                    if len(seen_set) >= 3 and num < max_seen and num in seen_set:
                        in_dup_schedule_pass.add(bk_key)
                        continue
                    seen_set.add(num)
                    eff_end = max(num, parsed_end_num) if parsed_end_num >= num else num
                    if eff_end > max_seen:
                        max_num_by_block_kind[bk_key] = eff_end

                slot_counter_by_block[course_block] = slot_counter_by_block.get(course_block, 0) + 1
                slot_idx = slot_counter_by_block[course_block]

                if slot_status in ("BRIDGE_BREAK_OR_EXAM", "BRIDGE_LAB_OR_PRACTICAL"):
                    bridgeable_slots_by_block.setdefault(course_block, set()).add(slot_idx)
                    if num > 0 and kind in ("Week", "Module", "Unit", "Lecture", "Chapter"):
                        bridgeable_nums_by_block_kind.setdefault((course_block, kind), set()).add(num)
                    continue

                if slot_status in ("NON_TOPIC_SPEAKER", "NON_TOPIC_ADMIN"):
                    # Explicitly non-bridgeable boundary (guest speaker / presentations / admin HW row)
                    continue

                # Check if this slot is an explicit same-topic continuation (e.g. "B-Trees (cont.)",
                # "dynamic programming continued") of the immediately preceding unit in this course block.
                prev_u = last_unit_in_block.get(course_block)
                concepts = extract_concepts_from_unit_text(
                    body,
                    max_concepts=5 if kind in ("Module", "Unit") else 3,
                    allow_open_discovery=allow_open_discovery,
                    preserve_list_order=(kind in ("Module", "Unit")),
                )
                is_cont = False
                if prev_u is not None:
                    prev_stem = _norm_unit_stem(prev_u.clean_body)
                    curr_stem = _norm_unit_stem(body)
                    prev_cids = {c.concept_id for c in prev_u.concepts}
                    curr_cids = {c.concept_id for c in concepts}
                    if _is_explicit_continuation_text(body):
                        # Explicit continuation of previous unit if stem matches OR all concepts already appeared in prev_u
                        if (
                            (curr_stem and prev_stem and (curr_stem == prev_stem or curr_stem in prev_stem or prev_stem in curr_stem))
                            or (curr_cids and curr_cids.issubset(prev_cids))
                            or not curr_cids
                        ):
                            is_cont = True
                    elif curr_stem and prev_stem and curr_stem == prev_stem:
                        is_cont = True

                if is_cont:
                    # Clean trailing standalone Part-1 numeral ('1' / 'I') on the merged preceding unit's
                    # open-discovered concepts now that a matching continuation part has been merged.
                    if prev_u is not None:
                        cleaned_prev_concepts: list[ConceptRef] = []
                        for c in prev_u.concepts:
                            if c.taxonomy_status == "OPEN_DISCOVERED":
                                m_p1 = re.match(r"^(.{3,}?)(?:,?\s+[Pp]art)?\s+(?:1|I)$", c.canonical_name) or re.match(
                                    r"^(.+\s[A-Za-z][a-z]{3,})-1$", c.canonical_name
                                )
                                if m_p1:
                                    base_name = m_p1.group(1).strip()
                                    if base_name.lower() not in _STOP_TOPIC_PHRASES:
                                        cleaned_prev_concepts.append(ConceptRef(
                                            concept_id=stable_id("open_cpt", base_name.lower()),
                                            canonical_name=base_name,
                                            domain=c.domain,
                                            taxonomy_status=c.taxonomy_status,
                                            surface_form=c.surface_form,
                                        ))
                                        continue
                            cleaned_prev_concepts.append(c)
                        prev_u.concepts = cleaned_prev_concepts
                    bridgeable_slots_by_block.setdefault(course_block, set()).add(slot_idx)
                    if num > 0 and kind in ("Week", "Module", "Unit", "Lecture", "Chapter"):
                        bridgeable_nums_by_block_kind.setdefault((course_block, kind), set()).add(num)
                    continue

                if not concepts:
                    # Unparsed substantive lecture (e.g. truncated or unrecognized): NOT bridgeable!
                    # Exception: purely generic "Introduction / Course Overview" as the very first slot
                    # does not create any predecessor gap because there is no prior unit yet.
                    continue

                order_counter_by_block[course_block] = order_counter_by_block.get(course_block, 0) + 1
                ord_idx = order_counter_by_block[course_block]
                unit_num_val = num if num > 0 else ord_idx
                unit_end_val = parsed_end_num if parsed_end_num >= unit_num_val else unit_num_val
                label = f"{kind} {num}-{parsed_end_num}" if (num > 0 and parsed_end_num > num) else (f"{kind} {num}" if num > 0 else f"{kind} {ord_idx}")
                u_obj = SyllabusUnit(
                    course_block=course_block,
                    course_name=course_name,
                    order_idx=ord_idx,
                    unit_kind=kind,
                    unit_num=unit_num_val,
                    label=label,
                    raw_line=raw_src[:260],
                    clean_body=body[:260],
                    concepts=concepts,
                    raw_slot_idx=slot_idx,
                    is_continuation=False,
                    unit_end_num=unit_end_val,
                )
                units.append(u_obj)
                last_unit_in_block[course_block] = u_obj
        else:
            # Track numbered list fallback ("1. Relational Model", "2. B-Trees", ...)
            # Guard strictly against policy/procedural numbered lists (e.g. technical difficulties,
            # academic integrity, grading steps, late policies) that are not syllabus topics.
            ln_hdr = re.sub(r"^#{1,4}\s*", "", ln).strip()
            if len(ln_hdr) <= 85:
                if re.search(
                    r"\b(?:technical\s+difficulties|academic\s+integrity|honor\s+code|grading\s+policy|"
                    r"late\s+policy|course\s+policies|policies|accommodations?|disability|attendance|"
                    r"regrade|protocol|procedures?|communication|collaboration\s+policy|prerequisites?|"
                    r"learning\s+outcomes?|learning\s+objectives?|course\s+objectives?|course\s+outcomes?|"
                    r"course\s+goals?|student\s+outcomes?|required\s+texts?|textbooks?|readings?|"
                    r"references?|materials?|grading|evaluation|requirements?|assignments?)\b",
                    ln_hdr,
                    re.I,
                ) and not re.search(r"\b(?:schedule|outline|topics|modules?|curriculum)\b", ln_hdr, re.I):
                    in_policy_section = True
                elif re.search(
                    r"\b(?:course\s+(?:schedule|outline|topics|plan|calendar)|weekly\s+schedule|"
                    r"lecture\s+schedule|syllabus\s+topics|topic\s+outline|course\s+modules)\b",
                    ln_hdr,
                    re.I,
                ):
                    in_policy_section = False

            m_num = _NUMBERED_ITEM_RE.match(ln)
            if m_num and not in_policy_section:
                n_val = int(m_num.group("num"))
                body = _strip_benign_schedule_notes(m_num.group("body").strip())
                is_policy_prose = bool(
                    len(body) > 95
                    or re.match(
                        r"^(?:create|derive|construct|describe|define|list|explain|identify|compare|"
                        r"evaluate|analyze|apply|demonstrate|understand|develop|design|implement|"
                        r"calculate|determine|use|write|solve|prove|recognize|summarize|formulate|"
                        r"assess|interpret|characterize|acquire|learn\s+to|be\s+able\s+to|diagram|"
                        r"compute|state|illustrate|classify|distinguish|select|choose)\b",
                        body,
                        re.I,
                    )
                    or re.search(r"\.\s+[A-Z]", body)
                    or re.search(
                        r"\b(?:\d+(?:st|nd|rd|th)\s+ed\.?|edition|isbn|handouts?|online\s+readings?|"
                        r"mcgraw|pearson|wiley|springer|addison|o'reilly|prentice\s+hall|"
                        r"university\s+press|mit\s+press|as\s+assigned)\b",
                        body,
                        re.I,
                    )
                    or re.search(
                        r"\b(?:inform|contact|course\s+staff|instructor(?:'s)?\s+discretion|email|"
                        r"submit|notify|notification|brightspace|gradescope|canvas|piazza|vocareum|"
                        r"penalty|regrade|verification\s+process|technical\s+issues?|screenshots?|"
                        r"plagiarism|disability|accommodation|excused|absence|deadline|credit|grade|points?)\b",
                        body,
                        re.I,
                    )
                )
                if 1 <= n_val <= 30 and not is_policy_prose and _classify_slot_body(body) == "PARSED":
                    seen_numbered_fallback.append((n_val, body, ln))

    # Fallback 1: If no explicit Week/Module/Lecture units were parsed, accept >= 3 sequential numbered items
    if not units and len(seen_numbered_fallback) >= 3:
        nums = [x[0] for x in seen_numbered_fallback]
        if nums[0] == 1 and any(nums[i] == nums[i - 1] + 1 for i in range(1, len(nums))):
            ord_idx = 0
            slot_idx = 0
            for n_val, body, raw_src in seen_numbered_fallback:
                slot_idx += 1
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
                    raw_slot_idx=slot_idx,
                ))

    return units, bridgeable_slots_by_block, bridgeable_nums_by_block_kind


def parse_syllabus_units(text: str, allow_open_discovery: bool = True) -> list[SyllabusUnit]:
    """Parse ordered curriculum units from plain text, table rows, or PDF module schedules."""
    units, _, _ = parse_syllabus_units_with_ledger(text, allow_open_discovery=allow_open_discovery)
    return units


# Explicit course-code & section-block prerequisite patterns (2-4 digits, excluding years & term codes)
_COURSE_CODE_RE = re.compile(r"\b([A-Z]{2,5}\s?\d{2,5}[A-Z]{0,2})\b")
_NON_COURSE_PREFIXES = frozenset({
    "CO", "PO", "CH", "NO", "WK", "PG", "PP", "HR", "PT", "ID", "VS",
    "PDF", "PPT", "LEC", "LAB", "HW", "PA", "PS", "MT", "WEEK", "UNIT", "PART", "MOD",
    "SP", "FA", "WI", "SU", "FALL", "SPR", "WIN", "SUM", "SEM", "QTR", "TERM",
    "ROOM", "BLDG", "HALL", "SEC", "FIG", "TAB", "EQ", "REF", "VOL", "VER",
})
_COURSE_PREREQ_SENT_RE = re.compile(
    r"\b(?:enforced\s+as\s+a\s+prerequisite|mandatory\s+prerequisite|required\s+prerequisite|"
    r"prerequisites?\s*(?:include|are|is|:)|expect\s+students\s+to\s+have\s+taken|"
    r"requires?\s+(?:completion\s+of\s+)?[A-Z]{2,5}\s?\d{2,4})\b",
    re.I,
)
_PREREQ_NEGATION_RE = re.compile(
    r"(?:\b(?:no\s+longer\s+(?:an?\s+)?(?:enforced\s+)?prerequisite|"
    r"not\s+(?:a\s+)?(?:required|enforced\s+)?prerequisite|"
    r"not\s+required|no\s+(?:[a-z]+\s+){0,2}prerequisites?|none\s+required|optional\b|not\s+necessary)\b"
    r"|^\s*none\.?\s*$)",
    re.I,
)
# Hedged / optional / illustrative cues — abstain from emitting unconditional prerequisite_of
_PREREQ_HEDGE_RE = re.compile(
    r"(?:\b(?:recommended|suggested|helpful|useful|advised|encouraged|preferable|preferred|"
    r"ideally|bonus|plus|or\s+equivalent|for\s+example|such\s+as|"
    r"any\s+of|would\s+be\s+much\s+more\s+than\s+necessary|more\s+than\s+necessary|"
    r"not\s+strictly\s+required|may\s+be\s+helpful)\b|\b(?:e\.g\.|i\.e\.|equiv\.))",
    re.I,
)
# Explicit course-code disjunction ("MCS 360 or CS 251", "CS107 or CS145", "CS221, CS229, or CS124")
_PREREQ_COURSE_DISJUNCTION_RE = re.compile(
    r"\b[A-Z]{2,5}\s?\d{2,4}[A-Z]?\b[^.;]{0,40}\bor\b[^.;]{0,40}\b[A-Z]{2,5}\s?\d{2,4}[A-Z]?\b",
    re.I,
)
_PREREQ_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s*)?(?:course\s+)?pre-?requisites?(?:\s+and\s+background)?\s*:?$",
    re.I,
)
_PREREQ_INLINE_RE = re.compile(
    r"^(?:course\s+)?pre-?requisites?\s*[-–—:]\s*(.*)$",
    re.I,
)
_PREREQ_STOP_SECTION_RE = re.compile(
    r"^(?:reference\s+(?:texts?|materials?)|(?:reading|supplementary)\s+materials?|"
    r"(?:required|recommended|optional)\s+(?:text(?:book)?s?|software|hardware|materials?)|textbooks?|"
    r"software\s+(?:environment|requirements?|tools?|setup)?\b|computing\s+environment\b|hardware\b|"
    r"learning\s+resources?\b|course\s+infrastructure\b|"
    r"programming\s+tutorials?|isbn\b|co-?requisites?\b|"
    r"units?\s+earned\b|credits?(?:\s+earned)?\b|\[enter\b|"
    r"course\s+(?:description|overview|details?|objectives?|goals?|summary|info(?:rmation)?|website|webpage|"
    r"schedule|materials|outcomes|policies|logistics|format|staff|code|title|name|number|credit|"
    r"communication(?:s)?|announcements?|expectations?|requirements?|technology|environment|structure|"
    r"infrastructure|calendar|attendance|evaluation|assessment|accommodations?|resources?|support|operations?)|"
    r"(?:class\s+)?communication(?:s)?\b|required\s+technology\b|announcements?\b|"
    r"(?:student\s+)?learning\s+outcomes?|student\s+learner\s+outcomes?|"
    r"catalog\s+(?:course\s+)?description|description\b|overview\b|grading|office\s+hours|schedule|"
    r"staff|instructors?|lecturer\b|teaching\s+assistants?|meeting\s+times?|class\s+times?|lecture\s+times?|"
    r"location\b|recitation\b|lecture\s+on\b|"
    r"exams?\b|assignments?\b|participation\b|labs?\b|academic\s+integrity|disability\b|"
    r"faq|discussion\s+sections?|module\b|week\s+\d|unit\s+\d|lecture\s+\d|co\d+\b)",
    re.I,
)
# Subheader inside a Prerequisites section switching from mandatory prerequisites to optional/recommended/disjunctive lists
_PREREQ_OPTIONAL_SUBHDR_RE = re.compile(
    r"(?:\bbelow\s+are\s+(?:optional|recommended)|"
    r"\boptional\s*,?\s*(?:but\s+)?(?:strongly\s+)?recommended\b|"
    r"\b(?:strongly\s+)?recommended\s+that\s+students\s+have\s+taken\b|"
    r"\b(?:one|any|at\s+least\s+one)\s+of\s+the\s+following\b[^.]{0,100}:\s*$|"
    r"^(?:optional|recommended)\s+(?:background|preparation|tools|software|setup|reading|readings?)\b)",
    re.I,
)
# Any capitalized syllabus metadata key-value line ("Required Textbook: ...", "Office Hours: ...", "Meeting Time: ...")
_METADATA_KEYVAL_LINE_RE = re.compile(
    r"^[A-Z][A-Za-z0-9 /&()-]{1,36}:\s+\S"
)
# Prose/pronoun/imperative/software-setup tokens that must never appear as a prerequisite concept head
_PREREQ_NON_CONCEPT_PROSE_RE = re.compile(
    r"(?:^(?:what|how|why|when|where|whether)\s+|"
    r"\b(?:i|we|you|your|my|our|students?|instructor|professor|prerequisites?|"
    r"ensure|install|enable|download|bring|attend|submit|enter\s+credits?|"
    r"units?\s+earned|credits?\s+earned|course\s+details?|recitation|location|"
    r"lecture\s+on\s+(?:monday|tuesday|wednesday|thursday|friday)|"
    r"vs\s*code|visual\s+studio|ide|jupyter|notebook|notebooks|laptop|extension|extensions|"
    r"textbook|textbooks|no\s+textbook|required\s+textbook|recommended\s+text|"
    r"grading|syllabus|office\s+hours|course\s+website|course\s+format|course\s+operations?)\b)",
    re.I,
)
_PREREQ_DANGLING_END_RE = re.compile(
    r"\b(?:additional|following|various|several|useful|related|appropriate|other|such|more|less|"
    r"is|are|was|were|be|been|have|has|had|must|should|will|would|can|could|may|might|that|which|who)\s*$",
    re.I,
)
_PREREQ_LEAD_FILLER_RE = re.compile(
    r"^(?:\(\d+\)\s*|[-•●▪◦*]\s*|basic\s+knowledge\s+of\s+|fundamental\s+concepts?\s+of\s+|"
    r"concepts?\s+of\s+(?:basic\s+)?|knowledge\s+(?:in|of)\s+(?:basic\s+)?|"
    r"familiarity\s+with\s+(?:basic\s+)?|some\s+idea\s+about\s+|elementary\s+)",
    re.I,
)
_PREREQ_CLAUSE_CUT_RE = re.compile(
    r"(?:\b(?:includes?|covers?|such\s+as|with\s+problem-solving|at\s+a\s+level\s+sufficient|which\s+|that\s+)|"
    r"\s+(?:is|are)\s+(?:assumed|expected|required|recommended|preferred|needed|helpful|useful|encouraged)\b).*$",
    re.I,
)
# Boilerplate/vague prerequisite phrases that should not be emitted as standalone concepts
_VAGUE_PREREQ_PHRASE_RE = re.compile(
    r"^(?:basic\s+computer\s+science\s+principles(?:\s+and\s+skills)?|"
    r"computer\s+science\s+principles(?:\s+and\s+skills)?|"
    r"writing\s+rigorous\s+proofs|rigorous\s+proofs|"
    r"required\s+textbook|recommended\s+text(?:book)?|"
    r"course\s+description|instructor\s+permission|consent\s+of\s+instructor)$",
    re.I,
)


def _canon_course_code(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.upper()).strip()
    m = re.match(r"^([A-Z]{2,5})\s*(\d{2,5}[A-Z]{0,2})$", s)
    return f"{m.group(1)} {m.group(2)}" if m else s


def _extract_valid_course_codes(segment: str, target_code: str | None = None) -> list[str]:
    codes: list[str] = []
    for m in _COURSE_CODE_RE.finditer(segment.upper()):
        code = _canon_course_code(m.group(1))
        parts = code.split()
        if len(parts) != 2:
            continue
        prefix, num_part = parts
        if prefix in _NON_COURSE_PREFIXES:
            continue
        digits = re.sub(r"[A-Z]+$", "", num_part)
        # Reject 4-digit calendar years (1900-2099)
        if len(digits) == 4 and digits.startswith(("19", "20")):
            continue
        if target_code and code == target_code:
            continue
        if code not in codes:
            codes.append(code)
    return codes


def _extract_mandatory_course_codes(item_clean: str, target_code: str | None = None) -> list[str]:
    """Extract course codes ONLY from unhedged, non-disjunctive mandatory clauses/parentheticals."""
    # Split parentheticals vs. main text so hedged parentheticals like "(e.g., CS107 or CS145 recommended)"
    # are screened independently from mandatory parentheticals like "(MATH 51)" or "(at a minimum, CS 103)".
    codes: list[str] = []
    parens = list(re.finditer(r"\(([^()]+)\)", item_clean))
    main_without_parens = re.sub(r"\([^()]+\)", " ", item_clean).strip()

    # 1. Check main text outside parentheses
    if main_without_parens and not _PREREQ_HEDGE_RE.search(main_without_parens) and not _PREREQ_COURSE_DISJUNCTION_RE.search(main_without_parens):
        # If there's a trailing "and ideally ..." tail, cut before the hedge cue
        main_strict = re.split(r"\b(?:and\s+ideally|ideally|or\s+equivalent|recommended|optional)\b", main_without_parens, maxsplit=1, flags=re.I)[0]
        if not _PREREQ_COURSE_DISJUNCTION_RE.search(main_strict):
            for c in _extract_valid_course_codes(main_strict, target_code=target_code):
                if c not in codes:
                    codes.append(c)

    # 2. Check each parenthetical individually
    for pm in parens:
        p_txt = pm.group(1).strip()
        if _PREREQ_NEGATION_RE.search(p_txt):
            continue
        if _PREREQ_HEDGE_RE.search(p_txt):
            continue
        if _PREREQ_COURSE_DISJUNCTION_RE.search(p_txt):
            continue
        # Reject disjunctive bare "or" between short course tokens inside parens (e.g. "(CS107 or CS145)")
        if re.search(r"\bor\b", p_txt, re.I) and len(_extract_valid_course_codes(p_txt, target_code=target_code)) >= 2:
            continue
        for c in _extract_valid_course_codes(p_txt, target_code=target_code):
            if c not in codes:
                codes.append(c)

    return codes


def _extract_prereq_concepts_from_lead(lead_part: str, max_items: int = 4) -> list[ConceptRef]:
    """Extract surface-faithful canonical INDEXED_REF concepts first, then clean OPEN_DISCOVERED prerequisite phrases."""
    out: list[ConceptRef] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()

    # Strip parentheticals first so hedged parenthetical examples don't leak into concept extraction
    lead_no_parens = re.sub(r"\([^()]*\)", " ", lead_part)
    lead_no_parens = re.sub(r"\s+", " ", lead_no_parens).strip(" .,:;-–—")
    if not lead_no_parens:
        return out
    # Reject narrative numbered sentences starting with pronouns/conditionals ("1. I use...", "2. If you use...")
    if re.match(r"^(?:\d+[.)]\s+)?(?:i|we|you|if|although|below|above|please)\b", lead_no_parens, re.I):
        return out

    # Strip course codes & anchor boilerplate (e.g. "CS 149 Course Description") before open discovery
    lead_no_codes = _COURSE_CODE_RE.sub(" ", lead_no_parens)
    lead_no_codes = re.sub(r"\bCourse\s+(?:Description|Overview|Title|Code)\b", " ", lead_no_codes, flags=re.I)
    lead_no_codes = re.sub(r"\s+", " ", lead_no_codes).strip(" .,:;-–—")

    # 1. Surface-faithful canonical INDEXED_REF hits first
    for _s, _e, cid, cname, cdom, surf in find_concept_mentions_v2(lead_no_parens):
        if not _is_surface_faithful_indexed_match(cname, lead_no_parens):
            continue
        if cid not in seen_ids:
            seen_ids.add(cid)
            seen_names.add(cname.lower())
            out.append(ConceptRef(cid, cname, cdom, "INDEXED_REF", surf))
            if len(out) >= max_items:
                return out

    # 2. Clean open-discovered phrases (cut explanatory clauses BEFORE splitting on , / ; / safe 'and')
    cleaned = _PREREQ_CLAUSE_CUT_RE.sub("", lead_no_codes)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,:;-–—")
    for raw_seg in _split_conjunctive_concept_phrases(cleaned):
        if len(out) >= max_items:
            break
        seg = _PREREQ_LEAD_FILLER_RE.sub("", raw_seg.strip()).strip(" .,:;-–—")
        if not seg or re.search(r"\blike\b", seg, re.I):
            continue
        if _VAGUE_PREREQ_PHRASE_RE.match(seg):
            continue
        if _PREREQ_HEDGE_RE.search(seg):
            continue
        if _PREREQ_NON_CONCEPT_PROSE_RE.search(seg) or _PREREQ_DANGLING_END_RE.search(seg):
            continue
        seg_idx = [
            h for h in find_concept_mentions_v2(seg)
            if _is_surface_faithful_indexed_match(h[3], lead_no_parens)
        ]
        if seg_idx:
            continue
        norm = _normalize_open_concept_name(seg)
        if not norm:
            continue
        if _VAGUE_PREREQ_PHRASE_RE.match(norm) or _PREREQ_NON_CONCEPT_PROSE_RE.search(norm):
            continue
        nlow = norm.lower()
        if nlow in seen_names:
            continue
        cid = stable_id("open_cpt", nlow)
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        seen_names.add(nlow)
        out.append(ConceptRef(cid, norm, "OPEN_DISCOVERED", "OPEN_DISCOVERED", seg[:64]))
    return out


def _infer_doc_course_target(text: str, doc_title: str) -> tuple[str | None, str]:
    target_code: str | None = None
    for code in _extract_valid_course_codes(doc_title.replace("_", " ")):
        target_code = code
        break
    if not target_code:
        header_clean = re.sub(
            r"\b(?:location|room|office|building|classroom|hall|place|where|phone)\s*:\s*[^|\n]{1,40}",
            " ",
            text[:400],
            flags=re.I,
        )
        for code in _extract_valid_course_codes(header_clean):
            target_code = code
            break
    if target_code:
        return target_code, f"{target_code} Course"
    cleaned_title = re.sub(r"\s+", " ", doc_title.replace("_", " ")).strip()
    if cleaned_title and cleaned_title.lower() != "custom user syllabus":
        return None, cleaned_title[:60]
    return None, "Target Course"


def extract_course_prereq_edges(
    text: str,
    doc_title: str = "",
) -> tuple[list[ConceptRef], list[dict[str, Any]]]:
    """Extract strictly mandatory course-level prerequisite statements and Prerequisites section blocks."""
    text = _normalize_unicode_text(text)
    doc_target_code, doc_target_norm = _infer_doc_course_target(text, doc_title)

    concepts_out: list[ConceptRef] = []
    edges_out: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    block_edge_counts: dict[str, int] = {}

    def _emit_prereq(h_ref: ConceptRef, t_norm: str, t_surf: str, quote_span: str, rule_name: str, entail: float) -> bool:
        t_cid = stable_id("open_cpt", t_norm.lower())
        if h_ref.concept_id == t_cid or (h_ref.concept_id, t_cid) in seen_pairs:
            return False
        if rule_name == "explicit_prereq_section" and block_edge_counts.get(t_cid, 0) >= 8:
            return False
        seen_pairs.add((h_ref.concept_id, t_cid))
        block_edge_counts[t_cid] = block_edge_counts.get(t_cid, 0) + 1
        concepts_out.append(h_ref)
        concepts_out.append(ConceptRef(t_cid, t_norm, "OPEN_DISCOVERED", "OPEN_DISCOVERED", t_surf))
        edges_out.append({
            "head_concept_id": h_ref.concept_id,
            "head_name": h_ref.canonical_name,
            "head_domain": h_ref.domain,
            "head_taxonomy_status": h_ref.taxonomy_status,
            "tail_concept_id": t_cid,
            "tail_name": t_norm,
            "tail_domain": "OPEN_DISCOVERED",
            "tail_taxonomy_status": "OPEN_DISCOVERED",
            "relation_type": "prerequisite_of",
            "evidence_channel": "EXPLICIT_PROSE",
            "entailment_prob": entail,
            "contradiction_prob": 0.02,
            "nuance_prob": 0.05,
            "quote_span": quote_span,
            "rule_name": rule_name,
        })
        return True

    # Part 1: Single-sentence explicit mandatory course-code prerequisite statements (e.g., CS 61A/B/C -> CS 186 Course)
    if doc_target_code:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
            s = sent.strip()
            if len(s) < 20 or len(s) > 360:
                continue
            if not _COURSE_PREREQ_SENT_RE.search(s):
                continue
            if _PREREQ_NEGATION_RE.search(s):
                continue
            if _PREREQ_HEDGE_RE.search(s) or _PREREQ_COURSE_DISJUNCTION_RE.search(s):
                continue
            codes = _extract_valid_course_codes(s, target_code=doc_target_code)
            for code in codes[:4]:
                h_norm = f"{code} Course"
                h_cid = stable_id("open_cpt", h_norm.lower())
                _emit_prereq(
                    ConceptRef(h_cid, h_norm, "OPEN_DISCOVERED", "OPEN_DISCOVERED", code),
                    doc_target_norm,
                    doc_target_code,
                    s,
                    "explicit_course_prerequisite",
                    0.84,
                )

    # Part 2: General multi-line Prerequisites section-block & inline hyphen/colon parser
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    current_course_code: str | None = None
    current_course_name: str | None = None
    in_toc_nav_block = False
    i = 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^#{1,4}\s+(?:on\s+this\s+page|table\s+of\s+contents|navigation|contents)\s*$", ln, re.I):
            in_toc_nav_block = True
            i += 1
            continue
        if in_toc_nav_block:
            if re.match(r"^#{1,4}\s+", ln):
                in_toc_nav_block = False
            else:
                i += 1
                continue
        m_cc = re.match(r"^Course\s+Code\s*[-–—:]\s*([A-Z0-9-]+)", ln, re.I)
        if m_cc:
            current_course_code = _canon_course_code(m_cc.group(1))
            current_course_name = None
            i += 1
            continue
        m_ct = re.match(r"^Course\s+(?:Title|Name)\s*[-–—:]\s*(.+)", ln, re.I)
        if m_ct:
            cname = re.sub(r"\s+", " ", m_ct.group(1)).strip(" .,:;-–—")
            if cname:
                current_course_name = cname[:80]
            i += 1
            continue

        collected_items: list[str] = []
        if _PREREQ_HEADING_RE.match(ln):
            j = i + 1
            while j < len(lines) and len(collected_items) < 8:
                nxt = lines[j]
                if (
                    re.match(r"^#{1,4}\s+", nxt)
                    or re.match(r"^Course\s+(?:Code|Title|Name)\s*[-–—:]", nxt, re.I)
                    or " | " in nxt
                    or _PREREQ_STOP_SECTION_RE.match(nxt)
                    or _PREREQ_OPTIONAL_SUBHDR_RE.search(nxt)
                    or re.match(r"^[●•▪◦*]\s*(?:lecture|recitation|lab|location|time|room|instructor|email|office|section)\b", nxt, re.I)
                ):
                    break
                if collected_items and re.match(r"^[a-z(]", nxt) and not re.match(r"^[-•●▪◦*]\s+", nxt):
                    collected_items[-1] = f"{collected_items[-1]} {nxt}"
                else:
                    collected_items.append(nxt)
                j += 1
            i = j
        else:
            m_in = _PREREQ_INLINE_RE.match(ln)
            if m_in:
                body = m_in.group(1).strip()
                if not body:
                    j = i + 1
                    while j < len(lines) and len(collected_items) < 4:
                        nxt = lines[j]
                        if (
                            re.match(r"^#{1,4}\s+", nxt)
                            or re.match(r"^Course\s+(?:Code|Title|Name)\s*[-–—:]", nxt, re.I)
                            or " | " in nxt
                            or _PREREQ_STOP_SECTION_RE.match(nxt)
                            or _PREREQ_OPTIONAL_SUBHDR_RE.search(nxt)
                            or re.match(r"^[●•▪◦*]\s*(?:lecture|recitation|lab|location|time|room|instructor|email|office|section)\b", nxt, re.I)
                        ):
                            break
                        if collected_items and re.match(r"^[a-z(]", nxt) and not re.match(r"^[-•●▪◦*]\s+", nxt):
                            collected_items[-1] = f"{collected_items[-1]} {nxt}"
                        else:
                            collected_items.append(nxt)
                        j += 1
                    i = j
                else:
                    # Only append the next line if it genuinely continues the prerequisite clause
                    # (never merge a subsequent section heading or Key: Value syllabus metadata field)
                    if not body.endswith(".") and i + 1 < len(lines):
                        nxt = lines[i + 1]
                        is_section_hdr = bool(
                            re.match(r"^#{1,4}\s+", nxt)
                            or _PREREQ_STOP_SECTION_RE.match(nxt)
                            or _PREREQ_OPTIONAL_SUBHDR_RE.search(nxt)
                            or _METADATA_KEYVAL_LINE_RE.match(nxt)
                            or re.fullmatch(r"(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\s*:?", nxt)
                        )
                        if len(nxt) <= 180 and not is_section_hdr and " | " not in nxt:
                            body = f"{body} {nxt}"
                            i += 1
                    collected_items.append(body)
                    i += 1
            else:
                i += 1
                continue

        if not collected_items:
            continue

        t_code = current_course_code or doc_target_code
        t_norm = current_course_name or (f"{current_course_code} Course" if current_course_code else doc_target_norm)
        t_surf = t_code or t_norm

        for item in collected_items:
            item_clean = re.sub(r"\s+", " ", item).strip()
            if len(item_clean) < 4 or _PREREQ_NEGATION_RE.search(item_clean):
                continue

            # If the entire main clause (outside parentheses) is hedged/recommended/optional, abstain
            main_outside_parens = re.sub(r"\([^()]+\)", " ", item_clean).strip()
            if _PREREQ_HEDGE_RE.search(main_outside_parens) and not re.search(r"\b(?:prerequisite|required|mandatory|at\s+a\s+minimum)\b", main_outside_parens, re.I):
                # Allow "Core programming and algorithm skills: CS 107, CS 161, and ideally ..." where hedge is in trailing tail
                lead_before_colon = main_outside_parens.split(": ", 1)[0] if ": " in main_outside_parens else main_outside_parens
                if _PREREQ_HEDGE_RE.search(lead_before_colon):
                    continue

            # If the entire item is a course-code disjunction (e.g. "MCS 360 or CS 251. See instructor..."), abstain
            first_sent = re.split(r"(?<!\be\.g)(?<!\bi\.e)(?<!\bequiv)\.\s+", item_clean, maxsplit=1, flags=re.I)[0]
            if _PREREQ_COURSE_DISJUNCTION_RE.search(re.sub(r"\([^()]+\)", " ", first_sent)):
                continue

            quote_span = f"[Prerequisites] {item_clean[:260]}"
            item_for_split = re.sub(
                r"^(?:[-*•●▪◦]\s*)?(?:required|mandatory|prerequisites?)\s*:\s*",
                "",
                item_clean,
                flags=re.I,
            ).strip()
            colon_idx = item_for_split.find(": ")
            if 0 < colon_idx <= 100:
                lead_part = item_for_split[:colon_idx].strip()
                body_part = item_for_split[colon_idx + 2:].strip()
            elif len(item_for_split) <= 160:
                lead_part = item_for_split
                body_part = ""
            else:
                sent_parts = re.split(r"(?<!\be\.g)(?<!\bi\.e)(?<!\bequiv)\.\s+", item_clean, maxsplit=1, flags=re.I)
                if len(sent_parts[0]) <= 220:
                    lead_part = sent_parts[0].strip()
                    body_part = sent_parts[1].strip() if len(sent_parts) > 1 else ""
                else:
                    lead_part = item_clean[:220].strip()
                    body_part = item_clean[220:].strip()

            item_emitted = 0
            # 1. Strictly mandatory course codes (zero hedged/optional/disjunctive codes)
            codes = _extract_mandatory_course_codes(lead_part, target_code=t_code)
            if not codes and body_part:
                codes = _extract_mandatory_course_codes(body_part[:200], target_code=t_code)
            for code in codes[:2]:
                h_norm = f"{code} Course"
                h_cid = stable_id("open_cpt", h_norm.lower())
                if _emit_prereq(
                    ConceptRef(h_cid, h_norm, "OPEN_DISCOVERED", "OPEN_DISCOVERED", code),
                    t_norm,
                    t_surf,
                    quote_span,
                    "explicit_prereq_section",
                    0.85,
                ):
                    item_emitted += 1
                    if item_emitted >= 3:
                        break

            # 2. Clean technical prerequisite concept phrases (skip if clause is purely a course-code list,
            #    a single '<CODE>, <Course Title>' listing already captured by its course code,
            #    or an explanatory sentence like "Familiarity with writing...")
            lead_plain = re.sub(r"\([^()]*\)", " ", lead_part).strip()
            is_code_titled_course_line = bool(
                codes and re.match(r"^(?:[-*•●▪◦]\s*)?[A-Z]{2,5}\s?\d{2,4}[A-Z]?\s*(?:[,:\-–—]\s*|$)", lead_plain, re.I)
            )
            is_explanatory_prose_lead = bool(
                re.match(r"^(?:familiarity\s+with\s+writing|knowledge\s+of\s+basic\s+computer\s+science)\b", lead_plain, re.I)
            )
            # Abstain on long running-prose, explanatory ("in part means..."), or disjunctive ("A or B" / "e.g.") prerequisite sentences
            is_disjunctive_or_long_prose = bool(
                (colon_idx <= 0 and len(lead_plain) > 110)
                or re.search(r"\b(?:or\s+c\+\+|or\s+equivalent|e\.g\.|such\s+as|typical|in\s+part\s+means)\b", lead_part, re.I)
                or (re.search(r"\b(?:required\s+)?experience\s+with\b", lead_plain, re.I) and re.search(r"\bor\b", lead_plain, re.I))
            )
            if item_emitted < 5 and not is_code_titled_course_line and not (codes and is_explanatory_prose_lead) and not is_disjunctive_or_long_prose:
                # Also abstain from emitting vague lead concept when parenthetical explicitly hedges the requirement as "recommended"
                if re.search(r"\([^)]*\brecommended\b[^)]*\)", item_clean, re.I) and not find_concept_mentions_v2(lead_plain):
                    continue
                for cref in _extract_prereq_concepts_from_lead(lead_part, max_items=4):
                    if _emit_prereq(cref, t_norm, t_surf, quote_span, "explicit_prereq_section", 0.85):
                        item_emitted += 1
                        if item_emitted >= 5:
                            break

    return concepts_out, edges_out


def extract_syllabus_outline_graph(
    text: str,
    doc_title: str = "",
    allow_open_discovery: bool = True,
    max_edges_per_block: int = 45,
) -> dict[str, Any]:
    """
    Parse structured syllabus units and emit:
      - `units`: list of SyllabusUnit metadata dicts
      - `concepts`: deduplicated list of ConceptRef dicts (INDEXED_REF + OPEN_DISCOVERED)
      - `candidates`: list of candidate edges (strictly adjacent SYLLABUS_SEQUENCE progressions + within-unit contrasts + mandatory course prereqs)
      - `concept_first_order`: dict[concept_id -> {course_block, order_idx, label, name}] for order-reversal conflict detection
    """
    units, bridgeable_slots_by_block, bridgeable_nums_by_block_kind = parse_syllabus_units_with_ledger(
        text, allow_open_discovery=allow_open_discovery
    )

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
        bridge_slots = bridgeable_slots_by_block.get(blk, set())

        # 1. Within-unit explicit contrast ("B-Trees vs. LSM-Trees", "Query Optimization: Selinger Algorithm vs SimpleDB")
        for u in blk_units:
            if _CONTRAST_IN_UNIT_RE.search(u.clean_body):
                clauses = re.split(r"\s*[:;|]\s*", u.clean_body)
                for clause in clauses:
                    m_con = _CONTRAST_IN_UNIT_RE.search(clause)
                    if not m_con:
                        continue
                    left_raw = clause[:m_con.start()].strip()
                    right_raw = clause[m_con.end():].split(",", 1)[0].strip()
                    # Resolve shared technical head noun in elided contrasts ("Generative vs discriminative models")
                    lw_raw = re.findall(r"[A-Za-z0-9+#-]+", left_raw)
                    rw_raw = re.findall(r"[A-Za-z0-9+#-]+", right_raw)
                    if (
                        len(lw_raw) == 1
                        and len(rw_raw) == 2
                        and rw_raw[1].lower() in {
                            "models", "algorithms", "methods", "networks", "classifiers",
                            "learning", "systems", "trees", "search", "testing",
                            "programming", "routing", "hashing", "scheduling", "allocation", "memory",
                        }
                        and lw_raw[0].lower() != rw_raw[1].lower()
                    ):
                        left_raw = f"{left_raw} {rw_raw[1]}"
                    left_cpts = extract_concepts_from_unit_text(
                        left_raw, max_concepts=1, allow_open_discovery=allow_open_discovery
                    )
                    right_cpts = extract_concepts_from_unit_text(
                        right_raw, max_concepts=1, allow_open_discovery=allow_open_discovery
                    )
                    if not left_cpts or not right_cpts:
                        continue
                    c1, c2 = left_cpts[0], right_cpts[0]
                    if c1.concept_id == c2.concept_id:
                        continue
                    # Guard against PDF-merged run-on contrast tails (e.g. "Bias vs. Variance Polynomial Regression"
                    # or "Pictures vs numbers Introduction to visualization Data Viz")
                    w1 = re.findall(r"[A-Za-z0-9+#-]+", c1.canonical_name)
                    w2 = re.findall(r"[A-Za-z0-9+#-]+", c2.canonical_name)
                    if len(w1) >= 5 or len(w2) >= 5:
                        continue
                    if len(w1) == 1 and len(w2) >= 3 and not re.search(r"\b(?:of|for|in|to|and)\b", c2.canonical_name, re.I):
                        continue
                    if len(w2) == 1 and len(w1) >= 3 and not re.search(r"\b(?:of|for|in|to|and)\b", c1.canonical_name, re.I):
                        continue
                    concepts_by_id.setdefault(c1.concept_id, c1)
                    concepts_by_id.setdefault(c2.concept_id, c2)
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

        def _is_acronym_equivalent(n1: str, n2: str) -> bool:
            def _strip_part_num(s: str) -> str:
                return re.sub(rf"(?:,?\s+[Pp]art)?\s+(?:{_ROMAN_PART_RE_STR}|{_ARABIC_PART_RE_STR})\s*$", "", s.strip()).strip()
            s1, s2 = _strip_part_num(n1), _strip_part_num(n2)
            # Check explicit parenthetical acronym match: "Convolutional Neural Network (CNN)" vs "CNN"
            p1 = [m.upper() for m in re.findall(r"\(([A-Za-z][A-Za-z0-9-]{1,8})\)", s1)]
            p2 = [m.upper() for m in re.findall(r"\(([A-Za-z][A-Za-z0-9-]{1,8})\)", s2)]
            s1_nopar = re.sub(r"\([^)]*\)", " ", s1).strip()
            s2_nopar = re.sub(r"\([^)]*\)", " ", s2).strip()
            if s2_nopar.upper() in p1 or s2_nopar.upper().rstrip("S") in p1:
                return True
            if s1_nopar.upper() in p2 or s1_nopar.upper().rstrip("S") in p2:
                return True
            w1 = [w for w in re.findall(r"[A-Za-z0-9]+", s1_nopar) if w.lower() not in {"of", "and", "in", "on", "for", "the", "a", "an"}]
            w2 = [w for w in re.findall(r"[A-Za-z0-9]+", s2_nopar) if w.lower() not in {"of", "and", "in", "on", "for", "the", "a", "an"}]
            if not w1 or not w2:
                return False
            def _matches(multi: list[str], short: list[str]) -> bool:
                if len(multi) < 2 or len(short) != 1:
                    return False
                init = "".join(w[0].upper() for w in multi)
                s_up = short[0].upper()
                return len(init) >= 2 and (s_up == init or s_up == init + "S")
            return _matches(w1, w2) or _matches(w2, w1)

        # 2. Strictly adjacent curriculum progression links (SYLLABUS_SEQUENCE) with Continuity Gate
        prev_unit: SyllabusUnit | None = None
        prev_primary: ConceptRef | None = None

        _GENERIC_SUBTOPICS = frozenset({
            "foundation", "foundations", "overview", "introduction", "intro",
            "basics", "fundamentals", "review", "recap", "summary",
        })

        for u_idx, u in enumerate(blk_units):
            if block_edge_count >= max_edges_per_block:
                break
            if prev_unit is not None and _norm_unit_stem(u.clean_body) == _norm_unit_stem(prev_unit.clean_body):
                # Same-topic repeat: mark slot/num bridgeable and keep prev_primary without self-loop
                bridge_slots.add(u.raw_slot_idx)
                if u.unit_num > 0:
                    bridgeable_nums_by_block_kind.setdefault((blk, u.unit_kind), set()).add(u.unit_num)
                prev_unit = u
                continue

            # Pick primary concept (or full ordered subtopic chain for comma/semicolon-enumerated multi-topic modules)
            prev_unit_cids = {c.concept_id for c in prev_unit.concepts} if prev_unit is not None else set()
            prev_primary_stem = _norm_unit_stem(prev_primary.canonical_name) if prev_primary is not None else ""
            prev_unit_stems = {_norm_unit_stem(c.canonical_name) for c in prev_unit.concepts} if prev_unit is not None else set()
            next_u = blk_units[u_idx + 1] if u_idx + 1 < len(blk_units) else None

            def _same_as_prev(c: ConceptRef) -> bool:
                if prev_primary is None:
                    return False
                c_stem = _norm_unit_stem(c.canonical_name)
                return bool(
                    c.concept_id == prev_primary.concept_id
                    or (c_stem and c_stem == prev_primary_stem)
                    or _is_acronym_equivalent(c.canonical_name, prev_primary.canonical_name)
                )

            def _prefer_more_specific_sibling(c: ConceptRef) -> bool:
                if len(u.concepts) < 2:
                    return False
                # Case 1: Repeated "ModulePrefix: Subtopic" header shared with the immediately next unit
                if (
                    c.concept_id == u.concepts[0].concept_id
                    and next_u is not None
                    and u.clean_body.lower().startswith(c.canonical_name.lower() + ":")
                    and next_u.clean_body.lower().startswith(c.canonical_name.lower() + ":")
                    and u.concepts[1].canonical_name.strip().lower() not in _GENERIC_SUBTOPICS
                ):
                    return True
                # Case 2: Single-word concept that is already a whole-word component of prev_primary
                # (e.g. "Imperfect Competition" -> "Competition, Productivity and Misallocation")
                c_txt = c.canonical_name.strip()
                if (
                    prev_primary is not None
                    and " " not in c_txt
                    and len(c_txt) >= 4
                    and re.search(rf"\b{re.escape(c_txt.lower())}\b", prev_primary.canonical_name.lower())
                ):
                    return True
                return False

            # v9.0 M4: For comma-enumerated multi-topic Module/Unit headers (e.g., "Module 2: CPU Scheduling,
            # Synchronization, Deadlocks"), retain all distinct short non-generic subtopics in left-to-right order
            # instead of dropping u.concepts[1:], while keeping Lecture/Week primary transitions unchanged.
            body_no_parens = re.sub(r"\([^()]*\)", " ", u.clean_body)
            is_multi_topic_enum = (
                u.unit_kind in ("Module", "Unit")
                and "," in body_no_parens
                and len(u.concepts) >= 2
                and not _CONTRAST_IN_UNIT_RE.search(u.clean_body)
            )
            unit_chain: list[ConceptRef] = []
            if is_multi_topic_enum:
                seen_local_ids: set[str] = set()
                seen_local_stems: set[str] = set()
                for c in u.concepts:
                    if len(c.canonical_name.split()) > 5:
                        continue
                    if c.canonical_name.strip().lower() in _GENERIC_SUBTOPICS:
                        continue
                    if _same_as_prev(c) or _prefer_more_specific_sibling(c):
                        continue
                    c_stem = _norm_unit_stem(c.canonical_name)
                    if c.concept_id in seen_local_ids or (c_stem and c_stem in seen_local_stems):
                        continue
                    seen_local_ids.add(c.concept_id)
                    if c_stem:
                        seen_local_stems.add(c_stem)
                    unit_chain.append(c)

            if len(unit_chain) >= 2:
                curr_entry = unit_chain[0]
                curr_exit = unit_chain[-1]
            else:
                curr_primary: ConceptRef | None = None
                for c in u.concepts:
                    c_stem = _norm_unit_stem(c.canonical_name)
                    if _same_as_prev(c) or _prefer_more_specific_sibling(c):
                        continue
                    if c.concept_id not in prev_unit_cids and c_stem not in prev_unit_stems and concept_first_order.get(c.concept_id, {}).get("order_idx") == u.order_idx:
                        curr_primary = c
                        break
                if curr_primary is None:
                    for c in u.concepts:
                        c_stem = _norm_unit_stem(c.canonical_name)
                        if _same_as_prev(c) or _prefer_more_specific_sibling(c):
                            continue
                        if c.concept_id not in prev_unit_cids and c_stem not in prev_unit_stems:
                            curr_primary = c
                            break
                if curr_primary is None:
                    for c in u.concepts:
                        if _same_as_prev(c):
                            continue
                        curr_primary = c
                        break
                if curr_primary is None:
                    # Entire unit repeated prev_primary (same-topic continuation): bridge over it
                    bridge_slots.add(u.raw_slot_idx)
                    if u.unit_num > 0:
                        bridgeable_nums_by_block_kind.setdefault((blk, u.unit_kind), set()).add(u.unit_num)
                    prev_unit = u
                    continue
                unit_chain = [curr_primary]
                curr_entry = curr_primary
                curr_exit = curr_primary

            if prev_unit is not None and prev_primary is not None:
                # Strict Adjacency Continuity Gate:
                # (a) Every raw schedule slot strictly between prev_unit and u must be explicitly bridgeable.
                slot_continuous = all(
                    s_idx in bridge_slots
                    for s_idx in range(prev_unit.raw_slot_idx + 1, u.raw_slot_idx)
                )
                # (b) If prev_unit and u share the same unit_kind (e.g. Lecture->Lecture or Week->Week)
                #     with explicit monotonic numbering, every skipped integer unit_num must be accounted
                #     for by a bridgeable break/exam/continuation slot.
                num_continuous = True
                if prev_unit.unit_kind == u.unit_kind and prev_unit.unit_num > 0 and u.unit_num > 0:
                    prev_end = max(prev_unit.unit_num, prev_unit.unit_end_num)
                    if u.unit_num < prev_unit.unit_num:
                        num_continuous = False
                    elif u.unit_num > prev_end + 1:
                        b_nums = bridgeable_nums_by_block_kind.get((blk, u.unit_kind), set())
                        num_continuous = all(
                            n in b_nums for n in range(prev_end + 1, u.unit_num)
                        )

                if slot_continuous and num_continuous:
                    h_ord = concept_first_order[prev_primary.concept_id]["order_idx"]
                    t_ord = concept_first_order[curr_entry.concept_id]["order_idx"]
                    if prev_primary.concept_id != curr_entry.concept_id and h_ord < t_ord:
                        key = (prev_primary.concept_id, curr_entry.concept_id, "precedes_in_syllabus")
                        if key not in seen_triples:
                            seen_triples.add(key)
                            candidates.append({
                                "head_concept_id": prev_primary.concept_id,
                                "head_name": prev_primary.canonical_name,
                                "head_domain": prev_primary.domain,
                                "head_taxonomy_status": prev_primary.taxonomy_status,
                                "tail_concept_id": curr_entry.concept_id,
                                "tail_name": curr_entry.canonical_name,
                                "tail_domain": curr_entry.domain,
                                "tail_taxonomy_status": curr_entry.taxonomy_status,
                                "relation_type": "precedes_in_syllabus",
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

            # Emit ordered within-unit subtopic progression links for multi-topic enumerated modules
            if len(unit_chain) >= 2:
                for sub_i in range(len(unit_chain) - 1):
                    if block_edge_count >= max_edges_per_block:
                        break
                    c_a, c_b = unit_chain[sub_i], unit_chain[sub_i + 1]
                    if c_a.concept_id == c_b.concept_id:
                        continue
                    # Avoid back-edges into topics already introduced in an earlier unit
                    if concept_first_order.get(c_b.concept_id, {}).get("order_idx", u.order_idx) < u.order_idx:
                        continue
                    key = (c_a.concept_id, c_b.concept_id, "precedes_in_syllabus")
                    if key not in seen_triples:
                        seen_triples.add(key)
                        candidates.append({
                            "head_concept_id": c_a.concept_id,
                            "head_name": c_a.canonical_name,
                            "head_domain": c_a.domain,
                            "head_taxonomy_status": c_a.taxonomy_status,
                            "tail_concept_id": c_b.concept_id,
                            "tail_name": c_b.canonical_name,
                            "tail_domain": c_b.domain,
                            "tail_taxonomy_status": c_b.taxonomy_status,
                            "relation_type": "precedes_in_syllabus",
                            "evidence_channel": "SYLLABUS_SEQUENCE",
                            "entailment_prob": 0.78,
                            "contradiction_prob": 0.02,
                            "nuance_prob": 0.12,
                            "quote_span": f"[{u.label}] {u.clean_body}",
                            "rule_name": "syllabus_unit_subtopic_progression",
                            "unit_order_head": u.order_idx,
                            "unit_order_tail": u.order_idx,
                        })
                        block_edge_count += 1

            prev_unit = u
            prev_primary = curr_exit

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
        r"\b(?:is|are)\s+(?:a\s+|an\s+|the\s+)?(?:mandatory\s+|required\s+|core\s+|key\s+|essential\s+)?(?:pre-?requisite|foundation)s?\s+(?:for|of|to)\b",
        re.I,
    ), "open_prose_prereq_fwd"),
    ("prerequisite_of", "FWD", re.compile(
        r"\b(?:before\s+(?:taking|enrolling\s+in|studying|starting|attempting)?|prior\s+to\s+(?:taking|enrolling\s+in|studying)?)\b",
        re.I,
    ), "open_prose_before_taking"),
    ("prerequisite_of", "REV", re.compile(
        r"\b(?:strictly\s+|typically\s+)?requires?\b.*\bas\s+(?:a\s+|an\s+)?(?:mandatory\s+|required\s+)?pre-?requisite\b",
        re.I,
    ), "open_prose_prereq_rev"),
    ("prerequisite_of", "REV", re.compile(
        r"\b(?:strictly\s+requires?|requires?\s+(?:prior\s+)?(?:knowledge|mastery|completion)\s+of|builds?\s+(?:directly\s+)?on|assumes?\s+(?:prior\s+)?(?:knowledge|mastery|completion)\s+of)\b",
        re.I,
    ), "open_prose_requires_rev"),
    ("contrasts_with", "SYM", re.compile(
        r"\b(?:contrasts?\s+with|compared\s+(?:to|with)|versus|vs\.?|alternative\s+to|differs?\s+from)\b",
        re.I,
    ), "open_prose_contrast"),
]

# Protected compound academic terms that must NOT be split on "and"
_PROTECTED_AND_COMPOUNDS = frozenset({
    "divide and conquer",
    "probability and statistics",
    "fault tolerance and replication",
    "design and analysis",
    "research and development",
    "search and rescue",
    "input and output",
    "branch and bound",
    "map and reduce",
    "publish and subscribe",
    "encode and decode",
    "bias and variance",
    "exploration and exploitation",
    "syntax and semantics",
    "parsing and translation",
    "network communication and rpc",
    "authentication and authorization",
})

_SINGLE_WORD_ACADEMIC_TOPICS = frozenset({
    "algorithms", "calculus", "statistics", "probability", "algebra", "geometry", "topology",
    "trigonometry", "combinatorics", "optimization", "cryptography", "networking", "compilers",
    "databases", "graphics", "security", "robotics", "electronics", "thermodynamics", "mechanics",
    "electromagnetism", "microeconomics", "macroeconomics", "econometrics", "biochemistry",
    "genetics", "immunology", "neuroscience", "pharmacology", "pathology", "epidemiology",
    "python", "java", "rust", "golang", "javascript", "typescript", "matlab", "haskell", "scala",
    "sql", "c++", "c#", "linux", "unix", "git", "docker", "kubernetes",
    "concurrency", "parallelism", "virtualization", "paging", "deadlocks", "synchronization",
    "threads", "processes", "hashing", "indexing", "caching", "routing", "scheduling",
    "backpropagation", "regularization", "tokenization", "embeddings", "transformers",
    "recursion", "pointers", "graphs", "trees", "heaps", "sorting", "searching",
})


def _split_conjunctive_concept_phrases(text: str) -> list[str]:
    """Split comma/semicolon and safe coordinating 'and'/'&' lists into separate concept phrases."""
    out: list[str] = []
    for seg in re.split(r"\s*(?:,\s+(?:and|&)\s+|[,;])\s*", text.strip(), flags=re.I):
        s = seg.strip(" .,:;-–—")
        if not s:
            continue
        low = re.sub(r"\s+", " ", s.lower())
        if (
            low in _PROTECTED_AND_COMPOUNDS
            or any(low.endswith(" " + comp) for comp in _PROTECTED_AND_COMPOUNDS)
            or not re.search(r"\s+(?:and|&)\s+", s, re.I)
        ):
            out.append(s)
            continue
        parts = [p.strip(" .,:;-–—") for p in re.split(r"\s+(?:and|&)\s+", s, flags=re.I) if p.strip(" .,:;-–—")]
        if len(parts) < 2:
            out.append(s)
            continue
        # Only split on 'and' if every piece looks like an independent academic phrase
        # (multi-word concept, technical acronym, or recognized single-word discipline/topic)
        valid_split = True
        for p in parts:
            pw = re.findall(r"[A-Za-z0-9+#/-]+", p)
            if not pw or len(pw) > 6:
                valid_split = False
                break
            if len(pw) == 1:
                w = pw[0]
                if w.lower() not in _SINGLE_WORD_ACADEMIC_TOPICS and w.upper() not in _TECHNICAL_ACRONYMS:
                    valid_split = False
                    break
        if valid_split:
            out.extend(parts)
        else:
            out.append(s)
    return out


_OPEN_PROSE_LEAD_SCAFFOLD_RE = re.compile(
    r"^(?:"
    r"(?:week|module|unit|lecture|session)\s+\d{1,2}\s*(?:\([^)]{1,50}\))?\s*[:\-–—]\s*|"
    r"(?:in\s+this\s+(?:course|module|unit|class),?\s+)?|"
    r"(?:students|learners|participants)\s+(?:must|should|are\s+required\s+to|are\s+expected\s+to|need\s+to)\s+(?:have\s+)?(?:completed|taken|passed|mastered|studied|understood|known)\s+|"
    r"(?:having\s+)?(?:completed|taken|passed|mastered|studied)\s+|"
    r"(?:prior\s+|solid\s+|strong\s+|basic\s+|working\s+|foundational\s+)?(?:knowledge|mastery|understanding|background|completion|experience|proficiency|familiarity)\s+(?:of|in|with)\s+|"
    r"(?:taking|enrolling\s+in|studying|starting|learning)\s+|"
    r"(?:a\s+|an\s+|the\s+)"
    r")+",
    re.I,
)

_OPEN_PROSE_TRAIL_CUT_RE = re.compile(
    r"(?:"
    r"\s+(?:in\s+order\s+to|so\s+that|to\s+(?:understand|preserve|guarantee|select|ground|enable|learn|master|succeed)|"
    r"across\s+|within\s+|during\s+|when\s+|where\s+|which\s+|that\s+|with\s+a\s+grade|"
    r"as\s+a\s+(?:mandatory\s+|required\s+)?pre-?requisite|in\s+this\s+course|in\s+modern\s+|in\s+sql\s+|in\s+crash-stop\s+|"
    r"in\s+(?:distributed|database|operating|computer|machine|neural|network|parallel|concurrent|information|software)\s+\w+)"
    r").*$",
    re.I,
)

_OPEN_PROSE_CLAUSE_PATTERNS: list[tuple[str, str, re.Pattern[str], str]] = [
    (
        "prerequisite_of",
        "FWD",
        re.compile(
            r"^(?P<lhs>.{3,140}?)\s+(?:is|are)\s+(?:a\s+|an\s+|the\s+)?(?:mandatory\s+|required\s+|core\s+|key\s+|essential\s+)?"
            r"(?:pre-?requisite|foundation)s?\s+(?:for|of|to)\s+(?P<rhs>.{3,140})$",
            re.I,
        ),
        "open_prose_clause_prereq_fwd",
    ),
    (
        "prerequisite_of",
        "FWD",
        re.compile(
            r"^(?:(?:students|learners|participants)\s+(?:must|should|are\s+required\s+to|are\s+expected\s+to|need\s+to)\s+)?"
            r"(?:have\s+)?(?:completed|taken|passed|mastered|studied)\s+(?P<lhs>.{3,120}?)\s+"
            r"(?:before\s+(?:taking|enrolling\s+in|studying|starting|attempting)?|prior\s+to\s+(?:taking|enrolling\s+in|studying)?)\s+"
            r"(?P<rhs>.{3,120})$",
            re.I,
        ),
        "open_prose_clause_before_taking",
    ),
    (
        "prerequisite_of",
        "FWD",
        re.compile(
            r"^(?P<lhs>.{3,120}?)\s+must\s+be\s+(?:completed|taken|passed|mastered)\s+"
            r"(?:before|prior\s+to)\s+(?:taking\s+|enrolling\s+in\s+|studying\s+)?(?P<rhs>.{3,120})$",
            re.I,
        ),
        "open_prose_clause_must_before",
    ),
    (
        "prerequisite_of",
        "REV",
        re.compile(
            r"^(?P<lhs>.{3,120}?)\s+(?:strictly\s+)?requires?\s+(?P<rhs>.{3,120}?)\s+"
            r"as\s+(?:a\s+|an\s+)?(?:mandatory\s+|required\s+)?pre-?requisite\.?$",
            re.I,
        ),
        "open_prose_clause_prereq_rev",
    ),
    (
        "prerequisite_of",
        "REV",
        re.compile(
            r"^(?P<lhs>.{3,120}?)\s+(?:builds?\s+(?:directly\s+)?on|assumes?\s+(?:prior\s+)?(?:knowledge|mastery|completion)\s+of|"
            r"requires?\s+(?:prior\s+)?(?:knowledge|mastery|completion)\s+of)\s+(?P<rhs>.{3,120})$",
            re.I,
        ),
        "open_prose_clause_requires_rev",
    ),
]

_PROSE_PRONOUN_OR_META_RE = re.compile(
    r"^(?:it|this|that|these|those|they|them|we|you|students?|learners?|instructors?|"
    r"this\s+course|the\s+course|this\s+class|the\s+class|course|class|syllabus|homework|"
    r"assignment|laptop|textbook|permission|consent|instructor\s+permission)$",
    re.I,
)


def _resolve_open_prose_concepts(span: str, max_items: int = 3) -> list[dict[str, Any]]:
    """Resolve a cleaned prose LHS/RHS span into INDEXED_REF or validated OPEN_DISCOVERED concept dicts."""
    s = _normalize_unicode_text(span).strip(" .,:;-–—")
    s = _OPEN_PROSE_LEAD_SCAFFOLD_RE.sub("", s).strip(" .,:;-–—")
    s = _OPEN_PROSE_TRAIL_CUT_RE.sub("", s).strip(" .,:;-–—")
    # Strip trailing parenthetical qualifiers when not technical acronyms
    s = re.sub(r"\s*\([^()]{1,60}\)\s*$", "", s).strip(" .,:;-–—")
    if not s or len(s) < 2 or _PROSE_PRONOUN_OR_META_RE.fullmatch(s):
        return []
    # Abstain on disjunctive "A or B" spans
    if re.search(r"\bor\b", s, re.I):
        return []

    resolved: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for part in _split_conjunctive_concept_phrases(s):
        if len(resolved) >= max_items:
            break
        p = _OPEN_PROSE_LEAD_SCAFFOLD_RE.sub("", part).strip(" .,:;-–—")
        if not p or _PROSE_PRONOUN_OR_META_RE.fullmatch(p):
            continue
        if _PREREQ_HEDGE_RE.search(p) or _PREREQ_NEGATION_RE.search(p):
            continue
        if _PREREQ_NON_CONCEPT_PROSE_RE.search(p) or _PREREQ_DANGLING_END_RE.search(p):
            continue

        # 1. Exact or surface-faithful INDEXED_REF match first (only if the match covers the phrase cleanly)
        idx_hits = [
            h for h in find_concept_mentions_v2(p)
            if _is_surface_faithful_indexed_match(h[3], p)
        ]
        if idx_hits:
            best_h = max(idx_hits, key=lambda h: len(h[5]))
            _s, _e, cid, cname, cdom, surf = best_h
            # Only bind to INDEXED_REF if it covers most of the phrase (avoid collapsing "Linear Algebra" vs "Machine Learning")
            if len(surf) >= max(3, int(0.65 * len(p))):
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    resolved.append({
                        "concept_id": cid,
                        "canonical_name": cname,
                        "domain": cdom,
                        "taxonomy_status": "INDEXED_REF",
                        "surface_form": surf,
                    })
                continue

        # 2. Validated OPEN_DISCOVERED phrase
        norm = _normalize_open_concept_name(p)
        if not norm:
            continue
        if _VAGUE_PREREQ_PHRASE_RE.match(norm) or _PROSE_PRONOUN_OR_META_RE.fullmatch(norm):
            continue
        words = re.findall(r"[A-Za-z0-9+#/-]+", norm)
        if len(words) > 6:
            continue
        cid = stable_id("open_cpt", norm.lower())
        if cid not in seen_ids:
            seen_ids.add(cid)
            resolved.append({
                "concept_id": cid,
                "canonical_name": norm,
                "domain": "OPEN_DISCOVERED",
                "taxonomy_status": "OPEN_DISCOVERED",
                "surface_form": p[:64],
            })
    return resolved


def extract_open_prose_relations(
    paragraph: str,
    known_concepts: list[dict[str, Any]],
    prompt_injection_flagged: bool = False,
) -> list[dict[str, Any]]:
    """Extract explicit prose relations involving OPEN_DISCOVERED concepts (0 LLM tokens).

    v9.0 runs two complementary passes:
      1. Known-concept matcher across catalog + outline-discovered concepts.
      2. Open clause-span NP extractor around explicit academic prerequisite cues,
         so standalone prose like 'Linear Algebra is a prerequisite for Machine Learning.'
         or 'Students should have completed Data Structures before taking Algorithms.'
         extracts accurately even with zero catalog or schedule pre-population.
    """
    if len(paragraph) < 16:
        return []
    # Build longest-first matchers over all known concepts (INDEXED_REF + OPEN_DISCOVERED)
    patterns: list[tuple[int, dict[str, Any], re.Pattern[str]]] = []
    seen_names: set[str] = set()
    for c in (known_concepts or []):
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
        s = re.sub(r"\s+", " ", _normalize_unicode_text(sent)).strip()
        if len(s) < 16 or s.endswith("?"):
            continue
        # Strict sentence-level negation & hedge guard for prerequisite cues
        sent_negated = bool(_PREREQ_NEGATION_RE.search(s))
        sent_hedged = bool(_PREREQ_HEDGE_RE.search(s))

        # --- Pass 1: Known-concept matcher (catalog + outline concepts) ---
        if patterns:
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
            if len(mentions) >= 2:
                for i in range(len(mentions) - 1):
                    s1, e1, c1 = mentions[i]
                    s2, e2, c2 = mentions[i + 1]
                    if c1["concept_id"] == c2["concept_id"]:
                        continue
                    if c1["taxonomy_status"] == "INDEXED_REF" and c2["taxonomy_status"] == "INDEXED_REF":
                        continue
                    between = s[e1:s2]
                    if len(between) > 120:
                        continue
                    for rel_type, direction, rpat, rname in _OPEN_PROSE_RULES:
                        if rel_type == "prerequisite_of" and (sent_negated or sent_hedged):
                            continue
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

        # --- Pass 2: Open clause-span NP extraction for out-of-catalog standalone prose ---
        if sent_negated or sent_hedged:
            continue
        # Strip optional leading "Injected Poison Block:" or "Week N (Label):" header for clause matching
        s_clause = re.sub(r"^Injected\s+Poison\s+Block\s*:\s*", "", s, flags=re.I)
        s_clause = re.sub(r"^(?:Week|Module|Unit|Lecture)\s+\d{1,2}\s*(?:\([^)]{1,50}\))?\s*:\s*", "", s_clause, flags=re.I)
        s_clause = s_clause.rstrip(".!;").strip()
        if len(s_clause) < 16 or len(s_clause) > 260:
            continue

        for rel_type, direction, cpat, rname in _OPEN_PROSE_CLAUSE_PATTERNS:
            m_cl = cpat.match(s_clause)
            if not m_cl:
                continue
            lhs_raw = m_cl.group("lhs")
            rhs_raw = m_cl.group("rhs")
            # If both LHS and RHS already contain distinct canonical INDEXED_REF mentions (e.g.,
            # "Raft Consensus is a prerequisite of Paxos Consensus in distributed systems"),
            # defer strictly to the canonical INDEXED_REF extractor so no duplicate open edge is emitted.
            lhs_idx_ids = {h[2] for h in find_concept_mentions_v2(lhs_raw)}
            rhs_idx_ids = {h[2] for h in find_concept_mentions_v2(rhs_raw)}
            if lhs_idx_ids and rhs_idx_ids and (lhs_idx_ids != rhs_idx_ids or len(lhs_idx_ids) > 1):
                break
            lhs_cpts = _resolve_open_prose_concepts(lhs_raw, max_items=3)
            rhs_cpts = _resolve_open_prose_concepts(rhs_raw, max_items=3)
            if not lhs_cpts or not rhs_cpts:
                continue
            heads, tails = (lhs_cpts, rhs_cpts) if direction == "FWD" else (rhs_cpts, lhs_cpts)
            for hc in heads:
                for tc in tails:
                    if hc["concept_id"] == tc["concept_id"]:
                        continue
                    # Preserve v2 extractor ownership when both endpoints are INDEXED_REF on standard cues
                    if hc["taxonomy_status"] == "INDEXED_REF" and tc["taxonomy_status"] == "INDEXED_REF":
                        continue
                    key = (hc["concept_id"], tc["concept_id"], rel_type)
                    if key in seen_keys:
                        continue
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


def _extract_html_elem_text(elem: Any) -> str:
    """Extract readable text from an HTML list item/definition, keeping bold/br title boundaries clear."""
    has_break = elem.find(["br", "p", "div"]) is not None
    if has_break:
        raw_parts = [
            re.sub(r"\s+", " ", part).strip()
            for part in elem.get_text("\n", strip=True).splitlines()
        ]
        # Re-merge short inline fragments (from <a>, <b>, <span>) onto their logical line using block tags
        segs: list[str] = []
        buf: list[str] = []
        for child in elem.children:
            cname = getattr(child, "name", None)
            if cname in ("br", "p", "div"):
                if buf:
                    s_cur = re.sub(r"\s+", " ", " ".join(buf)).strip()
                    if s_cur:
                        segs.append(s_cur)
                    buf = []
                if cname in ("p", "div"):
                    s_blk = re.sub(r"\s+", " ", child.get_text(" ", strip=True)).strip()
                    if s_blk:
                        segs.append(s_blk)
            else:
                txt_c = child.get_text(" ", strip=True) if hasattr(child, "get_text") else str(child)
                txt_c = re.sub(r"\s+", " ", txt_c).strip()
                if txt_c:
                    buf.append(txt_c)
        if buf:
            s_cur = re.sub(r"\s+", " ", " ".join(buf)).strip()
            if s_cur:
                segs.append(s_cur)
        if not segs:
            return ""
        if len(segs) >= 2 and len(segs[0]) <= 110 and segs[0][-1] not in ".?!:;":
            return f"{segs[0]}: {' '.join(segs[1:])}"
        return " ".join(segs)
    return re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()


_WEEKDAY_HDR_RE = re.compile(
    r"^(?:mon(?:day)?|tue(?:s|sday)?|wed(?:nesday)?|thu(?:rs|rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)\.?$",
    re.I,
)
_NON_LECTURE_EVENT_CLASSES = frozenset({
    "hw", "homework", "assignment", "assignments", "lab", "labs",
    "section", "sections", "recitation", "recitations", "discussion", "discussions",
    "exam", "exams", "midterm", "final", "quiz", "quizzes",
    "oh", "office", "officehours", "holiday", "holidays", "other",
    "deadline", "deadlines", "due", "project", "projects", "noevent",
})
_LECTURE_EVENT_CLASSES = frozenset({
    "lecture", "lectures", "lec", "class", "classes", "topic", "topics", "talk", "seminar",
})
_RESOURCE_ANCHOR_TEXTS = frozenset({
    "slides", "slide", "recording", "recordings", "video", "videos", "pdf", "pptx", "ppt",
    "notes", "note", "class notes", "lecture notes", "blank", "blank slides",
    "annotated", "annotated slides", "inked", "inked slides", "handout", "handouts",
    "html", "handwritten", "solutions", "sols", "solution",
    "worksheet", "colab", "demo", "code", "reading", "readings", "transcript",
    "part a", "part b", "zoom", "panopto", "youtube", "podcast",
})
_TOPIC_COL_HDR_RE = re.compile(
    r"\b(?:topic|topics|lecture|lectures|content|contents|subject|subjects|"
    r"material|materials|description|title|lesson|agenda|theme)\b",
    re.I,
)
_NON_TOPIC_COL_HDR_RE = re.compile(
    r"\b(?:reading|readings|reference|references|homework|hw|assignment|assignments|"
    r"discussion|lab|project|projects|quiz|exam|notes/assignments|due|deadline|slides)\b",
    re.I,
)
_TIME_OR_LOC_PREFIX_RE = re.compile(
    r"^(?:\d{1,2}\s+)?(?:\d{1,2}:\d{2}(?:\s*(?:am|pm))?(?:\s*[-–—]\s*\d{1,2}:\d{2}(?:\s*(?:am|pm))?)?\s*)?"
    r"(?:lecture\s*[:\-–—]?\s*)?",
    re.I,
)


def _is_hidden_elem(elem: Any) -> bool:
    """Return True if an HTML element or any ancestor is hidden via style/hidden/aria-hidden."""
    cur = elem
    while cur is not None and getattr(cur, "name", None):
        attrs = getattr(cur, "attrs", {}) or {}
        if "hidden" in attrs or str(attrs.get("aria-hidden", "")).lower() == "true":
            return True
        style = str(attrs.get("style", "")).lower()
        if re.search(r"display\s*:\s*none|visibility\s*:\s*hidden", style):
            return True
        cur = getattr(cur, "parent", None)
    return False


_BRIDGE_EVENT_CLASSES = frozenset({
    "exam", "exams", "midterm", "final", "holiday", "holidays", "break", "recess",
})


def _clean_html_topic_cell(cell: Any, br_sep: str = " ") -> str:
    """Extract clean topic text from a schedule cell, removing pure resource links (Slides/Recording/PDF)."""
    import copy

    frag = copy.copy(cell)
    # Remove known boilerplate metadata spans if present
    for sp in frag.find_all(["span", "div"], class_=True):
        cls_set = {c.lower() for c in (sp.get("class") or [])}
        if cls_set & {"datespan", "location", "room", "time", "badge", "label"}:
            sp.decompose()
    # Remove pure resource-link anchors ("Slides", "Recording", "PDF", "Notes", "Class Notes")
    for a in list(frag.find_all("a")):
        atxt = _normalize_unicode_text(re.sub(r"\s+", " ", a.get_text(" ", strip=True))).strip(" []()|/•-").lower()
        if atxt in _RESOURCE_ANCHOR_TEXTS or re.fullmatch(r"(?:lec|lecture|note|notes|slides?|pdf)\s*\d*", atxt):
            a.decompose()
    # Replace <br> with chosen separator so adjacent lines don't concatenate words
    for br in frag.find_all("br"):
        br.replace_with(br_sep)
    # Delimit nested <li> items with '; ' so heading + sub-bullet lists stay cleanly separated
    for li in frag.find_all("li"):
        li.insert_before("; ")
        li.insert_after("; ")
    txt = _normalize_unicode_text(re.sub(r"\s+", " ", frag.get_text(" ", strip=True))).strip()
    # Strip bracketed resource tags (e.g. "[Blank: ]", "[Class Notes]") and empty brackets/parens
    txt = _BRACKET_RESOURCE_TAG_RE.sub(" ", txt)
    txt = re.sub(r"\[\s*(?:[,/|;:]\s*)*\]|\(\s*(?:[,/|;:]\s*)*\)", " ", txt)
    txt = _strip_benign_schedule_notes(txt)
    # Strip any unmatched trailing '[' fragment left by partially decomposed resource markup
    if "[" in txt and "]" not in txt[txt.rfind("["):]:
        txt = txt[:txt.rfind("[")].strip()
    txt = re.sub(r"\s*;\s*(?:;\s*)*", "; ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    # Strip orphaned resource delimiters like trailing "/ " or "Slides / Recording"
    txt = re.sub(r"(?:\s*[/|•;]\s*)+$", "", txt).strip()
    txt = re.sub(r"^(?:\s*[/|•;]\s*)+", "", txt).strip()
    txt = re.sub(r"\b(?:slides?|recording|video|pdf|pptx|notes?)\s*(?:/\s*(?:slides?|recording|video|pdf|pptx|notes?)\s*)*$", "", txt, flags=re.I).strip()
    txt = re.sub(r"(?:\s*[/|•;]\s*)+$", "", txt).strip()
    return txt


def _extract_calendar_cell_lectures(td: Any) -> list[tuple[str, str]]:
    """
    Extract 0+ (slot_status, clean_text) tuples from a single weekday calendar-grid <td> cell.
    slot_status is 'PARSED', 'BRIDGE_BREAK_OR_EXAM', or 'NON_TOPIC_SPEAKER'.
    """
    import copy

    td_classes = {c.lower() for c in (td.get("class") or [])}
    if td_classes & {"holiday", "holidays", "exam", "exams"}:
        txt = _clean_html_topic_cell(td) or "Holiday"
        return [("BRIDGE_BREAK_OR_EXAM", txt)]
    if td_classes & {"noevent", "empty", "pad", "daytd", "monthtd"}:
        return []

    # Check whether this day cell uses structured event <div>/<p>/<li> blocks with semantic classes
    typed_blocks: list[tuple[str, Any]] = []
    for blk in td.find_all(["div", "li", "p"], class_=True):
        cls_set = {c.lower() for c in (blk.get("class") or [])}
        if cls_set & _LECTURE_EVENT_CLASSES:
            typed_blocks.append(("lecture", blk))
        elif cls_set & _BRIDGE_EVENT_CLASSES:
            typed_blocks.append(("bridge", blk))
        elif cls_set & _NON_LECTURE_EVENT_CLASSES:
            typed_blocks.append(("non_lecture", blk))

    out: list[tuple[str, str]] = []
    if typed_blocks:
        has_lecture = any(k == "lecture" for k, _ in typed_blocks)
        for kind, blk in typed_blocks:
            if kind == "bridge" and not has_lecture:
                btxt = _clean_html_topic_cell(blk) or "Exam/Holiday"
                out.append(("BRIDGE_BREAK_OR_EXAM", btxt))
                continue
            if kind != "lecture":
                continue
            # Prefer explicit description span/div when provided (e.g. createcal.pl calendars)
            desc = blk.find(["span", "div"], class_=lambda c: c and "description" in str(c).lower())
            if desc is not None:
                topic = _clean_html_topic_cell(desc)
            else:
                frag = copy.copy(blk)
                for sp in frag.find_all(["span", "div"], class_=True):
                    cs = {c.lower() for c in (sp.get("class") or [])}
                    if cs & {"datespan", "location", "room", "time"}:
                        sp.decompose()
                    elif "summary" in cs and re.fullmatch(r"lecture|class|topic", sp.get_text(" ", strip=True), re.I):
                        sp.decompose()
                topic = _clean_html_topic_cell(frag)
                topic = _TIME_OR_LOC_PREFIX_RE.sub("", topic).strip(" :-–—|")
            if not topic or len(topic) < 3:
                continue
            st = _classify_slot_body(topic)
            if st == "PARSED":
                out.append(("PARSED", topic))
            elif st == "BRIDGE_BREAK_OR_EXAM":
                out.append(("BRIDGE_BREAK_OR_EXAM", topic))
            elif st in ("NON_TOPIC_SPEAKER", "NON_TOPIC_ADMIN"):
                out.append(("NON_TOPIC_SPEAKER", topic))
        return out

    # Untyped calendar cell (e.g., MIT 6.5840 or plain weekday calendar grids)
    raw_txt = _clean_html_topic_cell(td)
    if not raw_txt or len(raw_txt) < 4:
        return []
    # Preserve explicit inline "LEC N (inst): Topic" markers if present
    m_lec = _INLINE_LEC_RE.search(raw_txt)
    if m_lec:
        body_raw = _strip_benign_schedule_notes(m_lec.group("body").strip())
        st = _classify_slot_body(body_raw)
        if st == "BRIDGE_BREAK_OR_EXAM":
            out.append(("BRIDGE_BREAK_OR_EXAM", body_raw))
        elif st in ("NON_TOPIC_SPEAKER", "NON_TOPIC_ADMIN"):
            out.append(("NON_TOPIC_SPEAKER", body_raw))
        else:
            body = _strip_speaker_attribution(body_raw)
            if body:
                out.append(("PARSED", body))
            else:
                out.append(("NON_TOPIC_SPEAKER", body_raw))
        return out
    cleaned = _TIME_OR_LOC_PREFIX_RE.sub("", raw_txt).strip(" :-–—|")
    if len(cleaned) < 4 or re.fullmatch(r"\d{1,2}", cleaned):
        return []
    cleaned_no_date = _DATE_TOKEN_RE.sub("", cleaned).strip(" .,:;-–—|")
    if len(cleaned_no_date) < 4:
        return []
    if _BRIDGEABLE_BREAK_OR_EXAM_RE.search(cleaned_no_date[:90]):
        out.append(("BRIDGE_BREAK_OR_EXAM", cleaned))
        return out
    if re.match(r"^(?:due|assigned|hw|homework|lab|section|recitation|quiz|project|office\s+hours?|add\s+date|drop\s+date)\b", cleaned_no_date, re.I):
        return []
    st = _classify_slot_body(cleaned_no_date)
    if st == "PARSED":
        out.append(("PARSED", cleaned_no_date))
    elif st == "BRIDGE_BREAK_OR_EXAM":
        out.append(("BRIDGE_BREAK_OR_EXAM", cleaned))
    elif st == "NON_TOPIC_SPEAKER":
        out.append(("NON_TOPIC_SPEAKER", cleaned_no_date))
    return out


def _expand_html_table_grid(table: Any) -> list[list[Any]]:
    """Expand an HTML <table> with rowspan/colspan into a 2D aligned grid of BeautifulSoup cell nodes."""
    grid: list[list[Any]] = []
    # Handle HTML5 shorthand where <thead> contains direct <th>/<td> without an enclosing <tr>
    thead = table.find("thead", recursive=False)
    if thead is not None and not _is_hidden_elem(thead):
        direct_hdr_cells = thead.find_all(["th", "td"], recursive=False)
        if direct_hdr_cells and not thead.find("tr", recursive=False):
            hdr_row: list[Any] = []
            for th in direct_hdr_cells:
                try:
                    cs = max(1, int(th.get("colspan", 1)))
                except (TypeError, ValueError):
                    cs = 1
                for off in range(cs):
                    hdr_row.append(th if off == 0 else None)
            if hdr_row:
                grid.append(hdr_row)

    trs = [tr for tr in table.find_all("tr") if tr.find_parent("table") == table and not _is_hidden_elem(tr)]
    # pending[col] = (remaining_rows, cell_or_none_for_placeholder)
    pending: dict[int, tuple[int, Any]] = {}
    for tr in trs:
        row_cells: list[Any] = []
        col = 0
        raw_tds = tr.find_all(["th", "td"], recursive=False)
        idx = 0
        while idx < len(raw_tds) or any(k >= col for k in pending):
            if col in pending:
                rem, spanned_cell = pending[col]
                row_cells.append(spanned_cell)
                if rem <= 1:
                    del pending[col]
                else:
                    pending[col] = (rem - 1, spanned_cell)
                col += 1
                continue
            if idx >= len(raw_tds):
                break
            td = raw_tds[idx]
            idx += 1
            try:
                cs = max(1, int(td.get("colspan", 1)))
            except (TypeError, ValueError):
                cs = 1
            try:
                rs = max(1, int(td.get("rowspan", 1)))
            except (TypeError, ValueError):
                rs = 1
            for offset in range(cs):
                row_cells.append(td if offset == 0 else None)
                if rs > 1:
                    # Store None placeholder for spanned rows so column indices stay exact without duplicating text
                    pending[col + offset] = (rs - 1, None)
            col += cs
        if row_cells:
            grid.append(row_cells)
    return grid


_MULTI_LEC_CODE_SPLIT_RE = re.compile(r"(?<!^)(?=\bL\d{1,2}\s+[A-Z])")
_SINGLE_LEC_CODE_RE = re.compile(r"^L0*(\d{1,2})\s*[:\-–—.]?\s*(.+)$")


def _extract_topic_cell_items(cell: Any, is_slides_col: bool = False) -> list[str]:
    """
    Extract 1+ logical lecture/slot items from a single HTML schedule topic cell.
    Handles multi-lecture cells containing multiple <p>/<li>/<div> blocks (e.g. UMich EECS 485)
    as well as multi-link slide cells separated by <br> (e.g. Princeton COS 226).
    """
    # Check for distinct block children (<p>, <li>, <div>) holding separate lectures/slots
    block_children = [
        ch for ch in cell.find_all(["p", "li", "div"], recursive=False)
        if not _is_hidden_elem(ch)
    ]
    if not block_children:
        # Handle <ul>/<ol> wrapping <li> items directly inside <td>
        direct_lists = [ch for ch in cell.find_all(["ul", "ol"], recursive=False) if not _is_hidden_elem(ch)]
        if len(direct_lists) == 1:
            block_children = [li for li in direct_lists[0].find_all("li", recursive=False) if not _is_hidden_elem(li)]

    def _choose_br_sep(node: Any) -> str:
        non_res_links = [
            a for a in node.find_all("a")
            if _normalize_unicode_text(a.get_text(" ", strip=True)).strip(" []()|/•-").lower() not in _RESOURCE_ANCHOR_TEXTS
        ]
        has_cap_br_topics = False
        if node.find("br") is not None:
            raw_br_segs = [
                _normalize_unicode_text(s).strip()
                for s in node.stripped_strings
                if _normalize_unicode_text(s).strip()
                and _normalize_unicode_text(s).strip(" []()|/•-").lower() not in _RESOURCE_ANCHOR_TEXTS
                and not _BRACKET_RESOURCE_TAG_RE.fullmatch(_normalize_unicode_text(s).strip())
            ]
            if len(raw_br_segs) >= 2 and sum(1 for seg in raw_br_segs if seg[0].isupper() and len(seg) >= 4) >= 2:
                has_cap_br_topics = True
        return "; " if (is_slides_col or has_cap_br_topics or (len(non_res_links) >= 2 and node.find("br") is not None)) else " "

    if len(block_children) >= 2:
        items: list[str] = []
        for ch in block_children:
            t = _clean_html_topic_cell(ch, br_sep=_choose_br_sep(ch))
            if t and len(t) >= 3:
                items.append(t)
        if items:
            return items

    cell_txt = _clean_html_topic_cell(cell, br_sep=_choose_br_sep(cell))
    if not cell_txt or len(cell_txt) < 3:
        return []

    # Split inline multi-lecture strings like "L01 Introduction L02 Static Pages"
    if len(re.findall(r"\bL\d{1,2}\s+[A-Z]", cell_txt)) >= 2:
        parts = [p.strip() for p in _MULTI_LEC_CODE_SPLIT_RE.split(cell_txt) if p.strip()]
        if len(parts) >= 2:
            return parts
    return [cell_txt]


def _validate_slides_topic_column(grid: list[list[Any]], hdr_row_idx: int, col_idx: int) -> bool:
    """Return True if a 'SLIDES' column carries descriptive topic titles rather than generic 'Slides'/'PDF' links."""
    non_empty = 0
    substantive = 0
    for r_i in range(hdr_row_idx + 1, min(len(grid), hdr_row_idx + 25)):
        row = grid[r_i]
        if col_idx >= len(row) or row[col_idx] is None:
            continue
        raw_all = _normalize_unicode_text(row[col_idx].get_text(" ", strip=True)).strip()
        if not raw_all or raw_all in ("-", "–", "—", "N/A"):
            continue
        non_empty += 1
        cleaned = _clean_html_topic_cell(row[col_idx], br_sep="; ")
        if len(cleaned) >= 4 and re.search(r"[A-Za-z]{3,}", cleaned):
            substantive += 1
    return substantive >= 4 and non_empty > 0 and (substantive / non_empty) >= 0.45


def extract_structured_text_from_html(path: Path) -> str:
    """
    Extract structure-preserving syllabus text from HTML (v6.5):
      1. Multi-column weekday calendar grids (Mon..Fri): extracts chronological lecture blocks
         and explicit bridge/non-topic markers (exams, holidays, guest speakers) so the
         continuity gate never fabricates jump-edges.
      2. Headered schedule tables with rowspan/colspan alignment: detects explicit Topic/Lecture
         columns (plus validated SLIDES-link topic columns like Princeton COS 226), tracks
         explicit '#' lecture numbers, splits multi-lecture cells (like UMich EECS 485),
         and emits explicit bridge/non-topic slot markers.
      3. Page-layout wrapper tables (1-2 rows containing sidebar nav + main <ul>/<p>/<h2> body):
         unwrapped into DOM-order traversal instead of collapsing into a single pipe row.
      4. Generic/unheadered tables: preserves pipe-separated rows (' | ') for legacy formats.
      5. Non-table headings, paragraphs, and list items in DOM order.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    for anchor in soup.find_all("a", class_=lambda c: c and any(k in (c if isinstance(c, list) else [c]) for k in ("headerlink", "anchor-link", "anchorjs-link"))):
        anchor.decompose()
    for nav_tag in list(soup.find_all(["nav"])) + list(soup.find_all(attrs={"role": "navigation"})):
        if nav_tag.parent is not None and nav_tag.find("table") is None:
            nav_tag.decompose()

    lines: list[str] = []
    seen: set[str] = set()
    calendar_lec_seq = 0
    table_lec_seq = 0
    marker_seq = 0
    layout_tables: set[int] = set()

    def _emit(line: str, dedup: bool = True) -> None:
        s = _normalize_unicode_text(re.sub(r"\s+", " ", line)).strip()
        if not s:
            return
        if not dedup or s not in seen:
            seen.add(s)
            lines.append(s)

    # Process innermost content tables (skip outer layout wrapper tables)
    all_tables = [t for t in soup.find_all("table") if not _is_hidden_elem(t) and t.find("table") is None]
    for tbl in all_tables:
        direct_trs = [tr for tr in tbl.find_all("tr") if tr.find_parent("table") == tbl and not _is_hidden_elem(tr)]
        if not direct_trs:
            continue

        # Detect Case 1: Multi-day weekday calendar grid (any header row has >= 3 distinct weekday names)
        weekday_hdr_idx = -1
        for r_i, tr in enumerate(direct_trs[:3]):
            hdr_texts = [re.sub(r"\s+", " ", c.get_text(" ", strip=True)) for c in tr.find_all(["th", "td"], recursive=False)]
            wk_hits = {t.lower()[:3] for t in hdr_texts if _WEEKDAY_HDR_RE.match(t)}
            if len(wk_hits) >= 3:
                weekday_hdr_idx = r_i
                break

        if weekday_hdr_idx != -1:
            for tr in direct_trs[weekday_hdr_idx + 1:]:
                tds = tr.find_all("td", recursive=False)
                if not tds:
                    continue
                for td in tds:
                    if _is_hidden_elem(td):
                        continue
                    try:
                        if int(td.get("colspan", 1)) >= 3:
                            continue
                    except (TypeError, ValueError):
                        pass
                    for st, topic in _extract_calendar_cell_lectures(td):
                        if st == "PARSED":
                            calendar_lec_seq += 1
                            _emit(f"Lecture {calendar_lec_seq}: {topic}")
                        elif st == "BRIDGE_BREAK_OR_EXAM":
                            marker_seq += 1
                            _emit(f"__BRIDGE_SLOT__ [c{marker_seq}] {topic}", dedup=False)
                        else:
                            calendar_lec_seq += 1
                            marker_seq += 1
                            _emit(f"__NON_TOPIC_SLOT__ [c{marker_seq}] Lecture {calendar_lec_seq}: {topic}", dedup=False)
            continue

        # Detect Case 2: Headered schedule table with explicit Topic/Lecture (or validated SLIDES) column
        grid = _expand_html_table_grid(tbl)
        if len(grid) >= 2:
            hdr_row_idx = -1
            topic_col = -1
            lec_num_col = -1
            is_slides_topic_col = False
            has_date_or_week_col = False
            for r_i in range(min(2, len(grid))):
                non_null = [c for c in grid[r_i] if c is not None]
                if not non_null:
                    continue
                row_txts = [
                    _normalize_unicode_text(re.sub(r"\s+", " ", c.get_text(" ", strip=True))) if c is not None else ""
                    for c in grid[r_i]
                ]
                if r_i > 0 and not all(getattr(c, "name", "") == "th" for c in non_null):
                    continue
                if any(re.match(r"^(?:week|wk|lec|lecture)\s*\d+\b", t, re.I) or _DATE_TOKEN_RE.search(t) for t in row_txts):
                    continue
                cand_topic = -1
                cand_priority = -1
                cand_slides = -1
                cand_num_col = -1
                cand_dw = False
                has_deliverable_hdr = False
                has_explicit_lec_topic_hdr = False
                for c_i, htxt in enumerate(row_txts):
                    hlow = htxt.lower().strip()
                    if re.search(r"\b(?:due\s+date|method\s+of\s+submission|submission|date\s+assigned|deliverable|turn\s*in)\b", hlow):
                        has_deliverable_hdr = True
                    if re.search(r"\b(?:topic|topics|lecture|lectures|lesson|syllabus|agenda)\b", hlow) and not _NON_TOPIC_COL_HDR_RE.search(hlow):
                        has_explicit_lec_topic_hdr = True
                    if re.search(r"(?:\b(?:date|day|week|wk\.?|session|lec\.?)\b|^#$)", hlow):
                        cand_dw = True
                    if re.fullmatch(r"(?:#|no\.?|num\.?|lec\.?\s*#?|lecture\s*#)", hlow):
                        cand_num_col = c_i
                    if _TOPIC_COL_HDR_RE.search(hlow) and not _NON_TOPIC_COL_HDR_RE.search(hlow):
                        prio = 2 if re.search(r"\b(?:topic|topics|description|content|contents|subject|subjects|title)\b", hlow) else 1
                        if prio > cand_priority:
                            cand_priority = prio
                            cand_topic = c_i
                    elif re.search(r"\bslides?\b", hlow) and cand_slides == -1:
                        cand_slides = c_i
                if has_deliverable_hdr and not has_explicit_lec_topic_hdr:
                    continue
                if cand_topic != -1 and cand_dw:
                    hdr_row_idx = r_i
                    topic_col = cand_topic
                    lec_num_col = cand_num_col if cand_num_col != cand_topic else -1
                    has_date_or_week_col = True
                    break
                if cand_topic == -1 and cand_slides != -1 and cand_dw:
                    if _validate_slides_topic_column(grid, r_i, cand_slides):
                        hdr_row_idx = r_i
                        topic_col = cand_slides
                        lec_num_col = cand_num_col if cand_num_col != cand_slides else -1
                        is_slides_topic_col = True
                        has_date_or_week_col = True
                        break

            if hdr_row_idx != -1 and topic_col != -1 and has_date_or_week_col:
                for r_i in range(hdr_row_idx + 1, len(grid)):
                    row = grid[r_i]
                    if topic_col >= len(row) or row[topic_col] is None:
                        continue
                    row_lec_num: int | None = None
                    if lec_num_col != -1 and lec_num_col < len(row) and row[lec_num_col] is not None:
                        num_txt = _normalize_unicode_text(row[lec_num_col].get_text(" ", strip=True)).strip()
                        if re.fullmatch(r"\d{1,2}", num_txt):
                            row_lec_num = int(num_txt)

                    items = _extract_topic_cell_items(row[topic_col], is_slides_col=is_slides_topic_col)
                    for item_txt in items:
                        # 1. Explicit "L01 Introduction" / "L12 Google File System" format
                        m_lcode = _SINGLE_LEC_CODE_RE.match(item_txt)
                        if m_lcode:
                            lec_n = int(m_lcode.group(1))
                            body = _strip_benign_schedule_notes(m_lcode.group(2).strip())
                            st = _classify_slot_body(body)
                            table_lec_seq = max(table_lec_seq + 1, lec_n)
                            if st == "PARSED":
                                _emit(f"Lecture {lec_n}: {body}")
                            elif st == "BRIDGE_BREAK_OR_EXAM":
                                marker_seq += 1
                                _emit(f"__BRIDGE_SLOT__ [t{marker_seq}] Lecture {lec_n}: {body}", dedup=False)
                            else:
                                marker_seq += 1
                                _emit(f"__NON_TOPIC_SLOT__ [t{marker_seq}] Lecture {lec_n}: {body}", dedup=False)
                            continue

                        # 2. Inline "LEC N:" format
                        m_in = _INLINE_LEC_RE.search(item_txt)
                        if m_in:
                            lec_n = int(m_in.group("num"))
                            body_raw = _strip_benign_schedule_notes(m_in.group("body").strip())
                            st = _classify_slot_body(body_raw)
                            table_lec_seq = max(table_lec_seq + 1, lec_n)
                            if st == "PARSED":
                                body = _strip_speaker_attribution(body_raw)
                                if body:
                                    _emit(f"Lecture {lec_n}: {body}")
                                else:
                                    marker_seq += 1
                                    _emit(f"__NON_TOPIC_SLOT__ [t{marker_seq}] Lecture {lec_n}: {body_raw}", dedup=False)
                            elif st == "BRIDGE_BREAK_OR_EXAM":
                                marker_seq += 1
                                _emit(f"__BRIDGE_SLOT__ [t{marker_seq}] Lecture {lec_n}: {body_raw}", dedup=False)
                            else:
                                marker_seq += 1
                                _emit(f"__NON_TOPIC_SLOT__ [t{marker_seq}] Lecture {lec_n}: {body_raw}", dedup=False)
                            continue

                        # 3. Leading lecture number ("1. Intro to AI")
                        m_lead_num = re.match(r"^(?:(?:Lecture|Lec|Session)\s+)?(\d{1,2})[.):]\s+(.+)$", item_txt, re.I)
                        if m_lead_num:
                            lec_n = int(m_lead_num.group(1))
                            body = _strip_benign_schedule_notes(m_lead_num.group(2).strip())
                            st = _classify_slot_body(body)
                            table_lec_seq = max(table_lec_seq + 1, lec_n)
                            if st == "PARSED":
                                _emit(f"Lecture {lec_n}: {body}")
                            elif st == "BRIDGE_BREAK_OR_EXAM":
                                marker_seq += 1
                                _emit(f"__BRIDGE_SLOT__ [t{marker_seq}] Lecture {lec_n}: {body}", dedup=False)
                            else:
                                marker_seq += 1
                                _emit(f"__NON_TOPIC_SLOT__ [t{marker_seq}] Lecture {lec_n}: {body}", dedup=False)
                            continue

                        # 4. General topic/break/non-topic cell (with optional explicit row_lec_num from '#' column)
                        # Skip pure resource-only cells (e.g. "Slides: PPT | PDF/6 | PDF/1")
                        if re.fullmatch(
                            r"(?:slides?|notes?|videos?|handouts?|materials?)\s*:?"
                            r"(?:\s*(?:ppt|pptx|pdf(?:/\d+)?|html|video|recording|zip|\||/|•|-|;))*",
                            item_txt,
                            re.I,
                        ):
                            continue
                        st = _classify_slot_body(item_txt)
                        if st == "BRIDGE_BREAK_OR_EXAM":
                            marker_seq += 1
                            if row_lec_num is not None:
                                table_lec_seq = max(table_lec_seq + 1, row_lec_num)
                                _emit(f"__BRIDGE_SLOT__ [t{marker_seq}] Lecture {row_lec_num}: {item_txt}", dedup=False)
                            else:
                                _emit(f"__BRIDGE_SLOT__ [t{marker_seq}] {item_txt}", dedup=False)
                            continue
                        if st == "NON_TOPIC_ADMIN":
                            # Interleaved assignment/homework/quiz release/due row — not a lecture slot
                            continue
                        if st == "NON_TOPIC_SPEAKER":
                            marker_seq += 1
                            if row_lec_num is not None:
                                table_lec_seq = max(table_lec_seq + 1, row_lec_num)
                                _emit(f"__NON_TOPIC_SLOT__ [t{marker_seq}] Lecture {row_lec_num}: {item_txt}", dedup=False)
                            else:
                                _emit(f"__NON_TOPIC_SLOT__ [t{marker_seq}] {item_txt}", dedup=False)
                            continue

                        if row_lec_num is not None:
                            lec_n = row_lec_num
                            table_lec_seq = max(table_lec_seq + 1, lec_n)
                        else:
                            table_lec_seq += 1
                            lec_n = table_lec_seq
                        _emit(f"Lecture {lec_n}: {item_txt}")
                continue

        # Detect Case 2b: Page-layout wrapper table (1-2 rows where a cell holds structured lists/headings)
        if len(direct_trs) <= 2:
            rich_blocks = sum(len(td.find_all(["li", "p", "h1", "h2", "h3", "h4"])) for tr in direct_trs for td in tr.find_all(["td", "th"], recursive=False))
            has_list = any(td.find(["ul", "ol"]) is not None for tr in direct_trs for td in tr.find_all(["td", "th"], recursive=False))
            if rich_blocks >= 4 or (has_list and rich_blocks >= 3):
                layout_tables.add(id(tbl))
                continue

        # Case 3: Generic/unheadered table (preserve pipe-separated rows for MIT/custom tables)
        for tr in direct_trs:
            cells = [_normalize_unicode_text(re.sub(r"\s+", " ", c.get_text(" ", strip=True))) for c in tr.find_all(["th", "td"], recursive=False)]
            cells = [c for c in cells if c]
            if cells:
                row_txt = " | ".join(cells)
                if len(row_txt) >= 12:
                    _emit(row_txt)

    # Preserve DOM reading order for non-table (and layout-wrapper) headings, paragraphs, and list items
    for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "dd"]):
        if _is_hidden_elem(elem):
            continue
        parent_tbl = elem.find_parent("table")
        if parent_tbl is not None and id(parent_tbl) not in layout_tables:
            continue
        if elem.find("tr") is not None:
            continue
        if elem.name == "p" and elem.find_parent("li") is not None:
            continue
        if elem.name in ("h1", "h2", "h3", "h4"):
            txt = _normalize_unicode_text(re.sub(r"\s+", " ", elem.get_text(" ", strip=True))).strip()
            if len(txt) < 3:
                continue
            out_line = f"## {txt}"
        elif elem.name in ("li", "dd"):
            txt = _normalize_unicode_text(_extract_html_elem_text(elem))
            if len(txt) < 4:
                continue
            out_line = txt
        else:
            if elem.find("br") is not None:
                import copy
                frag_p = copy.copy(elem)
                for br_t in frag_p.find_all("br"):
                    br_t.replace_with("\n")
                br_segs = [
                    _normalize_unicode_text(re.sub(r"[ \t\r]+", " ", seg)).strip()
                    for seg in frag_p.get_text(" ").split("\n")
                    if seg.strip()
                ]
                unit_seg_hits = sum(
                    1 for seg in br_segs
                    if re.match(r"^(?:Weeks?|Wk|Module|Unit|Lecture|LEC|Lec|Chapter|Session)\s*\d{1,2}\s*[:\-–—]", seg, re.I)
                )
                if unit_seg_hits >= 2:
                    for seg in br_segs:
                        if len(seg) >= 4:
                            _emit(seg)
                    continue
            txt = _normalize_unicode_text(re.sub(r"\s+", " ", elem.get_text(" ", strip=True))).strip()
            if len(txt) < 15:
                continue
            out_line = txt
        _emit(out_line)

    return "\n".join(lines)


# Intentional hyphen prefixes to preserve when rejoining PDF line-break hyphens (e.g. "NP-\ncompleteness")
_KEEP_HYPHEN_PREFIX_RE = re.compile(
    r"(?:^|[\s(/])(?:"
    r"[A-Z]{1,4}|[0-9]+|[a-z]|"
    r"self|non|pre|sub|co|re|multi|semi|cross|pseudo|quasi|anti|auto|inter|intra|"
    r"meta|micro|macro|over|under|post|super|hyper|real|high|low|large|small|fine|coarse|"
    r"well|ill|open|closed|depth|breadth|top|bottom|client|server|key|read|write|"
    r"single|double|two|three|one|in|out|up|down|on|off|end|back|front|half|full|"
    r"first|second|best|worst|zero|few|divide|min|max|left|right|red|black|quick|merge|"
    r"time|space|data|bit|byte|word|line|row|col|load|cache|page|block|disk|file|log|lock|"
    r"wait|dead|live|race|fork|join|map|reduce|feed|nearest|decision|support"
    r")-$",
)
_NEW_PDF_LINE_START_RE = re.compile(
    r"^(?:(?:Week|Wk|Module|Unit|Lecture|Lec|Session)\s+\d{1,2}\b|Course\s+(?:Code|Title|Name)\b|"
    r"Pre-?requisites?\s*[:\-–—]|Text\s*Books?\s*:|References?\s*:|Grading\b|Exams?\b|Assignment\b|#[#\s])",
    re.I,
)
_INLINE_SCHEDULE_HINT_RE = re.compile(
    r"\b(?:Week|Module|Unit|Lecture)\s+\d{1,2}\s*[:\-–—]",
    re.I,
)


def _rejoin_pdf_wrapped_lines(raw_lines: list[str]) -> list[str]:
    """
    Rejoin PDF line-break hyphenations, unclosed parentheticals, and wrapped inline schedule
    paragraphs after NFKC normalization, while preserving distinct schedule rows/headings.
    """
    out: list[str] = []
    for ln in raw_lines:
        cur = _normalize_unicode_text(re.sub(r"\s+", " ", ln)).strip()
        if not cur:
            continue
        if not out:
            out.append(cur)
            continue

        prev = out[-1]
        # 1. Line-break hyphenation ("struc-\ntures", "pro-\ngramming", "NP-\ncompleteness")
        if prev.endswith("-") and not prev.endswith("--") and re.match(r"^[a-z]", cur):
            if _KEEP_HYPHEN_PREFIX_RE.search(prev):
                out[-1] = prev + cur
            else:
                out[-1] = prev[:-1] + cur
            continue

        # Never merge if the next line explicitly begins a new schedule row or section heading
        if _NEW_PDF_LINE_START_RE.match(cur):
            out.append(cur)
            continue

        # 2. Unclosed parenthetical continuation ("... mini-topics (ensembles, attention,\ntransformers, etc.)")
        if prev.count("(") > prev.count(")"):
            out[-1] = f"{prev} {cur}"
            continue

        # 3. Wrapped inline multi-unit schedule paragraph ("Weekly schedule: Week 1: ..., Week 5: greedy\ngraph algorithms, Week 6: ...")
        if _INLINE_SCHEDULE_HINT_RE.search(prev) and not prev.endswith((".", "?", "!")):
            if _INLINE_SCHEDULE_HINT_RE.search(cur) or re.match(r"^[a-z]", cur):
                out[-1] = f"{prev} {cur}"
                continue

        out.append(cur)
    return out


def _extract_pdf_with_pymupdf(path: Path) -> str:
    """Extract course headers, Pre-requisite lines, and table-aligned Module rows via PyMuPDF."""
    import fitz

    doc = fitz.open(str(path))
    out_lines: list[str] = []
    in_course = False
    in_module_table = False
    for pg in doc:
        raw_pg_lines = [
            _normalize_unicode_text(re.sub(r"\s+", " ", l)).strip()
            for l in (pg.get_text("text") or "").splitlines()
        ]
        page_lines = _rejoin_pdf_wrapped_lines([l for l in raw_pg_lines if l])
        has_mod_header = False
        # Emit plain lines (skipping raw vertical module cells once inside a module table)
        emitted_page_tbl_rows: list[str] = []
        tabs = pg.find_tables()
        for t in tabs.tables:
            rows = t.extract()
            if not rows or len(rows[0]) < 3:
                continue
            hdr0 = _normalize_unicode_text(" ".join(str(c or "") for c in rows[0][:3])).lower()
            is_headered_mod = "module" in hdr0 and "topic" in hdr0
            if is_headered_mod:
                in_module_table = True
                has_mod_header = True
            if is_headered_mod or (
                in_course
                and in_module_table
                and len(rows[0]) >= 6
                and any(re.fullmatch(r"[1-6]", str(r[0] or "").strip()) for r in rows)
            ):
                for r in rows:
                    c0 = _normalize_unicode_text(re.sub(r"\s+", " ", str(r[0] or ""))).strip()
                    c1 = _normalize_unicode_text(re.sub(r"\s+", " ", str(r[1] or ""))).strip()
                    if re.fullmatch(r"[1-6]", c0) and len(c1) >= 4:
                        c1 = re.sub(r"-\s+", "-", c1)
                        emitted_page_tbl_rows.append(f"Module {c0}: {c1}")

        skip_raw_after_mod = False
        for ln in page_lines:
            if re.search(r"Course\s+(?:Code|Title|Name)\s*[-–—:]", ln, re.I):
                in_course = True
                in_module_table = False
                skip_raw_after_mod = False
                out_lines.append(ln)
                continue
            if re.search(r"^(?:Text\s*Books?|References?)\s*:|^(?:Course\s+Outcomes|Study\s+Material|Course\s+Evaluation)\b", ln, re.I):
                skip_raw_after_mod = False
                if not re.match(r"^Course\s+Outcomes", ln, re.I):
                    in_module_table = False
                out_lines.append(ln)
                continue
            if re.fullmatch(r"Module(?:\s+No\.?)?", ln, re.I):
                in_module_table = True
                skip_raw_after_mod = True
                continue
            if not skip_raw_after_mod:
                out_lines.append(ln)
        if has_mod_header or emitted_page_tbl_rows:
            out_lines.extend(emitted_page_tbl_rows)
    return "\n".join(out_lines)


_PDF_KEY_COL_HDR_RE = re.compile(
    r"^(?:date|dates|week|wk|wks|day|session|class|lec|lecture|module|unit|meeting|#|no\.?)\b",
    re.I,
)
_PDF_TOPIC_COL_HDR_RE = re.compile(
    r"\b(?:topic|topics|lecture|lectures|content|contents|subject|subjects|"
    r"description|title|material|materials|lesson|agenda|theme|coverage)\b",
    re.I,
)
_PDF_NON_TOPIC_HDR_RE = re.compile(
    r"^(?:reading|readings|assignment|assignments|homework|hw|due|deadline|project|lab|labs|quiz|hours|hrs)\b",
    re.I,
)
_PDF_SUBLINE_ADMIN_RE = re.compile(
    r"^(?:lab|recitation|discussion|hw|homework|assignment|project|reading|readings|"
    r"due|quiz|deliverable|checkpoint|milestone|slides?|notes?)\s*(?:\d+\s*)?[:\-–—]",
    re.I,
)
_PDF_DATE_OR_NUM_KEY_RE = re.compile(
    r"^(?:"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+\d{1,2}\b|"
    r"\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|"
    r"\d{4}-\d{2}-\d{2}\b|"
    r"(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\.?\s*,?\s*(?:\d{1,2}/\d{1,2}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)\.?\s+\d{1,2})\b|"
    r"(?:week|wk|session|class|lec|lecture|module|unit)\s*\d{1,2}\b|"
    r"\d{1,2}\b"
    r")",
    re.I,
)


_PDF_WRAP_END_WORD_RE = re.compile(
    r"(?:[,:/\-–—]|\b(?:and|or|of|in|on|to|for|with|the|a|an|by|from|as|at|into|using|via|their|its|is|are|be|that|which)|\b(?:the|a|an)\s+[A-Z][a-z]+)$",
    re.I,
)


def _clean_pdf_table_topic_cell(raw_cell: str) -> str:
    """Clean a multi-line PDF schedule table topic cell, de-hyphenating, dropping lab/HW sub-lines, and separating distinct topic lines."""
    raw_lines = [
        _normalize_unicode_text(re.sub(r"\s+", " ", ln)).strip()
        for ln in str(raw_cell or "").splitlines()
    ]
    non_empty = [ln for ln in raw_lines if ln]
    if not non_empty:
        return ""
    # Rejoin line-break hyphenation across sub-lines
    rejoined: list[str] = []
    for ln in non_empty:
        if rejoined and rejoined[-1].endswith("-") and not rejoined[-1].endswith("--") and ln and ln[0].islower():
            rejoined[-1] = rejoined[-1][:-1] + ln
        else:
            rejoined.append(ln)
    # Drop administrative sub-lines (e.g. "Lab: Python review", "HW 1 due:") when substantive topic lines exist
    substantive = [ln for ln in rejoined if not _PDF_SUBLINE_ADMIN_RE.match(ln)]
    kept = substantive if substantive else rejoined
    # Join wrapped continuations with ' ' and distinct capitalized topic lines with '; '
    merged_parts: list[str] = []
    for ln in kept:
        clean_ln = re.sub(r"^[•▪◦‣\-\*]\s+", "", ln).strip()
        if not clean_ln:
            continue
        is_bullet = clean_ln != ln
        if not merged_parts:
            merged_parts.append(clean_ln)
        else:
            prev = merged_parts[-1]
            # Wrapped continuation if lowercase start, previous line ended with a connector/preposition/article,
            # or a 1-word non-plural modifier wraps into a single-word head noun (e.g. "Linear\nRegression"),
            # without merging distinct stacked topics like "Procedures\nCompiler basics" or "Exceptions\nProcesses and process control".
            is_single_word_title_wrap = (
                len(prev.split()) == 1
                and prev[-1] not in ".:;?!"
                and len(clean_ln.split()) == 1
                and not prev.lower().endswith(("s", "ion"))
            )
            if (not is_bullet) and (
                clean_ln[0].islower()
                or _PDF_WRAP_END_WORD_RE.search(prev)
                or is_single_word_title_wrap
            ):
                merged_parts[-1] = f"{prev} {clean_ln}"
            else:
                merged_parts.append(clean_ln)
    joined = re.sub(r"\s+", " ", "; ".join(merged_parts)).strip()
    joined = _strip_benign_schedule_notes(joined)
    return joined


def _extract_pdf_schedule_tables_pymupdf(path: Path) -> list[str]:
    """
    Extract Date/Week|Topic schedule tables from a PDF using PyMuPDF find_tables(),
    supporting multi-page continuation tables without repeated headers.
    Returns formatted 'Week N: <topic>' or 'Lecture N: <topic>' lines.
    """
    try:
        import fitz  # PyMuPDF
    except Exception:
        return []

    doc = fitz.open(str(path))
    schedule_lines: list[str] = []
    active_schema: tuple[int, int, int, str, list[int], list[int]] | None = None
    seq_counter = 0
    explicit_unit_key_re = re.compile(r"^(?:week|wk|module|unit|lec|lecture|session|class)\s*\d{1,2}\b", re.I)

    def _pick_row_key(row: list[Any], key_span: list[int]) -> str:
        # First prefer an explicit unit key (e.g. 'Module 2', 'Week 1') anywhere in the key column span
        for ci in key_span:
            if ci < len(row):
                val = _normalize_unicode_text(re.sub(r"\s+", " ", str(row[ci] or ""))).strip()
                if val and explicit_unit_key_re.match(val):
                    return val
        # Otherwise pick the first date/number key in priority order (header col, left padding, right padding)
        for ci in key_span:
            if ci < len(row):
                val = _normalize_unicode_text(re.sub(r"\s+", " ", str(row[ci] or ""))).strip()
                if val and _PDF_DATE_OR_NUM_KEY_RE.match(val):
                    return val
        # Return primary cell text if non-empty so repeated-header checks still work
        if key_span and key_span[0] < len(row):
            return _normalize_unicode_text(re.sub(r"\s+", " ", str(row[key_span[0]] or ""))).strip()
        return ""

    def _pick_row_topic(row: list[Any], topic_cands: list[int]) -> str:
        for ci in topic_cands:
            if ci < len(row):
                t_val = _clean_pdf_table_topic_cell(str(row[ci] or ""))
                if t_val and len(t_val) >= 3:
                    return t_val
        return ""

    for pg in doc:
        try:
            tabs = pg.find_tables()
        except Exception:
            continue
        for t in tabs.tables:
            rows = t.extract()
            if not rows or len(rows[0]) < 2:
                continue
            ncols = len(rows[0])
            hdr_cells = [_normalize_unicode_text(re.sub(r"\s+", " ", str(c or ""))).strip() for c in rows[0]]

            key_col = -1
            topic_col = -1
            default_kind = "Lecture"
            for ci, hc in enumerate(hdr_cells):
                if key_col == -1 and _PDF_KEY_COL_HDR_RE.match(hc):
                    key_col = ci
                    if re.match(r"^(?:week|wk|wks)\b", hc, re.I):
                        default_kind = "Week"
                    elif re.match(r"^(?:module|unit)\b", hc, re.I):
                        default_kind = "Module"
                elif topic_col == -1 and _PDF_TOPIC_COL_HDR_RE.search(hc) and not _PDF_NON_TOPIC_HDR_RE.match(hc):
                    topic_col = ci

            start_row = 0
            if key_col != -1 and topic_col != -1 and key_col != topic_col:
                key_lo = key_col
                while key_lo > 0 and hdr_cells[key_lo - 1] == "" and (key_lo - 1) != topic_col:
                    key_lo -= 1
                key_hi = key_col
                while key_hi + 1 < ncols and hdr_cells[key_hi + 1] == "" and (key_hi + 1) != topic_col:
                    key_hi += 1
                key_span = (
                    [key_col]
                    + list(range(key_col - 1, key_lo - 1, -1))
                    + list(range(key_col + 1, key_hi + 1))
                )
                key_span_set = set(key_span)
                topic_cands = [topic_col]
                if topic_col - 1 >= 0 and (topic_col - 1) not in key_span_set and hdr_cells[topic_col - 1] == "":
                    topic_cands.append(topic_col - 1)
                if topic_col + 1 < ncols and (topic_col + 1) not in key_span_set and hdr_cells[topic_col + 1] == "":
                    topic_cands.append(topic_col + 1)
                active_schema = (ncols, key_col, topic_col, default_kind, key_span, topic_cands)
                start_row = 1
            elif active_schema is not None and ncols == active_schema[0]:
                # Multi-page continuation table: verify first non-empty key cell looks like a date/week/number
                _, ak, at, adk, aks, atc = active_schema
                first_key = _pick_row_key(rows[0], aks)
                if _PDF_DATE_OR_NUM_KEY_RE.match(first_key):
                    key_col, topic_col, default_kind, key_span, topic_cands = ak, at, adk, aks, atc
                    start_row = 0
                else:
                    continue
            else:
                continue

            for r in rows[start_row:]:
                if len(r) <= max(key_col, topic_col):
                    continue
                k_raw = _pick_row_key(r, key_span)
                t_clean = _pick_row_topic(r, topic_cands)
                if not t_clean or len(t_clean) < 3:
                    continue
                # Skip repeated header rows inside a split table
                if _PDF_KEY_COL_HDR_RE.match(k_raw) and _PDF_TOPIC_COL_HDR_RE.search(t_clean) and len(t_clean) <= 25:
                    continue
                if not k_raw:
                    # Continuation of previous row's topic cell when PDF splits a single row across pages
                    if schedule_lines and not _BRIDGEABLE_BREAK_OR_EXAM_RE.search(t_clean):
                        schedule_lines[-1] = f"{schedule_lines[-1]} {t_clean}"
                    continue
                if not _PDF_DATE_OR_NUM_KEY_RE.match(k_raw):
                    continue

                m_wk = re.match(r"^(?:week|wk)\s*(\d{1,2})\b", k_raw, re.I)
                m_mod = re.match(r"^(?:module|unit)\s*(\d{1,2})\b", k_raw, re.I)
                m_lec = re.match(r"^(?:lec|lecture|session|class)\s*(\d{1,2})\b", k_raw, re.I)
                m_num = re.fullmatch(r"(\d{1,2})", k_raw)
                if m_wk:
                    schedule_lines.append(f"Week {int(m_wk.group(1))}: {t_clean}")
                elif m_mod:
                    schedule_lines.append(f"Module {int(m_mod.group(1))}: {t_clean}")
                elif m_lec:
                    schedule_lines.append(f"Lecture {int(m_lec.group(1))}: {t_clean}")
                elif m_num and default_kind in ("Week", "Module", "Lecture"):
                    schedule_lines.append(f"{default_kind} {int(m_num.group(1))}: {t_clean}")
                else:
                    seq_counter += 1
                    schedule_lines.append(f"Lecture {seq_counter}: {t_clean}")

    return schedule_lines


def extract_structured_text_from_pdf(path: Path) -> str:
    """Extract line-preserving syllabus text from PDFs (v6.4: NFKC, de-hyphenation, wrapped-line rejoining, PyMuPDF Date|Topic table fallback)."""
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
        try:
            mu_txt = _extract_pdf_with_pymupdf(path)
            if mu_txt.strip():
                return mu_txt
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
    raw_lines = [
        _normalize_unicode_text(re.sub(r"\s+", " ", l)).strip()
        for l in raw.splitlines()
    ]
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

    out_lines = _rejoin_pdf_wrapped_lines(out_lines)
    plain_text = "\n".join(out_lines)

    # v6.4: If plain pypdf text yields < 3 parsed schedule units, try PyMuPDF Date/Week|Topic table extraction
    try:
        plain_units, _, _ = parse_syllabus_units_with_ledger(plain_text, allow_open_discovery=True)
    except Exception:
        plain_units = []
    if len(plain_units) < 3:
        tbl_lines = _extract_pdf_schedule_tables_pymupdf(path)
        if len(tbl_lines) >= 3:
            # Preserve prose/metadata lines (course title, prerequisites) while omitting stray partial unit lines
            prose_lines = [
                ln for ln in out_lines
                if not _UNIT_HEADER_RE.match(ln) and not _INLINE_LEC_RE.search(ln)
            ]
            return "\n".join(prose_lines + ["", "Course Schedule"] + tbl_lines)

    return plain_text

