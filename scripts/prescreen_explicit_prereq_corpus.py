#!/usr/bin/env python3
"""
Parser-Blind Corpus Pre-Screener for Frozen-v8.2 Explicit-Prerequisite Unseen Expansion (v2).

CRITICAL ZERO-LEAKAGE GUARANTEE:
  This script NEVER imports `src.ingestion.syllabus_outline_v4` or runs any Archipelago parser.
  It checks ONLY four objective, parser-independent document quality criteria BEFORE freezing
  the corpus manifest and executing frozen v8.2 once:
    A. Institution & slug disjointness against ALL 135+ prior institutions (v6.2-v8.2 + 8 pilot files).
    B. Real readable text layer (>= 1,500 visible non-commented chars for HTML; >= 1,500 chars &
       >= 150 words for PDF via PyMuPDF/pypdf/pdftotext — blocks scanned image PDFs and commented HTML).
    C. Active, non-negated explicit `Prerequisite(s)` / `Pre-requisite(s)` clause in visible text
       (blocks `Prerequisites: None`, `No prerequisites`, and zero-prerequisite pages).
    D. Full course syllabus content (>= 2 standard syllabus sections such as grading, exams,
       schedule, textbook, objectives, policies, office hours — blocks bare 3-line catalog stubs).

Usage:
  python3 scripts/prescreen_explicit_prereq_corpus.py \
      --input-dir data/heldout_syllabi_v8_2_explicit_prereq_v2
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Comment

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXCLUSION_FILE = (
    REPO_ROOT
    / "eval_audit_human"
    / "v8_2_explicit_prereq_expansion_v2"
    / "EXCLUDED_INSTITUTIONS_COMPLETE.json"
)

_NEGATED_PREREQ_RE = re.compile(
    r"pre-?requisites?\s*[:\-–—|]?\s*(?:\?\s*\|?\s*)?"
    r"(?:none\.?(?:\s|$)|no\s+(?:formal\s+|course\s+)?pre-?requisites?|not\s+required|n/a\b|nil\b)",
    re.I,
)
_PREREQ_CUE_RE = re.compile(r"\bpre-?requisites?\b", re.I)
_SYLLABUS_SECTIONS_RE = {
    "grading_or_eval": re.compile(
        r"\b(?:grading|grade\s+breakdown|evaluation|assessment|weighting|letter\s+grade)\b", re.I
    ),
    "exams_or_hw": re.compile(
        r"\b(?:midterm|final\s+exam|homework|assignments?|problem\s+sets?|projects?|labs?)\b", re.I
    ),
    "schedule_or_topics": re.compile(
        r"\b(?:schedule|tentative\s+schedule|week\s*1|lecture\s*1|topics\s+covered|course\s+outline|syllabus)\b",
        re.I,
    ),
    "textbook_or_readings": re.compile(
        r"\b(?:textbook|required\s+text|recommended\s+text|readings?|references?)\b", re.I
    ),
    "objectives_or_outcomes": re.compile(
        r"\b(?:learning\s+outcomes?|course\s+objectives?|course\s+goals?|course\s+description)\b", re.I
    ),
    "policies_or_logistics": re.compile(
        r"\b(?:office\s+hours|academic\s+integrity|honor\s+code|late\s+policy|accommodations?)\b", re.I
    ),
}
_COURSE_CODE_OR_TOPIC_RE = re.compile(
    r"(?:\b[A-Z]{2,5}\s*[-]?\s*\d{2,4}[A-Z]?\b|\b(?:calculus|linear\s+algebra|probability|statistics|"
    r"data\s+structures?|algorithms?|discrete\s+math|operating\s+systems?|computer\s+architecture|"
    r"programming|python|java|c\+\+|machine\s+learning|databases?|computer\s+networks?|compilers?)\b)",
    re.I,
)
_PURE_DISJUNCTION_ONLY_RE = re.compile(
    r"pre-?requisites?\s*[:\-–—]?\s*(?:one\s+of|any\s+of|either)\b",
    re.I,
)


def extract_visible_text_parser_blind(path: Path) -> tuple[str, str]:
    suf = path.suffix.lower()
    if suf in {".html", ".htm"}:
        raw = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(raw, "html.parser")
        for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
            c.extract()
        for t in soup(["script", "style", "noscript", "svg", "nav"]):
            t.decompose()
        txt = re.sub(r"[ \t\r]+", " ", soup.get_text("\n"))
        txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
        return txt, "HTML"
    if suf == ".pdf":
        txt = ""
        try:
            import fitz  # type: ignore

            doc = fitz.open(str(path))
            txt = "\n".join(page.get_text("text") or "" for page in doc)
            doc.close()
        except Exception:
            pass
        if len(txt.strip()) < 100:
            try:
                from pypdf import PdfReader  # type: ignore

                reader = PdfReader(str(path))
                txt = "\n".join((p.extract_text() or "") for p in reader.pages)
            except Exception:
                pass
        if len(txt.strip()) < 100:
            try:
                proc = subprocess.run(
                    ["pdftotext", str(path), "-"], capture_output=True, text=True, timeout=20
                )
                if proc.returncode == 0:
                    txt = proc.stdout
            except Exception:
                pass
        return txt.strip(), "PDF"
    return path.read_text(encoding="utf-8", errors="replace").strip(), "TEXT"


def check_institution_disjoint(
    inst: str, filename: str, url: str, excl_names: set[str], excl_slugs: set[str]
) -> list[str]:
    reasons: list[str] = []
    inst_low = inst.strip().lower()
    if not inst_low:
        reasons.append("missing institution name")
        return reasons
    if inst_low in excl_names:
        reasons.append(f"institution exact overlap: {inst}")
    stem_prefix = Path(filename).stem.split("_")[0].lower()
    if stem_prefix in excl_slugs:
        reasons.append(f"filename prefix '{stem_prefix}' matches excluded prior slug")
    host = (urlparse(url).hostname or "").lower()
    host_parts = set(re.split(r"[.\-]", host))
    for slug in excl_slugs:
        if len(slug) >= 4 and slug in host_parts:
            reasons.append(f"URL host '{host}' matches excluded slug '{slug}'")
            break
    return reasons


def screen_one(
    entry: dict[str, Any], input_dir: Path, excl_names: set[str], excl_slugs: set[str]
) -> dict[str, Any]:
    fn = str(entry.get("filename") or "").strip()
    inst = str(entry.get("institution") or "").strip()
    url = str(entry.get("source_url") or "").strip()
    fpath = input_dir / fn
    failures: list[str] = []

    failures.extend(check_institution_disjoint(inst, fn, url, excl_names, excl_slugs))
    if not fpath.exists():
        return {
            "filename": fn,
            "institution": inst,
            "passed": False,
            "failures": failures + [f"file not found: {fpath}"],
        }

    txt, fmt = extract_visible_text_parser_blind(fpath)
    n_chars = len(txt)
    n_words = len(re.findall(r"\b[A-Za-z]{2,}\b", txt))
    if n_chars < 1500 or n_words < 150:
        failures.append(
            f"insufficient visible text ({n_chars} chars, {n_words} words; need >=1500 chars & >=150 words)"
        )

    prereq_matches = list(_PREREQ_CUE_RE.finditer(txt))
    active_prereq_snippets: list[str] = []
    negated_only = False
    disj_only = False
    for m in prereq_matches:
        win = txt[m.start() : min(len(txt), m.start() + 360)]
        win_flat = re.sub(r"\s+", " ", win).strip()
        if _NEGATED_PREREQ_RE.match(win_flat):
            negated_only = True
            continue
        if _PURE_DISJUNCTION_ONLY_RE.match(win_flat):
            disj_only = True
            continue
        if _COURSE_CODE_OR_TOPIC_RE.search(win_flat):
            active_prereq_snippets.append(win_flat[:180])
    if not prereq_matches:
        failures.append("no 'Prerequisite(s)' mention found in visible text")
    elif not active_prereq_snippets:
        if negated_only:
            failures.append("prerequisite clause is explicitly negated ('None' / 'No prerequisites')")
        elif disj_only:
            failures.append("prerequisite clause is purely disjunctive ('One of / Any of ...')")
        else:
            failures.append("prerequisite mention lacks any course code or topic within 360 chars")

    sec_hits = [k for k, rx in _SYLLABUS_SECTIONS_RE.items() if rx.search(txt)]
    if len(sec_hits) < 2:
        failures.append(f"bare catalog stub (<2 syllabus sections found; hits={sec_hits})")

    return {
        "filename": fn,
        "institution": inst,
        "format": fmt,
        "visible_chars": n_chars,
        "visible_words": n_words,
        "syllabus_section_hits": sec_hits,
        "active_prereq_count": len(active_prereq_snippets),
        "sample_prereq_window": active_prereq_snippets[0] if active_prereq_snippets else "",
        "passed": len(failures) == 0,
        "failures": failures,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Parser-blind pre-screener for unseen explicit-prereq syllabi"
    )
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--exclusion-file", type=Path, default=DEFAULT_EXCLUSION_FILE)
    ap.add_argument(
        "--strict-pilot-allow",
        action="store_true",
        help="Do not fail on Rev3 pilot slugs (for diagnostic verification only)",
    )
    args = ap.parse_args()

    manifest_path = args.input_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"ERROR: manifest.json not found in {args.input_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("files") or manifest.get("syllabi") or []
    if not entries:
        raise SystemExit("ERROR: manifest.json has no 'files' entries")

    excl = json.loads(args.exclusion_file.read_text(encoding="utf-8"))
    excl_names = {s.strip().lower() for s in excl.get("named_institutions", []) if s.strip()}
    excl_slugs = {s.strip().lower() for s in excl.get("excluded_filename_slugs", []) if s.strip()}
    if args.strict_pilot_allow:
        excl_names -= {
            "university of cambridge",
            "university of edinburgh",
            "university of glasgow",
            "rice university",
            "simon fraser university",
            "university of sydney",
            "university of alberta",
            "university of calgary",
        }
        excl_slugs -= {
            "cambridge",
            "edinburgh",
            "glasgow",
            "rice",
            "sfu",
            "sydney",
            "ualberta",
            "ucalgary",
        }

    seen_insts: dict[str, str] = {}
    results = []
    for it in entries:
        r = screen_one(it, args.input_dir, excl_names, excl_slugs)
        ilow = str(it.get("institution") or "").strip().lower()
        if ilow and ilow in seen_insts:
            r["passed"] = False
            r["failures"].append(
                f"duplicate institution within manifest (already used by {seen_insts[ilow]})"
            )
        elif ilow:
            seen_insts[ilow] = r["filename"]
        results.append(r)

    n_pass = sum(1 for r in results if r["passed"])
    print(f"Parser-Blind Corpus Pre-Screen: {n_pass}/{len(results)} files PASSED")
    for r in results:
        tag = "PASS" if r["passed"] else "FAIL"
        print(
            f"  [{tag}] {r['filename']} ({r.get('format','?')}, {r['institution']}) "
            f"| chars={r.get('visible_chars',0)} | secs={len(r.get('syllabus_section_hits',[]))}"
        )
        if r["passed"]:
            print(f"         prereq preview: {r['sample_prereq_window'][:140]}")
        else:
            for f in r["failures"]:
                print(f"         REASON: {f}")

    report_path = args.input_dir / "prescreen_report.json"
    report_path.write_text(
        json.dumps({"passed": n_pass, "total": len(results), "files": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved pre-screen report: {report_path}")
    return 0 if n_pass == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
