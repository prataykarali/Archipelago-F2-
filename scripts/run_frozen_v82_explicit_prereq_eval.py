#!/usr/bin/env python3
"""
Frozen-Parser v8.2 Explicit-Prerequisite Expansion Evaluator (Solo Mid-January Audit Kit).

Purpose:
  Enforces the reviewer's "parser frozen first" rule on a new unseen corpus of university
  syllabi rich in explicit `Prerequisites:` clauses (strictly institution-disjoint from
  all 123 dev institutions + 6 existing v8.2 unseen institutions):
    1. Asserts `src/ingestion/syllabus_outline_v4.py` SHA-256 matches frozen v8.2 exactly.
    2. Checks every manifest entry against `EXCLUDED_INSTITUTIONS.json` (hard fail on overlap).
    3. Runs frozen v8.2 untouched on every HTML/PDF file in the expansion folder, plus the
       35-concept CS Prose-Only baseline and 5-repeat warm CPU timings.
    4. Writes machine-readable eval JSON, a blinded annotation CSV (shuffled with fixed seed),
       and a SHA-256-sealed answer key for downstream scoring via `scripts/score_v82_heldout.py`.

Usage:
  python3 scripts/run_frozen_v82_explicit_prereq_eval.py \
      --input-dir data/heldout_syllabi_v8_2_explicit_prereq \
      --out-dir eval_audit_human/v8_2_explicit_prereq_expansion
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

EXPECTED_FROZEN_V82_SHA256 = "e792e011096371e5873d08e64aeaba305bf188061834176c11c55ef4c2f6c91f"
DEFAULT_EXCLUSION_FILE = (
    REPO_ROOT / "eval_audit_human" / "v8_2_explicit_prereq_expansion" / "EXCLUDED_INSTITUTIONS.json"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_text_from_file(path: Path) -> tuple[str, str]:
    suf = path.suffix.lower()
    if suf in {".html", ".htm"}:
        from src.ingestion.syllabus_outline_v4 import extract_structured_text_from_html
        return extract_structured_text_from_html(path), "HTML"
    if suf == ".pdf":
        from src.ingestion.syllabus_outline_v4 import extract_structured_text_from_pdf
        return extract_structured_text_from_pdf(path), "PDF"
    return path.read_text(encoding="utf-8", errors="replace"), "TEXT"


def main() -> int:
    ap = argparse.ArgumentParser(description="Frozen-first v8.2 explicit-prerequisite unseen expansion evaluator")
    ap.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "data" / "heldout_syllabi_v8_2_explicit_prereq",
        help="Directory containing manifest.json and brand-new unseen HTML/PDF syllabi",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "eval_audit_human" / "v8_2_explicit_prereq_expansion",
        help="Output directory for eval JSON, blinded CSV, and SHA-256 sealed key",
    )
    ap.add_argument("--exclusion-file", type=Path, default=DEFAULT_EXCLUSION_FILE)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    # 1. Hard gate: verify frozen parser v8.2 SHA-256 BEFORE importing or parsing anything
    parser_path = REPO_ROOT / "src" / "ingestion" / "syllabus_outline_v4.py"
    actual_sha = sha256_file(parser_path)
    if actual_sha != EXPECTED_FROZEN_V82_SHA256:
        raise SystemExit(
            f"ABORT: Frozen parser v8.2 checksum mismatch!\n"
            f"  Expected: {EXPECTED_FROZEN_V82_SHA256}\n"
            f"  Actual:   {actual_sha}\n"
            f"Do NOT modify src/ingestion/syllabus_outline_v4.py before unseen evaluation."
        )
    print(f"[PASS] Frozen parser v8.2 SHA-256 verified: {actual_sha}")

    # 2. Load manifest & check institution disjointness
    manifest_path = args.input_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(
            f"Manifest not found: {manifest_path}\n"
            f"Create {manifest_path} with a 'files' list containing {{filename, institution, course, format, source_url}}."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("files") or manifest.get("syllabi") or []
    if not entries:
        raise SystemExit(f"No entries found in {manifest_path}")

    excluded_norm: set[str] = set()
    if args.exclusion_file.exists():
        excl = json.loads(args.exclusion_file.read_text(encoding="utf-8"))
        excluded_norm = {s.strip().lower() for s in excl.get("named_institutions", []) if s.strip()}

    leaks = []
    for it in entries:
        inst = str(it.get("institution") or "").strip()
        if not inst:
            raise SystemExit(f"Missing 'institution' field for entry: {it}")
        if inst.lower() in excluded_norm:
            leaks.append(inst)
    if leaks:
        raise SystemExit(f"ABORT: Institution overlap detected with prior splits: {leaks}")
    print(f"[PASS] 100% institution-disjoint ({len(entries)} entries checked against {len(excluded_norm)} prior institutions)")

    # 3. Import frozen parser & Prose-Only baseline
    from src.ingestion.syllabus_outline_v4 import (
        extract_open_prose_relations,
        extract_syllabus_outline_graph,
    )
    from src.ingestion.pipeline_v2 import extract_sentence_relations_v2

    per_file_results: list[dict[str, Any]] = []
    all_edges: list[dict[str, Any]] = []

    for it in entries:
        fpath = args.input_dir / it["filename"]
        if not fpath.exists():
            raise SystemExit(f"Missing syllabus file listed in manifest: {fpath}")
        try:
            raw_text, fmt = extract_text_from_file(fpath)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            fmt = "PDF" if fpath.suffix.lower() == ".pdf" else ("HTML" if fpath.suffix.lower() in {".html", ".htm"} else "TEXT")
            per_file_results.append({
                "filename": it["filename"],
                "institution": it["institution"],
                "format": fmt,
                "file_sha256": sha256_file(fpath),
                "extraction_error": err_msg,
                "units_extracted": 0,
                "syllabus_sequence_edges": 0,
                "explicit_prose_edges": 0,
                "total_edges": 0,
                "prose_only_35_baseline_edges": 0,
                "median_cpu_ms": 0.0,
            })
            print(f"  [WARN] {it['filename']} ({fmt}): extraction_error={err_msg}")
            continue

        # Warm timing over args.repeats runs
        times_ms: list[float] = []
        outline_res: dict[str, Any] = {}
        open_prose: list[dict[str, Any]] = []
        doc_title = str(it.get("course") or fpath.stem)
        for _ in range(max(1, args.repeats)):
            t0 = time.perf_counter()
            outline_res = extract_syllabus_outline_graph(raw_text, doc_title=doc_title)
            open_prose = extract_open_prose_relations(raw_text, outline_res.get("concepts", []))
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        prose_only_edges = extract_sentence_relations_v2(raw_text)

        candidates = outline_res.get("candidates", [])
        seen_keys: set[tuple[str, str, str]] = set()
        file_edge_rows: list[dict[str, Any]] = []
        seq_count = 0
        prereq_count = 0
        for e in list(candidates) + list(open_prose):
            rtype = str(e.get("relation_type") or "precedes_in_syllabus")
            channel = str(
                e.get("evidence_channel")
                or ("EXPLICIT_PROSE" if rtype == "prerequisite_of" else "SYLLABUS_SEQUENCE")
            )
            head = str(e.get("head_name") or e.get("head") or e.get("head_text") or "")
            tail = str(e.get("tail_name") or e.get("tail") or e.get("tail_text") or "")
            quote_span = str(e.get("quote_span") or e.get("evidence_quote") or "")
            dedup_key = (head, rtype, tail)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            if channel == "EXPLICIT_PROSE":
                prereq_count += 1
            else:
                seq_count += 1
            file_edge_rows.append({
                "file": it["filename"],
                "institution": it["institution"],
                "format": fmt,
                "channel": channel,
                "relation_type": rtype,
                "head": head,
                "tail": tail,
                "quote_span": quote_span,
            })

        all_edges.extend(file_edge_rows)
        per_file_results.append({
            "filename": it["filename"],
            "institution": it["institution"],
            "format": fmt,
            "file_sha256": sha256_file(fpath),
            "units_extracted": len(outline_res.get("units", [])),
            "syllabus_sequence_edges": seq_count,
            "explicit_prose_edges": prereq_count,
            "total_edges": len(file_edge_rows),
            "prose_only_35_baseline_edges": len(prose_only_edges),
            "median_cpu_ms": round(statistics.median(times_ms), 2),
        })
        print(
            f"  {it['filename']} ({fmt}): seq={seq_count} | prereq={prereq_count} "
            f"| prose_only_35={len(prose_only_edges)} | med={statistics.median(times_ms):.1f} ms"
        )

    # 4. Write deterministic outputs + blinded CSV + SHA-256 key
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    order = list(range(len(all_edges)))
    rng.shuffle(order)

    blind_rows = []
    key_rows = []
    for idx, orig_i in enumerate(order, start=1):
        eid = f"V82P_{idx:03d}"
        e = all_edges[orig_i]
        blind_rows.append({
            "edge_id": eid,
            "file": e["file"],
            "format": e["format"],
            "relation_type": e["relation_type"],
            "head": e["head"],
            "tail": e["tail"],
            "quote_span": e["quote_span"],
            "label": "",
            "notes": "",
        })
        key_rows.append({"edge_id": eid, **e})

    blind_csv = args.out_dir / "v8_2_explicit_prereq_blind_packet.csv"
    with blind_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["edge_id", "file", "format", "relation_type", "head", "tail", "quote_span", "label", "notes"],
        )
        w.writeheader()
        w.writerows(blind_rows)

    key_json = args.out_dir / "v8_2_explicit_prereq_key.json"
    key_json.write_text(json.dumps({"seed": args.seed, "edges": key_rows}, indent=2), encoding="utf-8")

    summary = {
        "frozen_parser_sha256": actual_sha,
        "seed": args.seed,
        "files_evaluated": len(per_file_results),
        "total_edges": len(all_edges),
        "total_syllabus_sequence": sum(r["syllabus_sequence_edges"] for r in per_file_results),
        "total_explicit_prose": sum(r["explicit_prose_edges"] for r in per_file_results),
        "blind_csv_sha256": sha256_file(blind_csv),
        "key_json_sha256": sha256_file(key_json),
        "per_file": per_file_results,
    }
    eval_json = args.out_dir / "v8_2_explicit_prereq_eval.json"
    eval_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[DONE] Total edges: {summary['total_edges']} "
        f"(EXPLICIT_PROSE={summary['total_explicit_prose']}, SYLLABUS_SEQUENCE={summary['total_syllabus_sequence']})"
    )
    print(f"  Eval JSON: {eval_json}")
    print(f"  Blind CSV: {blind_csv}")
    print(f"  Key JSON:  {key_json} (sha256={summary['key_json_sha256'][:12]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
