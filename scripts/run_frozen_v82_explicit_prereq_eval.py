#!/usr/bin/env python3
"""
Frozen-Parser v8.2 Explicit-Prerequisite Unseen Expansion Evaluator (v2 — Zero-Leakage Single-Shot).

Purpose:
  Enforces Reviewer 2's "parser frozen first" rule on a pre-screened, 100% institution-disjoint
  unseen corpus of university syllabi rich in explicit `Prerequisites:` clauses:
    1. Hard-asserts `src/ingestion/syllabus_outline_v4.py` SHA-256 == frozen v8.2 (`e792e011...`).
    2. Checks every manifest entry (institution name, filename prefix, URL host) against the
       exhaustive 135-institution exclusion registry (`EXCLUDED_INSTITUTIONS_COMPLETE.json`).
    3. Runs frozen v8.2 untouched on every HTML/PDF file in `--input-dir`, plus the 35-concept
       CS Prose-Only baseline and 5-repeat warm CPU timings.
    4. Writes:
         - `v8_2_explicit_prereq_eval.json` (full per-file & aggregate metrics)
         - `v8_2_explicit_prereq_ONLY_blind_packet.csv` (shuffled EXPLICIT_PROSE edges ONLY — fast 5-min solo blind audit)
         - `v8_2_explicit_prereq_ALL_blind_packet.csv` (shuffled ALL edges: EXPLICIT_PROSE + SYLLABUS_SEQUENCE)
         - `v8_2_explicit_prereq_key.json` (SHA-256 sealed answer key for both packets)
         - `EXPLICIT_PREREQ_RECALL_TEMPLATE.csv` (per-file template to record true mandatory explicit prereq count)

Usage:
  python3 scripts/run_frozen_v82_explicit_prereq_eval.py \
      --input-dir data/heldout_syllabi_v8_2_explicit_prereq_v2 \
      --out-dir eval_audit_human/v8_2_explicit_prereq_expansion_v2
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

EXPECTED_FROZEN_V82_SHA256 = "e792e011096371e5873d08e64aeaba305bf188061834176c11c55ef4c2f6c91f"
DEFAULT_EXCLUSION_FILE = (
    REPO_ROOT
    / "eval_audit_human"
    / "v8_2_explicit_prereq_expansion_v2"
    / "EXCLUDED_INSTITUTIONS_COMPLETE.json"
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
    ap = argparse.ArgumentParser(
        description="Frozen-first v8.2 explicit-prerequisite unseen expansion evaluator (v2)"
    )
    ap.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "data" / "heldout_syllabi_v8_2_explicit_prereq_v2",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "eval_audit_human" / "v8_2_explicit_prereq_expansion_v2",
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
            f"Do NOT modify src/ingestion/syllabus_outline_v4.py."
        )
    print(f"[PASS] Frozen parser v8.2 SHA-256 verified: {actual_sha}")

    # 2. Load manifest & check exhaustive institution/slug/domain disjointness
    manifest_path = args.input_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("files") or manifest.get("syllabi") or []
    if not entries:
        raise SystemExit(f"No entries found in {manifest_path}")

    excl = json.loads(args.exclusion_file.read_text(encoding="utf-8"))
    excl_names = {s.strip().lower() for s in excl.get("named_institutions", []) if s.strip()}
    excl_slugs = {s.strip().lower() for s in excl.get("excluded_filename_slugs", []) if s.strip()}

    leaks: list[str] = []
    seen_insts: set[str] = set()
    for it in entries:
        inst = str(it.get("institution") or "").strip()
        fn = str(it.get("filename") or "").strip()
        url = str(it.get("source_url") or "").strip()
        if not inst:
            raise SystemExit(f"Missing 'institution' field for entry: {it}")
        if inst.lower() in seen_insts:
            leaks.append(f"duplicate within split: {inst}")
        seen_insts.add(inst.lower())
        if inst.lower() in excl_names:
            leaks.append(f"name overlap: {inst}")
        prefix = Path(fn).stem.split("_")[0].lower()
        if prefix in excl_slugs:
            leaks.append(f"slug overlap: {fn} ({prefix})")
        host_parts = set(re.split(r"[.\-]", (urlparse(url).hostname or "").lower()))
        for s in excl_slugs:
            if len(s) >= 4 and s in host_parts:
                leaks.append(f"URL host overlap: {url} ({s})")
                break
    if leaks:
        raise SystemExit(f"ABORT: Institution overlap detected: {leaks}")
    print(
        f"[PASS] 100% institution-disjoint ({len(entries)} entries checked against "
        f"{len(excl_names)} named institutions & {len(excl_slugs)} prior slugs)"
    )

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
            fmt = (
                "PDF"
                if fpath.suffix.lower() == ".pdf"
                else ("HTML" if fpath.suffix.lower() in {".html", ".htm"} else "TEXT")
            )
            per_file_results.append(
                {
                    "filename": it["filename"],
                    "institution": it["institution"],
                    "course": it.get("course", ""),
                    "format": fmt,
                    "file_sha256": sha256_file(fpath),
                    "extraction_error": err_msg,
                    "units_extracted": 0,
                    "syllabus_sequence_edges": 0,
                    "explicit_prose_edges": 0,
                    "total_edges": 0,
                    "prose_only_35_baseline_edges": 0,
                    "median_cpu_ms": 0.0,
                }
            )
            print(f"  [WARN] {it['filename']} ({fmt}): extraction_error={err_msg}")
            continue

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
            file_edge_rows.append(
                {
                    "file": it["filename"],
                    "institution": it["institution"],
                    "course": doc_title,
                    "format": fmt,
                    "channel": channel,
                    "relation_type": rtype,
                    "head": head,
                    "tail": tail,
                    "quote_span": quote_span,
                }
            )

        all_edges.extend(file_edge_rows)
        per_file_results.append(
            {
                "filename": it["filename"],
                "institution": it["institution"],
                "course": doc_title,
                "format": fmt,
                "file_sha256": sha256_file(fpath),
                "units_extracted": len(outline_res.get("units", [])),
                "syllabus_sequence_edges": seq_count,
                "explicit_prose_edges": prereq_count,
                "total_edges": len(file_edge_rows),
                "prose_only_35_baseline_edges": len(prose_only_edges),
                "median_cpu_ms": round(statistics.median(times_ms), 2),
            }
        )
        print(
            f"  {it['filename']} ({fmt}): prereq={prereq_count} | seq={seq_count} "
            f"| prose_only_35={len(prose_only_edges)} | med={statistics.median(times_ms):.1f} ms"
        )

    # 4. Write deterministic blinded CSVs (EXPLICIT_PROSE-only AND ALL) + SHA-256 sealed key + recall template
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "edge_id",
        "file",
        "format",
        "relation_type",
        "head",
        "tail",
        "quote_span",
        "label",
        "notes",
    ]

    def _write_blind(edges_list: list[dict[str, Any]], prefix: str, csv_path: Path) -> list[dict[str, Any]]:
        rng = random.Random(args.seed)
        order = list(range(len(edges_list)))
        rng.shuffle(order)
        blind_rows = []
        key_rows = []
        for idx, orig_i in enumerate(order, start=1):
            eid = f"{prefix}_{idx:03d}"
            e = edges_list[orig_i]
            blind_rows.append(
                {
                    "edge_id": eid,
                    "file": e["file"],
                    "format": e["format"],
                    "relation_type": e["relation_type"],
                    "head": e["head"],
                    "tail": e["tail"],
                    "quote_span": e["quote_span"],
                    "label": "",
                    "notes": "",
                }
            )
            key_rows.append({"edge_id": eid, **e})
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(blind_rows)
        return key_rows

    ep_edges = [e for e in all_edges if e["channel"] == "EXPLICIT_PROSE"]
    ep_csv = args.out_dir / "v8_2_explicit_prereq_ONLY_blind_packet.csv"
    all_csv = args.out_dir / "v8_2_explicit_prereq_ALL_blind_packet.csv"
    ep_key = _write_blind(ep_edges, "V82EP", ep_csv)
    all_key = _write_blind(all_edges, "V82ALL", all_csv)

    key_json = args.out_dir / "v8_2_explicit_prereq_key.json"
    key_json.write_text(
        json.dumps({"seed": args.seed, "explicit_prose_edges": ep_key, "all_edges": all_key}, indent=2) + "\n",
        encoding="utf-8",
    )

    recall_csv = args.out_dir / "EXPLICIT_PREREQ_RECALL_TEMPLATE.csv"
    with recall_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "filename",
                "institution",
                "format",
                "extracted_explicit_prose",
                "true_mandatory_explicit_prereqs",
                "valid_extracted_explicit_prereqs",
                "notes",
            ],
        )
        w.writeheader()
        for r in per_file_results:
            w.writerow(
                {
                    "filename": r["filename"],
                    "institution": r["institution"],
                    "format": r["format"],
                    "extracted_explicit_prose": r["explicit_prose_edges"],
                    "true_mandatory_explicit_prereqs": "",
                    "valid_extracted_explicit_prereqs": "",
                    "notes": "",
                }
            )

    summary = {
        "frozen_parser_sha256": actual_sha,
        "seed": args.seed,
        "files_evaluated": len(per_file_results),
        "files_with_explicit_prose": sum(1 for r in per_file_results if r["explicit_prose_edges"] > 0),
        "total_edges": len(all_edges),
        "total_explicit_prose": len(ep_edges),
        "total_syllabus_sequence": sum(r["syllabus_sequence_edges"] for r in per_file_results),
        "total_prose_only_35_baseline_edges": sum(r["prose_only_35_baseline_edges"] for r in per_file_results),
        "median_cpu_ms_across_files": round(
            statistics.median([r["median_cpu_ms"] for r in per_file_results if r["median_cpu_ms"] > 0] or [0.0]),
            2,
        ),
        "explicit_prose_blind_csv_sha256": sha256_file(ep_csv),
        "all_edges_blind_csv_sha256": sha256_file(all_csv),
        "key_json_sha256": sha256_file(key_json),
        "per_file": per_file_results,
    }
    eval_json = args.out_dir / "v8_2_explicit_prereq_eval.json"
    eval_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[DONE] Files={summary['files_evaluated']} | EXPLICIT_PROSE={summary['total_explicit_prose']} "
        f"(across {summary['files_with_explicit_prose']} files) | SYLLABUS_SEQUENCE={summary['total_syllabus_sequence']} "
        f"| ProseOnly35={summary['total_prose_only_35_baseline_edges']}"
    )
    print(f"  Eval JSON:                {eval_json}")
    print(f"  EXPLICIT_PROSE Blind CSV: {ep_csv}")
    print(f"  ALL-Edges Blind CSV:      {all_csv}")
    print(f"  Recall Sheet Template:    {recall_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
