#!/usr/bin/env python3
"""
Frozen v3.0-pre-external-freeze evaluation on real, unmodified public university CS syllabi
(HTML course pages + local UEM/IEM B.Tech CSE AI & ML syllabus PDF).

Zero modifications to frozen code, thresholds (tau_endpoint_cosine_p10 = 0.353781),
or canonical/v2 SQLite databases. Outputs:
  1. results/v3_unseen_real_syllabi_frozen_run.json (full provenance + system states)
  2. eval_audit_human/v3_unseen_real_syllabi/unseen_real_syllabi_blind_annotation.csv
     (100% blind zero-AI scratch annotation sheet: NO scores, NO states, NO AI drafts)
  3. eval_audit_human/v3_unseen_real_syllabi/unseen_real_syllabi_blind_annotation.xlsx
     (same blind sheet with Excel dropdown menus, if openpyxl is installed)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for p in (str(REPO_ROOT), str(REPO_ROOT.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.api.syllabus_v2 import SyllabusAnalyzeRequest, SyllabusAnalyzerService
except ImportError:
    from archipelago.src.api.syllabus_v2 import SyllabusAnalyzeRequest, SyllabusAnalyzerService


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_html_text(path: Path) -> str:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    lines: list[str] = []
    seen: set[str] = set()
    for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "th", "dd"]):
        txt = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
        if len(txt) < 15:
            continue
        if not txt.endswith((".", "!", "?", ":")):
            txt += "."
        if txt not in seen:
            seen.add(txt)
            lines.append(txt)
    return "\n\n".join(lines)


def extract_pdf_text(path: Path) -> str:
    raw = ""
    # Prefer pypdf if available, fallback to pdftotext CLI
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
        raise RuntimeError(f"Could not extract text from PDF {path} (need pypdf or pdftotext)")
    raw = raw.replace("\x0c", "\n\n")
    blocks = re.split(r"\n\s*\n", raw)
    cleaned: list[str] = []
    for b in blocks:
        ln = re.sub(r"\s+", " ", b).strip()
        if len(ln) >= 20:
            cleaned.append(ln)
    return "\n\n".join(cleaned)


def chunk_text(text: str, max_chars: int = 20000) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for p in paras:
        if len(p) > max_chars:
            # Split overly long single block on sentence boundaries
            for i in range(0, len(p), max_chars):
                seg = p[i : i + max_chars].strip()
                if seg:
                    chunks.append(seg)
            continue
        add_len = len(p) + (2 if cur else 0)
        if cur and cur_len + add_len > max_chars:
            chunks.append("\n\n".join(cur))
            cur = [p]
            cur_len = len(p)
        else:
            cur.append(p)
            cur_len += add_len
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen v3 extractor on raw unseen real syllabi zip.")
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=REPO_ROOT.parent / "uploads" / "real_unseen_syllabi_raw.zip",
        help="Path to real_unseen_syllabi_raw.zip",
    )
    parser.add_argument(
        "--out-results",
        type=Path,
        default=REPO_ROOT / "results" / "v3_unseen_real_syllabi_frozen_run.json",
    )
    parser.add_argument(
        "--out-audit-dir",
        type=Path,
        default=REPO_ROOT / "eval_audit_human" / "v3_unseen_real_syllabi",
    )
    args = parser.parse_args()

    zip_path: Path = args.zip_path.resolve()
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip not found: {zip_path}")

    zip_sha = sha256_file(zip_path)
    print(f"Input ZIP: {zip_path.name} ({zip_path.stat().st_size} B) | SHA-256: {zip_sha}")

    args.out_results.parent.mkdir(parents=True, exist_ok=True)
    args.out_audit_dir.mkdir(parents=True, exist_ok=True)

    service = SyllabusAnalyzerService(
        v2_db_path=REPO_ROOT / "data" / "db" / "archipelago_f2_v2.sqlite",
        artifacts_dir=REPO_ROOT / "data" / "db",
        v2_policy_path=REPO_ROOT / "data" / "db" / "v2_sufficiency_policy_dev60.json",
        guard_artifact_path=REPO_ROOT / "data" / "db" / "v2_endpoint_guard_artifact.json",
        curated_manifest_path=REPO_ROOT / "eval_audit_human" / "v2_dual_audit" / "curated_snapshot_manifest_v2.json",
    )

    try:
        print(
            f"Frozen guard loaded: tau={service.tau_endpoint_cosine} | "
            f"sha={service.guard_artifact_meta.get('sha256', '')[:16]} | "
            f"concepts={len(service.concept_centroids)}"
        )

        with tempfile.TemporaryDirectory(prefix="unseen_real_syllabi_") as td:
            extract_dir = Path(td)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)

            raw_files = sorted(
                p for p in extract_dir.iterdir()
                if p.is_file() and p.suffix.lower() in (".html", ".htm", ".pdf", ".txt")
            )

            per_file_summary: list[dict] = []
            all_edges: list[dict] = []
            item_counter = 0

            for p in raw_files:
                fsha = sha256_file(p)
                ftype = p.suffix.lower().lstrip(".").upper()
                text = extract_html_text(p) if ftype in ("HTML", "HTM") else (
                    extract_pdf_text(p) if ftype == "PDF" else p.read_text(encoding="utf-8", errors="replace")
                )
                chunks = chunk_text(text, max_chars=20000)

                file_edges: list[dict] = []
                seen_rel_keys: set[tuple[str, str, str, str]] = set()
                total_ms = 0.0
                detected_concepts: set[str] = set()

                for ci, ch in enumerate(chunks, 1):
                    if len(ch.strip()) < 20:
                        continue
                    req = SyllabusAnalyzeRequest(
                        title=f"{p.stem}_chunk{ci}" if len(chunks) > 1 else p.stem,
                        syllabus_text=ch,
                        guard_mode="hybrid_cpu",
                        include_adversarial_injection=False,
                    )
                    resp = service.analyze_syllabus(req)
                    total_ms += float(resp.get("latency_ms", 0.0))
                    for c in resp.get("concepts_detected", []):
                        detected_concepts.add(c["canonical_name"])
                    for e in resp.get("edges", []):
                        dedup_key = (e["head"], e["relation_type"], e["tail"], e["quote_span"])
                        if dedup_key in seen_rel_keys:
                            continue
                        seen_rel_keys.add(dedup_key)
                        file_edges.append(e)

                states = Counter(e["qualification_state"] for e in file_edges)
                triggers = Counter(e["trigger_reason"] for e in file_edges)
                rels = Counter(e["relation_type"] for e in file_edges)

                print(
                    f"\n[{ftype}] {p.name} ({p.stat().st_size} B | text={len(text)} chars | chunks={len(chunks)})"
                )
                print(
                    f"  concepts_detected={len(detected_concepts)} | edges={len(file_edges)} | "
                    f"latency_ms={total_ms:.2f} | states={dict(states)} | triggers={dict(triggers)}"
                )
                for e in file_edges[:12]:
                    print(
                        f"    ({e['head']} --{e['relation_type']}--> {e['tail']}) | "
                        f"{e['qualification_state']} / {e['trigger_reason']} | "
                        f"ep_cos={e['endpoint_cosine']} | quote={e['quote_span'][:100]}"
                    )

                per_file_summary.append({
                    "filename": p.name,
                    "file_type": ftype,
                    "byte_size": p.stat().st_size,
                    "sha256": fsha,
                    "extracted_text_chars": len(text),
                    "chunks_analyzed": len(chunks),
                    "concepts_detected_count": len(detected_concepts),
                    "concepts_detected": sorted(detected_concepts),
                    "latency_ms": round(total_ms, 2),
                    "total_extracted_edges": len(file_edges),
                    "qualification_state_counts": dict(states),
                    "trigger_reason_counts": dict(triggers),
                    "relation_type_counts": dict(rels),
                })

                for e in file_edges:
                    item_counter += 1
                    all_edges.append({
                        "item_id": f"REAL_{item_counter:03d}",
                        "syllabus_file": p.name,
                        "source_concept": e["head"],
                        "relation_type": e["relation_type"],
                        "target_concept": e["tail"],
                        "verbatim_sentence": e["quote_span"],
                        # Sealed system fields (excluded from blind CSV/XLSX)
                        "system_qualification_state": e["qualification_state"],
                        "system_trigger_reason": e["trigger_reason"],
                        "system_cycle_resolution": e.get("cycle_resolution", "NONE"),
                        "system_endpoint_cosine": e["endpoint_cosine"],
                        "system_curated_conflict": e.get("curated_conflict_detail"),
                    })

        agg_states = Counter(e["system_qualification_state"] for e in all_edges)
        agg_triggers = Counter(e["system_trigger_reason"] for e in all_edges)
        print(f"\n=== TOTAL REAL UNSEEN EDGES: {len(all_edges)} ===")
        print("Aggregate states  :", dict(agg_states))
        print("Aggregate triggers:", dict(agg_triggers))

        payload = {
            "frozen_tag_reference": "v3.0-pre-external-freeze (6bcc20c)",
            "input_zip_name": zip_path.name,
            "input_zip_bytes": zip_path.stat().st_size,
            "input_zip_sha256": zip_sha,
            "tau_endpoint_cosine_p10": service.tau_endpoint_cosine,
            "guard_artifact_sha256": service.guard_artifact_meta.get("sha256", ""),
            "n_files": len(per_file_summary),
            "total_extracted_edges": len(all_edges),
            "aggregate_qualification_state_counts": dict(agg_states),
            "aggregate_trigger_reason_counts": dict(agg_triggers),
            "per_file": per_file_summary,
            "edges_with_system_states": all_edges,
        }
        args.out_results.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        blind_cols = [
            "item_id",
            "syllabus_file",
            "source_concept",
            "relation_type",
            "target_concept",
            "verbatim_sentence",
            "human_label",
            "error_reason_if_wrong_or_ambiguous",
            "confidence_1to5",
            "notes",
        ]
        blind_csv = args.out_audit_dir / "unseen_real_syllabi_blind_annotation.csv"
        with open(blind_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(blind_cols)
            for e in all_edges:
                w.writerow([
                    e["item_id"],
                    e["syllabus_file"],
                    e["source_concept"],
                    e["relation_type"],
                    e["target_concept"],
                    e["verbatim_sentence"],
                    "",
                    "",
                    "",
                    "",
                ])

        blind_xlsx = args.out_audit_dir / "unseen_real_syllabi_blind_annotation.xlsx"
        try:
            import openpyxl
            from openpyxl.styles import Alignment, Font, PatternFill
            from openpyxl.worksheet.datavalidation import DataValidation

            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Blind_Scratch_Annotation"
            ws.append(blind_cols)
            ws.freeze_panes = "A2"
            hfill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
            hfont = Font(color="FFFFFF", bold=True)
            for idx in range(1, len(blind_cols) + 1):
                c = ws.cell(row=1, column=idx)
                c.fill = hfill
                c.font = hfont
                c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            for e in all_edges:
                ws.append([
                    e["item_id"],
                    e["syllabus_file"],
                    e["source_concept"],
                    e["relation_type"],
                    e["target_concept"],
                    e["verbatim_sentence"],
                    "",
                    "",
                    "",
                    "",
                ])
            widths = {"A": 12, "B": 34, "C": 26, "D": 18, "E": 26, "F": 72, "G": 16, "H": 34, "I": 16, "J": 24}
            for col_let, wd in widths.items():
                ws.column_dimensions[col_let].width = wd
            for r in range(2, len(all_edges) + 2):
                ws.cell(row=r, column=6).alignment = Alignment(wrap_text=True, vertical="top")
            if all_edges:
                dv_lbl = DataValidation(type="list", formula1='"VALID,WRONG,AMBIGUOUS"', allow_blank=True)
                dv_conf = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
                ws.add_data_validation(dv_lbl)
                ws.add_data_validation(dv_conf)
                dv_lbl.add(f"G2:G{len(all_edges) + 1}")
                dv_conf.add(f"I2:I{len(all_edges) + 1}")
            wb.save(blind_xlsx)
            print(f"Wrote blind XLSX: {blind_xlsx} ({blind_xlsx.stat().st_size} B)")
        except Exception as ex:
            print(f"Note: XLSX skipped ({ex}); CSV written cleanly.")

        print(f"Wrote results JSON: {args.out_results} ({args.out_results.stat().st_size} B)")
        print(f"Wrote blind CSV   : {blind_csv} ({blind_csv.stat().st_size} B)")
    finally:
        service.close()


if __name__ == "__main__":
    main()
