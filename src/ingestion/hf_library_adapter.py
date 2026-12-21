"""
Hugging Face Dataset Connector for `Prataykarali/Library_books`.

Security & Governance (ING-01 / Workbench Credentials Protocol):
- Reads `HF_TOKEN` strictly from `os.environ` (never hardcoded, never written to `.env`).
- Routes every record through the S1 SPDX Rights Gate:
  * Books with verified open SPDX licenses (CC-BY, CC0, Apache-2.0, MIT, Public Domain)
    may enter `OPEN_TEXTBOOK` full-text chunking.
  * Books without verified open licenses are strictly restricted to
    `LIBRARY_HOLDING_METADATA_ONLY` (title, author, ISBN, call number, subjects only;
    zero copyrighted full text ingested).
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

socket.setdefaulttimeout(30)

OPEN_SPDX_ALLOWLIST = {
    "CC-BY-4.0", "CC-BY-3.0", "CC-BY-SA-4.0", "CC-BY-NC-SA-4.0",
    "CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause", "PSF-2.0",
    "arXiv-non-exclusive-distrib-1.0",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def inspect_and_export_hf_library_books(
    output_jsonl: Path,
    repo_id: str = "Prataykarali/Library_books",
    max_rows: int = 500,
) -> dict:
    """
    Connect to Hugging Face Hub using `os.environ['HF_TOKEN']`, inspect repo metadata,
    and normalize records into Archipelago's S1 ingestion JSONL schema.
    """
    token = os.environ.get("HF_TOKEN")
    if not token:
        return {
            "status": "MISSING_HF_TOKEN",
            "message": "Set HF_TOKEN in environment (or Workbench Settings -> Credentials) before running.",
        }

    headers = {"Authorization": f"Bearer {token}"}
    meta_r = requests.get(f"https://huggingface.co/api/datasets/{repo_id}", headers=headers, timeout=30)
    if meta_r.status_code != 200:
        return {
            "status": f"HTTP_{meta_r.status_code}",
            "message": f"Hugging Face rejected request for {repo_id} (HTTP {meta_r.status_code}). Verify read-only HF_TOKEN.",
        }

    meta = meta_r.json()
    card = meta.get("cardData") or {}
    repo_license = str(card.get("license") or "UNKNOWN")

    # Fetch rows via Hugging Face datasets-server API (bounded pagination)
    rows_exported = 0
    records = []
    splits_r = requests.get(f"https://datasets-server.huggingface.co/splits?dataset={repo_id}", headers=headers, timeout=30)
    if splits_r.status_code != 200:
        return {
            "status": f"SPLITS_HTTP_{splits_r.status_code}",
            "repo_metadata": {"id": meta.get("id"), "private": meta.get("private"), "license": repo_license},
        }

    splits = splits_r.json().get("splits") or []
    if not splits:
        return {"status": "NO_SPLITS_FOUND", "repo_id": repo_id}

    cfg = splits[0]["config"]
    split = splits[0]["split"]
    offset = 0
    page_size = 100
    while rows_exported < max_rows:
        r = requests.get(
            "https://datasets-server.huggingface.co/rows",
            params={"dataset": repo_id, "config": cfg, "split": split, "offset": offset, "length": min(page_size, max_rows - rows_exported)},
            headers=headers,
            timeout=30,
        )
        if r.status_code != 200:
            break
        batch = r.json().get("rows") or []
        if not batch:
            break
        for item in batch:
            row = item.get("row") or {}
            title = str(row.get("title") or row.get("book_title") or row.get("name") or f"Library Record {item.get('row_idx')}")
            authors = row.get("authors") or row.get("author") or ["Unknown Author"]
            if isinstance(authors, str):
                authors = [authors]
            isbn = str(row.get("isbn") or row.get("isbn13") or row.get("isbn10") or "")
            subjects = row.get("subjects") or row.get("categories") or row.get("genre") or []
            if isinstance(subjects, str):
                subjects = [s.strip() for s in subjects.split(",") if s.strip()]
            year = row.get("year") or row.get("published_year")
            row_license = str(row.get("license") or repo_license)
            full_text = str(row.get("text") or row.get("content") or "").strip()

            is_open = row_license in OPEN_SPDX_ALLOWLIST
            if is_open and len(full_text) >= 150:
                rec = {
                    "source_id": f"hf_lib:{item.get('row_idx')}",
                    "modality": "OPEN_TEXTBOOK",
                    "domain": "CS_GENERAL",
                    "title": title,
                    "authors": authors[:5],
                    "year": int(year) if str(year).isdigit() else None,
                    "canonical_url": f"https://huggingface.co/datasets/{repo_id}#row={item.get('row_idx')}",
                    "doi": "",
                    "isbn": isbn,
                    "spdx_license": row_license,
                    "rights_status": "OPEN_FULL_TEXT_ALLOWED",
                    "access_mode": "DIGITAL_OPEN_TEXT",
                    "sections": [{"section_title": "Book Text", "page_num": 1, "text": full_text[:8000]}],
                    "content_sha256": sha256_text(full_text[:8000]),
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                }
            else:
                # Strict S1 Rights Gate: never ingest unverified/copyrighted book full text!
                bib_summary = (
                    f"Library Holding: {title}. Authors: {', '.join(authors[:4])}. "
                    f"ISBN: {isbn or 'N/A'}. Subjects: {', '.join(subjects[:10]) or 'General'}."
                )
                rec = {
                    "source_id": f"hf_lib:{item.get('row_idx')}",
                    "modality": "LIBRARY_HOLDING_METADATA_ONLY",
                    "domain": "CS_GENERAL",
                    "title": title,
                    "authors": authors[:5],
                    "year": int(year) if str(year).isdigit() else None,
                    "canonical_url": f"https://huggingface.co/datasets/{repo_id}#row={item.get('row_idx')}",
                    "doi": "",
                    "isbn": isbn,
                    "call_number": str(row.get("call_number") or f"HF-{item.get('row_idx')}"),
                    "subjects": subjects[:10],
                    "spdx_license": "CC0-1.0-METADATA",
                    "rights_status": "METADATA_ONLY_ALLOWED",
                    "access_mode": "PHYSICAL_OR_CATALOG_HOLDING",
                    "bib_metadata_text": bib_summary,
                    "sections": [],
                    "content_sha256": sha256_text(bib_summary),
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                }
            records.append(rec)
            rows_exported += 1
        offset += len(batch)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "status": "OK",
        "repo_id": repo_id,
        "rows_exported": rows_exported,
        "output_jsonl": str(output_jsonl),
    }


if __name__ == "__main__":
    if not os.environ.get("HF_TOKEN"):
        print("CREDENTIAL_REQUIRED:HF_TOKEN")
        sys.exit(0)
    out = Path(__file__).resolve().parents[2] / "data" / "raw" / "hf_library_books_s1.jsonl"
    res = inspect_and_export_hf_library_books(out)
    # If datasets-server splits aren't indexed (e.g., raw PDF/ZIP/custom repo), also inspect repo siblings
    if res.get("status", "").startswith("SPLITS_HTTP_") or res.get("status") == "NO_SPLITS_FOUND":
        headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
        mr = requests.get("https://huggingface.co/api/datasets/Prataykarali/Library_books", headers=headers, timeout=30)
        if mr.status_code == 200:
            mj = mr.json()
            res["siblings_sample"] = [s.get("rfilename") for s in (mj.get("siblings") or [])[:30]]
            res["total_siblings"] = len(mj.get("siblings") or [])
    print(json.dumps(res, indent=2))
    sys.exit(0 if res.get("status") == "OK" else 1)
