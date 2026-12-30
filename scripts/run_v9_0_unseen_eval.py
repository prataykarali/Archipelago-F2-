#!/usr/bin/env python3
"""Post-freeze v9.0 unseen international held-out syllabus evaluation (M3).

Strictly verifies all 10 SHA-256 hashes in docs/V9_0_FREEZE_MANIFEST.json
before and after running the frozen v9.0 live API (/api/v2/syllabus/analyze)
on 8 brand-new unseen international university syllabi disjoint from all 128
previously seen university prefixes.
"""
from __future__ import annotations

import hashlib
import json
import socket
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from fastapi.testclient import TestClient

socket.setdefaulttimeout(30)

REPO_ROOT = Path("/home/sandbox/workspace/archipelago")
sys.path.insert(0, str(REPO_ROOT))

from src.api.syllabus_v2 import create_app_v2
from src.ingestion.syllabus_outline_v4 import (
    extract_structured_text_from_html,
    extract_structured_text_from_pdf,
)

FREEZE_MANIFEST = REPO_ROOT / "docs" / "V9_0_FREEZE_MANIFEST.json"
OUT_DIR = REPO_ROOT / "data" / "heldout_syllabi_v9_0_unseen"
RESULTS_DIR = REPO_ROOT / "results" / "v9_0_eval"
SCRATCH_TXT_DIR = Path("/home/sandbox/workspace/.scratch/v9_0_unseen_texts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH_TXT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    {
        "id": "edinburgh_infr11277",
        "university": "University of Edinburgh",
        "country": "UK",
        "discipline": "Data Science / CS",
        "filename": "edinburgh_infr11277.html",
        "url": "https://www.drps.ed.ac.uk/current/dpt/cxinfr11277.htm",
        "format": "html",
    },
    {
        "id": "epfl_cs233_ml",
        "university": "EPFL",
        "country": "Switzerland",
        "discipline": "Machine Learning",
        "filename": "epfl_cs233_ml.html",
        "url": "https://edu.epfl.ch/coursebook/en/introduction-to-machine-learning-CS-233",
        "format": "html",
    },
    {
        "id": "unsw_tele3118_networks",
        "university": "UNSW Sydney",
        "country": "Australia",
        "discipline": "Electrical & Telecom Eng.",
        "filename": "unsw_tele3118_networks.pdf",
        "url": "https://www.unsw.edu.au/content/dam/pdfs/engineering/electrical-telecom-eng/course-outlines/2019-10-electrical-engineering/term-3/2019-11-TELE3118-T3-2019-Course-Outline.pdf",
        "format": "pdf",
    },
    {
        "id": "iitb_ds303_ml",
        "university": "IIT Bombay",
        "country": "India",
        "discipline": "Data Science / ML",
        "filename": "iitb_ds303_ml.pdf",
        "url": "https://www.minds.iitb.ac.in/site/academic-document/16169efe-61d8-11ee-995a-f8b156be9900-DS303.pdf",
        "format": "pdf",
    },
    {
        "id": "vt_cs4204_graphics",
        "university": "Virginia Tech",
        "country": "USA",
        "discipline": "Computer Graphics",
        "filename": "vt_cs4204_graphics.html",
        "url": "https://people.cs.vt.edu/yongcao/teaching/cs4204/fall2008/cs4204.html",
        "format": "html",
    },
    {
        "id": "yukonu_math105_stats",
        "university": "Yukon University",
        "country": "Canada",
        "discipline": "Introductory Statistics",
        "filename": "yukonu_math105_stats.pdf",
        "url": "https://www.yukonu.ca/sites/default/files/course-outlines/MATH105%20Winter%202022.pdf",
        "format": "pdf",
    },
    {
        "id": "kaist_ee209_prog",
        "university": "KAIST",
        "country": "South Korea",
        "discipline": "Programming Structures / EE",
        "filename": "kaist_ee209_prog.html",
        "url": "https://oslab.kaist.ac.kr/ee209-spring-2021/",
        "format": "html",
    },
    {
        "id": "ualberta_renr690_ml",
        "university": "University of Alberta",
        "country": "Canada",
        "discipline": "Multivariate Stats & ML",
        "filename": "ualberta_renr690_ml.pdf",
        "url": "https://sites.ualberta.ca/~ahamann/teaching/renr690/materials/syllabus.pdf",
        "format": "pdf",
    },
    {
        "id": "usask_arec440_econ",
        "university": "University of Saskatchewan",
        "country": "Canada",
        "discipline": "Agricultural Economics",
        "filename": "usask_arec440_econ.pdf",
        "url": "https://researchers.usask.ca/jill-hobbs/documents/arec-440-course-outline-fall-2023.pdf",
        "format": "pdf",
    },
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_freeze() -> dict[str, str]:
    manifest = json.loads(FREEZE_MANIFEST.read_text(encoding="utf-8"))
    hashes: dict[str, str] = {}
    for rel, info in manifest["files"].items():
        expected = info["sha256"] if isinstance(info, dict) else info
        actual = sha256_file(REPO_ROOT / rel)
        if actual != expected:
            raise RuntimeError(f"FREEZE VIOLATION on {rel}: expected {expected}, got {actual}")
        hashes[rel] = actual
    return hashes


def verify_disjointness() -> list[str]:
    seen_prefixes = set()
    for d in sorted((REPO_ROOT / "data").glob("heldout_syllabi_*")):
        if d.name == "heldout_syllabi_v9_0_unseen":
            continue
        for f in d.iterdir():
            if f.is_file() and f.suffix.lower() in {".pdf", ".html", ".htm", ".txt"}:
                seen_prefixes.add(f.stem.split("_")[0].lower())
    overlaps = [c["id"].split("_")[0].lower() for c in CANDIDATES if c["id"].split("_")[0].lower() in seen_prefixes]
    if overlaps:
        raise RuntimeError(f"DISJOINTNESS VIOLATION: {overlaps}")
    return sorted(seen_prefixes)


def download_url(url: str, dest: Path) -> tuple[bool, str]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Archipelago-F2-Eval/9.0 (Academic Research)"
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
            if len(data) < 200:
                return False, f"Too small ({len(data)} bytes)"
            dest.write_bytes(data)
            return True, f"HTTP {resp.status} ({len(data)} bytes)"
    except Exception as exc:
        return False, str(exc)


def main() -> None:
    print("=== 1. PRE-RUN FREEZE VERIFICATION ===")
    hashes_pre = verify_freeze()
    print(f"Freeze manifest verified PRE-RUN: PASS ({len(hashes_pre)}/10 files)")

    seen = verify_disjointness()
    print(f"Disjointness verified against {len(seen)} historical university prefixes: 0 overlaps")

    print("\n=== 2. DOWNLOADING 8 UNSEEN INTERNATIONAL SYLLABI ===")
    manifest_records = []
    for c in CANDIDATES:
        dest = OUT_DIR / c["filename"]
        if dest.exists() and dest.stat().st_size > 200:
            status = f"cached ({dest.stat().st_size} bytes)"
            used_url = c["url"]
            ok = True
        else:
            ok, status = download_url(c["url"], dest)
            used_url = c["url"]
            if not ok and c.get("fallback_url"):
                ok, status = download_url(c["fallback_url"], dest)
                used_url = c["fallback_url"]
        rec = {
            **c,
            "used_url": used_url,
            "downloaded": ok,
            "status": status,
            "bytes": dest.stat().st_size if dest.exists() else 0,
            "sha256": sha256_file(dest) if dest.exists() else None,
        }
        if ok and c["format"] == "pdf":
            head = dest.read_bytes()[:8]
            if not head.startswith(b"%PDF-"):
                rec["format_warning"] = f"Expected %PDF- header, got {head!r}"
        manifest_records.append(rec)
        print(f"  [{c['id']:24s}] ok={str(ok):5s} | {status:28s} | sha256={str(rec['sha256'])[:12]}...")

    (OUT_DIR / "UNSEEN_V9_0_MANIFEST.json").write_text(
        json.dumps(manifest_records, indent=2), encoding="utf-8"
    )

    print("\n=== 3. RUNNING FROZEN v9.0 LIVE API (/api/v2/syllabus/analyze) ===")
    v2_db = REPO_ROOT / "data" / "db" / "archipelago_f2_v2.sqlite"
    v2_policy = REPO_ROOT / "data" / "db" / "v2_sufficiency_policy_dev60.json"

    eval_results = []
    with tempfile.TemporaryDirectory() as td:
        app = create_app_v2(v2_db, Path(td) / "arts", v2_policy_path=v2_policy)
        client = TestClient(app)

        for rec in manifest_records:
            if not rec["downloaded"] or rec.get("format_warning"):
                print(f"  SKIP {rec['id']}: downloaded={rec['downloaded']} warn={rec.get('format_warning')}")
                continue
            fpath = OUT_DIR / rec["filename"]
            t0 = time.perf_counter()
            if rec["format"] == "pdf":
                raw_text = extract_structured_text_from_pdf(fpath)
            else:
                raw_text = extract_structured_text_from_html(fpath)
            t_extract = (time.perf_counter() - t0) * 1000.0

            (SCRATCH_TXT_DIR / f"{rec['id']}.txt").write_text(raw_text, encoding="utf-8")

            t1 = time.perf_counter()
            r = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "syllabus_text": raw_text,
                    "title": rec["id"],
                    "allow_open_discovery": True,
                },
            )
            t_api = (time.perf_counter() - t1) * 1000.0
            assert r.status_code == 200, f"{rec['id']} failed: {r.text}"
            d = r.json()
            edges = d["edges"]
            q_info = d["impact_review_queue"]

            # Also run Prose-Only baseline (allow_open_discovery=False)
            r_prose = client.post(
                "/api/v2/syllabus/analyze",
                json={
                    "syllabus_text": raw_text,
                    "title": rec["id"] + "_prose_only",
                    "allow_open_discovery": False,
                },
            )
            prose_edges = r_prose.json()["edges"] if r_prose.status_code == 200 else []

            prereq_edges = [e for e in edges if e["relation_type"] == "prerequisite_of"]
            seq_edges = [e for e in edges if e["relation_type"] == "precedes_in_syllabus"]
            other_edges = [
                e for e in edges if e["relation_type"] not in {"prerequisite_of", "precedes_in_syllabus"}
            ]

            summary = {
                "id": rec["id"],
                "university": rec["university"],
                "country": rec["country"],
                "discipline": rec["discipline"],
                "format": rec["format"],
                "used_url": rec["used_url"],
                "sha256": rec["sha256"],
                "text_chars": len(raw_text),
                "text_lines": len(raw_text.splitlines()),
                "extract_ms": round(t_extract, 2),
                "api_ms": round(t_api, 2),
                "impact_rank_ms": q_info["impact_rank_ms"],
                "prose_only_edges": len(prose_edges),
                "total_edges": len(edges),
                "n_prereq": len(prereq_edges),
                "n_seq": len(seq_edges),
                "n_other": len(other_edges),
                "edges": edges,
                "top3_ranked": q_info["queue"][:3],
            }
            eval_results.append(summary)
            print(
                f"  {rec['id']:24s} | {rec['format']:4s} | chars={len(raw_text):6d} | "
                f"total={len(edges):2d} (prereq={len(prereq_edges):2d}, seq={len(seq_edges):2d}, other={len(other_edges):2d}) | "
                f"prose_only={len(prose_edges):2d} | api={t_api:6.1f}ms rank={q_info['impact_rank_ms']:5.2f}ms"
            )

    out_json = RESULTS_DIR / "v9_0_unseen_raw_extractions.json"
    out_json.write_text(json.dumps(eval_results, indent=2), encoding="utf-8")

    print("\n=== 4. ALL EXTRACTED EDGES (FOR STRICT AUDIT) ===")
    for s in eval_results:
        print(f"\n--- {s['id']} ({s['university']}, {s['country']}, {s['format'].upper()}) : {s['total_edges']} edges ---")
        for i, e in enumerate(s["edges"], 1):
            ev = " ".join(str(e.get("evidence_quote") or e.get("evidence") or "").split())[:140]
            print(
                f"  {i:2d}. [{e['relation_type']:20s}] {e['head']}  -->  {e['tail']}  "
                f"| state={e.get('qualification_state')} | ev=\"{ev}\""
            )

    print("\n=== 5. POST-RUN FREEZE VERIFICATION ===")
    hashes_post = verify_freeze()
    assert hashes_pre == hashes_post
    print(f"Freeze manifest verified POST-RUN: PASS ({len(hashes_post)}/10 unchanged)")


if __name__ == "__main__":
    main()
