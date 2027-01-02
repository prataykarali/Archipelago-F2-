#!/usr/bin/env python3
"""Write or verify docs/V9_1_FREEZE_DELTA.json against docs/V9_0_FREEZE_MANIFEST.json."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
V90_MANIFEST = REPO_ROOT / "docs" / "V9_0_FREEZE_MANIFEST.json"
V91_DELTA = REPO_ROOT / "docs" / "V9_1_FREEZE_DELTA.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="Write docs/V9_1_FREEZE_DELTA.json from current workspace.")
    args = ap.parse_args()

    m = json.loads(V90_MANIFEST.read_text(encoding="utf-8"))
    unchanged: dict[str, dict[str, object]] = {}
    updated: dict[str, dict[str, object]] = {}

    for rel, info in m["files"].items():
        p = REPO_ROOT / rel
        got = sha256_file(p)
        exp = info["sha256"] if isinstance(info, dict) else info
        if rel == "src/api/syllabus_v2.py":
            updated[rel] = {
                "v9_0_sha256": exp,
                "v9_1_sha256": got,
                "size_bytes": p.stat().st_size,
                "scope": (
                    "UI/API-only v9.1 upgrade: POST /api/v2/syllabus/edge (manual CURATOR_ADDED edge creation), "
                    "Step 1 +Add Missing Edge bar, / and /chat -> /v2 redirects, v9.1 release links, and "
                    "create_default_app_v2(). Zero changes to frozen v9.0 parser, impact ranker, pipeline, "
                    "v9.0 tests, consumer demo, or SQLite snapshots."
                ),
            }
        else:
            assert got == exp, f"CORE FROZEN FILE MUTATED: {rel}: {got} != {exp}"
            unchanged[rel] = {"sha256": got, "size_bytes": p.stat().st_size}

    if args.write:
        delta = {
            "release": "v9.1-sigir2027-ui-api-delta",
            "base_freeze_manifest": "docs/V9_0_FREEZE_MANIFEST.json",
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
            "core_frozen_files_unchanged_count": len(unchanged),
            "core_frozen_files_unchanged": unchanged,
            "updated_files": updated,
            "canonical_db_mutated": False,
        }
        V91_DELTA.write_text(json.dumps(delta, indent=2) + "\n", encoding="utf-8")
        v91_sha = updated["src/api/syllabus_v2.py"]["v9_1_sha256"]
        print(f"V9_1_FREEZE_DELTA WRITTEN: {len(unchanged)}/9 core frozen files byte-identical; syllabus_v2.py={v91_sha}")
    else:
        delta = json.loads(V91_DELTA.read_text(encoding="utf-8"))
        exp_v91 = delta["updated_files"]["src/api/syllabus_v2.py"]["v9_1_sha256"]
        got_v91 = updated["src/api/syllabus_v2.py"]["v9_1_sha256"]
        assert got_v91 == exp_v91, f"syllabus_v2.py v9.1 SHA mismatch: {got_v91} != {exp_v91}"
        print(f"V9_1_FREEZE_DELTA PASS: {len(unchanged)}/9 core frozen v9.0 files byte-identical; syllabus_v2.py v9.1={got_v91[:16]}...")


if __name__ == "__main__":
    main()
