#!/usr/bin/env python3
"""
Archipelago F2 v9.1 — Public Syllabus Corpus Fetcher & SHA-256 Verifier.

Reads `data/v9_0_benchmark_corpus_manifest.json` (130 pinned pre-v9.0 syllabi) and
downloads publicly hosted university syllabus HTML/PDF files into `data/<cohort>/`
while verifying SHA-256 integrity against the benchmark snapshot.

Note: University URLs can drift or rotate over time, and one staging syllabus
(`csu_stat451_sports2_syllabus.pdf`) lacks a recorded public URL. For guaranteed
byte-identical offline reproduction of the N=93 and N=22 benchmarks on a fresh
clone without third-party PDF binaries, use `--mode cache` (default in `--mode auto`
when raw files are absent), which replays `data/v9_0_benchmark_structural_cache.json.gz`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import urllib.error
import urllib.request
from pathlib import Path

socket.setdefaulttimeout(30)

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "v9_0_benchmark_corpus_manifest.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch publicly hosted v9.0 benchmark syllabi.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--only-b1", action="store_true", help="Fetch only the 93 Protocol B1 qualifying syllabi.")
    parser.add_argument("--force", action="store_true", help="Re-download even if local file matches SHA-256.")
    parser.add_argument("--timeout", type=int, default=30, help="Per-URL HTTP timeout in seconds.")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest.get("files", [])
    if args.only_b1:
        entries = [e for e in entries if e.get("in_b1_n93")]

    already_ok = 0
    downloaded_exact = 0
    downloaded_drifted = 0
    no_url = 0
    failed = 0

    for item in entries:
        rel = Path(item["relative_path"])
        dest = REPO_ROOT / rel
        expected_sha = item["sha256"]
        url = item.get("public_url")

        if dest.exists() and not args.force:
            if sha256_bytes(dest.read_bytes()) == expected_sha:
                already_ok += 1
                continue

        if not url:
            no_url += 1
            print(f"  [NO_URL] {item['filename']} (use --mode cache for offline replay)")
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Archipelago-F2-Reproducibility-Fetcher/9.1"},
        )
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                body = resp.read()
            actual_sha = sha256_bytes(body)
            dest.write_bytes(body)
            if actual_sha == expected_sha:
                downloaded_exact += 1
                print(f"  [EXACT ] {item['filename']}")
            else:
                downloaded_drifted += 1
                print(f"  [DRIFT ] {item['filename']} (upstream changed; use --mode cache for exact paper numbers)")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            failed += 1
            print(f"  [FAIL  ] {item['filename']} ({exc})")

    print(
        f"\nCorpus fetch summary (total={len(entries)}): "
        f"already_exact={already_ok}, downloaded_exact={downloaded_exact}, "
        f"downloaded_drifted={downloaded_drifted}, no_url={no_url}, failed={failed}."
    )
    if downloaded_drifted or no_url or failed:
        print(
            "Tip: Run `PYTHONPATH=. python3 scripts/eval_v9_0_impact_queue_and_regression.py --mode cache` "
            "and `PYTHONPATH=. python3 scripts/eval_v9_0_equal_risk_ablation.py --mode cache` for exact offline replay."
        )


if __name__ == "__main__":
    main()
