#!/usr/bin/env python3
"""
Capture genuine 2x-DPR browser screenshots of the live Archipelago F2 v5 /v2 workbench
for Figure 2 (`--screenshots-dir` input to `scripts/generate_v5_figures.py`).

Requirements (local machine / Antigravity):
    pip install playwright && playwright install chromium

Usage:
    # Against deployed Vercel v5:
    python3 scripts/capture_v5_screenshots.py \
        --url https://archipelago-sigir.vercel.app/v2 \
        --out-dir sigir2027_v2/screenshots

    # Or against a local FastAPI instance (`uvicorn ... --port 8000`):
    python3 scripts/capture_v5_screenshots.py \
        --url http://127.0.0.1:8000/v2 \
        --out-dir sigir2027_v2/screenshots
"""
from __future__ import annotations

import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright


def capture(url: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": 1240, "height": 960},
            device_scale_factor=2,
        )
        page = context.new_page()
        page.goto(url, wait_until="networkidle", timeout=60000)

        # Wait for presets to populate
        page.wait_for_function(
            "() => document.querySelectorAll('#presetSelect option').length >= 3",
            timeout=30000,
        )

        # 1. Select Database Internals + Outline+Prose + Domain-Aware Hybrid + Attack ON
        page.select_option("#presetSelect", "database_internals")
        page.select_option("#extractSelect", "hybrid_outline_and_prose")
        page.select_option("#guardSelect", "domain_aware_hybrid")
        chk = page.locator("#injectChk")
        if not chk.is_checked():
            chk.check()

        # Click Analyze Syllabus
        page.get_by_role("button", name="Analyze Syllabus (0 LLM Tokens)").click()
        page.wait_for_function(
            "() => (document.getElementById('syllabusOut')?.innerText || '').includes('Session Rev #1')",
            timeout=30000,
        )

        syl_text = page.locator("#syllabusOut").inner_text()
        assert "Non-Injected Preserved: 4/4" in syl_text, f"Unexpected Step 1 text:\n{syl_text}"
        assert "Injected Blocked: 4/4" in syl_text, f"Unexpected Step 1 text:\n{syl_text}"
        assert "Contested: 0" in syl_text, f"Expected Contested: 0, got:\n{syl_text}"

        # Tighten textarea height slightly only for clean viewport framing (no data alteration)
        page.eval_on_selector("#syllabusText", "el => { el.style.minHeight = '54px'; el.style.height = '54px'; }")

        # Capture Step 1 screening panel (header + summary bar + first cards)
        step1_panel = page.locator(".panel").nth(0)
        shot_a = out_dir / "fig2a_db_attack_domain_aware.png"
        step1_panel.screenshot(path=str(shot_a))
        print(f"Saved {shot_a} ({shot_a.stat().st_size} bytes)")

        # 2. Run Step 2 session-coupled query at Rev #1
        page.fill("#queryInput", "How does B-Tree Indexing organize storage pages?")
        page.get_by_role("button", name="Check Sufficiency & Active Graph Context").click()
        page.wait_for_function(
            "() => (document.getElementById('queryOut')?.innerText || '').includes('Session Rev #1')",
            timeout=30000,
        )
        q1_text = page.locator("#queryOut").inner_text()
        assert "3 active session edge(s) included" in q1_text, f"Unexpected Rev #1 queryOut:\n{q1_text}"
        assert "LSM-Tree Storage" in q1_text, f"Expected LSM-Tree Storage in Rev #1:\n{q1_text}"

        # Save Rev #1 Step 2 panel as well for reference
        step2_panel = page.locator(".panel").nth(1)
        shot_rev1 = out_dir / "fig2b_rev1_before_quarantine.png"
        step2_panel.screenshot(path=str(shot_rev1))
        print(f"Saved {shot_rev1} ({shot_rev1.stat().st_size} bytes)")

        # 3. Click Quarantine on B-Tree Indexing <-> LSM-Tree Storage and verify live auto-refresh to Rev #2
        target_card = page.locator(".edge-card").filter(has_text="B-Tree Indexing").filter(has_text="LSM-Tree Storage").first
        target_card.get_by_role("button", name="Quarantine").click()
        page.wait_for_function(
            "() => (document.getElementById('queryOut')?.innerText || '').includes('Session Rev #2')",
            timeout=30000,
        )
        q2_text = page.locator("#queryOut").inner_text()
        assert "2 active session edge(s) included" in q2_text, f"Unexpected Rev #2 queryOut:\n{q2_text}"
        assert "4 quarantined edge(s) excluded" in q2_text, f"Unexpected Rev #2 exclusions:\n{q2_text}"

        shot_b = out_dir / "fig2b_db_after_quarantine.png"
        step2_panel.screenshot(path=str(shot_b))
        print(f"Saved {shot_b} ({shot_b.stat().st_size} bytes)")

        # Full-page reference capture
        shot_full = out_dir / "v5_full_page_rev2.png"
        page.screenshot(path=str(shot_full), full_page=True)
        print(f"Saved {shot_full} ({shot_full.stat().st_size} bytes)")

        browser.close()
    print("ALL SCREENSHOTS CAPTURED AND ASSERTED CLEANLY.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture real browser screenshots of Archipelago F2 v5 /v2.")
    parser.add_argument("--url", default="https://archipelago-sigir.vercel.app/v2", help="Live or local /v2 URL")
    parser.add_argument("--out-dir", type=Path, default=Path("sigir2027_v2/screenshots"), help="Output directory")
    args = parser.parse_args()
    capture(args.url, args.out_dir)


if __name__ == "__main__":
    main()
