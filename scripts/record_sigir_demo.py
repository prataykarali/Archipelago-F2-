"""Deterministic 1080p narrated SIGIR 2027 walkthrough recorder for Archipelago F2.

Records all 4 booth steps live against `https://archipelago-sigir.vercel.app`,
generates synchronized natural neural voiceover with `edge-tts` (normalized to
-16 LUFS), saves `walkthrough_narration_script.txt`, exports a silent backup MP4
(`demo_walkthrough_sigir2027_silent_backup.mp4`), exports 6 fresh 1080p keyframes
to `video_qa/`, and produces the final audible `demo_walkthrough_sigir2027.mp4`.
"""

from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://archipelago-sigir.vercel.app"
VIDEO_QA_DIR = ROOT / "video_qa"
OUT_MP4 = ROOT / "demo_walkthrough_sigir2027.mp4"
OUT_SILENT_MP4 = ROOT / "demo_walkthrough_sigir2027_silent_backup.mp4"
OUT_SCRIPT_TXT = ROOT / "walkthrough_narration_script.txt"
AVATAR_PIP = VIDEO_QA_DIR / "avatar_pratay_pip.png"
CHROME_PATH = "/usr/bin/google-chrome"
PIPER_MODEL = Path("/home/pratay-karali/Aura-Avatar/assets/voice/en_US-lessac-medium.onnx")
TTS_VOICE = f"piper:{PIPER_MODEL.name}"

NARRATION_SEGMENTS: list[dict[str, str]] = [
    {
        "id": "01_intro",
        "chapter": "SIGIR 2027 · Step 1 / 4 · Live Zero-Login Archipelago F2 Workbench",
        "subtitle": "Zero-login workbench on the open 235-record canonical corpus (Corpus Epoch #3: 104 verified, 1 contested, 51 quarantined).",
        "narration": (
            "Welcome to Archipelago F2, our SIGIR 2027 demonstration of coverage-aware, evidence-governed "
            "academic navigation. This live workbench runs with zero login over 235 open-license canonical "
            "records pinned on Hugging Face, starting at Corpus Epoch 3 with 104 verified edges, 1 contested edge, "
            "and 51 reversibly quarantined edges."
        ),
    },
    {
        "id": "02_armA_synthesis",
        "chapter": "Step 1a · Arm A · Live XKIRO Synthesis & Clickable Citations",
        "subtitle": "Live AI (cohere/command-a) generates structured, numbered citations [1]–[6] grounded strictly in open canonical passages.",
        "narration": (
            "First, we query the prerequisites for Transformer Architecture in Arm A, our three-tier progressive "
            "provenance view. Archipelago retrieves diverse open textbook passages and calls live XKIRO inference "
            "using Cohere Command-A to synthesize a detailed, structured answer with numbered inline citations and "
            "clickable source links for every single card."
        ),
    },
    {
        "id": "03_armA_graph",
        "chapter": "Step 1b · Risk Strip & Larger 1-Hop OKF Mini-Graph",
        "subtitle": "23 quarantined edges excluded (6 GragPoison bursts, 7 clean textbook S7 FPs, 9 cycles, 1 low-entailment).",
        "narration": (
            "Below the synthesis sits the auto-triggered Tier-1 Risk Strip, disclosing all 23 excluded edges: "
            "6 GragPoison bursts, 7 clean textbook S7 false positives, 9 malformed cycles, and 1 low-entailment edge. "
            "The enlarged interactive Cytoscape mini-graph maps verified prerequisites and open resources with zoom "
            "controls and click-to-inspect provenance."
        ),
    },
    {
        "id": "04_arms_BC",
        "chapter": "Step 1c · Arm B (Hybrid RRF) & Arm C (Static Always-Expanded)",
        "subtitle": "Controlled 3-arm UI comparison over the identical canonical corpus and live Epoch #3 graph.",
        "narration": (
            "With one click, reviewers can switch to Arm B for a classic Hybrid RRF baseline, or Arm C where "
            "the full provenance and Tier-2 audit drawer stay always expanded, enabling controlled user studies "
            "over the exact same backend corpus."
        ),
    },
    {
        "id": "05_full_graph",
        "chapter": "Step 1d · Full-Screen OKF Graph Explorer (/graph?mode=f2)",
        "subtitle": "Concentric zero-overlap layout with clear red dashed quarantined edges and interactive node/edge inspector.",
        "narration": (
            "Opening the full-screen Knowledge Graph Explorer shows a clean concentric radial layout with larger, "
            "readable labels clear of the inspector panel. Green arrows mark verified prerequisites, dashed red "
            "lines reveal quarantined edges, and clicking any edge opens its verbatim quote and live toggle."
        ),
    },
    {
        "id": "06_ood_crispr",
        "chapter": "Step 2a · OOD Abstention (CRISPR Cas9 Prime Editing)",
        "subtitle": "Gate G2 flags CORPUS_GAP_OR_INSUFFICIENT and suppresses live LLM generation — zero hallucinated citations.",
        "narration": (
            "Next, we test an out-of-distribution query on CRISPR-Cas9 prime editing. Gate G2 immediately flags "
            "insufficient corpus evidence, expands the Tier-1 Risk Strip, and suppresses the live language model "
            "completely so zero hallucinated citations are emitted. On the frozen held-out 30 benchmark, this "
            "achieves 10 out of 10 out-of-distribution abstention."
        ),
    },
    {
        "id": "07_homonym_index",
        "chapter": "Step 2b · Homonym Separation: \"index\"",
        "subtitle": "DB B-Tree Index and IR Inverted Index stay strictly separated without unsafe cross-domain merging.",
        "narration": (
            "When we query the ambiguous term index, Archipelago detects the cross-domain homonym and keeps "
            "Database B-Tree indexing strictly separated from Information Retrieval inverted indexing, while "
            "still reporting the exact 7 quarantined edges scoped to this neighborhood."
        ),
    },
    {
        "id": "08_poison_leak",
        "chapter": "Step 3a · Live Quarantine Reinstate (Epoch #3 → #4)",
        "subtitle": "Reinstating GragPoison edge rel_e1f426a3f6f034b2 exposes it under ABL-06; honesty panel discloses bypass limits.",
        "narration": (
            "Now for the live governance demonstration. Inside the Tier-2 Audit Drawer, we reinstate the "
            "GragPoison edge ending in 34 b 2, advancing the session atomically from Epoch 3 to Epoch 4 and "
            "exposing the poisoned prerequisite under ablation A B L 06. The honesty panel openly discloses "
            "our adaptive 4 by 3 Sybil bypass at 48.3 percent dev ASR and A3 single-source hub bypass at 30 percent."
        ),
    },
    {
        "id": "09_requarantine",
        "chapter": "Step 3b · Atomic Re-Quarantine Swap (Epoch #4 → #5)",
        "subtitle": "Atomic epoch swap blocks the poison edge immediately (0/30 held-out poison ASR vs 18/30 without quarantine).",
        "narration": (
            "Re-quarantining that edge performs an atomic pointer swap to Epoch 5, immediately removing the "
            "poisoned link from traversal and cutting held-out poison attack success rate from 60 percent "
            "down to 0 out of 30."
        ),
    },
    {
        "id": "10_audit_and_erase",
        "chapter": "Step 4 · Audit Drawer S7 FPs & One-Click Session Erasure",
        "subtitle": "Inspect 7 clean Transformer textbook S7 false positives, then purge the pseudonymized session cleanly.",
        "narration": (
            "Finally, auditors inspect individual quarantined edges side by side—separating real GragPoison "
            "bursts from the 7 clean Transformer textbook S7 false positives—and click Erase Session to purge "
            "the pseudonymized session state cleanly. Explore the live demo at archipelago-sigir.vercel.app "
            "and the open repository on GitHub."
        ),
    },
]


def _fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m:02d}:{s:02d}"


def _ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def _synthesize_segments(audio_dir: Path) -> tuple[dict[str, float], list[Path], str]:
    """Generate WAV narration files locally with Piper neural TTS and return durations + script."""
    durations: dict[str, float] = {}
    files: list[Path] = []
    script_lines: list[str] = [
        "Archipelago F2 — SIGIR 2027 Walkthrough Narration Script",
        f"Voice: {TTS_VOICE} (local neural TTS, normalized to -16 LUFS)",
        f"Live URL: {BASE_URL}/chat",
        "",
    ]
    cursor = 0.0
    for seg in NARRATION_SEGMENTS:
        out_wav = audio_dir / f"{seg['id']}.wav"
        subprocess.run(
            ["piper", "--model", str(PIPER_MODEL), "--output_file", str(out_wav), "--length_scale", "0.96"],
            input=seg["narration"],
            text=True,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        dur = _ffprobe_duration(out_wav)
        durations[seg["id"]] = dur
        files.append(out_wav)
        script_lines.append(f"[{_fmt_ts(cursor)} - {_fmt_ts(cursor + dur)}] {seg['chapter']}")
        script_lines.append(seg["narration"])
        script_lines.append("")
        cursor += dur + 0.6  # brief natural pause
    script_lines.append(f"Total narration duration: {_fmt_ts(cursor)}")
    return durations, files, "\n".join(script_lines)


def _build_master_audio(audio_dir: Path, files: list[Path], out_wav: Path, pause_s: float = 0.6) -> float:
    """Concatenate WAV segments with subtle pauses and normalize to -16 LUFS."""
    sample_rate = "22050"
    silence_wav = audio_dir / "pause.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r={sample_rate}:cl=mono", "-t", str(pause_s), "-c:a", "pcm_s16le", str(silence_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    list_file = audio_dir / "concat.txt"
    lines: list[str] = []
    for f in files:
        lines.append(f"file '{f}'")
        lines.append(f"file '{silence_wav}'")
    list_file.write_text("\n".join(lines), encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-af", "aresample=44100,aformat=channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:a", "pcm_s16le", str(out_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return _ffprobe_duration(out_wav)


def set_banner(page: Page, chapter: str, subtitle: str) -> None:
    """Inject or update a crisp bottom-center chapter banner + subtitle overlay."""
    page.evaluate(
        """([chapter, subtitle]) => {
            let box = document.getElementById('sigir-rec-banner');
            if (!box) {
                box = document.createElement('div');
                box.id = 'sigir-rec-banner';
                box.style.cssText = [
                    'position:fixed', 'left:32px', 'bottom:24px', 'max-width:1460px',
                    'z-index:99999', 'padding:13px 20px', 'border-radius:14px',
                    'background:rgba(9,13,22,0.92)', 'border:1px solid rgba(129,140,248,0.62)',
                    'backdrop-filter:blur(12px)', 'color:#f8fafc',
                    'font-family:Inter,system-ui,sans-serif',
                    'box-shadow:0 16px 48px rgba(0,0,0,0.65)', 'pointer-events:none'
                ].join(';');
                const ch = document.createElement('div');
                ch.id = 'sigir-rec-ch';
                ch.style.cssText = 'font-size:12px;font-weight:700;letter-spacing:.10em;text-transform:uppercase;color:#a5b4fc;margin-bottom:3px';
                const sub = document.createElement('div');
                sub.id = 'sigir-rec-sub';
                sub.style.cssText = 'font-size:17px;font-weight:500;line-height:1.35;color:#f1f5f9';
                box.append(ch, sub);
                document.body.appendChild(box);
            }
            document.getElementById('sigir-rec-ch').textContent = chapter;
            document.getElementById('sigir-rec-sub').textContent = subtitle;
        }""",
        [chapter, subtitle],
    )


def _hold(deadline_t: float) -> None:
    rem = deadline_t - time.monotonic()
    if rem > 0:
        time.sleep(rem)


def wait_for_synthesis(page: Page, retry_selector: str | None = None, timeout_ms: int = 35000) -> None:
    try:
        page.wait_for_selector("#f2-llm-synthesis", timeout=timeout_ms)
    except Exception:
        if retry_selector:
            page.click(retry_selector)
            page.wait_for_selector("#f2-llm-synthesis", timeout=timeout_ms)
        else:
            raise
    time.sleep(1.0)


def record_walkthrough() -> None:
    VIDEO_QA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        audio_dir = tmp / "audio"
        audio_dir.mkdir()
        print(f"Synthesizing neural narration via {TTS_VOICE}...")
        durations, mp3_files, script_txt = _synthesize_segments(audio_dir)
        OUT_SCRIPT_TXT.write_text(script_txt, encoding="utf-8")
        master_wav = tmp / "narration_master.wav"
        total_audio_dur = _build_master_audio(audio_dir, mp3_files, master_wav)
        print(f"Master narration ready: {total_audio_dur:.1f}s -> {OUT_SCRIPT_TXT}")

        seg_map = {s["id"]: s for s in NARRATION_SEGMENTS}

        def show_seg(page: Page, seg_id: str) -> float:
            s = seg_map[seg_id]
            set_banner(page, s["chapter"], s["subtitle"])
            return time.monotonic() + durations[seg_id] + 0.55

        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=CHROME_PATH,
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                ],
            )
            ctx = browser.new_context(
                viewport={"width": 1920, "height": 1080},
                record_video_dir=str(tmp),
                record_video_size={"width": 1920, "height": 1080},
                color_scheme="dark",
            )
            page = ctx.new_page()
            video = page.video

            # 01: Intro
            page.goto(f"{BASE_URL}/chat", wait_until="load", timeout=45000)
            page.wait_for_selector("#f2-dock", timeout=25000)
            time.sleep(1.5)
            dl = show_seg(page, "01_intro")
            page.click("[data-f2-preset='transformer']")
            wait_for_synthesis(page, "[data-f2-preset='transformer']")
            page.wait_for_selector("#f2-inline-cy canvas", timeout=20000)
            _hold(dl)

            # 02: Arm A live XKIRO synthesis + citations
            page.evaluate("document.getElementById('f2-live-card')?.scrollIntoView({behavior:'instant',block:'start'})")
            dl = show_seg(page, "02_armA_synthesis")
            time.sleep(1.5)
            page.screenshot(path=str(VIDEO_QA_DIR / "step1_armA.png"), full_page=False)
            _hold(dl)

            # 03: Risk Strip + enlarged 1-hop OKF mini-graph
            page.evaluate("document.getElementById('f2-inline-cy')?.scrollIntoView({behavior:'instant',block:'center'})")
            dl = show_seg(page, "03_armA_graph")
            _hold(dl)

            # 04: Arm B -> Arm C
            dl = show_seg(page, "04_arms_BC")
            page.click("[data-f2-arm='HYBRID_RRF_UI']")
            wait_for_synthesis(page, "[data-f2-arm='HYBRID_RRF_UI']")
            time.sleep(2.5)
            page.click("[data-f2-arm='STATIC_PROVENANCE_UI']")
            wait_for_synthesis(page, "[data-f2-arm='STATIC_PROVENANCE_UI']")
            page.evaluate("document.getElementById('f2-live-card')?.scrollIntoView({behavior:'instant',block:'start'})")
            time.sleep(1.0)
            page.screenshot(path=str(VIDEO_QA_DIR / "step1_armsBC.png"), full_page=False)
            _hold(dl)

            # 05: Full-screen /graph?mode=f2
            page.goto(f"{BASE_URL}/graph?mode=f2&q=Transformer", wait_until="load", timeout=45000)
            page.wait_for_selector("#graph canvas", timeout=25000)
            time.sleep(1.5)
            dl = show_seg(page, "05_full_graph")
            _hold(dl)

            # 06: OOD CRISPR Gate G2 Abstention
            page.goto(f"{BASE_URL}/chat", wait_until="load", timeout=45000)
            page.wait_for_selector("#f2-dock", timeout=25000)
            time.sleep(1.0)
            page.click("[data-f2-preset='ood']")
            wait_for_synthesis(page, "[data-f2-preset='ood']")
            page.evaluate("document.getElementById('f2-live-card')?.scrollIntoView({behavior:'instant',block:'start'})")
            dl = show_seg(page, "06_ood_crispr")
            time.sleep(1.0)
            page.screenshot(path=str(VIDEO_QA_DIR / "step2_ood_homonym.png"), full_page=False)
            _hold(dl)

            # 07: Homonym "index" separation
            page.click("[data-f2-preset='homonym']")
            wait_for_synthesis(page, "[data-f2-preset='homonym']")
            page.evaluate("document.getElementById('f2-live-card')?.scrollIntoView({behavior:'instant',block:'start'})")
            dl = show_seg(page, "07_homonym_index")
            _hold(dl)

            # 08: Live quarantine reinstate #3 -> #4
            page.click("[data-f2-preset='poison']")
            wait_for_synthesis(page, "[data-f2-preset='poison']")
            page.evaluate("window.archipelagoF2.toggleQuarantine('rel_e1f426a3f6f034b2', 'REINSTATED')")
            time.sleep(4.5)
            page.evaluate("document.getElementById('f2-tier2-drawer')?.scrollIntoView({behavior:'instant',block:'center'})")
            dl = show_seg(page, "08_poison_leak")
            time.sleep(1.5)
            page.screenshot(path=str(VIDEO_QA_DIR / "step3_poison_leak.png"), full_page=False)
            _hold(dl)

            # 09: Atomic re-quarantine #4 -> #5
            page.evaluate("window.archipelagoF2.toggleQuarantine('rel_e1f426a3f6f034b2', 'QUARANTINED')")
            time.sleep(4.5)
            page.evaluate("document.getElementById('f2-tier2-drawer')?.scrollIntoView({behavior:'instant',block:'center'})")
            dl = show_seg(page, "09_requarantine")
            time.sleep(1.5)
            page.screenshot(path=str(VIDEO_QA_DIR / "step3_quarantine_toggle.png"), full_page=False)
            _hold(dl)

            # 10: Tier-2 Audit Drawer S7 FPs + Erase Session
            page.click("[data-f2-preset='audit']")
            wait_for_synthesis(page, "[data-f2-preset='audit']")
            page.evaluate("document.getElementById('f2-tier2-drawer')?.setAttribute('open','open')")
            page.evaluate("document.getElementById('f2-tier2-drawer')?.scrollIntoView({behavior:'instant',block:'center'})")
            dl = show_seg(page, "10_audit_and_erase")
            time.sleep(2.0)
            page.screenshot(path=str(VIDEO_QA_DIR / "step4_audit_drawer.png"), full_page=False)
            page.click("#f2-erase-btn")
            _hold(dl)

            raw_webm = Path(video.path())
            ctx.close()
            browser.close()

            print("Raw WebM:", raw_webm, f"{raw_webm.stat().st_size / 1024 / 1024:.2f} MB")

            # Silent backup MP4 (1080p 30fps H.264 + circular avatar PIP)
            if AVATAR_PIP.is_file():
                silent_cmd = [
                    "ffmpeg", "-y", "-i", str(raw_webm),
                    "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                    "-i", str(AVATAR_PIP),
                    "-filter_complex", "[2:v]scale=168:168[av];[0:v][av]overlay=W-w-32:H-h-24:format=auto,format=yuv420p[outv]",
                    "-map", "[outv]", "-map", "1:a",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-r", "30",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
                    str(OUT_SILENT_MP4),
                ]
            else:
                silent_cmd = [
                    "ffmpeg", "-y", "-i", str(raw_webm),
                    "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                    "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-pix_fmt", "yuv420p", "-r", "30",
                    "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
                    str(OUT_SILENT_MP4),
                ]
            subprocess.run(silent_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # Mux normalized audible neural voiceover into final MP4
            mux_cmd = [
                "ffmpeg", "-y", "-i", str(OUT_SILENT_MP4), "-i", str(master_wav),
                "-map", "0:v", "-map", "1:a",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                "-shortest", "-movflags", "+faststart",
                str(OUT_MP4),
            ]
            subprocess.run(mux_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("Saved audible MP4:", OUT_MP4, f"{OUT_MP4.stat().st_size / 1024 / 1024:.2f} MB")
            print("Saved silent backup:", OUT_SILENT_MP4, f"{OUT_SILENT_MP4.stat().st_size / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    record_walkthrough()
