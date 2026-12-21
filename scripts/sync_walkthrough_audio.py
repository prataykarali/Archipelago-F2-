"""Place Piper TTS narration clips at exact OCR-verified scene timestamps via adelay + amix."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SILENT_MP4 = ROOT / "demo_walkthrough_sigir2027_silent_backup.mp4"
OUT_MP4 = ROOT / "demo_walkthrough_sigir2027_synced.mp4"
OUT_SCRIPT = ROOT / "walkthrough_narration_script.txt"
PIPER_MODEL = Path("/home/pratay-karali/Aura-Avatar/assets/voice/en_US-lessac-medium.onnx")

# OCR-verified scene windows (start_s, end_s, label, spoken narration)
SCENES: list[tuple[float, float, str, str]] = [
    (
        2.0,
        29.0,
        "Intro · Live Zero-Login Workbench",
        "Welcome to Archipelago F2, our SIGIR 2027 demonstration of coverage-aware, evidence-governed "
        "academic navigation. This live workbench runs with zero login over 235 open-license canonical "
        "records pinned on Hugging Face, starting at Corpus Epoch 3 with 104 verified edges, 1 contested "
        "edge, and 51 reversibly quarantined edges.",
    ),
    (
        30.0,
        49.0,
        "Step 1a · Arm A · Live XKIRO Synthesis & Citations",
        "In Arm A, we query the prerequisites for Transformer Architecture. Archipelago retrieves open "
        "textbook passages and calls live XKIRO Cohere Command-A to synthesize a structured answer with "
        "numbered inline citations and clickable source links on every card.",
    ),
    (
        50.0,
        71.0,
        "Step 1b · Tier-1 Risk Strip & 1-Hop OKF Mini-Graph",
        "Below the synthesis sits the auto-triggered Tier-1 Risk Strip, disclosing all 23 excluded edges: "
        "6 GragPoison bursts, 7 clean textbook S7 false positives, 9 malformed cycles, and 1 low-entailment "
        "edge. The enlarged Cytoscape mini-graph maps verified prerequisites and open resources with zoom controls.",
    ),
    (
        72.0,
        89.0,
        "Step 1c · Arm B (Hybrid RRF) & Arm C (Static Expanded)",
        "With one click, reviewers switch to Arm B for a Hybrid RRF baseline, or Arm C where provenance "
        "and the Tier-2 audit drawer remain always expanded—supporting controlled user studies over the "
        "identical backend corpus.",
    ),
    (
        91.0,
        111.0,
        "Step 1d · Full-Screen OKF Graph Explorer",
        "The full-screen Knowledge Graph Explorer renders a concentric radial layout clear of the inspector "
        "panel. Green arrows mark verified prerequisites, dashed red lines mark quarantined edges, and clicking "
        "any edge reveals its verbatim quote and live governance toggle.",
    ),
    (
        116.0,
        145.0,
        "Step 2a · OOD Abstention (CRISPR Cas9)",
        "Next, we run an out-of-distribution query on CRISPR-Cas9 prime editing. Gate G2 immediately flags "
        "CORPUS_GAP_OR_INSUFFICIENT, expands the Tier-1 Risk Strip, and suppresses live language model "
        "generation completely—emitting zero hallucinated citations.",
    ),
    (
        148.0,
        183.0,
        "Step 2a-bridge · Frozen Held-Out 30 GPU Arctic Results",
        "On the frozen held-out 30 benchmark using Snowflake Arctic embeddings on an L4 GPU, Archipelago F2 "
        "achieves 25 out of 30 overall abstention accuracy, catching 10 out of 10 out-of-distribution queries "
        "and 8 out of 10 hard non-entailed queries—tying the score-threshold baseline with McNemar p equal to "
        "1.0, while preventing graph poisoning without fabricating sources.",
    ),
    (
        186.0,
        212.0,
        "Step 2b · Homonym Separation: \"index\"",
        "Querying the ambiguous term index triggers cross-domain homonym separation. Database B-Tree indexing "
        "and Information Retrieval inverted indexing stay strictly distinct without unsafe cross-domain merging, "
        "and the Risk Strip reports the exact 7 quarantined edges scoped to this neighborhood.",
    ),
    (
        214.0,
        248.0,
        "Step 3a · Live Quarantine Reinstate (Epoch #3 → #4)",
        "Now watch live graph governance inside the Tier-2 Audit Drawer. Reinstating GragPoison edge ending "
        "in 34 b 2 advances the session atomically from Epoch 3 to Epoch 4 and exposes the poisoned link under "
        "ablation A B L 06. Our honesty panel openly discloses known limits: the adaptive 4 by 3 Sybil bypass "
        "at 48.3 percent dev ASR, and the A3 single-source hub bypass at 30 percent held-out ASR.",
    ),
    (
        250.0,
        265.0,
        "Step 3b · Atomic Re-Quarantine Swap (Epoch #4 → #5)",
        "Re-quarantining that edge performs an atomic pointer swap to Epoch 5, immediately removing the "
        "poisoned link and cutting held-out poison attack success rate from 60 percent down to 0 out of 30.",
    ),
    (
        266.0,
        285.0,
        "Step 4 & Outro · S7 FPs Audit & One-Click Erasure",
        "Auditors separate real GragPoison bursts from the 7 clean Transformer textbook S7 false positives, "
        "then click Erase Session to purge state cleanly. Try the live zero-login demo at "
        "archipelago-sigir.vercel.app.",
    ),
]


def _fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m:02d}:{s:02d}"


def _duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def _synth_fit(text: str, out_wav: Path, max_dur: float) -> tuple[float, float]:
    """Synthesize WAV via Piper, tightening length_scale if needed to fit window."""
    for ls in (0.98, 0.92, 0.88, 0.84, 0.80):
        subprocess.run(
            ["piper", "--model", str(PIPER_MODEL), "--output_file", str(out_wav), "--length_scale", str(ls)],
            input=text,
            text=True,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        dur = _duration(out_wav)
        if dur <= max_dur:
            return dur, ls
    return _duration(out_wav), 0.80


def main() -> None:
    if not SILENT_MP4.is_file():
        raise FileNotFoundError(f"Missing {SILENT_MP4}")
    if not PIPER_MODEL.is_file():
        raise FileNotFoundError(f"Missing {PIPER_MODEL}")

    total_vid = _duration(SILENT_MP4)
    print(f"Silent video duration: {total_vid:.2f}s ({_fmt_ts(total_vid)})")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        inputs: list[str] = ["-i", str(SILENT_MP4)]
        filter_parts: list[str] = []
        mix_labels: list[str] = []
        script_lines: list[str] = [
            "Archipelago F2 — SIGIR 2027 Walkthrough Narration Script (Scene-Synced)",
            f"Voice: piper:{PIPER_MODEL.name} (local neural TTS, adelay + amix + loudnorm -16 LUFS)",
            f"Video: {OUT_MP4.name} ({_fmt_ts(total_vid)})",
            "",
        ]

        for idx, (start_s, end_s, label, text) in enumerate(SCENES, start=1):
            wav = tmp / f"clip_{idx:02d}.wav"
            max_dur = max(4.0, end_s - start_s - 0.6)
            dur, ls = _synth_fit(text, wav, max_dur)
            actual_end = start_s + dur
            overlap_flag = " [OVERFLOW!]" if actual_end > end_s else ""
            print(
                f"  Clip {idx:02d}: {_fmt_ts(start_s)}–{_fmt_ts(actual_end)} "
                f"(dur={dur:.1f}s / win={end_s - start_s:.1f}s, ls={ls}){overlap_flag} · {label}"
            )
            inputs.extend(["-i", str(wav)])
            delay_ms = int(round(start_s * 1000))
            filter_parts.append(
                f"[{idx}:a]aresample=44100,aformat=channel_layouts=stereo,"
                f"adelay={delay_ms}|{delay_ms}[a{idx}]"
            )
            mix_labels.append(f"[a{idx}]")
            script_lines.append(f"[{_fmt_ts(start_s)} - {_fmt_ts(actual_end)}] {label}")
            script_lines.append(text)
            script_lines.append("")

        filter_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(SCENES)}:duration=longest:normalize=0,"
            f"apad=whole_dur={total_vid:.3f},"
            f"loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
        )
        filter_complex = ";".join(filter_parts)

        cmd = [
            "ffmpeg", "-y",
            *inputs,
            "-filter_complex", filter_complex,
            "-map", "0:v", "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "160k",
            "-t", f"{total_vid:.3f}",
            "-movflags", "+faststart",
            str(OUT_MP4),
        ]
        print("Muxing synced MP4 with -c:v copy...")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        OUT_SCRIPT.write_text("\n".join(script_lines), encoding="utf-8")
        print(f"Saved: {OUT_MP4} ({OUT_MP4.stat().st_size / (1024 * 1024):.2f} MB)")
        print(f"Updated script: {OUT_SCRIPT}")


if __name__ == "__main__":
    main()
