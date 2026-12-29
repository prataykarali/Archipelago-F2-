# Archipelago F2 — Live Vercel `/v2` 1-Click Demo Patch & First-Load QA Checklist

This companion guide pairs with the updated local FastAPI booth UI (`src/api/syllabus_v2.py`) so your live Daylight Vercel deployment (`https://archipelago-sigir.vercel.app/v2`) exposes the exact same **1-click Poisoned Database Example** and **1-click Missed-Schedule Failure** quick-starts, and passes clean incognito + mobile first-load verification before submission freeze.

---

## 1. Drop-In React/Next.js Quick-Start Snippet for Daylight Vercel `/v2`

Add these two handlers and the compact quick-start bar right above the preset dropdown in your Vercel `/v2` page component (keeps `/api/v2/syllabus/presets` and `"2.5.0-f2-v6"` untouched):

```tsx
const MISSED_SCHEDULE_FAILURE_TEXT = `Course Calendar — Technical Interaction Design (Unstructured CSS Card Export)
Introductory studio sessions run across the autumn term in workshop rooms 2A and 3C.
Autumn Break — No scheduled studio meetings.
Studio Q&A — Open prototyping review and project check-ins (no new material).
Design Critique — Peer feedback on interactive prototypes and sensor sketches.
Final Portfolio Preparation — Exam briefing and submission logistics.`;

async function handleOneClickPoisonedDb() {
  setPresetId("database_internals");
  setExtractionMode("hybrid_outline_and_prose");
  setGuardMode("domain_aware_hybrid");
  setIncludeAttack(true);
  setQuery("How does B-Tree Indexing compare with LSM-Tree Storage?");
  // Call existing analyze + query handlers directly with explicit overrides
  // so the user lands immediately on Screened Step 1 + Step 1b + Step 2
  const session = await runAnalyze({
    preset_id: "database_internals",
    extraction_mode: "hybrid_outline_and_prose",
    guard_mode: "domain_aware_hybrid",
    include_adversarial_injection: true,
  });
  if (session?.session_id) {
    await runStep2Query("How does B-Tree Indexing compare with LSM-Tree Storage?", session.session_id);
  }
}

async function handleOneClickMissedSchedule() {
  setPresetId("");
  setExtractionMode("hybrid_outline_and_prose");
  setGuardMode("domain_aware_hybrid");
  setIncludeAttack(false);
  setSyllabusText(MISSED_SCHEDULE_FAILURE_TEXT);
  await runAnalyze({
    preset_id: null,
    title: "Missed-Schedule Failure Example (Unstructured CSS Cards)",
    syllabus_text: MISSED_SCHEDULE_FAILURE_TEXT,
    extraction_mode: "hybrid_outline_and_prose",
    guard_mode: "domain_aware_hybrid",
    include_adversarial_injection: false,
  });
}
```

### Optional URL Deep-Link Trigger (on initial mount)
```tsx
useEffect(() => {
  const demo = new URLSearchParams(window.location.search).get("demo")?.toLowerCase();
  if (demo === "poisoned-db" || demo === "poisoned_db") {
    void handleOneClickPoisonedDb();
  } else if (demo === "missed-schedule" || demo === "missed_schedule") {
    void handleOneClickMissedSchedule();
  }
}, []);
```

### Honest `0`-Edge Abstention Callout (when `session.edges.length === 0`)
Render an amber callout card whenever `session && session.edges.length === 0`:
> **0 edges extracted (Honest Abstention — Manual Review Required):** The deterministic outline and prerequisite parser recognized no structured schedule table, numbered week list, or explicit prerequisite clause in this text (a known Stage 1 recall boundary, e.g., ITU Copenhagen TID 0/12 CSS cards). Rather than hallucinating links, Archipelago F2 abstains and hands this syllabus to the curator.

---

## 2. Private-Window & Mobile First-Load QA Checklist (Late January Freeze Gate)

Run every check below in a **fresh browser private/incognito window** (no cookies, no cached assets, no warm backend) AND on a **real smartphone** (or DevTools mobile viewport `390×844` with 4G throttling):

| # | Environment | URL / Action | Pass Criteria | Status |
|---|---|---|---|---|
| 1 | Desktop Incognito (Cold Load) | Open `https://archipelago-sigir.vercel.app/v2` | First meaningful paint + `/api/v2/health` badge (`2.5.0-f2-v6`) loads cleanly with `0` console/5xx errors; record cold-load wall time (`___ s`). | [ ] |
| 2 | Desktop Incognito | Click **`1-Click: Poisoned Database Example`** | Single click populates `Database Internals` with attack ON, runs Step 1 (`4/4` clean kept, `4/4` blocked), renders Step 1b *Proposed Study Order* (`Query Optimization`), and runs Step 2 coupled context. | [ ] |
| 3 | Desktop Incognito | Click **`Reinstate`** on `Raft -> B-Tree`, then click **`Quarantine`** | Step 1b immediately shows `+ ADDED: Raft Consensus (#1)` and `Query Optimization #3 -> #4`, then snaps back `#4 -> #3` on Quarantine; `Canonical DB Mutated: false` throughout. | [ ] |
| 4 | Desktop Incognito | Click **`1-Click: Missed-Schedule Failure (CSS Cards)`** | Returns `0` edges cleanly and displays the amber **Honest Abstention — Manual Review Required** callout (no JS error, no fabricated links). | [ ] |
| 5 | Desktop Incognito | Click **`Export Audited Graph JSON`** | Downloads valid `.json` with `schema_version: "archipelago-f2-audited-graph-v1"`, `llm_tokens: 0`, `canonical_db_mutated: false`. | [ ] |
| 6 | Desktop Incognito | Open `?demo=poisoned-db` directly | Auto-runs Poisoned Database Example on first load without any extra click. | [ ] |
| 7 | Phone / Mobile (`390×844`, Private Tab) | Open `https://archipelago-sigir.vercel.app/v2` | No horizontal overflow (`scrollWidth <= innerWidth`); quick-start buttons wrap cleanly; `Quarantine`/`Reinstate` buttons are tappable without overlapping edge text; Step 1b DAG rows remain legible. | [ ] |
| 8 | Phone / Mobile (Private Tab) | Open `/` landing, `/chat`, `/graph?mode=f2`, `/api/v2/health` | All 4 routes return HTTP 200 with zero broken images or hydration warnings. | [ ] |
| 9 | Clean Machine / Fresh Venv | Run the 1-block README verification command | `run_all_v2_benchmarks.py --verify-only` OK, `117/117` pytest passed (including PyMuPDF), `score_v82_heldout.py` exit 0, `graphrag_consumer_demo.py` exit 0. | [ ] |
