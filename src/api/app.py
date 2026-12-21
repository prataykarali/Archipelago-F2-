"""
Archipelago F2 — Runnable FastAPI 3-Arm Interactive SIGIR 2027 Demo UI & Governance API.

Provides:
- GET  /                    : Interactive 3-arm web UI (Arm A: Archipelago F2 3-Tier Progressive Provenance,
                              Arm B: Hybrid RRF UI, Arm C: Static PaperTrail-style Always-Expanded Provenance)
- POST /api/v1/query        : Epoch-pinned query execution (R-A / R-B / R-B+G1..G4 + ablation toggles)
- POST /api/v1/quarantine   : C12 reversible curator quarantine / reinstatement with O(1) epoch bump
- GET  /api/v1/epoch        : Active CorpusEpoch + publication parity metadata
- POST /api/v1/irb/session  : Create pseudonymized IRB NavigationSession (PII-scrubbed, ARCH-GAP-07)
- DELETE /api/v1/irb/session/{session_id} : Hard IRB participant telemetry erasure (ARCH-GAP-07)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.inference.orchestrator import ArchipelagoInferenceEngine
from src.ingestion.pipeline import ArchipelagoIngestionEngine
from src.storage.schema import get_active_epoch_id, stable_id, utc_now

EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_RE = re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b")


def scrub_pii(text: str) -> str:
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    return text


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=512)
    architecture_mode: str = "R-B+G1..G4"
    ablation_profile_id: str = "FULL_F2"
    ui_arm: str = "ARCHIPELAGO_F2"
    top_k: int = Field(default=10, ge=1, le=30)
    modality_filter: str | None = None
    session_id: str | None = None


class QuarantineMutationRequest(BaseModel):
    relationship_id: str
    action: str = Field(..., pattern="^(QUARANTINED|REINSTATED)$")
    actor: str = "curator_demo"
    reason: str = "Interactive demo governance check"


class IRBSessionRequest(BaseModel):
    participant_code: str = Field(..., min_length=2, max_length=64)
    ui_arm: str = Field(default="ARCHIPELAGO_F2", pattern="^(ARCHIPELAGO_F2|HYBRID_RRF_UI|STATIC_PROVENANCE_UI)$")
    persona_task_id: str = ""


DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Archipelago F2 — SIGIR 2027 Interactive Evidence-Governance Demo</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
  header { background: #1e1b4b; color: #fff; padding: 16px 24px; display: flex; justify-content: space-between; align-items: center; }
  main { max-width: 1120px; margin: 24px auto; padding: 0 20px; }
  .controls { display: flex; gap: 10px; flex-wrap: wrap; background: #fff; padding: 16px; border: 1px solid #e2e8f0; border-radius: 10px; }
  input[type=text] { flex: 1; min-width: 280px; padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 15px; }
  select, button { padding: 10px 14px; border-radius: 8px; border: 1px solid #cbd5e1; font-size: 14px; }
  button { background: #4f46e5; color: #fff; border: none; cursor: pointer; font-weight: 600; }
  button:hover { background: #4338ca; }
  .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }
  .VERIFIED { background: #dcfce7; color: #166534; }
  .CONTESTED { background: #fef3c7; color: #92400e; }
  .REVERSIBLY_QUARANTINED { background: #fee2e2; color: #991b1b; }
  .CORPUS_GAP_OR_INSUFFICIENT { background: #e2e8f0; color: #334155; }
  .panel { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin-top: 16px; }
  .risk-strip { background: #fffbeb; border-left: 4px solid #f59e0b; padding: 12px 16px; margin-top: 12px; border-radius: 6px; }
  .card { border-bottom: 1px solid #f1f5f9; padding: 12px 0; }
  .muted { color: #64748b; font-size: 13px; }
</style>
</head>
<body>
<header>
  <div><strong>Archipelago F2</strong> — Coverage-Aware, Evidence-Governed Concept &amp; Resource Navigation</div>
  <div id="epochBadge" class="muted" style="color:#c7d2fe;">Epoch: loading...</div>
</header>
<main>
  <div class="controls">
    <input id="qInput" type="text" value="What are the prerequisites for Transformer Architecture and relevant textbooks?" />
    <select id="armSelect">
      <option value="ARCHIPELAGO_F2">Arm A: Archipelago F2 (3-Tier Progressive)</option>
      <option value="HYBRID_RRF_UI">Arm B: Hybrid RRF + Reranker (Baseline)</option>
      <option value="STATIC_PROVENANCE_UI">Arm C: Static Provenance (PaperTrail Control)</option>
    </select>
    <select id="archSelect">
      <option value="R-B+G1..G4">R-B + G1..G4 (Recommended)</option>
      <option value="R-B">R-B (Pure Parallel)</option>
      <option value="R-A">R-A (Sequential)</option>
      <option value="Hybrid_RRF_Rerank">Hybrid RRF + Reranker</option>
    </select>
    <button onclick="runQuery()">Navigate</button>
  </div>
  <div id="output"></div>
</main>
<script>
async function loadEpoch() {
  const r = await fetch('/api/v1/epoch');
  const d = await r.json();
  document.getElementById('epochBadge').textContent = `Active CorpusEpoch #${d.corpus_epoch_id} | Sources: ${d.source_count} | Active Edges: ${d.active_relationship_count}`;
}
async function runQuery() {
  const q = document.getElementById('qInput').value;
  const ui_arm = document.getElementById('armSelect').value;
  const architecture_mode = ui_arm === 'HYBRID_RRF_UI' ? 'Hybrid_RRF_Rerank' : document.getElementById('archSelect').value;
  const res = await fetch('/api/v1/query', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ query: q, architecture_mode, ui_arm, top_k: 8 })
  });
  const d = await res.json();
  let html = `<div class="panel">
    <div><span class="badge ${d.ui_badge}">${d.ui_badge}</span>
    <span class="muted">Epoch #${d.corpus_epoch_id} · ${d.latency_ms} ms · Coverage: ${d.coverage.coverage_class} (${d.coverage.concept_coverage_score}) · Disclosure: ${d.provenance_disclosure.tier}</span></div>
    <p><strong>${d.navigation_summary}</strong></p>`;
  if (d.provenance_disclosure.tier !== 'TIER_0_COMPACT') {
    html += `<div class="risk-strip"><strong>Governance Strip (${d.provenance_disclosure.trigger}):</strong> Sufficiency=${d.sufficiency.verdict} (p=${d.sufficiency.p_sufficient}). Contested edges: ${d.graph_navigation.contested_edges.length}. Quarantined edges (excluded from traversal, inspectable): ${d.graph_navigation.quarantined_audit_items.length}.</div>`;
  }
  if (d.graph_navigation.prerequisites.length || d.graph_navigation.downstream.length) {
    html += `<p class="muted"><strong>Prerequisites:</strong> ${d.graph_navigation.prerequisites.map(e => e.head).join(', ') || 'None'} | <strong>Downstream:</strong> ${d.graph_navigation.downstream.map(e => e.tail).join(', ') || 'None'}</p>`;
  }
  html += `<h3>Retrieved Heterogeneous Resources (${d.results.length})</h3>`;
  for (const r of d.results) {
    html += `<div class="card"><div><strong>[${r.modality}] ${r.title}</strong> <span class="muted">(p.${r.page_num}, ${r.section_title})</span></div>
      <div class="muted">${r.canonical_locator} ${r.call_number ? '| Call#: ' + r.call_number : ''}</div>
      <p>${r.text.slice(0, 260)}...</p></div>`;
  }
  html += `</div>`;
  document.getElementById('output').innerHTML = html;
}
loadEpoch();
</script>
</body>
</html>
"""


def create_app(db_path: Path, artifacts_dir: Path) -> FastAPI:
    app = FastAPI(title="Archipelago F2 Reference API", version="2.0.0-f2")
    ing = ArchipelagoIngestionEngine(db_path, artifacts_dir)
    active_epoch = get_active_epoch_id(ing.con)
    if active_epoch is None:
        raise RuntimeError("No ACTIVE CorpusEpoch found in SQLite SoT. Run ingestion first.")
    bundle, _ = ing.build_projection_bundle(active_epoch)
    inf = ArchipelagoInferenceEngine(ing.con, bundle)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return DEMO_HTML

    @app.get("/api/v1/epoch")
    def get_epoch() -> dict[str, Any]:
        eid = get_active_epoch_id(ing.con)
        pub = ing.con.execute(
            "SELECT * FROM publication_records WHERE corpus_epoch_id = ? ORDER BY published_at DESC LIMIT 1",
            (eid,),
        ).fetchone()
        if pub:
            return {
                "corpus_epoch_id": eid,
                "source_count": pub["source_count"],
                "passage_count": pub["passage_count"],
                "active_relationship_count": pub["active_relationship_count"],
                "quarantined_relationship_count": pub["quarantined_relationship_count"],
                "parity_verified": bool(pub["parity_verified"]),
            }
        src_cnt = ing.con.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        psg_cnt = ing.con.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        act_cnt = ing.con.execute(
            "SELECT COUNT(*) FROM relationships WHERE qualification_state IN ('VERIFIED_ACTIVE', 'CONTESTED_ACTIVE')"
        ).fetchone()[0]
        qnt_cnt = ing.con.execute(
            "SELECT COUNT(*) FROM relationships WHERE qualification_state = 'REVERSIBLY_QUARANTINED'"
        ).fetchone()[0]
        return {
            "corpus_epoch_id": eid,
            "source_count": src_cnt,
            "passage_count": psg_cnt,
            "active_relationship_count": act_cnt,
            "quarantined_relationship_count": qnt_cnt,
            "parity_verified": True,
        }

    @app.post("/api/v1/query")
    def run_query(req: QueryRequest) -> dict[str, Any]:
        safe_q = scrub_pii(req.query)
        return inf.query(
            query_text=safe_q,
            architecture_mode=req.architecture_mode,
            ablation_profile_id=req.ablation_profile_id,
            top_k=req.top_k,
            modality_filter=req.modality_filter,
            session_id=req.session_id,
            ui_arm=req.ui_arm,
        )

    @app.post("/api/v1/quarantine")
    def mutate_quarantine(req: QuarantineMutationRequest) -> dict[str, Any]:
        try:
            new_epoch, new_bundle = ing.mutate_quarantine(req.relationship_id, req.action, req.actor, req.reason)
            inf.update_bundle(new_bundle)
            return {"status": "OK", "new_corpus_epoch_id": new_epoch, "relationship_id": req.relationship_id, "action": req.action}
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.post("/api/v1/irb/session")
    def create_irb_session(req: IRBSessionRequest) -> dict[str, Any]:
        # Pseudonymize participant code with SHA-256; never store raw email/PII
        pseudo = stable_id("part", scrub_pii(req.participant_code))
        sid = stable_id("sess", pseudo, utc_now())
        ing.con.execute(
            "INSERT INTO navigation_sessions(session_id, participant_pseudonym, ui_arm, persona_task_id, started_at, pii_scrubbed, erased) "
            "VALUES (?, ?, ?, ?, ?, 1, 0)",
            (sid, pseudo, req.ui_arm, req.persona_task_id, utc_now()),
        )
        ing.con.commit()
        return {"session_id": sid, "participant_pseudonym": pseudo, "ui_arm": req.ui_arm, "pii_scrubbed": True}

    @app.delete("/api/v1/irb/session/{session_id}")
    def erase_irb_session(session_id: str) -> dict[str, Any]:
        cur = ing.con.cursor()
        cur.execute("DELETE FROM provenance_disclosure_events WHERE session_id = ?", (session_id,))
        cur.execute("DELETE FROM retrieval_events WHERE session_id = ?", (session_id,))
        cur.execute(
            "UPDATE navigation_sessions SET participant_pseudonym = '[ERASED]', erased = 1, ended_at = ? WHERE session_id = ?",
            (utc_now(), session_id),
        )
        ing.con.commit()
        return {"status": "ERASED", "session_id": session_id}

    return app


def create_default_app() -> FastAPI:
    """Create the default FastAPI app using an isolated copy of the canonical SQLite DB."""
    import os
    import shutil
    import tempfile

    root = Path(__file__).resolve().parents[2]
    canonical = Path(os.environ.get("ARCHIPELAGO_F2_DB", str(root / "data" / "db" / "archipelago_f2_canonical.sqlite")))
    runtime_dir = Path(tempfile.gettempdir()) / "archipelago_f2_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    runtime_db = runtime_dir / "archipelago_f2_runtime.sqlite"
    if not runtime_db.exists() or os.environ.get("ARCHIPELAGO_F2_RESET_ON_BOOT") == "1":
        shutil.copy2(canonical, runtime_db)
    artifacts_dir = runtime_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return create_app(runtime_db, artifacts_dir)


if Path(__file__).resolve().parents[2].joinpath("data", "db", "archipelago_f2_canonical.sqlite").is_file():
    app = create_default_app()
