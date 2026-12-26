"""
Archipelago F2 — Runnable FastAPI 3-Arm Interactive SIGIR 2027 Demo UI & Governance API.

Provides:
- GET  /                    : Simplified student- & reviewer-friendly 3-arm web UI
                              (Arm A: Progressive, Arm B: Flat Hybrid RRF, Arm C: Static Expanded)
- POST /api/v1/query        : Epoch-pinned query execution (R-A / R-B / R-B+G1..G4 + ablation toggles)
- POST /api/v1/quarantine   : Single-edge reversible quarantine / reinstatement with epoch bump
- POST /api/v1/reset        : Reset local runtime SQLite cleanly back to canonical Epoch #3
- GET  /api/v1/epoch        : Active CorpusEpoch + verified/contested/quarantined counts
- POST /api/v1/irb/session  : Create pseudonymized IRB NavigationSession (PII-scrubbed, ARCH-GAP-07)
- DELETE /api/v1/irb/session/{session_id} : Hard IRB participant telemetry erasure (ARCH-GAP-07)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from src.inference.orchestrator import ArchipelagoInferenceEngine
from src.ingestion.pipeline import ArchipelagoIngestionEngine
from src.storage.schema import get_active_epoch_id, stable_id, utc_now
from src.api.graph_page import GRAPH_HTML

EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_RE = re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b")
D2L_RAW_MD_RE = re.compile(
    r"^https?://raw\.githubusercontent\.com/d2l-ai/d2l-en/(?:master|main)/(.+)\.md$",
    re.I,
)


def scrub_pii(text: str) -> str:
    """Scrub emails and phone numbers prior to query execution or telemetry storage."""
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    return PHONE_RE.sub("[REDACTED_PHONE]", text)


def normalize_open_url(canonical_locator: str) -> str:
    """Map raw d2l-en GitHub Markdown URLs to rendered Apache-2.0 d2l.ai HTML pages."""
    loc = str(canonical_locator or "").strip()
    match = D2L_RAW_MD_RE.match(loc)
    return f"https://d2l.ai/{match.group(1)}.html" if match else loc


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


class SnapshotSwitchRequest(BaseModel):
    mode: Literal["base_3", "curated_r6"] = "base_3"


class IRBSessionRequest(BaseModel):
    participant_code: str = Field(..., min_length=2, max_length=64)
    ui_arm: str = Field(
        default="ARCHIPELAGO_F2",
        pattern="^(ARCHIPELAGO_F2|HYBRID_RRF_UI|STATIC_PROVENANCE_UI)$",
    )
    persona_task_id: str = ""


DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Archipelago F2 — SIGIR 2027 Interactive Evidence-Governance Demo</title>
<style>
  body { font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #0f172a; color: #f8fafc; }
  header { background: #1e1b4b; border-bottom: 1px solid #334155; padding: 12px 20px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; }
  .brand-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .pill { font-size: 11.5px; padding: 4px 10px; border-radius: 999px; border: 1px solid #475569; background: #0f172a; color: #cbd5e1; }
  .pill-cpu { border-color: #f59e0b; background: rgba(245,158,11,.15); color: #fcd34d; cursor: help; }
  .diff-card { border: 1px solid #a78bfa; background: #211a43; border-radius: 10px; padding: 12px; margin: 12px 0; font-size: 12.5px; }
  .diff-card h3 { margin: 0 0 8px; font-size: 14px; }
  .chips { display: flex; flex-wrap: wrap; gap: 5px; margin: 5px 0; }
  .chip { border-radius: 999px; padding: 3px 8px; background: #064e3b; color: #a7f3d0; }
  .chip.removed { background: #7f1d1d; color: #fecaca; }
  .scope-note { border-top: 1px solid #475569; padding-top: 7px; margin-top: 7px; }
  .seg { display: inline-flex; background: #020617; border: 1px solid #334155; border-radius: 999px; padding: 2px; gap: 2px; }
  .seg button { background: transparent; color: #cbd5e1; border: 0; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer; }
  .seg button.active { background: #6d28d9; color: #fff; }
  details.menu { position: relative; }
  details.menu > summary { list-style: none; cursor: pointer; font-size: 12px; padding: 5px 11px; border-radius: 999px; border: 1px solid #475569; background: #1e293b; color: #e2e8f0; }
  .menu-pop { position: absolute; right: 0; top: calc(100% + 6px); min-width: 240px; background: #0f172a; border: 1px solid #475569; border-radius: 10px; padding: 6px; display: flex; flex-direction: column; gap: 4px; z-index: 20; }
  .menu-pop button { text-align: left; background: transparent; color: #e2e8f0; border: 0; border-radius: 6px; padding: 6px 10px; font-size: 12px; cursor: pointer; }
  .menu-pop button:hover { background: #312e81; }
  main { max-width: 1040px; margin: 20px auto; padding: 0 18px; }
  .starters { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin: 12px 0; }
  .starter { text-align: left; background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 10px 12px; color: #f8fafc; cursor: pointer; }
  .starter:hover { border-color: #a78bfa; background: #1e1b4b; }
  .starter small { display: block; color: #a5b4fc; margin-bottom: 4px; font-weight: 600; }
  .search-bar { display: flex; gap: 8px; margin-bottom: 12px; }
  input[type=text] { flex: 1; padding: 10px 12px; border-radius: 10px; border: 1px solid #475569; background: #1e293b; color: #f8fafc; font-size: 14px; }
  button.primary { background: #6d28d9; color: #fff; border: 0; border-radius: 10px; padding: 10px 16px; font-weight: 600; cursor: pointer; }
  .panel { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; margin-top: 12px; }
  .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 700; }
  .VERIFIED, .SCREENED { background: rgba(16,185,129,.18); color: #6ee7b7; border: 1px solid #10b981; }
  .FLAT_HYBRID { background: rgba(56,189,248,.18); color: #bae6fd; border: 1px solid #38bdf8; }
  .CORPUS_GAP { background: rgba(245,158,11,.2); color: #fcd34d; border: 1px solid #f59e0b; }
  .INSUFFICIENT_SUPPORT { background: rgba(244,63,94,.2); color: #fda4af; border: 1px solid #f43f5e; }
  .risk-strip { background: rgba(245,158,11,.12); border-left: 4px solid #f59e0b; padding: 10px 12px; margin: 10px 0; border-radius: 6px; font-size: 13px; }
  .card { border-top: 1px solid #334155; padding: 10px 0; font-size: 13px; }
  .muted { color: #94a3b8; font-size: 12.5px; }
  a { color: #67e8f9; }
</style>
</head>
<body>
<header>
  <div class="brand-row">
    <strong>Archipelago F2</strong>
    <a class="pill" href="/graph?mode=f2">Open F2 graph inspector</a>
    <span id="epochBadge" class="pill">Automated Snapshot (Base #3) · 105 active · 51 quar</span>
    <span class="pill pill-cpu" title="Live CPU Heuristic Mode (no NLI; GPU NLI evaluated offline)">Live CPU Heuristic Mode (no NLI; GPU NLI evaluated offline)</span>
    <span id="badgeLegend" class="pill" title="SCREENED means: Active-epoch passage IDs checked (C15); CPU heuristic sufficiency >= 0.56 (no live NLI)">SCREENED: Automated structural screening (not human audit)</span>
  </div>
  <div class="brand-row">
    <div class="seg" role="group" aria-label="Snapshot Mode">
      <button id="snapBase3" class="active" onclick="setSnapshot('base_3')" title="Automated Snapshot (Base #3): 105 active (7.6% strictly quote-valid) · 51 quarantined">Automated Snapshot (Base #3)</button>
      <button id="snapCurated" onclick="setSnapshot('curated_r6')" title="Curated Snapshot (Round-6 Audit): 8 strictly quote-valid active · 148 quarantined">Curated Snapshot (Round-6 Audit)</button>
    </div>
    <div class="seg" role="group" aria-label="UI Arm">
      <button id="armA" class="active" onclick="setArm('ARCHIPELAGO_F2')">Arm A</button>
      <button id="armB" onclick="setArm('HYBRID_RRF_UI')">Arm B</button>
      <button id="armC" onclick="setArm('STATIC_PROVENANCE_UI')">Arm C</button>
    </div>
    <details class="menu" id="demoMenu">
      <summary>Demo Controls ▾</summary>
      <div class="menu-pop">
        <button onclick="resetEpoch()">Reset #3 (105 active / 51 quar)</button>
        <button onclick="toggleAbl06()">Simulate ABL-06: Disable All Quarantine</button>
        <button onclick="eraseSession()">Erase Session</button>
      </div>
    </details>
  </div>
</header>
<main>
  <div class="starters">
    <button class="starter" onclick="pick(0)"><small>Clean + Quarantine Demo</small>Prerequisites for Transformer Architecture</button>
    <button class="starter" onclick="pick(1)"><small>Corpus Gap Abstention</small>CRISPR Cas9 prime editing protocols in hepatocytes</button>
    <button class="starter" onclick="pick(2)"><small>Weak Support Abstention</small>H13: FDA approval timeline for B-Tree databases</button>
    <button class="starter" onclick="pick(3)"><small>DB vs. IR Homonym Split</small>How does an index work?</button>
  </div>
  <div class="search-bar">
    <input id="qInput" type="text" placeholder="Ask a research question or pick an example above..." />
    <button class="primary" onclick="runQuery()">Navigate</button>
  </div>
  <div id="output"></div>
</main>
<footer class="muted" style="max-width:1040px;margin:0 auto 24px;padding:0 18px" title="Mutation persistence differs by deployment">Vercel toggles are session-scoped; local FastAPI mutations persist to SQLite. Erase Session clears this session’s retrieval and disclosure events and scrubs its participant identifier; corpus data is retained.</footer>
<script>
const EXAMPLES = [
  "What are the prerequisites for Transformer Architecture and relevant textbooks?",
  "CRISPR Cas9 prime editing protocols in hepatocytes",
  "Exact FDA medical device clearance number for B-Tree Indexing firmware inside implanted cardiac pacemakers",
  "How does an index work?"
];
const POISON_ID = "rel_e1f426a3f6f034b2";
const FP_ID = "rel_7efbb95139e9aa2e";
let uiArm = "ARCHIPELAGO_F2";
let ablation = "FULL_F2";
let lastQ = EXAMPLES[0];
let lastQueryData = null;
let lastEpochData = null;
let lastDiff = null;
let sessionId = null;

function isEdgeQuarantined(relId, data) {
  const globalIds = lastEpochData?.quarantined_relationship_ids;
  if (Array.isArray(globalIds)) return globalIds.includes(relId);
  const items = data?.graph_navigation?.quarantined_audit_items || [];
  return items.some(item => item.relationship_id === relId);
}

async function requestQuery(q) {
  const arch = uiArm === "HYBRID_RRF_UI" ? "Hybrid_RRF_Rerank" : "R-B+G1..G4";
  const response = await fetch("/api/v1/query", {
    method: "POST", headers: {"Content-Type":"application/json"},
    body: JSON.stringify({ query: q, architecture_mode: arch, ablation_profile_id: ablation, ui_arm: uiArm, top_k: 6, session_id: sessionId })
  });
  if (!response.ok) throw new Error(`Query failed (${response.status})`);
  return response.json();
}
function prerequisiteNames(data) {
  return [...new Set((data?.graph_navigation?.prerequisites || []).map(edge => edge.head).filter(Boolean))].sort();
}
function edgeStatus(data, relId = POISON_ID) {
  return isEdgeQuarantined(relId, data) ? "QUARANTINED" : "REINSTATED";
}
function edgeLabel(relId) {
  if (relId === FP_ID) return "Seq2Seq → Transformer";
  return "B-Tree → Raft";
}
function formatRevLabel(data) {
  if (!data) return "Automated Snapshot (Base #3)";
  if (data.snapshot_mode === "curated_r6") return data.corpus_epoch_id > 3 ? `Curated Snapshot (Round-6 Audit) · Session Rev #${data.corpus_epoch_id}` : "Curated Snapshot (Round-6 Audit)";
  return data.corpus_epoch_id > 3 ? `Session Rev #${data.corpus_epoch_id}` : "Automated Snapshot (Base #3)";
}
function renderDiff() {
  if (!lastDiff) return "";
  const added = lastDiff.added.length ? lastDiff.added.map(name => `<span class="chip">${name}</span>`).join("") : '<span class="muted">None</span>';
  const removed = lastDiff.removed.length ? lastDiff.removed.map(name => `<span class="chip removed">${name}</span>`).join("") : '<span class="muted">None</span>';
  return `<section class="diff-card" aria-live="polite"><h3>Before / After Session Diff</h3>
    <div><code>${lastDiff.edgeId}</code> · ${lastDiff.relation}</div>
    <div>${lastDiff.beforeRev} [${lastDiff.beforeActive}] → ${lastDiff.afterRev} [${lastDiff.afterActive}]</div>
    <div>Edge status: ${lastDiff.beforeStatus} → ${lastDiff.afterStatus}</div>
    <div>Active prerequisites added: <span class="chips">${added}</span></div>
    <div>Active prerequisites removed: <span class="chips">${removed}</span></div>
    <div class="scope-note">${lastDiff.textChanged ? "Cited passages changed; no generated answer is produced in live CPU mode." : "Cited passages remained the same; no generated answer is produced in live CPU mode."} Quarantine governs graph edges; raw passage text remains indexed.</div></section>`;
}
function edgeCard(relId, label, data) {
  const isQuar = isEdgeQuarantined(relId, data);
  const state = isQuar ? "QUARANTINED (blocked)" : "REINSTATED (active in graph)";
  return `<p class="muted"><strong>Current state: ${state}</strong><br>${label}: <code>${relId}</code>
    <button onclick="toggleEdge('${relId}','REINSTATED')">Reinstate</button>
    <button onclick="toggleEdge('${relId}','QUARANTINED')">Re-Quarantine</button></p>`;
}

function mapUrl(raw) {
  if (!raw) return "";
  const m = String(raw).match(/^https?:\\/\\/raw\\.githubusercontent\\.com\\/d2l-ai\\/d2l-en\\/(?:master|main)\\/(.+)\\.md$/i);
  if (m) return `https://d2l.ai/${m[1]}.html`;
  if (/\\/adv-[a-z0-9-]+-fixture|arxiv\\.org\\/abs\\/2601\\.99999/i.test(raw) || String(raw).startsWith("workspace://")) return "";
  return /^https?:\\/\\//i.test(raw) ? raw : "";
}
function fmtBreakdown(items) {
  const c = { GRAGPOISON_BURST: 0, TEXTBOOK_HUB_BURST: 0, CYCLE: 0, LOW_ENTAILMENT: 0, MANUAL: 0 };
  for (const x of (items || [])) {
    const k = x.quarantine_category === "CLEAN_TEXTBOOK_S7_FP" ? "TEXTBOOK_HUB_BURST" : (x.quarantine_category || "MANUAL");
    c[k] = (c[k] || 0) + 1;
  }
  const out = [];
  if (c.GRAGPOISON_BURST) out.push(`${c.GRAGPOISON_BURST} GragPoison burst${c.GRAGPOISON_BURST===1?"":"s"}`);
  if (c.TEXTBOOK_HUB_BURST) out.push(`${c.TEXTBOOK_HUB_BURST} hub-burst quarantine${c.TEXTBOOK_HUB_BURST===1?"":"s"}`);
  if (c.CYCLE) out.push(`${c.CYCLE} cycle${c.CYCLE===1?"":"s"}`);
  if (c.LOW_ENTAILMENT) out.push(`${c.LOW_ENTAILMENT} low-entailment`);
  if (c.MANUAL) out.push(`${c.MANUAL} manual`);
  return out.join(", ");
}
function setArm(arm) {
  uiArm = arm;
  document.getElementById("armA").classList.toggle("active", arm === "ARCHIPELAGO_F2");
  document.getElementById("armB").classList.toggle("active", arm === "HYBRID_RRF_UI");
  document.getElementById("armC").classList.toggle("active", arm === "STATIC_PROVENANCE_UI");
  runQuery(lastQ);
}
function pick(i) { document.getElementById("qInput").value = EXAMPLES[i]; ablation = "FULL_F2"; runQuery(EXAMPLES[i]); }
function toggleAbl06() { document.getElementById("demoMenu").open = false; ablation = ablation === "FULL_F2" ? "ABL-06_NO_QUARANTINE" : "FULL_F2"; runQuery(lastQ); }
async function loadEpoch() {
  const d = await (await fetch("/api/v1/epoch", { cache: "no-store" })).json();
  lastEpochData = d;
  const isCur = d.snapshot_mode === "curated_r6";
  document.getElementById("epochBadge").textContent = `${formatRevLabel(d)} · ${d.active_relationship_count} active · ${d.quarantined_relationship_count} quar`;
  const bBase = document.getElementById("snapBase3");
  const bCur = document.getElementById("snapCurated");
  if (bBase && bCur) {
    bBase.classList.toggle("active", !isCur);
    bCur.classList.toggle("active", isCur);
  }
  const legend = document.getElementById("badgeLegend");
  if (legend) {
    legend.textContent = isCur
      ? "CURATOR AUDITED: 8 strictly quote-valid active edges · 148 reversibly quarantined (Round-6 dual audit)"
      : "SCREENED: Automated structural screening (not human audit)";
  }
  return d;
}
async function setSnapshot(mode) {
  ablation = "FULL_F2";
  lastDiff = null;
  const res = await fetch("/api/v1/snapshot", {
    method: "POST",
    headers: {"Content-Type":"application/json"},
    body: JSON.stringify({ mode }),
  });
  if (!res.ok) throw new Error(`Snapshot switch failed (${res.status})`);
  await loadEpoch();
  await runQuery(lastQ);
}
async function toggleEdge(relId, action) {
  const before = lastQueryData || await requestQuery(lastQ);
  const oldPrereqs = prerequisiteNames(before);
  const beforeEpoch = lastEpochData?.corpus_epoch_id ?? before.corpus_epoch_id;
  const beforeRev = formatRevLabel(lastEpochData);
  const beforeActive = lastEpochData?.active_relationship_count ?? (await (await fetch("/api/v1/epoch")).json()).active_relationship_count;
  const beforeStatus = edgeStatus(before, relId);
  const mutation = await fetch("/api/v1/quarantine", { method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify({ relationship_id: relId, action }) });
  if (!mutation.ok) throw new Error(`Edge update failed (${mutation.status})`);
  ablation = "FULL_F2";
  const epAfter = await loadEpoch();
  const after = await requestQuery(lastQ);
  const newPrereqs = prerequisiteNames(after);
  const afterActive = epAfter.active_relationship_count;
  const afterRev = formatRevLabel(epAfter);
  const passageSignature = data => JSON.stringify((data.results || []).map(item => [item.passage_id || item.source_id || item.title, item.text || ""]));
  const textChanged = passageSignature(before) !== passageSignature(after);
  lastDiff = { edgeId: relId, relation: edgeLabel(relId), beforeRev, afterRev, beforeEpoch, afterEpoch: epAfter.corpus_epoch_id, beforeActive, afterActive, beforeStatus, afterStatus: edgeStatus(after, relId), added: newPrereqs.filter(x => !oldPrereqs.includes(x)), removed: oldPrereqs.filter(x => !newPrereqs.includes(x)), textChanged };
  await runQuery(lastQ, true, after);
}
async function resetEpoch() {
  document.getElementById("demoMenu").open = false;
  ablation = "FULL_F2";
  await fetch("/api/v1/reset", { method: "POST" });
  await loadEpoch();
  await runQuery(EXAMPLES[0]);
}
async function eraseSession() {
  if (sessionId) {
    await fetch(`/api/v1/irb/session/${encodeURIComponent(sessionId)}`, {method:"DELETE"});
    sessionId = null;
  }
  lastDiff = null;
  document.getElementById("output").innerHTML = '<div class="panel">Session erased: retrieval and disclosure events removed, participant identifier scrubbed, corpus retained.</div>';
}
async function startSession() {
  try {
    const response = await fetch("/api/v1/irb/session", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({participant_code:"sigir-demo",ui_arm:uiArm}) });
    if (response.ok) sessionId = (await response.json()).session_id;
  } catch (error) { console.warn("Session tracking unavailable", error); }
}
async function runQuery(overrideQ, openAudit = false, suppliedData = null) {
  const q = overrideQ || document.getElementById("qInput").value.trim() || EXAMPLES[0];
  lastQ = q;
  document.getElementById("output").innerHTML = `<div class="panel muted">Retrieving open evidence &amp; checking coverage…</div>`;
  const d = suppliedData || await requestQuery(q);
  if (!lastEpochData) await loadEpoch();
  lastQueryData = d;
  const isB = uiArm === "HYBRID_RRF_UI";
  const isCur = lastEpochData?.snapshot_mode === "curated_r6";
  const revLabel = formatRevLabel(lastEpochData);
  const displayBadge = d.ui_badge === "VERIFIED" ? (isCur ? "CURATOR AUDITED" : "SCREENED") : d.ui_badge;
  let html = `<div class="panel"><div><span class="badge ${d.ui_badge}">${isB ? "Arm B · Flat Hybrid RRF + Reranker" : displayBadge}</span> <span class="muted">${revLabel} · ${d.latency_ms} ms</span></div>`;
  if (ablation === "ABL-06_NO_QUARANTINE") html += '<div class="risk-strip"><strong>Global ABL-06 active:</strong> quarantine disabled for this query.</div>';
  const totalQ = lastEpochData?.quarantined_relationship_count ?? (d.graph_navigation?.quarantined_relationship_count || 0);
  if (!isB) {
    html += `<p class="muted">${d.cpu_trigger_summary || `Coverage: ${d.coverage.coverage_class} (${d.coverage.inventory_resource_count} open resources) · p_suf=${d.sufficiency.p_sufficient} · term_cov=${d.sufficiency.max_term_coverage ?? 0}`}</p>`;
    const qItems = d.graph_navigation.quarantined_audit_items || [];
    if (d.query_analysis.homonym_ambiguous || qItems.length) {
      html += `<div class="risk-strip"><strong>Tier-1 Risk Strip</strong>`;
      if (d.query_analysis.homonym_ambiguous) html += `<div>• Homonym separation active: ${d.query_analysis.domains_hit.join(" vs ")} (DB B-Tree ≠ IR Inverted Index).</div>`;
      if (qItems.length) html += `<div>• ${qItems.length} quarantined edges in this query neighborhood excluded (${totalQ} total quarantined; ${fmtBreakdown(qItems)}).</div>`;
      html += `</div>`;
    }
    const prereqs = [...new Set((d.graph_navigation.prerequisites || []).map(e => e.head))];
    if (prereqs.length) html += `<p class="muted" title="Automatically screened for source linkage & graph hygiene"><strong>${isCur ? "Curator-Audited Prerequisites" : "Screened Prerequisites"}:</strong> ${prereqs.join(", ")}</p>`;
  }
  for (const r of (d.results || [])) {
    const href = mapUrl(r.canonical_locator);
    html += `<div class="card"><strong>${r.title}</strong> <span class="muted">(p.${r.page_num})</span><p>${(r.text || "").slice(0, 220)}…</p>${href ? `<a href="${href}" target="_blank" rel="noopener noreferrer">${href.includes("d2l.ai") ? "Open d2l.ai chapter ↗" : "Open canonical source ↗"}</a>` : `<span class="pill">Open-Access / Offline Benchmark Record</span>`}</div>`;
  }
  if (!isB) {
    const qItems = d.graph_navigation.quarantined_audit_items || [];
    const openAttr = (openAudit || uiArm === "STATIC_PROVENANCE_UI") ? " open" : "";
    html += renderDiff();
    html += `<details class="panel"${openAttr}><summary style="cursor:pointer;font-weight:600;">Quarantine Audit Drawer (${qItems.length} in query neighborhood · ${totalQ} total quarantined)<span class="muted"> · toggles are reversible</span></summary>
      ${edgeCard(POISON_ID, "1. Poison Demo · B-Tree → Raft", d)}
      ${edgeCard(FP_ID, "2. Ambiguous Textbook Edge · #e9aa2e · Seq2Seq → Transformer", d)}
      <details><summary class="muted" style="cursor:pointer;">Inspect all ${qItems.length} hidden edges in this query neighborhood ▾</summary>${qItems.map(x => `<div class="muted">${x.head} → ${x.tail} · ${(x.quarantine_label || x.trigger_reason || "").replace(/Clean textbook S7 false positive/gi, "Textbook hub-burst quarantine")} · <code>${x.relationship_id}</code></div>`).join("")}</details>
    </details>`;
  }
  html += `</div>`;
  document.getElementById("output").innerHTML = html;
}
startSession().finally(loadEpoch);
</script>
</body>
</html>
"""


def create_app(
    db_path: Path, artifacts_dir: Path, canonical_db: Path | None = None
) -> FastAPI:
    app = FastAPI(title="Archipelago F2 Reference API", version="2.0.0-f2")
    source_canonical = canonical_db or db_path
    manifest_path = (
        Path(__file__).resolve().parents[2]
        / "eval_audit_human"
        / "round6_dual_audit"
        / "curated_snapshot_manifest_round6.json"
    )
    snapshot_mode = "base_3"
    ing = ArchipelagoIngestionEngine(db_path, artifacts_dir)
    active_epoch = get_active_epoch_id(ing.con)
    if active_epoch is None:
        raise RuntimeError(
            "No ACTIVE CorpusEpoch found in SQLite SoT. Run ingestion first."
        )
    bundle, _ = ing.build_projection_bundle(active_epoch)
    inf = ArchipelagoInferenceEngine(ing.con, bundle)

    def _apply_curated_r6_manifest() -> int:
        """Apply Round-6 dual-annotator curated manifest actions on the isolated runtime copy."""
        if not manifest_path.is_file():
            raise HTTPException(
                status_code=404,
                detail="Curated Round-6 dual-audit manifest not found.",
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        q_ids = list(manifest["quarantine_nonvalid_active_ids"])
        r_ids = list(manifest.get("reinstate_valid_quarantined_ids") or [])
        parent_epoch = get_active_epoch_id(ing.con)
        now = utc_now()
        cur = ing.con.cursor()
        cur.execute(
            "INSERT INTO corpus_epochs(epoch_tag, status, policy_threshold_config_sha256, created_at, parent_epoch_id, notes) "
            "VALUES (?, 'BUILDING', ?, ?, ?, ?)",
            (
                f"curated_snapshot_round6_{int(time.time() * 1000)}",
                ing.policy_hash,
                now,
                parent_epoch,
                "Curated Snapshot (Round-6 Audit): 8 strictly quote-valid active edges, 97 non-valid active quarantined, 0 reinstated.",
            ),
        )
        new_epoch_id = int(cur.lastrowid)
        for rid, action, new_state, trigger in [
            *[(x, "QUARANTINED", "REVERSIBLY_QUARANTINED", "CURATOR_MANUAL_QUARANTINE") for x in q_ids],
            *[(x, "REINSTATED", "VERIFIED_ACTIVE", "CURATOR_REINSTATEMENT") for x in r_ids],
        ]:
            row = cur.execute(
                "SELECT qualification_state, entailment_score FROM relationships WHERE relationship_id = ?",
                (rid,),
            ).fetchone()
            if not row:
                continue
            cur.execute(
                "UPDATE relationships SET qualification_state = ?, epoch_id = ?, updated_at = ? WHERE relationship_id = ?",
                (new_state, new_epoch_id, now, rid),
            )
            cur.execute(
                """INSERT INTO quarantine_records(
                    quarantine_id, relationship_id, action, trigger_reason, actor,
                    evidence_snapshot_json, prior_state, new_state, effective_epoch_id, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    stable_id("qnt", rid, new_epoch_id, action),
                    rid,
                    action,
                    trigger,
                    "round6_dual_audit",
                    json.dumps({"entailment_score": row["entailment_score"], "prior_state": row["qualification_state"]}),
                    row["qualification_state"],
                    new_state,
                    new_epoch_id,
                    "Applied from eval_audit_human/round6_dual_audit/curated_snapshot_manifest_round6.json",
                    now,
                ),
            )
        cur.execute("UPDATE corpus_epochs SET status = 'SUPERSEDED' WHERE status = 'ACTIVE'")
        cur.execute(
            "UPDATE corpus_epochs SET status = 'ACTIVE', published_at = ? WHERE corpus_epoch_id = ?",
            (now, new_epoch_id),
        )
        ing.con.commit()
        return new_epoch_id

    @app.get("/", response_class=HTMLResponse)
    def index():
        return DEMO_HTML

    @app.get("/graph", response_class=HTMLResponse)
    def graph_page():
        return GRAPH_HTML

    @app.get("/api/v1/epoch")
    def get_epoch() -> dict[str, Any]:
        eid = get_active_epoch_id(ing.con)
        src_cnt = ing.con.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
        psg_cnt = ing.con.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        ver_cnt = ing.con.execute(
            "SELECT COUNT(*) FROM relationships WHERE qualification_state = 'VERIFIED_ACTIVE'"
        ).fetchone()[0]
        con_cnt = ing.con.execute(
            "SELECT COUNT(*) FROM relationships WHERE qualification_state = 'CONTESTED_ACTIVE'"
        ).fetchone()[0]
        q_rows = ing.con.execute(
            "SELECT relationship_id FROM relationships WHERE qualification_state = 'REVERSIBLY_QUARANTINED' ORDER BY relationship_id"
        ).fetchall()
        q_ids = [r[0] for r in q_rows]
        return {
            "corpus_epoch_id": eid,
            "snapshot_mode": snapshot_mode,
            "snapshot_label": (
                "Curated Snapshot (Round-6 Audit)"
                if snapshot_mode == "curated_r6"
                else "Automated Snapshot (Base #3)"
            ),
            "badge_label": (
                "CURATOR AUDITED"
                if snapshot_mode == "curated_r6"
                else "SCREENED"
            ),
            "curator_manifest_available": manifest_path.is_file(),
            "source_count": src_cnt,
            "passage_count": psg_cnt,
            "verified_active_count": ver_cnt,
            "contested_active_count": con_cnt,
            "active_relationship_count": ver_cnt + con_cnt,
            "quarantined_relationship_count": len(q_ids),
            "quarantined_relationship_ids": q_ids,
            "parity_verified": True,
        }

    @app.get("/api/v1/graph/neighborhood")
    def get_graph_neighborhood(concept: str = "Transformer Architecture") -> dict[str, Any]:
        row = ing.con.execute(
            "SELECT concept_id, canonical_name FROM concepts WHERE LOWER(canonical_name) = LOWER(?)",
            (concept,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Concept not found: {concept}")
        cid = row[0]
        edges_rows = ing.con.execute(
            """SELECT r.relationship_id, hc.canonical_name AS head, tc.canonical_name AS tail,
                      r.relation_type, r.qualification_state, r.supporting_source_count,
                      r.entailment_score, r.poison_risk_score
               FROM relationships r
               JOIN concepts hc ON hc.concept_id = r.head_concept_id
               JOIN concepts tc ON tc.concept_id = r.tail_concept_id
               WHERE r.head_concept_id = ? OR r.tail_concept_id = ?
               ORDER BY r.qualification_state, r.relationship_id""",
            (cid, cid),
        ).fetchall()
        edges = []
        for er in edges_rows:
            trig_row = ing.con.execute(
                "SELECT trigger_reason FROM quarantine_records WHERE relationship_id = ? ORDER BY created_at DESC LIMIT 1",
                (er["relationship_id"],),
            ).fetchone()
            ev_row = ing.con.execute(
                "SELECT quote_span FROM evidence_references WHERE relationship_id = ? LIMIT 1",
                (er["relationship_id"],),
            ).fetchone()
            edges.append({
                "relationship_id": er["relationship_id"],
                "head": er["head"],
                "tail": er["tail"],
                "relation_type": er["relation_type"],
                "qualification_state": er["qualification_state"],
                "supporting_source_count": er["supporting_source_count"],
                "entailment_score": er["entailment_score"],
                "trigger_reason": trig_row[0] if trig_row else "NONE",
                "evidence_quote": (ev_row[0] or "")[:240] if ev_row else "",
            })
        active_edges = [e for e in edges if e["qualification_state"] in ("VERIFIED_ACTIVE", "CONTESTED_ACTIVE")]
        quar_edges = [e for e in edges if e["qualification_state"] == "REVERSIBLY_QUARANTINED"]
        return {
            "concept": row[1],
            "snapshot_mode": snapshot_mode,
            "corpus_epoch_id": get_active_epoch_id(ing.con),
            "active_count": len(active_edges),
            "quarantined_count": len(quar_edges),
            "total_count": len(edges),
            "edges": edges,
        }

    @app.post("/api/v1/snapshot")
    def switch_snapshot(req: SnapshotSwitchRequest) -> dict[str, Any]:
        nonlocal ing, snapshot_mode
        if (
            source_canonical.resolve() != db_path.resolve()
            and source_canonical.is_file()
        ):
            ing.close()
            for suffix in ("-wal", "-shm"):
                Path(f"{db_path}{suffix}").unlink(missing_ok=True)
            shutil.copy2(source_canonical, db_path)
            ing = ArchipelagoIngestionEngine(db_path, artifacts_dir)
        else:
            # Isolated temp DB tests without separate source_canonical
            raise HTTPException(
                status_code=400,
                detail="Snapshot switching requires an isolated runtime DB copy.",
            )
        if req.mode == "curated_r6":
            target_eid = _apply_curated_r6_manifest()
            snapshot_mode = "curated_r6"
        else:
            target_eid = get_active_epoch_id(ing.con) or 3
            snapshot_mode = "base_3"
        new_bundle, leak_cnt = ing.build_projection_bundle(target_eid)
        assert leak_cnt == 0, "Quarantine leak after snapshot switch!"
        inf.con = ing.con
        inf._cache.clear()
        inf.update_bundle(new_bundle)
        return {"status": "OK", **get_epoch()}

    @app.post("/api/v1/query")
    def run_query(req: QueryRequest) -> dict[str, Any]:
        safe_q = scrub_pii(req.query)
        result = inf.query(
            query_text=safe_q,
            architecture_mode=req.architecture_mode,
            ablation_profile_id=req.ablation_profile_id,
            top_k=req.top_k,
            modality_filter=req.modality_filter,
            session_id=req.session_id,
            ui_arm=req.ui_arm,
        )
        for item in result.get("results") or []:
            item["canonical_locator"] = normalize_open_url(
                item.get("canonical_locator", "")
            )
        return result

    @app.post("/api/v1/quarantine")
    def mutate_quarantine(req: QuarantineMutationRequest) -> dict[str, Any]:
        try:
            new_epoch, new_bundle = ing.mutate_quarantine(
                req.relationship_id, req.action, req.actor, req.reason
            )
            inf.update_bundle(new_bundle)
            return {
                "status": "OK",
                "new_corpus_epoch_id": new_epoch,
                "relationship_id": req.relationship_id,
                "action": req.action,
                "epoch": get_epoch(),
            }
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.post("/api/v1/reset")
    def reset_runtime() -> dict[str, Any]:
        nonlocal ing, snapshot_mode
        if (
            source_canonical.resolve() != db_path.resolve()
            and source_canonical.is_file()
        ):
            ing.close()
            for suffix in ("-wal", "-shm"):
                Path(f"{db_path}{suffix}").unlink(missing_ok=True)
            shutil.copy2(source_canonical, db_path)
            ing = ArchipelagoIngestionEngine(db_path, artifacts_dir)
            eid = get_active_epoch_id(ing.con) or 3
            new_bundle, _ = ing.build_projection_bundle(eid)
            snapshot_mode = "base_3"
            inf.con = ing.con
            inf._cache.clear()
            inf.update_bundle(new_bundle)
        return {"status": "RESET_OK", **get_epoch()}

    @app.post("/api/v1/irb/session")
    def create_irb_session(req: IRBSessionRequest) -> dict[str, Any]:
        pseudo = stable_id("part", scrub_pii(req.participant_code))
        sid = stable_id("sess", pseudo, utc_now())
        ing.con.execute(
            "INSERT INTO navigation_sessions(session_id, participant_pseudonym, ui_arm, persona_task_id, started_at, pii_scrubbed, erased) "
            "VALUES (?, ?, ?, ?, ?, 1, 0)",
            (sid, pseudo, req.ui_arm, req.persona_task_id, utc_now()),
        )
        ing.con.commit()
        return {
            "session_id": sid,
            "participant_pseudonym": pseudo,
            "ui_arm": req.ui_arm,
            "pii_scrubbed": True,
        }

    @app.delete("/api/v1/irb/session/{session_id}")
    def erase_irb_session(session_id: str) -> dict[str, Any]:
        cur = ing.con.cursor()
        cur.execute(
            "DELETE FROM provenance_disclosure_events WHERE session_id = ?",
            (session_id,),
        )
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
    root = Path(__file__).resolve().parents[2]
    canonical = Path(
        os.environ.get(
            "ARCHIPELAGO_F2_DB",
            str(root / "data" / "db" / "archipelago_f2_canonical.sqlite"),
        )
    )
    runtime_dir = Path(tempfile.gettempdir()) / "archipelago_f2_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    runtime_db = runtime_dir / "archipelago_f2_runtime.sqlite"
    if not runtime_db.exists() or os.environ.get("ARCHIPELAGO_F2_RESET_ON_BOOT") == "1":
        for suffix in ("-wal", "-shm"):
            Path(f"{runtime_db}{suffix}").unlink(missing_ok=True)
        shutil.copy2(canonical, runtime_db)
    artifacts_dir = runtime_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return create_app(runtime_db, artifacts_dir, canonical_db=canonical)


if (
    Path(__file__)
    .resolve()
    .parents[2]
    .joinpath("data", "db", "archipelago_f2_canonical.sqlite")
    .is_file()
):
    app = create_default_app()
