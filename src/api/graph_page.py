"""F2 graph explorer page with Epoch #3/#4 toggle and zoomed 1-hop concept view."""

from __future__ import annotations

GRAPH_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Archipelago F2 Graph Inspector</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#0f172a;color:#f8fafc;font:14px Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
header{padding:12px 20px;background:#1e1b4b;border-bottom:1px solid #334155;display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px}
a{color:#67e8f9}
main{max-width:1180px;margin:auto;padding:16px}
.seg{display:inline-flex;background:#0f172a;border:1px solid #475569;border-radius:10px;padding:3px;gap:2px}
.seg button{background:transparent;color:#cbd5e1;border:0;padding:6px 11px;border-radius:7px;cursor:pointer;font-size:12px;font-weight:600}
.seg button.active{background:#6d28d9;color:#fff}
.legend{display:flex;gap:16px;flex-wrap:wrap;align-items:center;font-size:13px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:middle}
.layout{display:grid;grid-template-columns:minmax(0,2.2fr) minmax(260px,1fr);gap:14px;margin-top:12px}
.panel{background:#111c33;border:1px solid #334155;border-radius:12px;padding:14px}
.plot{width:100%;height:auto;display:block;background:radial-gradient(circle at center,#1e293b 0%,#0f172a 72%);border-radius:10px;border:1px solid #1e293b}
.node{cursor:pointer}
.node rect{transition:filter .15s}
.node:hover rect{filter:brightness(1.2)}
.node text{fill:#f8fafc;font-size:14px;font-weight:600;text-anchor:middle;dominant-baseline:middle;pointer-events:none}
.center-node text{font-size:15.5px;font-weight:700}
.edge-line{cursor:pointer;fill:none;stroke-linecap:round}
.active-line{stroke:#34d399;stroke-opacity:.82}
.contested-line{stroke:#f59e0b;stroke-opacity:.9}
.q-line{stroke:#fb7185;stroke-dasharray:6 5;stroke-opacity:.52}
.edge-badge{display:inline-block;padding:4px 10px;border-radius:999px;font-size:11.5px;font-weight:700;white-space:nowrap;flex-shrink:0}
.badge-e3{background:rgba(16,185,129,.18);color:#6ee7b7;border:1px solid #10b981}
.badge-e4{background:rgba(139,92,246,.22);color:#ddd6fe;border:1px solid #8b5cf6}
button.ctrl{background:#334155;color:#fff;border:1px solid #64748b;border-radius:7px;padding:6px 10px;cursor:pointer;font-size:12px;margin-right:6px;margin-top:6px}
.muted{color:#94a3b8;font-size:12.5px}
.toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin-bottom:10px}
@media(max-width:780px){.layout{grid-template-columns:1fr}}
</style></head><body>
<header>
  <div><a href="/">← Chat</a> · <strong>Archipelago F2 Graph Inspector</strong> · <span id="epochLabel">Loading…</span></div>
  <div class="seg" role="group" aria-label="Snapshot Mode">
    <button id="snapBase3" class="active" onclick="switchSnapshot('base_3')">Automated Snapshot (Base #3)</button>
    <button id="snapCurated" onclick="switchSnapshot('curated_r6')">Curated Snapshot (Round-6 Audit)</button>
  </div>
</header>
<main>
  <div class="panel toolbar">
    <div>
      <strong id="viewTitle">Transformer Architecture — 1-Hop Concept Graph</strong>
      <span id="viewBadge" class="edge-badge badge-e3" style="margin-left:8px">SCREENED</span>
      <div class="muted" id="hopSummary">Loading 1-hop neighborhood…</div>
    </div>
    <label class="muted"><input type="checkbox" id="showQuar" onchange="renderGraph()"> Show quarantined (red dashed)</label>
  </div>
  <div class="layout">
    <section class="panel" id="graphCard">
      <svg class="plot" id="plot" viewBox="0 0 800 540" role="img" aria-label="Transformer Architecture 1-hop concept neighborhood"></svg>
      <div class="legend" style="margin-top:10px;justify-content:center" aria-label="Graph legend">
        <span><span class="dot" style="background:#34d399"></span>Active (<b id="activeCount">—</b>)</span>
        <span><span class="dot" style="background:#f59e0b"></span>Contested (<b id="contestedCount">—</b>)</span>
        <span><span style="color:#fb7185;font-weight:700;margin-right:4px">╌</span>Quarantined (<b id="quarantinedCount">—</b>)</span>
        <span class="muted">1-hop: <b id="hopCount">—</b></span>
      </div>
    </section>
    <aside class="panel" id="inspector" aria-live="polite">
      <h2 style="margin-top:0;font-size:16px">F2 Evidence Inspector</h2>
      <p class="muted">Click any concept node or edge to inspect its relation type, source count, and quote — or toggle any edge reversibly.</p>
    </aside>
  </div>
</main>
<script>
const CX=400,CY=270,RX=305,RY=220;
const svg=document.getElementById('plot'),inspector=document.getElementById('inspector');
let currentConcept='Transformer Architecture',currentData=null,currentEpoch=null;

function el(tag,attrs={}){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,String(v));return n}
function shortLabel(s){
  const m={'Evidence Sufficiency and Abstention':'Evidence Sufficiency','Retrieval-Augmented Generation':'RAG','Recurrent Neural Networks':'RNNs','Probability and Statistics':'Probability & Stats','Knowledge Graph RAG':'KG-RAG','Cross-Encoder Reranking':'Cross-Encoder','Reciprocal Rank Fusion':'RRF','Sequence-to-Sequence':'Seq2Seq','Relational Data Model':'Relational Model','Transformer Architecture':'Transformer Architecture','Positional Encoding':'Positional Encoding','Attention Mechanism':'Attention Mechanism','State Space Models':'State Space Models'};
  return m[s]||s;
}
function showEdge(e){
  inspector.replaceChildren();
  const h=document.createElement('h2');h.style.marginTop='0';h.style.fontSize='15px';h.textContent=`${e.head} → ${e.tail}`;inspector.append(h);
  const p1=document.createElement('p');p1.className='muted';p1.textContent=`${e.relation_type} · ${e.qualification_state} · src=${e.supporting_source_count} · ${e.relationship_id}`;inspector.append(p1);
  if(e.trigger_reason&&e.trigger_reason!=='NONE'){const tr=document.createElement('p');tr.className='muted';tr.textContent=`Trigger: ${e.trigger_reason}`;inspector.append(tr)}
  const q=document.createElement('p');q.style.fontSize='13px';q.textContent=e.evidence_quote||'No verbatim quote available.';inspector.append(q);
  const btnR=document.createElement('button');btnR.className='ctrl';btnR.textContent='Reinstate';btnR.onclick=()=>mutateEdge(e.relationship_id,'REINSTATED');
  const btnQ=document.createElement('button');btnQ.className='ctrl';btnQ.textContent='Re-Quarantine';btnQ.onclick=()=>mutateEdge(e.relationship_id,'QUARANTINED');
  inspector.append(btnR,btnQ);
}
function showNode(name,edges){
  inspector.replaceChildren();
  const h=document.createElement('h2');h.style.marginTop='0';h.style.fontSize='16px';h.textContent=name;inspector.append(h);
  const rel=edges.filter(e=>e.head===name||e.tail===name);
  const p=document.createElement('p');p.className='muted';p.textContent=`${rel.length} edges shown touching ${name}`;inspector.append(p);
  for(const e of rel){
    const d=document.createElement('div');d.style.cssText='padding:6px 0;border-top:1px solid #334155;font-size:12.5px;cursor:pointer';
    d.textContent=`${e.head} --[${e.relation_type}]--> ${e.tail} (${e.qualification_state==='REVERSIBLY_QUARANTINED'?'QUAR':'ACTIVE'})`;
    d.onclick=()=>showEdge(e);
    inspector.append(d);
  }
}
async function mutateEdge(rid,action){
  const r=await fetch('/api/v1/quarantine',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({relationship_id:rid,action})});
  if(!r.ok)throw new Error('Toggle failed');
  await loadAll();
}
async function switchSnapshot(mode){
  const r=await fetch('/api/v1/snapshot',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode})});
  if(!r.ok)throw new Error('Snapshot switch failed');
  await loadAll();
}
function renderGraph(){
  if(!currentData)return;
  svg.replaceChildren();
  const showQ=document.getElementById('showQuar').checked;
  const visible=currentData.edges.filter(e=>showQ||e.qualification_state!=='REVERSIBLY_QUARANTINED');
  const neighbors=[...new Set(visible.flatMap(e=>[e.head,e.tail]).filter(n=>n&&n!==currentConcept))].sort();
  const pts=new Map([[currentConcept,{x:CX,y:CY}]]);
  neighbors.forEach((n,i)=>{
    const isSmall=neighbors.length<=6;
    const a=isSmall?((i/neighbors.length)*Math.PI*2-Math.PI/2):((i/Math.max(neighbors.length,1))*Math.PI*2-Math.PI/2);
    const rx=isSmall?285:RX;
    const ry=isSmall?195:RY;
    pts.set(n,{x:CX+Math.cos(a)*rx,y:CY+Math.sin(a)*ry});
  });
  // Group parallel edges between same pair for clean curved arcs
  const pairSeen=new Map();
  const pendingPills=[];
  for(const e of visible){
    const p1=pts.get(e.head),p2=pts.get(e.tail);
    if(!p1||!p2)continue;
    const key=[e.head,e.tail].sort().join('||');
    const idx=pairSeen.get(key)||0;
    pairSeen.set(key,idx+1);
    const isSmall=neighbors.length<=6;
    const [na, nb] = e.head < e.tail ? [p1, p2] : [p2, p1];
    const mx=(na.x+nb.x)/2,my=(na.y+nb.y)/2;
    const dx=nb.x-na.x,dy=nb.y-na.y,len=Math.hypot(dx,dy)||1;
    const step=isSmall?62:20;
    const isMulti=visible.filter(x=>[x.head,x.tail].sort().join('||')===key).length>1;
    const offset=isSmall?(isMulti?(idx===0?-step:step):0):(idx===0?0:(idx%2===1?1:-1)*Math.ceil(idx/2)*step);
    const cx=mx+(-dy/len)*offset,cy=my+(dx/len)*offset;
    const isQ=e.qualification_state==='REVERSIBLY_QUARANTINED';
    const isC=e.qualification_state==='CONTESTED_ACTIVE';
    const path=el('path',{d:`M ${p1.x} ${p1.y} Q ${cx} ${cy} ${p2.x} ${p2.y}`,class:`edge-line ${isQ?'q-line':(isC?'contested-line':'active-line')}`,'stroke-width':isQ?1.5:(isSmall?3.0:2.2)});
    const t=el('title');t.textContent=`${e.head} --[${e.relation_type}]--> ${e.tail} (${e.qualification_state})`;path.append(t);
    path.addEventListener('click',()=>showEdge(e));
    svg.append(path);
    if(isSmall && !isQ){
      const lx=0.25*p1.x+0.5*cx+0.25*p2.x,ly=0.25*p1.y+0.5*cy+0.25*p2.y;
      pendingPills.push({lx,ly,label:e.relation_type});
    }
  }
  for(const pl of pendingPills){
    const pw=Math.max(88,pl.label.length*7.2+18);
    svg.append(el('rect',{x:pl.lx-pw/2,y:pl.ly-11,width:pw,height:22,rx:11,fill:'#0f172a',stroke:'#34d399','stroke-width':1.2,'fill-opacity':0.96}));
    const lt=el('text',{x:pl.lx,y:pl.ly+1,fill:'#a7f3d0','font-size':'11.5','font-weight':'600','text-anchor':'middle','dominant-baseline':'middle'});
    lt.textContent=pl.label;
    svg.append(lt);
  }
  for(const [name,pt] of pts){
    const isCenter=name===currentConcept;
    const label=shortLabel(name);
    const padX=isCenter?18:13;
    const w=Math.max(isCenter?205:118,label.length*(isCenter?8.8:7.8)+padX*2);
    const h=isCenter?44:34;
    const g=el('g',{class:`node ${isCenter?'center-node':''}`,'aria-label':name});
    g.append(el('rect',{x:pt.x-w/2,y:pt.y-h/2,width:w,height:h,rx:9,fill:isCenter?'#4c1d95':'#1e3a5f',stroke:isCenter?'#c4b5fd':'#60a5fa','stroke-width':isCenter?2.6:1.8}));
    const tx=el('text',{x:pt.x,y:pt.y+1});tx.textContent=label;g.append(tx);
    g.addEventListener('click',()=>showNode(name,visible));
    svg.append(g);
  }
}
async function loadAll(){
  const [nbRes,epRes]=await Promise.all([
    fetch(`/api/v1/graph/neighborhood?concept=${encodeURIComponent(currentConcept)}`,{cache:'no-store'}),
    fetch('/api/v1/epoch',{cache:'no-store'})
  ]);
  currentData=await nbRes.json();
  currentEpoch=await epRes.json();
  const isCur=currentEpoch.snapshot_mode==='curated_r6';
  document.getElementById('snapBase3').classList.toggle('active',!isCur);
  document.getElementById('snapCurated').classList.toggle('active',isCur);
  const revLabel=isCur
    ? (currentEpoch.corpus_epoch_id>3?`Curated Snapshot (Round-6 Audit) · Session Rev #${currentEpoch.corpus_epoch_id}`:'Curated Snapshot (Round-6 Audit)')
    : (currentEpoch.corpus_epoch_id>3?`Session Rev #${currentEpoch.corpus_epoch_id}`:'Automated Snapshot (Base #3)');
  document.getElementById('epochLabel').textContent=`${revLabel} · ${currentEpoch.active_relationship_count} active · ${currentEpoch.quarantined_relationship_count} quar`;
  document.getElementById('activeCount').textContent=currentEpoch.active_relationship_count;
  document.getElementById('contestedCount').textContent=currentEpoch.contested_active_count;
  document.getElementById('quarantinedCount').textContent=currentEpoch.quarantined_relationship_count;
  document.getElementById('hopCount').textContent=`${currentData.active_count} active / ${currentData.quarantined_count} quar (${currentData.total_count} total)`;
  const badge=document.getElementById('viewBadge');
  badge.textContent=isCur?'CURATOR AUDITED':'SCREENED';
  badge.className=`edge-badge ${isCur?'badge-e4':'badge-e3'}`;
  document.getElementById('hopSummary').textContent=isCur
    ? `After (Curated Snapshot · Round-6 Audit): ${currentData.active_count} strictly quote-valid active edges · ${currentData.quarantined_count} reversibly quarantined`
    : `Before (Automated Snapshot · Base #3): ${currentData.active_count} active edges (noisy) · ${currentData.quarantined_count} quarantined`;
  renderGraph();
}
loadAll();
</script></body></html>"""
