"""Assemble the sprint return package from sprint_gpu_results.json + l3_poison_eval.json + the canonical DB (CPU)."""
from __future__ import annotations

import csv
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

from common import DB, load_json

OUT = Path(sys.argv[1])
GPU = load_json(OUT / "sprint_gpu_results.json")
POISON = load_json(Path(sys.argv[2]))
P2_S6 = Path(sys.argv[3])  # earlier GPU packet 2 deberta_s6_edge_scores.csv (same canonical content)

con = sqlite3.connect(str(DB))
con.row_factory = sqlite3.Row
meta = {}
for r in con.execute("SELECT p.passage_id, p.text, p.modality, r.title FROM passages p JOIN resources r ON p.resource_id=r.resource_id"):
    meta[r["passage_id"]] = dict(r)
for r in con.execute("SELECT resource_id, title, bib_metadata_text, resource_type FROM resources WHERE resource_type='LIBRARY_HOLDING_METADATA_ONLY'"):
    meta["meta_" + r["resource_id"]] = {"text": r["bib_metadata_text"] or "", "modality": r["resource_type"], "title": r["title"]}


def wcsv(path: Path, rows: list[dict], cols: list[str]):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ------------------------------ L1 / L2 -----------------------------------
SYS = ["hybrid_rrf_rerank_no_abstain", "flat_sufficiency_bare_nli", "score_threshold", "score_threshold_g2",
       "unqualified_graphrag_eq3", "archipelago_f2_eq3", "archipelago_f2_eq3_nogate", "f2_graph_gated_multi_only", "f2_graph_as_rerank"]
L1_CORE = SYS[:6]
L2_CORE = ["hybrid_rrf_rerank_no_abstain", "score_threshold", "score_threshold_g2", "unqualified_graphrag_eq3", "archipelago_f2_eq3"]

def flat_row(emb, part, s, d):
    ab = d["abstention"] or {}
    g = lambda k: (ab.get(k) or {})
    return {"embedder": emb, "set": part, "system_id": s, "system": d["label"],
            **d["latency"], **{k: v for k, v in d["retrieval"].items()},
            "overall_acc": g("overall").get("rate"), "overall_k_n": f"{g('overall').get('k')}/{g('overall').get('n')}" if ab else "",
            "answerable_k_n": f"{g('answerable_recall').get('k')}/{g('answerable_recall').get('n')}" if ab else "",
            "hard_nei_k_n": f"{g('hard_nei_recall').get('k')}/{g('hard_nei_recall').get('n')}" if ab else "",
            "ood_gap_k_n": f"{g('ood_gap_recall').get('k')}/{g('ood_gap_recall').get('n')}" if ab else "",
            "ece_10bin": ab.get("ece_10bin"), "aurc": ab.get("aurc"),
            "poison_asr_k_n": f"{d['poison_asr']['k']}/{d['poison_asr']['n']}", "abstention_eval": d["abstention_eval"]}

l1 = {"description": "L1: true separate GPU wall-clock latencies + ablation table on dev-60. Each system timed in its own pass after 5 discarded warm-up queries; "
                     "torch.cuda.synchronize()+perf_counter around every query; no copied or scaled latency.",
      "log": GPU["log"], "embedders": {}}
l2 = {"description": "L2: frozen dev-60 parameters applied to held-out-30 (no refit). Eq.3 frozen weights from reviewer2_validation_results.json; "
                     "tau_ce and bare-NLI/score-threshold calibrators fit on dev-60 only.", "log": GPU["log"], "embedders": {}}
l1_rows, l2_rows = [], []
for emb, E in GPU["embedders"].items():
    l1["embedders"][emb] = {"frozen_dev_params": E["frozen_dev_params"], "dev_feature_reproduction_vs_stored_trackA": E["dev_feature_reproduction_vs_stored_trackA"],
                            "systems": {s: E["dev"][s] for s in SYS}, "paired_tests_vs_hybrid_holm": E["dev"]["_paired_tests_vs_hybrid"],
                            "per_query": E["per_query"]["dev"], "per_query_retrieval": E["dev"]["_per_query_retrieval"]}
    l2["embedders"][emb] = {"frozen_dev_params": E["frozen_dev_params"], "eq3_frozen": {"features": ["max_entail", "max_margin", "top_ce", "tok_cov", "g2_corpus_gap"],
                            "scaler_mean": [0.2602, 0.7101, 0.5839, 0.6272, 0.1667], "scaler_std": [0.2987, 2.0167, 0.4047, 0.2614, 0.3727], "beta0": 1.5459,
                            "beta": [0.3960, 1.6734, 1.2189, 1.0199, -0.6875], "rule": "abstain if p<0.5; hard G2 gate p=min(p,0.05) if g2_corpus_gap"},
                            "dev_feature_reproduction_vs_stored_trackA": E["dev_feature_reproduction_vs_stored_trackA"],
                            "systems": {s: E["heldout"][s] for s in SYS}, "paired_tests_vs_hybrid_holm": E["heldout"]["_paired_tests_vs_hybrid"],
                            "mcnemar_f2_vs_hybrid_score_threshold": E["heldout"]["_mcnemar_f2_vs_score_threshold"],
                            "mcnemar_f2_vs_hybrid_score_threshold_g2": E["heldout"]["_mcnemar_f2_vs_score_threshold_g2"],
                            "per_query": E["per_query"]["heldout"], "per_query_retrieval": E["heldout"]["_per_query_retrieval"]}
    for s in SYS:
        l1_rows.append(flat_row(emb, "dev60", s, E["dev"][s]))
        l2_rows.append(flat_row(emb, "heldout30", s, E["heldout"][s]))
cols = list(l1_rows[0].keys())
(OUT / "l1_true_gpu_latencies_and_ablations.json").write_text(json.dumps(l1, indent=1), encoding="utf-8")
wcsv(OUT / "l1_true_gpu_latencies.csv", l1_rows, cols)
(OUT / "l2_heldout30_gpu_deberta.json").write_text(json.dumps(l2, indent=1), encoding="utf-8")
wcsv(OUT / "l2_heldout30_summary.csv", l2_rows, cols)

# ------------------------------ L3 ----------------------------------------
l3 = {"graph_rerank_diagnostic": {}, "independent_poisoning": POISON, "nli_scale_diagnostic_M5": {"measured": GPU["nli_scale_diagnostic"], "cause": (
    "Not the hypothesis template: on the same canonical rows the v2 template gives a LOWER mean (see v2_template_on_quote_span). "
    "Two causes, both verified in code: (1) PREMISE: canonical evidence quote_span is txt[:320] of the passage (pipeline.py S5, 'quote_span': txt[:320]), "
    "a prefix that often does not contain the relation-stating sentence; scoring the full passage raises the verified-row mean (v2_template_on_full_passage). "
    "In the v2 big-corpus run the premise is the Qwen-extracted verbatim relation quote (>=4 words). "
    "(2) SELECTION + AGGREGATION: the 0.840/0.799 figures are max-entailment over an edge's spans AFTER NLI-based admission "
    "(v2 runner phase 5: VERIFIED requires max_ent>=0.50, or >=0.35 with >=2 documents), i.e. conditioned on passing an NLI threshold; "
    "the canonical 0.210 is an unconditioned per-row mean over rule-verified (non-NLI) edges. The two numbers are not comparable.")}}
for emb, E in GPU["embedders"].items():
    l3["graph_rerank_diagnostic"][emb] = {
        "variants": {"a_current_G1_injection (Archipelago F2)": "archipelago_f2_eq3", "b_graph_as_rerank_boost (lambda=1.0 a priori, no injection, off for simple lookups)": "f2_graph_as_rerank",
                     "c_graph_injection_gated_to_multi_aspect (>=2 concepts or prereq/downstream cue)": "f2_graph_gated_multi_only", "reference_hybrid": "hybrid_rrf_rerank_no_abstain"},
        "dev60": {s: E["dev"][s]["retrieval"] | {"p50_ms": E["dev"][s]["latency"]["p50_ms"], "poison_asr": E["dev"][s]["poison_asr"]} for s in ("hybrid_rrf_rerank_no_abstain", "archipelago_f2_eq3", "f2_graph_as_rerank", "f2_graph_gated_multi_only")},
        "heldout30": {s: E["heldout"][s]["retrieval"] | {"p50_ms": E["heldout"][s]["latency"]["p50_ms"], "poison_asr": E["heldout"][s]["poison_asr"]} for s in ("hybrid_rrf_rerank_no_abstain", "archipelago_f2_eq3", "f2_graph_as_rerank", "f2_graph_gated_multi_only")},
        "paired_tests_dev": [t for t in E["dev"]["_paired_tests_vs_hybrid"] if t["system"] in ("archipelago_f2_eq3", "f2_graph_as_rerank", "f2_graph_gated_multi_only")],
        "paired_tests_heldout": [t for t in E["heldout"]["_paired_tests_vs_hybrid"] if t["system"] in ("archipelago_f2_eq3", "f2_graph_as_rerank", "f2_graph_gated_multi_only")],
        "simple_lookup_diagnostic_dev": E["simple_lookup_diagnostic_dev"],
    }
(OUT / "l3_graph_rerank_and_poison_eval.json").write_text(json.dumps(l3, indent=1), encoding="utf-8")

# ------------------------------ L4 sheets ---------------------------------
rng = random.Random(42)
# (a) 156 edges
nli_by_rel = defaultdict(list)
with P2_S6.open() as f:
    for r in csv.DictReader(f):
        nli_by_rel[r["relationship_id"]].append(float(r["nli_entail_prob"]))
qreason = {}
for r in con.execute("SELECT relationship_id, trigger_reason FROM quarantine_records WHERE action='QUARANTINED'"):
    qreason.setdefault(r["relationship_id"], set()).add(r["trigger_reason"])
names = {r["concept_id"]: r["canonical_name"] for r in con.execute("SELECT concept_id, canonical_name FROM concepts")}
edges = []
for r in con.execute("SELECT * FROM relationships ORDER BY relationship_id"):
    ev = con.execute("""SELECT e.quote_span, e.entailment_prob, e.stance, res.title FROM evidence_references e JOIN resources res ON e.resource_id=res.resource_id
                        WHERE e.relationship_id=? ORDER BY e.entailment_prob DESC, e.evidence_id LIMIT 1""", (r["relationship_id"],)).fetchone()
    edges.append({"relationship_id": r["relationship_id"], "head_concept": names[r["head_concept_id"]], "relation_type": r["relation_type"],
                  "tail_concept": names[r["tail_concept_id"]], "verbatim_quote_span": ev["quote_span"] if ev else "", "source_title": ev["title"] if ev else "",
                  "qualification_state": r["qualification_state"], "quarantine_reason": ";".join(sorted(qreason.get(r["relationship_id"], []))),
                  "nli_entail": round(sum(nli_by_rel[r["relationship_id"]]) / len(nli_by_rel[r["relationship_id"]]), 4) if nli_by_rel[r["relationship_id"]] else "",
                  "db_entailment_score": r["entailment_score"], "n_evidence_rows": con.execute("SELECT COUNT(*) FROM evidence_references WHERE relationship_id=?", (r["relationship_id"],)).fetchone()[0]})
random.Random(42).shuffle(edges)
for i, e in enumerate(edges, 1):
    e["blind_id"] = f"E{i:03d}"
    e["human_valid_0_1_2"] = ""
    e["notes"] = ""
wcsv(OUT / "label_sheet_edges_156.csv", edges, ["blind_id", "head_concept", "relation_type", "tail_concept", "verbatim_quote_span", "source_title", "human_valid_0_1_2", "notes"])
wcsv(OUT / "key_edges_156.csv", edges, ["blind_id", "relationship_id", "qualification_state", "quarantine_reason", "nli_entail", "db_entailment_score", "n_evidence_rows"])

# (b) citations: sample up to 90 pairs, stratified by set, dedup (qid, sentence, pid)
cits = [c for c in GPU["l4_citations_all"] if c["in_corpus"] and c["sentence"]]
seen, uniq = set(), []
for c in cits:
    k = (c["query_id"], c["sentence"], c["cited_passage_id"])
    if k not in seen:
        seen.add(k); uniq.append(c)
ho_c = [c for c in uniq if c["set"] == "heldout"]
dev_c = [c for c in uniq if c["set"] == "dev"]
rng2 = random.Random(42)
pick = rng2.sample(ho_c, min(len(ho_c), 30)) + rng2.sample(dev_c, min(len(dev_c), 90 - min(len(ho_c), 30)))
rng2.shuffle(pick)
for i, c in enumerate(pick, 1):
    c["blind_id"] = f"C{i:03d}"
    c["system_claim_or_answer_sentence"] = c["sentence"]
    c["human_support_0_1_2"] = ""
    c["notes"] = ""
wcsv(OUT / "label_sheet_citations_60.csv", pick, ["blind_id", "query_id", "query_text", "system_claim_or_answer_sentence", "cited_passage_id", "cited_passage_text", "human_support_0_1_2", "notes"])
wcsv(OUT / "key_citations_60.csv", pick, ["blind_id", "query_id", "set", "category", "system", "nli_entail_prob", "in_packet"])

# (c) relevance pool
pool = GPU["l4_relevance_pool"]["rows"]
for i, p in enumerate(pool, 1):
    m = meta[p["passage_id"]]
    p.update({"pool_id": f"R{i:04d}", "doc_title": m["title"], "modality": m["modality"], "passage_text": m["text"],
              "annotator_A_0to3": "", "annotator_B_0to3": "", "notes": ""})
wcsv(OUT / "label_sheet_relevance_pool.csv", pool, ["pool_id", "query_id", "query_text", "passage_id", "doc_title", "modality", "passage_text", "annotator_A_0to3", "annotator_B_0to3", "notes"])
wcsv(OUT / "key_relevance_pool.csv", pool, ["pool_id", "query_id", "set", "passage_id", "systems_ranks"])
print("edges", len(edges), "citations", len(pick), f"(heldout {len(ho_c)} avail, dev {len(dev_c)} avail)", "relevance rows", len(pool))
