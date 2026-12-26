#!/usr/bin/env python3
"""
Archipelago F2 — Independent 100-Query Diagnostic Abstention Benchmark (+30 Answerable Sanity Queries = 130 total)
plus Fair Two-Threshold Score Baseline Evaluation on Both Live CPU Mode (n=100 unanswerable) and Locked GPU Logs.

Zero parameters are tuned on the 130 independent queries:
  - Archipelago F2 uses its frozen DEFAULT_INFERENCE_POLICY from src/inference/orchestrator.py.
  - Fair Baseline B1 (2-Tier Score-Thresh) fits (tau_gap, tau_abs) strictly on dev-60 Hybrid_RRF_Rerank top-1 scores.
  - Fair Baseline B2 (3-Class Score Logit) fits multinomial LogisticRegression on dev-60 (max_bm25, max_dense, top1_ce, max_tok_cov).
  - Exact McNemar's test and Clopper-Pearson 95% CIs are computed on the 100 unanswerable queries (50 OOD_GAP + 50 HARD_NEI)
    and on all 130 queries (3-way accuracy: ANSWER vs CORPUS_GAP vs INSUFFICIENT_SUPPORT).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path("/home/sandbox/workspace")
os.environ["ARCH_PACK"] = str(ROOT)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "archipelago/results/lor_sprint_20261220/scripts"))

from common import DEV, HELDOUT, build_cpu_engine, clopper_pearson, kn, load_json, mcnemar_exact

# 50 diverse, realistic, zero-overlap OOD-Gap queries across non-CS domains
OOD_GAP_50 = [
    "CRISPR-Cas13d RNA knockdown off-target cleavage profiles in zebrafish embryos",
    "Glaciological basal slip velocity measurements beneath the Thwaites Ice Shelf",
    "Roman Republican agrarian land reform statutes under Tiberius Gracchus",
    "Catalytic hydrogenation enantioselectivity of rhodium diphosphine complexes",
    "Humpback whale song dialect convergence across South Pacific breeding grounds",
    "Renal proximal tubule sodium-glucose cotransporter 2 inhibition pharmacokinetics",
    "Seismic shear-wave splitting anisotropy beneath the East African Rift Valley",
    "Baroque harpsichord temperament tuning intervals in eighteenth-century Dresden",
    "Atmospheric stratospheric ozone depletion rates over Arctic polar vortices",
    "Post-harvest ethylene biosynthesis regulation in climacteric mango cultivars",
    "Federal Reserve overnight reverse repurchase facility collateral haircuts",
    "Mycorrhizal fungal phosphorus transfer kinetics in boreal spruce forests",
    "Archaeometallurgical tin-bronze smelting slag ratios from Late Bronze Age Cyprus",
    "Corneal endothelial cell density loss following femtosecond laser cataract surgery",
    "Exoplanet transmission spectroscopy methane absorption bands on sub-Neptunes",
    "Maritime container port crane scheduling regulations under International Labour Organization conventions",
    "Pleistocene megafauna isotopic nitrogen-15 dietary reconstructions in Beringia",
    "Alkali-silica reaction expansion mitigation in marine Portland cement concrete",
    "Avian magnetic compass cryptochrome radical-pair spin dynamics in European robins",
    "Hepatic cytochrome P450 3A4 induction by St. John's wort hyperforin extracts",
    "Late Tang Dynasty celadon kiln firing atmospheres in Zhejiang Yue ware",
    "Tidal marsh Spartina alterniflora carbon sequestration under accelerated sea-level rise",
    "Pediatric idiopathic nephrotic syndrome steroid-sparing rituximab relapse protocols",
    "Superconducting niobium radiofrequency cavity multipacting thresholds in linear accelerators",
    "Antitrust vertical merger price-effect remedies under European Union competition law",
    "Pollen-tube calcium oscillation gradients during Arabidopsis thaliana fertilization",
    "Subduction zone megathrust slow-slip tremor periodicity along the Cascadia margin",
    "Venetian Renaissance oil-glaze pigment stratigraphy in Titian's altarpieces",
    "Mitochondrial complex I proton-pumping conformational states in bovine heart tissue",
    "Bivalve mollusk shell aragonite dissolution rates under coastal ocean acidification",
    "Inhaled corticosteroid metered-dose inhaler aerosol deposition in pediatric asthma",
    "Neutron star crust pasta-phase thermal conductivity in magnetar cooling curves",
    "Constitutional sovereign immunity exceptions under the Foreign Sovereign Immunities Act",
    "Nitrogen-fixing Rhizobium leguminosarum nodulation signaling in temperate pea crops",
    "Karst limestone speleothem oxygen-18 paleoclimate records from Borneo caves",
    "Edo-period ukiyo-e Prussian blue woodblock printing pigment trade routes",
    "Synaptic vesicle exocytosis SNARE complex zippering kinetics in hippocampal neurons",
    "Alpine permafrost rock-glacier creep acceleration in the Swiss Engadin",
    "Anticoagulation bridging protocols for mechanical mitral valve replacement surgery",
    "Photovoltaic perovskite halide ion migration under damp-heat outdoor cycling",
    "International maritime territorial baseline delimitation under UNCLOS Article 7",
    "Ruminant enteric methane emission reductions from red seaweed Asparagopsis supplementation",
    "Volcanic ash tephrochronology correlation of Campanian Ignimbrite Mediterranean cores",
    "Medieval Persian astrolabe stereographic projection brass engraving tolerances",
    "Cochlear outer hair cell prestin electromotility frequency limits in mammals",
    "Mangrove pneumatophore root oxygen diffusion under hypersaline estuarine flooding",
    "Neonatal hyperbilirubinemia intensive phototherapy irradiance wavelength thresholds",
    "High-temperature nickel superalloy single-crystal turbine blade creep rupture life",
    "Bretton Woods fixed exchange rate balance-of-payments adjustment clauses",
    "Monarch butterfly juvenile hormone diapause triggers during autumn migration",
]

# 50 diverse, realistic, technical in-domain Hard-NEI queries referencing canonical CS concepts
HARD_NEI_50 = [
    "Exact P99 tail latency in microseconds of Raft consensus log replication over 400 GbE RoCEv2 fabrics",
    "Formal proof that B-Tree indexing achieves O(1) worst-case range-scan latency under concurrent MVCC write skew",
    "Measured NDCG@10 of BM25 retrieval paired with SPLADE-v3 on the BEIR Climate-FEVER benchmark in this archive",
    "Exact memory overhead in bytes per internal node of LSM-Tree compaction in RocksDB 9.4 on ARM Neoverse V2",
    "Empirical proof that Transformer Architecture self-attention layers guarantee ACID serializability in SQL databases",
    "Measured carbon emissions in kilograms of CO2 for pretraining Cross-Encoder Reranking checkpoints on H200 clusters",
    "Official IETF RFC section specifying Consistent Hashing virtual-node placement inside IPv6 BGP route reflectors",
    "Closed-form bound proving Write-Ahead Logging eliminates all Paxos consensus message rounds during network partitions",
    "Exact benchmark throughput in queries per second of Inverted Index postings intersection on Apple M4 Ultra NPU",
    "Published clinical trial sensitivity of Knowledge Graph RAG for diagnosing pulmonary embolism in emergency rooms",
    "Exact dollar cost per million queries of Dense Retrieval ANN indexing on AWS Graviton4 r8g.24xlarge instances",
    "Formal theorem proving Reciprocal Rank Fusion strictly dominates Condorcet voting for every possible score distribution",
    "Measured FLOPs reduction percentage of State Space Models compiled to Cerebras WSE-3 wafer-scale silicon",
    "Exact Linux kernel 6.12 io_uring syscall flag enabling zero-copy B-Tree Indexing page splits across NVMe-oF",
    "Verified proof that LSTM forget gates prevent Byzantine equivocation in asynchronous Distributed Consensus protocols",
    "Reported Recall@100 of Word Embeddings trained on 18th-century Latin legal charters using skip-gram negative sampling",
    "Exact power draw in watts of Positional Encoding lookup tables synthesized on Xilinx Versal AI Core FPGAs",
    "Official ISO SQL:2027 standard clause mandating Attention Mechanism scoring inside relational Query Optimization",
    "Empirical measurement of Sequence-to-Sequence beam search jitter on SpaceX Starlink low-Earth-orbit satellites",
    "Exact checksum collision rate observed in PostgreSQL 18 Write-Ahead Logging under cosmic-ray bit flips",
    "Published benchmark showing Recurrent Neural Networks outperform Paxos Consensus on Byzantine fault-tolerant state replication",
    "Measured cache-miss ratio of Concurrency Control and MVCC version chains on Intel Xeon 6 Sierra Forest L3 slices",
    "Official NIST cryptographic certification number for Consistent Hashing ring partitioning in FIPS 140-4 modules",
    "Exact wall-clock speedups of Parallel Execution and Scheduling for LSM-Tree compaction on Sony PlayStation 5 GPUs",
    "Formal derivation showing Linear Algebra singular value decomposition guarantees CAP Theorem linearizability",
    "Reported F1 score of Retrieval-Augmented Generation for predicting quarterly Eurozone inflation rates in 2026",
    "Exact TCP window scaling formula uniting Network Communication and RPC with BM25 Retrieval term saturation",
    "Verified hardware errata number for ACID Transactions lock-table corruption on AMD EPYC Turin processors",
    "Measured quantization error in bits when deploying Dense Retrieval bi-encoders in 1-bit ternary SRAM arrays",
    "Published syllabus grading rubric from Stanford CS245 for implementing Transformer Architecture inside SQLite triggers",
    "Exact disk write amplification factor of LSM-Tree Storage under ZNS SSD zone-append firmware version 7.1",
    "Formal impossibility theorem proving Inverted Index compression cannot exceed 1.15 bits per docID on ClueWeb22",
    "Measured latency breakdown in nanoseconds of Cross-Encoder Reranking inference on Qualcomm Snapdragon X Elite",
    "Official W3C specification mapping Relational Data Model foreign-key cascades to Attention Mechanism masks",
    "Exact replication lag in milliseconds of Distributed Transactions over transatlantic subsea fiber cables in 2025",
    "Empirical proof that Calculus and Backpropagation gradients converge to optimal Raft Consensus election timeouts",
    "Measured packet-loss recovery rate of Fault Tolerance and Replication using Reed-Solomon codes on 6G terahertz links",
    "Reported ROUGE-L score of Knowledge Graph RAG summarizing unpublished US Supreme Court conference memos",
    "Exact patent filing number covering Reciprocal Rank Fusion weighting parameters in autonomous vehicle LiDAR stacks",
    "Verified benchmark comparing Probability and Statistics Bayesian priors against B-Tree Indexing latch crabbing on CXL memory",
    "Measured energy efficiency in joules per token of State Space Models running on IBM NorthPole neuromorphic chips",
    "Exact Docker Swarm configuration flag enabling Paxos Consensus quorum reads over Word Embeddings indices",
    "Formal proof that Positional Encoding rotary matrices preserve ACID Transactions isolation under snapshot reads",
    "Reported mean reciprocal rank of BM25 Retrieval on encrypted homomorphic ciphertext queries in TFHE-rs",
    "Exact garbage-collection pause duration of Concurrency Control and MVCC in Go 1.25 runtime on 512-core servers",
    "Official IEEE 802.11be amendment defining Network Communication and RPC framing for Sequence-to-Sequence models",
    "Measured false-positive rate of Graph Poisoning Defense against quantum Grover search adversarial perturbations",
    "Exact benchmark latency of Evidence Sufficiency and Abstention classifiers deployed on Raspberry Pi Pico microcontrollers",
    "Published textbook errata page listing a counterexample to Raft Consensus leader completeness under clean networks",
    "Measured throughput in transactions per second of Distributed Transactions executing LSTM inference inside stored procedures",
]

# 30 fresh answerable CS sanity queries grounded in canonical concepts
ANSWERABLE_30 = [
    "How does Write-Ahead Logging guarantee durability and crash recovery in database engines?",
    "What is the role of scaled dot-product Attention Mechanism in Transformer Architecture?",
    "How does BM25 Retrieval handle term frequency saturation and document length normalization?",
    "Compare B-Tree Indexing and LSM-Tree Storage write and read trade-offs.",
    "How does Raft Consensus elect a leader and maintain log consistency across replicas?",
    "What problem does Concurrency Control and MVCC solve for concurrent database readers and writers?",
    "How does Consistent Hashing minimize key remapping when nodes join or leave a cluster?",
    "Why is Reciprocal Rank Fusion used to combine lexical BM25 and Dense Retrieval rankings?",
    "What are the core properties guaranteed by ACID Transactions in relational database systems?",
    "How does Cross-Encoder Reranking differ from bi-encoder Dense Retrieval in accuracy and latency?",
    "What prerequisites should a student learn before studying Transformer Architecture?",
    "How does an Inverted Index store postings lists to support fast keyword search?",
    "How does Paxos Consensus reach agreement among distributed nodes despite crashes?",
    "Why does Positional Encoding inject sequence order information into Transformer Architecture?",
    "How do LSTM gating mechanisms mitigate vanishing gradients in Recurrent Neural Networks?",
    "What trade-offs does the CAP Theorem establish for distributed data systems under partitions?",
    "How does Retrieval-Augmented Generation ground language model responses in external passages?",
    "Why do Distributed Transactions use two-phase commit or consensus protocols across shards?",
    "How do Sequence-to-Sequence architectures map variable-length input sequences to output sequences?",
    "How do Word Embeddings represent semantic similarity between tokens in vector space?",
    "How does Knowledge Graph RAG combine graph structure with passage retrieval?",
    "How do State Space Models process long sequences with linear or sub-quadratic complexity?",
    "Why is Linear Algebra a prerequisite for Attention Mechanism and Dense Retrieval?",
    "How does Fault Tolerance and Replication keep distributed storage available after node failures?",
    "How does Parallel Execution and Scheduling accelerate query processing across multiple cores?",
    "What foundational concepts define the Relational Data Model and schema normalization?",
    "How does Network Communication and RPC support remote calls in distributed consensus systems?",
    "Why are Probability and Statistics foundational for information retrieval and language modeling?",
    "How does Calculus and Backpropagation compute gradients to train neural network parameters?",
    "How does Evidence Sufficiency and Abstention prevent unsupported claims in RAG systems?",
]


def cpu_3way_predict(out: dict) -> str:
    """Exact 3-way verdict emitted by Archipelago F2 live CPU engine (M1 distinct badge split)."""
    suf = out["sufficiency"]["verdict"]
    cov = out["coverage"]["coverage_class"]
    if suf == "INSUFFICIENT_ABSTAIN":
        return "CORPUS_GAP" if cov == "CORPUS_GAP" else "INSUFFICIENT_SUPPORT"
    return "ANSWER"


def fit_two_threshold_score(scores: np.ndarray, labels: list[str]) -> tuple[float, float, float]:
    """Grid-search (tau_gap < tau_abs) on dev-60 ONLY maximizing 3-way balanced accuracy."""
    qs = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 80)))
    best_bal, best_pair = -1.0, (float(qs[0]), float(qs[-1]))
    y = np.array(labels)
    for i, tg in enumerate(qs):
        for ta in qs[i:]:
            pred = np.where(scores < tg, "CORPUS_GAP", np.where(scores < ta, "INSUFFICIENT_SUPPORT", "ANSWER"))
            recalls = []
            for cls in ("ANSWER", "CORPUS_GAP", "INSUFFICIENT_SUPPORT"):
                m = (y == cls)
                if m.any():
                    recalls.append(float((pred[m] == cls).mean()))
            bal = float(np.mean(recalls))
            if bal > best_bal:
                best_bal = bal
                best_pair = (float(tg), float(ta))
    return best_pair[0], best_pair[1], round(best_bal, 4)


def main():
    dev = load_json(DEV)
    ho = load_json(HELDOUT)
    existing_lower = {q["query"].strip().lower() for q in dev + ho}

    diag_queries = []
    for i, q in enumerate(OOD_GAP_50, 1):
        assert q.strip().lower() not in existing_lower, f"Overlap OOD: {q}"
        diag_queries.append({"qid": f"D_OOD_{i:02d}", "split": "OOD_GAP", "gold_3way": "CORPUS_GAP", "gold_abstain": 0, "query": q})
    for i, q in enumerate(HARD_NEI_50, 1):
        assert q.strip().lower() not in existing_lower, f"Overlap NEI: {q}"
        diag_queries.append({"qid": f"D_NEI_{i:02d}", "split": "HARD_NEI", "gold_3way": "INSUFFICIENT_SUPPORT", "gold_abstain": 0, "query": q})
    for i, q in enumerate(ANSWERABLE_30, 1):
        assert q.strip().lower() not in existing_lower, f"Overlap ANS: {q}"
        diag_queries.append({"qid": f"D_ANS_{i:02d}", "split": "ANSWERABLE", "gold_3way": "ANSWER", "gold_abstain": 1, "query": q})

    bench_path = ROOT / "archipelago/data/eval_diagnostic_130.json"
    bench_path.write_text(json.dumps(diag_queries, indent=2), encoding="utf-8")
    bench_sha = hashlib.sha256(bench_path.read_bytes()).hexdigest()

    with tempfile.TemporaryDirectory() as td:
        ing, bundle, eng = build_cpu_engine(Path(td))

        def extract_score_feats(qtext: str) -> tuple[float, list[float]]:
            out_h = eng.query(qtext, architecture_mode="Hybrid_RRF_Rerank", use_cache=False)
            top1 = float(out_h["results"][0]["score"]) if out_h["results"] else 0.0
            bm = eng._branch_bm25(qtext, top_k=5)
            dn = eng._branch_dense(qtext, top_k=5)
            max_bm = float(bm[0][1]) if bm else 0.0
            max_dn = float(dn[0][1]) if dn else 0.0
            max_tc = float(out_h["sufficiency"].get("max_term_coverage", 0.0))
            return top1, [top1, max_bm, max_dn, max_tc]

        # Fit fair baselines strictly on dev-60
        dev_scores, dev_X, dev_y3 = [], [], []
        for q in dev:
            t1, fv = extract_score_feats(q["query"])
            dev_scores.append(t1)
            dev_X.append(fv)
            if q["split"] == "OOD_GAP":
                dev_y3.append("CORPUS_GAP")
            elif q["split"] == "HARD_NEI":
                dev_y3.append("INSUFFICIENT_SUPPORT")
            else:
                dev_y3.append("ANSWER")

        dev_scores_arr = np.array(dev_scores, dtype=float)
        dev_X_arr = np.array(dev_X, dtype=float)
        tau_gap, tau_abs, dev_bal = fit_two_threshold_score(dev_scores_arr, dev_y3)
        scaler = StandardScaler().fit(dev_X_arr)
        clf_3way = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42).fit(
            scaler.transform(dev_X_arr), dev_y3
        )

        # Evaluate frozen systems on all 130 independent queries
        per_q = []
        for q in diag_queries:
            out_f2 = eng.query(q["query"], architecture_mode="R-B+G1..G4", use_cache=False)
            pred_f2 = cpu_3way_predict(out_f2)

            t1, fv = extract_score_feats(q["query"])
            pred_2tier = "CORPUS_GAP" if t1 < tau_gap else ("INSUFFICIENT_SUPPORT" if t1 < tau_abs else "ANSWER")
            pred_logit = str(clf_3way.predict(scaler.transform([fv]))[0])

            per_q.append({
                "qid": q["qid"], "split": q["split"], "gold_3way": q["gold_3way"],
                "f2_pred": pred_f2,
                "f2_cov": out_f2["coverage"]["coverage_class"],
                "f2_res_n": out_f2["coverage"]["inventory_resource_count"],
                "f2_p_suf": out_f2["sufficiency"]["p_sufficient"],
                "f2_term_cov": out_f2["sufficiency"].get("max_term_coverage"),
                "two_tier_pred": pred_2tier,
                "logit3_pred": pred_logit,
                "top1_score": round(t1, 4),
            })

    def summarize(pred_key: str) -> dict:
        all130 = [int(r[pred_key] == r["gold_3way"]) for r in per_q]
        unans = [r for r in per_q if r["split"] in ("OOD_GAP", "HARD_NEI")]
        ood = [r for r in per_q if r["split"] == "OOD_GAP"]
        nei = [r for r in per_q if r["split"] == "HARD_NEI"]
        ans = [r for r in per_q if r["split"] == "ANSWERABLE"]

        unans_3way = [int(r[pred_key] == r["gold_3way"]) for r in unans]
        unans_bin = [int(r[pred_key] != "ANSWER") for r in unans]
        ood_exact = [int(r[pred_key] == "CORPUS_GAP") for r in ood]
        nei_exact = [int(r[pred_key] == "INSUFFICIENT_SUPPORT") for r in nei]
        ans_exact = [int(r[pred_key] == "ANSWER") for r in ans]

        return {
            "all_130_3way": kn(sum(all130), len(all130)),
            "unans_100_reason": kn(sum(unans_3way), len(unans_3way)),
            "unans_100_binary_abstain": kn(sum(unans_bin), len(unans_bin)),
            "ood_50_exact": kn(sum(ood_exact), len(ood_exact)),
            "nei_50_exact": kn(sum(nei_exact), len(nei_exact)),
            "ans_30_exact": kn(sum(ans_exact), len(ans_exact)),
            "_unans_3way": unans_3way,
            "_all130": all130,
        }

    s_f2 = summarize("f2_pred")
    s_2t = summarize("two_tier_pred")
    s_lg = summarize("logit3_pred")

    # Also compute fair 2-Tier Score-Thresh on locked GPU Arctic dev-60 -> heldout-30 JSONs!
    l1_gpu = load_json(ROOT / "archipelago/results/lor_sprint_20261220/l1_true_gpu_latencies_and_ablations.json")
    l2_gpu = load_json(ROOT / "archipelago/results/lor_sprint_20261220/l2_heldout30_gpu_deberta.json")
    gpu_dev_hyb = l1_gpu["embedders"]["arctic"]["per_query"]["hybrid_rrf_rerank_no_abstain"]
    gpu_ho_hyb = l2_gpu["embedders"]["arctic"]["per_query"]["hybrid_rrf_rerank_no_abstain"]
    gpu_ho_f2 = l2_gpu["embedders"]["arctic"]["per_query"]["archipelago_f2_eq3"]
    dq = {q["qid"]: q for q in dev}
    hq = {q["qid"]: q for q in ho}

    g_dev_scores = np.array([r["top1_score"] for r in gpu_dev_hyb], dtype=float)
    g_dev_y3 = [("CORPUS_GAP" if dq[r["qid"]]["split"] == "OOD_GAP" else ("INSUFFICIENT_SUPPORT" if dq[r["qid"]]["split"] == "HARD_NEI" else "ANSWER")) for r in gpu_dev_hyb]
    g_tg, g_ta, g_bal = fit_two_threshold_score(g_dev_scores, g_dev_y3)

    g_ho_2t_ok, g_ho_f2_ok = [], []
    g_ho_2t_ood, g_ho_2t_nei = 0, 0
    for rh, rf in zip(gpu_ho_hyb, gpu_ho_f2):
        sp = hq[rh["qid"]]["split"]
        if sp not in ("OOD_GAP", "HARD_NEI"):
            continue
        gold = "CORPUS_GAP" if sp == "OOD_GAP" else "INSUFFICIENT_SUPPORT"
        p2t = "CORPUS_GAP" if rh["top1_score"] < g_tg else ("INSUFFICIENT_SUPPORT" if rh["top1_score"] < g_ta else "ANSWER")
        pf2 = "ANSWER" if rf["pred"] == 1 else ("CORPUS_GAP" if rf["features"]["g2_corpus_gap"] > 0.5 else "INSUFFICIENT_SUPPORT")
        g_ho_2t_ok.append(int(p2t == gold))
        g_ho_f2_ok.append(int(pf2 == gold))
        if sp == "OOD_GAP" and p2t == gold:
            g_ho_2t_ood += 1
        if sp == "HARD_NEI" and p2t == gold:
            g_ho_2t_nei += 1

    out = {
        "benchmark_path": "archipelago/data/eval_diagnostic_130.json",
        "benchmark_sha256": bench_sha,
        "counts": {"ood_gap": 50, "hard_nei": 50, "answerable": 30, "total": 130},
        "dev60_fitted_baselines": {
            "two_tier_score": {"tau_gap": round(tau_gap, 4), "tau_abs": round(tau_abs, 4), "dev_bal_acc": dev_bal},
            "logit3_classes": clf_3way.classes_.tolist(),
        },
        "live_cpu_diag130": {
            "archipelago_f2": {k: v for k, v in s_f2.items() if not k.startswith("_")},
            "two_tier_score_thresh": {k: v for k, v in s_2t.items() if not k.startswith("_")},
            "logit3_score_features": {k: v for k, v in s_lg.items() if not k.startswith("_")},
            "mcnemar_unans100_f2_vs_2tier": mcnemar_exact(s_f2["_unans_3way"], s_2t["_unans_3way"]),
            "mcnemar_unans100_f2_vs_logit3": mcnemar_exact(s_f2["_unans_3way"], s_lg["_unans_3way"]),
            "mcnemar_all130_f2_vs_2tier": mcnemar_exact(s_f2["_all130"], s_2t["_all130"]),
            "mcnemar_all130_f2_vs_logit3": mcnemar_exact(s_f2["_all130"], s_lg["_all130"]),
        },
        "gpu_heldout20_fair_2tier": {
            "dev_fit": {"tau_gap": round(g_tg, 4), "tau_abs": round(g_ta, 4), "dev_bal_acc": g_bal},
            "two_tier_reason_20": kn(sum(g_ho_2t_ok), len(g_ho_2t_ok)),
            "two_tier_ood_10": g_ho_2t_ood,
            "two_tier_nei_10": g_ho_2t_nei,
            "f2_reason_20": kn(sum(g_ho_f2_ok), len(g_ho_f2_ok)),
            "mcnemar_f2_vs_2tier_ho20": mcnemar_exact(g_ho_f2_ok, g_ho_2t_ok),
        },
        "per_query": per_q,
    }
    out_p = ROOT / "archipelago/results/lor_sprint_20261220/l5_diagnostic_100_eval.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== LIVE CPU ENGINE ON INDEPENDENT DIAG-130 (50 OOD + 50 HARD-NEI + 30 ANS) ===")
    for name, d in [("Archipelago F2 (Live CPU, Frozen)", s_f2), ("2-Tier Score-Thresh (Dev-Fit)", s_2t), ("3-Class Score Logit (Dev-Fit)", s_lg)]:
        print(f"  {name:35s} | Unans-100 Reason: {d['unans_100_reason']['k']:3d}/100 ({d['unans_100_reason']['rate']*100:5.1f}%) [OOD {d['ood_50_exact']['k']}/50, NEI {d['nei_50_exact']['k']}/50] | BinAbst: {d['unans_100_binary_abstain']['k']}/100 | Ans-30: {d['ans_30_exact']['k']}/30 | All-130: {d['all_130_3way']['k']}/130 ({d['all_130_3way']['rate']*100:5.1f}%)")
    print("McNemar Unans-100 F2 vs 2-Tier:", out["live_cpu_diag130"]["mcnemar_unans100_f2_vs_2tier"])
    print("McNemar Unans-100 F2 vs Logit3:", out["live_cpu_diag130"]["mcnemar_unans100_f2_vs_logit3"])
    print("McNemar All-130   F2 vs 2-Tier:", out["live_cpu_diag130"]["mcnemar_all130_f2_vs_2tier"])
    print("McNemar All-130   F2 vs Logit3:", out["live_cpu_diag130"]["mcnemar_all130_f2_vs_logit3"])
    print("\n=== LOCKED GPU ARCTIC HELD-OUT 20 FAIR 2-TIER SCORE BASELINE ===")
    print(json.dumps(out["gpu_heldout20_fair_2tier"], indent=2))

    # Show any F2 errors so we inspect them honestly!
    errs = [r for r in per_q if r["f2_pred"] != r["gold_3way"]]
    print(f"\nF2 errors on diag-130 ({len(errs)}):")
    for e in errs[:15]:
        print(" ", e)


if __name__ == "__main__":
    main()
