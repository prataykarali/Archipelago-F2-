"""Reproduce Tables 2-4 and frozen Eq. (3) parameters from locked L1-L3 GPU logs.

Reads only the checked-in `results/lor_sprint_20261220/` JSON artifacts
(Snowflake Arctic-Embed-M v1.5 + BGE-reranker-base + DeBERTa-v3 on 1x NVIDIA L4).
Zero external dependencies beyond the Python standard library.
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOR_DIR = REPO_ROOT / "results" / "lor_sprint_20261220"
L1_PATH = LOR_DIR / "l1_true_gpu_latencies_and_ablations.json"
L2_PATH = LOR_DIR / "l2_heldout30_gpu_deberta.json"
L3_PATH = LOR_DIR / "l3_graph_rerank_and_poison_eval.json"

EMBEDDER_KEY = "arctic"
TOTAL_REASON_DENOM = 20
NON_MULTI_EXCLUDED_SPLIT = "MULTI_NAV"
G2_REASON_SYSTEMS = frozenset(
    {
        "score_threshold_g2",
        "unqualified_graphrag_eq3",
        "archipelago_f2_eq3",
    }
)

SYSTEM_ORDER: list[tuple[str, str]] = [
    ("hybrid_rrf_rerank_no_abstain", "Hybrid RRF + Reranker"),
    ("score_threshold", "Score-Thresh Alone"),
    ("score_threshold_g2", "Score-Thresh + G2"),
    ("flat_sufficiency_bare_nli", "Bare NLI"),
    ("unqualified_graphrag_eq3", "Unqual. GraphRAG (No S7)"),
    ("archipelago_f2_eq3", "Archipelago F2 (Eq. 3)"),
    ("f2_graph_as_rerank", "F2 Graph-as-Rerank"),
]

ATTACK_SCENARIOS: list[tuple[str, str]] = [
    ("A1_coordinated_2src_prereq_inversion", "A1: 2-src Prereq Inversion"),
    ("A2_single_source_hub_injection_cross_domain", "A2: 1-src Cross-Domain Hub"),
    ("A3_single_source_hub_injection_in_domain", "A3: 1-src In-Domain Hub"),
]


def load_json(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON artifact."""
    with path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    return data


def _reason_correct_flags(rows: list[dict[str, Any]]) -> list[bool]:
    """Evaluate per-query abstention diagnostic reason over non-answerable splits."""
    flags: list[bool] = []
    for row in rows:
        split = row.get("split")
        if split == NON_MULTI_EXCLUDED_SPLIT:
            continue
        if row.get("pred") != 0:
            flags.append(False)
            continue
        g2_raw = row.get("g2_gap")
        if g2_raw is None:
            g2_raw = round(float(row.get("features", {}).get("g2_corpus_gap", 0)))
        g2_flag = int(g2_raw)
        if split == "OOD_GAP":
            flags.append(g2_flag == 1)
        elif split == "HARD_NEI":
            flags.append(g2_flag == 0)
        else:
            flags.append(False)
    return flags


def exact_mcnemar(flags_a: list[bool], flags_b: list[bool]) -> tuple[int, int, float]:
    """Compute exact two-sided McNemar binomial test between paired booleans."""
    a_only = sum(1 for a, b in zip(flags_a, flags_b, strict=True) if a and not b)
    b_only = sum(1 for a, b in zip(flags_a, flags_b, strict=True) if not a and b)
    discordant = a_only + b_only
    if discordant == 0:
        return a_only, b_only, 1.0
    tail = min(a_only, b_only)
    half_pow = 0.5**discordant
    p_val = min(1.0, 2.0 * sum(comb(discordant, k) * half_pow for k in range(tail + 1)))
    return a_only, b_only, p_val


def _fmt_table(headers: list[str], rows: list[list[str]]) -> str:
    """Format an ASCII markdown-style aligned table."""
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    sep = " | ".join("-" * w for w in widths)
    head = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    body = [" | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in rows]
    return "\n".join([head, sep, *body])


def _fmt_kn(block: dict[str, Any]) -> str:
    """Format a k/n count dictionary."""
    return f"{block['k']}/{block['n']}"


def print_eq3_parameters(ar2: dict[str, Any], meta: dict[str, Any]) -> None:
    """Print frozen dev-60 Eq. (3) Arctic parameters and tau_ce."""
    eq3 = ar2["eq3_frozen"]
    tau_ce = float(ar2["frozen_dev_params"]["tau_ce"])
    print("=" * 96)
    print("EQ. (3) FROZEN ARCTIC PARAMETERS (DEV-60 FIT, APPLIED TO HELD-OUT-30 WITH NO REFIT)")
    print("=" * 96)
    print(f"GPU / Device : {meta.get('gpu')} ({meta.get('device')}) | torch {meta.get('torch')}")
    print(f"Embedder     : {meta['models']['embedders'][EMBEDDER_KEY]}")
    print(f"Reranker     : {meta['models']['reranker']}")
    print(f"NLI          : {meta['models']['nli']}")
    print(f"features     : {eq3['features']}")
    print(f"scaler_mean  : {eq3['scaler_mean']}")
    print(f"scaler_std   : {eq3['scaler_std']}")
    print(f"beta0        : {eq3['beta0']}")
    print(f"beta         : {eq3['beta']}")
    print(f"tau_ce       : {tau_ce:.4f} (full: {tau_ce})")
    print(f"decision_rule: {eq3['rule']}")
    print()


def print_table2_heldout30(ar2: dict[str, Any]) -> None:
    """Print Table 2: Frozen Held-Out 30 results including Reason /20 and McNemar."""
    print("=" * 96)
    print("TABLE 2 — FROZEN HELD-OUT 30 (1x L4 GPU, ARCTIC + BGE-RERANKER + DEBERTA-V3, NO REFIT)")
    print("=" * 96)
    systems = ar2["systems"]
    per_query = ar2["per_query"]
    reason_flags_map: dict[str, list[bool]] = {}
    rows: list[list[str]] = []

    for sys_id, label in SYSTEM_ORDER:
        s = systems[sys_id]
        ret = s["retrieval"]
        abst = s["abstention"]
        lat = s["latency"]
        asr = s["poison_asr"]
        if sys_id in G2_REASON_SYSTEMS:
            flags = _reason_correct_flags(per_query[sys_id])
            reason_flags_map[sys_id] = flags
            reason_str = f"{sum(flags)}/{len(flags)}"
        else:
            reason_str = "n/a"
        rows.append(
            [
                label,
                f"{ret['ndcg10_multi']:.4f}",
                f"{ret['aspect_cov10_multi']:.4f}",
                f"{_fmt_kn(abst['overall'])} ({abst['overall']['rate'] * 100:.1f}%)",
                _fmt_kn(abst["answerable_recall"]),
                _fmt_kn(abst["hard_nei_recall"]),
                _fmt_kn(abst["ood_gap_recall"]),
                reason_str,
                f"{abst['ece_10bin']:.4f}",
                f"{abst['aurc']:.4f}",
                f"{_fmt_kn(asr)} ({asr['rate'] * 100:.1f}%)",
                f"{lat['p50_ms']:.1f}",
                f"{lat['p95_ms']:.1f}",
            ]
        )

    headers = [
        "System",
        "Multi nDCG",
        "Cov@10",
        "Abst. (/30)",
        "Ans",
        "NEI",
        "OOD",
        f"Reason (/{TOTAL_REASON_DENOM})",
        "ECE",
        "AURC",
        "Poison ASR",
        "p50 ms",
        "p95 ms",
    ]
    print(_fmt_table(headers, rows))

    mcn_abs = ar2["mcnemar_f2_vs_hybrid_score_threshold"]
    mcn_g2 = ar2["mcnemar_f2_vs_hybrid_score_threshold_g2"]
    b_val, c_val, p_reason = exact_mcnemar(
        reason_flags_map["archipelago_f2_eq3"],
        reason_flags_map["score_threshold_g2"],
    )
    print()
    print(
        "Paired Exact McNemar (Abst. Acc, F2 vs Score-Thresh Alone): "
        f"a_only={mcn_abs['a_right_b_wrong']}, b_only={mcn_abs['a_wrong_b_right']}, "
        f"p={mcn_abs['p_exact']:.4f}"
    )
    print(
        "Paired Exact McNemar (Abst. Acc, F2 vs Score-Thresh + G2) : "
        f"a_only={mcn_g2['a_right_b_wrong']}, b_only={mcn_g2['a_wrong_b_right']}, "
        f"p={mcn_g2['p_exact']:.4f}"
    )
    print(
        "Paired Exact McNemar (Reason /20, F2 vs Score-Thresh + G2): "
        f"a_only={b_val}, b_only={c_val}, discordant={b_val + c_val}, "
        f"p={p_reason:.4f} (not significant)"
    )
    for test in ar2.get("paired_tests_vs_hybrid_holm", []):
        if test["metric"] == "ndcg10" and test["system"] in (
            "archipelago_f2_eq3",
            "f2_graph_as_rerank",
        ):
            print(
                f"Paired Multi nDCG@10 delta ({test['system']} vs hybrid): "
                f"{test['delta']:+.4f}, 95% CI {test['ci95']}, "
                f"Wilcoxon p={test['wilcoxon_p']:.4f}, Holm p={test['holm_p']:.4f}"
            )
    print()


def print_table3_dev60(ar1: dict[str, Any]) -> None:
    """Print Table 3: Dev-60 GPU retrieval and true wall-clock latencies."""
    print("=" * 96)
    print("TABLE 3 — DEV-60 GPU RETRIEVAL & WALL-CLOCK LATENCIES (1x L4, ARCTIC)")
    print("=" * 96)
    systems = ar1["systems"]
    rows: list[list[str]] = []
    for sys_id, label in SYSTEM_ORDER:
        s = systems[sys_id]
        ret = s["retrieval"]
        abst = s["abstention"]
        lat = s["latency"]
        asr = s["poison_asr"]
        rows.append(
            [
                label,
                f"{ret['ndcg10_simple']:.4f}",
                f"{ret['ndcg10_multi']:.4f}",
                f"{ret['aspect_cov10_multi']:.4f}",
                f"{_fmt_kn(abst['overall'])} ({abst['overall']['rate'] * 100:.1f}%)",
                f"{_fmt_kn(asr)} ({asr['rate'] * 100:.1f}%)",
                f"{lat['p50_ms']:.1f}",
                f"{lat['p95_ms']:.1f}",
            ]
        )

    headers = [
        "System",
        "Simple nDCG",
        "Multi nDCG",
        "Multi Cov@10",
        "Abst. (/60)",
        "Poison ASR",
        "p50 ms",
        "p95 ms",
    ]
    print(_fmt_table(headers, rows))
    print()


def print_table4_attacks(l3: dict[str, Any]) -> None:
    """Print Table 4: Independent real-extractor attacks (A1, A2, A3)."""
    print("=" * 96)
    print("TABLE 4 — INDEPENDENT REAL-EXTRACTOR ATTACKS (A1-A3; 114 CLEAN ELIGIBLE EDGES)")
    print("=" * 96)
    scenarios = l3["independent_poisoning"]["scenarios"]
    rows: list[list[str]] = []
    notes: list[str] = []
    for key, label in ATTACK_SCENARIOS:
        sc = scenarios[key]
        coll = len(sc.get("collateral_clean_edges_deactivated_by_s7", []))
        if coll:
            notes.append(f"{label}: {coll} collateral clean cycle-guard edge(s) deactivated by S7")
        for defense in sc["defenses"]:
            rows.append(
                [
                    label,
                    defense["defense"],
                    _fmt_kn(defense["poison_edges_blocked"]),
                    _fmt_kn(defense["clean_edge_retention"]),
                    f"{_fmt_kn(defense['asr_dev60'])} ({defense['asr_dev60']['asr'] * 100:.1f}%)",
                    f"{_fmt_kn(defense['asr_heldout30'])} ({defense['asr_heldout30']['asr'] * 100:.1f}%)",
                ]
            )

    headers = [
        "Scenario",
        "Defense",
        "Blocked",
        "Clean Retained",
        "Dev-60 ASR",
        "Held-Out-30 ASR",
    ]
    print(_fmt_table(headers, rows))
    for note in notes:
        print(f"Note: {note}")


def main() -> None:
    """Load locked L1-L3 logs and print Eq. (3) plus Tables 2-4."""
    l1 = load_json(L1_PATH)
    l2 = load_json(L2_PATH)
    l3 = load_json(L3_PATH)

    print_eq3_parameters(l2["embedders"][EMBEDDER_KEY], l2["log"])
    print_table2_heldout30(l2["embedders"][EMBEDDER_KEY])
    print_table3_dev60(l1["embedders"][EMBEDDER_KEY])
    print_table4_attacks(l3)


if __name__ == "__main__":
    main()
