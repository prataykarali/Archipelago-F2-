"""
Archipelago F2 — Lor GPU Packet 2:
Context-Only Neural NLI Cross-Encoder (MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli)
for S6 Edge Span Entailment/Contradiction Scoring + C14 Hard-NEI Sufficiency Verification
with Strict Out-of-Fold Temperature Scaling (Zero Post-Hoc Leakage).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def softmax_np(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(probs)) * abs(float(np.mean(labels[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def score_nli_batch(model, tokenizer, pairs: list[tuple[str, str]], device: str, batch_size: int = 32) -> np.ndarray:
    """Returns logits ordered as [entailment, neutral, contradiction] matching model.config.id2label."""
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_idx = next(i for i, l in id2label.items() if "entail" in l)
    neu_idx = next(i for i, l in id2label.items() if "neutral" in l)
    con_idx = next(i for i, l in id2label.items() if "contra" in l)

    all_logits = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            enc = tokenizer(
                [p[0] for p in batch],
                [p[1] for p in batch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.detach().cpu().numpy()
            reordered = np.stack([logits[:, ent_idx], logits[:, neu_idx], logits[:, con_idx]], axis=-1)
            all_logits.append(reordered)
    return np.vstack(all_logits) if all_logits else np.zeros((0, 3), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--benchmark", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-id", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Packet 2] Loading {args.model_id} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_id).to(device)

    con = sqlite3.connect(str(args.db))
    con.row_factory = sqlite3.Row

    # 1. Rescore all S6 evidence_references strictly from verbatim passage spans (context-only)
    ev_rows = con.execute(
        """SELECT e.evidence_id, e.relationship_id, e.quote_span, e.stance,
                  r.relation_type, r.qualification_state, r.entailment_score AS cpu_entail,
                  c1.canonical_name AS head_name, c2.canonical_name AS tail_name
           FROM evidence_references e
           JOIN relationships r ON e.relationship_id = r.relationship_id
           JOIN concepts c1 ON r.head_concept_id = c1.concept_id
           JOIN concepts c2 ON r.tail_concept_id = c2.concept_id"""
    ).fetchall()

    s6_pairs = []
    for row in ev_rows:
        hyp = f"{row['head_name']} has relation '{row['relation_type'].replace('_', ' ')}' to {row['tail_name']}."
        s6_pairs.append((row["quote_span"], hyp))

    s6_logits = score_nli_batch(model, tokenizer, s6_pairs, device, args.batch_size)
    s6_probs = softmax_np(s6_logits)

    out_s6 = []
    for row, pr in zip(ev_rows, s6_probs):
        out_s6.append({
            "evidence_id": row["evidence_id"],
            "relationship_id": row["relationship_id"],
            "head_name": row["head_name"],
            "relation_type": row["relation_type"],
            "tail_name": row["tail_name"],
            "cpu_state": row["qualification_state"],
            "cpu_entail": row["cpu_entail"],
            "nli_entail_prob": round(float(pr[0]), 4),
            "nli_neutral_prob": round(float(pr[1]), 4),
            "nli_contra_prob": round(float(pr[2]), 4),
        })
    pd.DataFrame(out_s6).to_csv(args.out_dir / "deberta_s6_edge_scores.csv", index=False)

    # 2. Context-only C14 Hard-NEI & Answerable Sufficiency Verification (strict out-of-fold calibration)
    passages = con.execute("SELECT passage_id, text FROM passages").fetchall()
    con.close()
    p_texts = [p["text"] for p in passages]
    queries = json.loads(args.benchmark.read_text(encoding="utf-8"))

    # Simple lexical top-5 context gathering per query (matching CPU retrieval pool)
    raw_logits_q = []
    labels_q = []
    q_classes = []
    q_ids = []
    for q in queries:
        q_toks = set(q["query"].lower().split())
        scored = sorted(
            ((len(q_toks & set(t.lower().split())), t) for t in p_texts),
            key=lambda x: -x[0],
        )[:5]
        ctx_pairs = [(t[:900], q["query"]) for _, t in scored]
        lg = score_nli_batch(model, tokenizer, ctx_pairs, device, args.batch_size)
        # Take max entailment logit margin across top-5 passages
        ent_margins = lg[:, 0] - np.maximum(lg[:, 1], lg[:, 2])
        best_margin = float(np.max(ent_margins)) if len(ent_margins) else -5.0
        raw_logits_q.append(best_margin)
        labels_q.append(1 if q["query_class"] in ("SIMPLE", "MULTI_NAV") else 0)
        q_classes.append(q["query_class"])
        q_ids.append(q["query_id"])

    raw_logits_q = np.asarray(raw_logits_q, dtype=np.float64)
    labels_q = np.asarray(labels_q, dtype=np.int32)

    # 5-fold stratified out-of-fold Platt/temperature scaling (zero leakage!)
    oof_probs = np.zeros_like(raw_logits_q)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, va in skf.split(raw_logits_q[:, None], labels_q):
        def nll(params):
            a, b = params
            z = np.clip(a * raw_logits_q[tr] + b, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            return -float(np.mean(labels_q[tr] * np.log(p + 1e-9) + (1 - labels_q[tr]) * np.log(1 - p + 1e-9)))
        res = minimize(nll, x0=[1.0, 0.0], method="BFGS")
        a_opt, b_opt = res.x
        oof_probs[va] = 1.0 / (1.0 + np.exp(-np.clip(a_opt * raw_logits_q[va] + b_opt, -20.0, 20.0)))

    preds = (oof_probs >= 0.50).astype(int)
    ans_mask = np.array([c in ("SIMPLE", "MULTI_NAV") for c in q_classes])
    nei_mask = np.array([c == "HARD_NEI" for c in q_classes])
    ood_mask = np.array([c == "OOD_GAP" for c in q_classes])

    report = {
        "device": device,
        "model_id": args.model_id,
        "s6_evidence_rows_rescored": len(out_s6),
        "c14_oof_answerable_recall": round(float(np.mean(preds[ans_mask] == 1)), 4),
        "c14_oof_hard_nei_recall": round(float(np.mean(preds[nei_mask] == 0)), 4),
        "c14_oof_ood_gap_recall": round(float(np.mean(preds[ood_mask] == 0)), 4),
        "c14_oof_ece": round(compute_ece(oof_probs, labels_q), 4),
        "per_query": [
            {
                "query_id": qid,
                "query_class": qc,
                "label_answerable": int(y),
                "raw_nli_margin": round(float(m), 4),
                "oof_calibrated_prob": round(float(p), 4),
                "pred_answerable": int(pr),
            }
            for qid, qc, y, m, p, pr in zip(q_ids, q_classes, labels_q, raw_logits_q, oof_probs, preds)
        ],
    }
    (args.out_dir / "deberta_c14_hard_nei_and_ece.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_query"}, indent=2))


if __name__ == "__main__":
    main()
