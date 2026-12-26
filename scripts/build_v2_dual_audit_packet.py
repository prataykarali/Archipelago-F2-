#!/usr/bin/env python3
"""Build Archipelago F2 v2 Blinded Dual-Annotator Audit Packet (65 items: 23 v2 + 42 Qwen canonical).

Creates strictly blinded CSV, XLSX (with dropdown validation), Markdown reading packet,
10-anchor calibration rubric, hidden provenance key, and scoring/manifest script under:
  archipelago/eval_audit_human/v2_dual_audit/

Does NOT modify archipelago_f2_canonical.sqlite or archipelago_f2_v2.sqlite.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sqlite3
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path("/home/sandbox/workspace")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "archipelago/scripts"))

from eval_v2_cross_extractor import (  # noqa: E402
    CANONICAL_REL_TYPES,
    build_canonicalizer,
    canonicalize_qwen_entity,
)
from archipelago.src.ingestion.pipeline_v2 import CONCEPT_ID_BY_NAME_V2  # noqa: E402
from archipelago.src.storage.schema import stable_id  # noqa: E402

ARCH = ROOT / "archipelago"
V1_DB = ARCH / "data/db/archipelago_f2_canonical.sqlite"
V1_CANONICAL_SHA = "25ba96079f57c20699f41d921491f8e8f162a0e7295e5a43c8fd4a6940995d50"
V2_DB = ARCH / "data/db/archipelago_f2_v2.sqlite"
QWEN_JSONL = ARCH / "results/gpu/qwen_s5_candidate_edges.jsonl"
OUT_DIR = ARCH / "eval_audit_human/v2_dual_audit"

DIRECTION_TEMPLATES = {
    "prerequisite_of": "{h} is a prerequisite for learning or understanding {t} ({h} comes BEFORE {t}).",
    "uses_method": "{h} uses {t} as a method, technique, or mechanism.",
    "part_of": "{h} is a component, sub-part, or constituent element of {t}.",
    "extends": "{h} extends, builds upon, generalizes, or improves {t}.",
    "implements": "{h} implements, realizes, or instantiates {t}.",
    "contrasts_with": "{h} is directly contrasted or compared as an alternative/trade-off with {t} (symmetric).",
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_blind_xlsx(rows: list[dict[str, Any]], out_xlsx: Path, annotator_title: str) -> bool:
    try:
        import openpyxl
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        return False

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Blind_Audit_65"

    headers = [
        "item_id",
        "head_concept",
        "relation_type",
        "tail_concept",
        "exact_claim_to_verify",
        "quote_count",
        "extracted_quotes",
        "full_linked_passages",
        "label",
        "rationale_note",
    ]
    ws.append(headers)

    header_fill = PatternFill(start_color="1E1B4B", end_color="1E1B4B", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    edit_fill = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")

    for col_idx, _h in enumerate(headers, start=1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, row in enumerate(rows, start=2):
        vals = [row[h] for h in headers]
        ws.append(vals)
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=r_idx, column=col_idx)
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            if col_idx in (9, 10):
                cell.fill = edit_fill

    # Dropdown validation for label column (I)
    dv = DataValidation(type="list", formula1='"VALID,AMBIGUOUS,WRONG"', allow_blank=True)
    dv.error = "Label must be VALID, AMBIGUOUS, or WRONG."
    dv.errorTitle = "Invalid Label"
    ws.add_data_validation(dv)
    dv.add(f"I2:I{len(rows) + 1}")

    widths = {
        "A": 9, "B": 24, "C": 16, "D": 24, "E": 44,
        "F": 11, "G": 52, "H": 68, "I": 14, "J": 44,
    }
    for col_letter, w in widths.items():
        ws.column_dimensions[col_letter].width = w
    ws.freeze_panes = "B2"

    # Instructions sheet
    ws2 = wb.create_sheet("Instructions")
    ws2.append(["Archipelago F2 v2 — Calibrated Blinded Dual-Annotator Audit"])
    ws2.append(["Annotator Sheet:", annotator_title])
    ws2.append(["Total Items:", len(rows)])
    ws2.append(["Allowed Labels:", "VALID | AMBIGUOUS | WRONG (dropdown in column I)"])
    ws2.append(["Rule 1:", "Read CALIBRATION_RUBRIC_V2.md (10 anchor examples) BEFORE labeling item V01."])
    ws2.append(["Rule 2:", "Judge strictly from extracted_quotes and full_linked_passages (zero AI drafting, no peeking at annotator_key_hidden_65.csv)."])
    ws2.append(["Rule 3:", "Every row MUST have both label and rationale_note (>= 5 words citing Q1/Q2)."])
    ws2.column_dimensions["A"].width = 24
    ws2.column_dimensions["B"].width = 96

    wb.save(out_xlsx)
    return True


CALIBRATION_RUBRIC_MD = """# Archipelago F2 v2 — Calibrated Dual-Annotator Verification Rubric (65 Items)

## 1. Purpose & Strict Blinding Rules
This audit evaluates **65 blinded candidate edges** (`V01`–`V65`, randomized with `seed=202702`) drawn from two automated extractors operating on the exact same 230-source CS corpus. **Extractor identity and automated qualification states are completely hidden** from both annotators.

1. **Two Independent Human Annotators:**
   - **Annotator 1 (Pratay Karali):** fill `annotator1_pratay_blind_65.xlsx` (or `.csv`), then save as `annotator1_pratay_completed_65.csv`.
   - **Annotator 2 (Independent CS/IR/ML Annotator):** fill `annotator2_independent_blind_65.xlsx` (or `.csv`), then save as `annotator2_independent_completed_65.csv`.
2. **Mandatory 5-Minute Calibration Pre-Pass:** Before labeling `V01`, **both annotators read Section 2 & all 10 Calibration Anchors in Section 4**. This resolves the exact `AMBIGUOUS` vs. `WRONG` boundary ambiguities that lowered Round-6 $\\kappa$, targeting $\\kappa \\ge 0.70$.
3. **Strict Blinding & Zero AI Drafting:** Do **not** open `annotator_key_hidden_65.csv` or use any LLM/script to suggest or pre-fill labels or notes. Judge strictly from `exact_claim_to_verify`, `extracted_quotes`, and `full_linked_passages`.
4. **Mandatory Non-Empty Rationale (`65/65`):** Every row must include `label` (`VALID`, `AMBIGUOUS`, or `WRONG`) and a concise human `rationale_note` (≥ 5 words citing `Q1`/`Q2`).

---

## 2. Directional Definitions (Identical to Round-6 Rubric for 100% Comparability)

Always test the **exact direction** in `exact_claim_to_verify` (`head --[relation_type]--> tail`). **Reversed direction = `WRONG`**, even if the reverse is true in computer science.

| `relation_type` | Exact Directional Meaning (`head -> tail`) | Fast Rejection Check |
|---|---|---|
| `prerequisite_of` | **`head` comes BEFORE `tail`** in learning/conceptual dependency order. | Quote says `tail` precedes `head` -> **`WRONG`**. |
| `uses_method` | **`head` employs/applies `tail`** as a method, mechanism, or technique. | Quote says `tail` uses `head`, or field moved *away* from `head` -> **`WRONG`**. |
| `part_of` | **`head` is a component/sub-part INSIDE `tail`**. | Quote says `tail` is inside `head` (or `head` is an instance of `tail`) -> **`WRONG`**. |
| `extends` | **`head` extends, builds upon, generalizes, or improves `tail`**. | Mere side-by-side combination (`A + B`) without `head` building on `tail` -> **`WRONG`**. |
| `implements` | **`head` implements, realizes, or instantiates `tail`**. | Reversed (`protocol implements algorithm`) -> **`WRONG`**. |
| `contrasts_with` | **`head` and `tail` are explicitly compared/contrasted as alternatives or trade-offs** *(symmetric)*. | Co-mentioned in a list with no comparison/alternative cue -> **`WRONG`**. |

---

## 3. Sharp Decision Boundary: `VALID` vs. `AMBIGUOUS` vs. `WRONG`

- **`VALID` (All 4 Required):**
  1. Both `head` and `tail` are explicitly present in at least one `extracted_quote` (or unmistakably resolved via standard acronym/pronoun in that quote + immediately adjacent sentence in `full_linked_passages`).
  2. The **exact** `relation_type` is explicitly stated by the text (not merely inferred from background CS knowledge).
  3. The **exact** direction holds.
  4. The text affirms (rather than denies, refutes, or asks an unanswered homework question about) the relation.
- **`AMBIGUOUS` (Use ONLY for Genuine Borderline Evidence — NOT Missing Concepts or Reversals!):**
  - Use `AMBIGUOUS` **only** when:
    - **(A1) True semantic overlap between two neighboring relation types:** e.g., the quote clearly says `A` is built on `B`, where `uses_method` vs. `extends` vs. `implements` is genuinely defensible either way in the right direction; **OR**
    - **(A2) Sub-sentence quote fragment omission:** the `extracted_quotes` cell is a short fragment that omits one endpoint or verb, *even though* the surrounding sentence in `full_linked_passages` actually supports the claim (if the full passage STILL does not support it -> **`WRONG`**!).
- **`WRONG` (Clear Failure — Do NOT soften clear failures into `AMBIGUOUS`!):**
  - Reversed direction (`tail -> head`) -> **`WRONG`**.
  - Either concept absent from BOTH the quote and full passage -> **`WRONG`**.
  - Mere co-mention / bibliography / unrelated clause without the claimed relation -> **`WRONG`**.
  - Wrong relation family (e.g., `contrasts_with` claimed as `uses_method`, or `part_of` claimed as `contrasts_with`) -> **`WRONG`**.
  - Exercise/homework prompt or unanswered question that asserts no fact -> **`WRONG`**.

---

## 4. Ten Calibration Anchors (Review Together Before Opening `V01`–`V65`)

| # | Claim (`head -> tail`) | Example Quote & Context | Anchor Label | Why (Boundary Rule) |
|---|---|---|---|---|
| **C01** | `Attention Mechanism -> part_of -> Transformer Architecture` | *"The Transformer architecture relies on stacked multi-head self-attention layers as its core building block."* | **`VALID`** | Both concepts explicit; "core building block" explicitly states `part_of` in the exact direction. |
| **C02** | `Transformer Architecture -> uses_method -> Attention Mechanism` | *"Transformers dispense with recurrence and use self-attention to compute sequence representations."* | **`VALID`** | Exact direction (`Transformer` uses `self-attention`) and explicit method verb. |
| **C03** | `Attention Mechanism -> uses_method -> Transformer Architecture` | *"Transformers use self-attention to compute sequence representations."* | **`WRONG`** | **Reversed direction** (`tail` uses `head`); never mark reversed direction `AMBIGUOUS`. |
| **C04** | `Raft Consensus -> implements -> Distributed Consensus` | *"Raft is a consensus algorithm designed to be easier to understand than Paxos for managing a replicated log."* | **`VALID`** | Explicitly defines Raft as an instantiation/algorithm for distributed consensus. |
| **C05** | `Distributed Consensus -> implements -> Raft Consensus` | *"Raft is a consensus algorithm for managing a replicated log."* | **`WRONG`** | **Reversed direction**: Raft implements consensus, not vice versa. |
| **C06** | `B-Tree Indexing -> contrasts_with -> LSM-Tree Storage` | *"Unlike B-Trees, LSM-Trees buffer writes sequentially in memory to trade read amplification for write throughput."* | **`VALID`** | Explicit contrast/trade-off cue ("Unlike ... trade ..."). |
| **C07** | `BM25 Retrieval -> extends -> Dense Retrieval` | *"Hybrid search combines BM25 lexical scores and dense vector similarity using reciprocal rank fusion."* | **`WRONG`** | Parallel combination (`A + B`) is **not** `extends`; do not mark `AMBIGUOUS`. |
| **C08** | `Knowledge Graph RAG -> extends -> Retrieval-Augmented Generation` | Extracted quote: `"graph-based extension"` (fragment), while `full_linked_passages` reads: *"Knowledge Graph RAG is a graph-based extension of standard Retrieval-Augmented Generation."* | **`AMBIGUOUS`** | **Rule A2**: Full passage supports the claim, but the extracted quote itself is a truncated fragment missing both entities. |
| **C09** | `State Space Models -> extends -> Recurrent Neural Networks` | *"Modern structured state space models draw inspiration from classical recurrent formulations while introducing parallelizable convolutional views."* | **`AMBIGUOUS`** | **Rule A1**: Direction is right and connection is real, but "draw inspiration from" sits genuinely between `extends` and `contrasts_with`. |
| **C10** | `Linear Algebra -> prerequisite_of -> Transformer Architecture` | *"Exercise 4: How does matrix multiplication affect attention scaling in Transformers?"* | **`WRONG`** | Homework/exercise question asserting no prerequisite relation. |

---

## 5. After Both Annotators Finish
Run the scoring script (which reads `annotator_key_hidden_65.csv` automatically to produce both overall and per-extractor precision + Cohen's $\\kappa$):

```bash
python3 archipelago/eval_audit_human/v2_dual_audit/score_v2_dual_audit.py \\
  --a1 archipelago/eval_audit_human/v2_dual_audit/annotator1_pratay_completed_65.csv \\
  --a2 archipelago/eval_audit_human/v2_dual_audit/annotator2_independent_completed_65.csv \\
  --key archipelago/eval_audit_human/v2_dual_audit/annotator_key_hidden_65.csv
```
"""


SCORE_SCRIPT = '''#!/usr/bin/env python3
"""Score the Archipelago F2 v2 65-item Blinded Dual-Annotator Audit.

Computes:
  - Inter-annotator agreement (exact 3-class, linear-weighted kappa, binary VALID kappa, binary WRONG kappa)
  - Stratified precision breakdown: Archipelago F2 v2 (23 edges) vs. Qwen2.5-7B-Instruct canonical (42 edges)
  - Exports adjudication_queue_v2.csv for any disagreements
  - When --adjudicated is provided, writes v2_dual_audit_summary.json and curated_snapshot_manifest_v2.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import cohen_kappa_score

LABELS = ("VALID", "AMBIGUOUS", "WRONG")
LBL_IDX = {"VALID": 2, "AMBIGUOUS": 1, "WRONG": 0}


def load_sheet(path: Path) -> dict[str, dict[str, str]]:
    if path.suffix.lower() == ".xlsx":
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True)
        ws = wb.active
        rows_iter = list(ws.iter_rows(values_only=True))
        headers = [str(h).strip() if h is not None else "" for h in rows_iter[0]]
        out = {}
        for r in rows_iter[1:]:
            if not r or not r[0]:
                continue
            d = {headers[i]: ("" if r[i] is None else str(r[i]).strip()) for i in range(len(headers))}
            out[d["item_id"]] = d
        return out
    with open(path, newline="", encoding="utf-8") as f:
        return {r["item_id"].strip(): {k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f) if r.get("item_id")}


def validate_sheet(sheet: dict[str, dict[str, str]], expected_ids: list[str], name: str) -> None:
    missing = [iid for iid in expected_ids if iid not in sheet]
    if missing:
        raise ValueError(f"{name}: missing {len(missing)} item_ids: {missing[:5]}")
    bad_lbl = [iid for iid in expected_ids if sheet[iid].get("label", "").upper() not in LABELS]
    if bad_lbl:
        raise ValueError(f"{name}: invalid or blank label on {len(bad_lbl)} items: {bad_lbl[:5]}")
    short_note = [iid for iid in expected_ids if len(sheet[iid].get("rationale_note", "").split()) < 4]
    if short_note:
        print(f"WARNING [{name}]: {len(short_note)} items have short rationale_note (<4 words): {short_note[:5]}")


def agreement_stats(a1_lbls: list[str], a2_lbls: list[str]) -> dict[str, Any]:
    n = len(a1_lbls)
    exact = sum(1 for x, y in zip(a1_lbls, a2_lbls) if x == y)
    k3 = float(cohen_kappa_score(a1_lbls, a2_lbls, labels=list(LABELS)))
    kw = float(cohen_kappa_score([LBL_IDX[x] for x in a1_lbls], [LBL_IDX[y] for y in a2_lbls], weights="linear"))
    b_val_1 = [1 if x == "VALID" else 0 for x in a1_lbls]
    b_val_2 = [1 if y == "VALID" else 0 for y in a2_lbls]
    k_val = float(cohen_kappa_score(b_val_1, b_val_2)) if len(set(b_val_1 + b_val_2)) > 1 else 1.0
    b_wrg_1 = [1 if x == "WRONG" else 0 for x in a1_lbls]
    b_wrg_2 = [1 if y == "WRONG" else 0 for y in a2_lbls]
    k_wrg = float(cohen_kappa_score(b_wrg_1, b_wrg_2)) if len(set(b_wrg_1 + b_wrg_2)) > 1 else 1.0
    return {
        "n": n,
        "exact_3class_k_n": f"{exact}/{n}",
        "exact_3class_pct": round(100.0 * exact / max(1, n), 1),
        "cohen_kappa_3class": round(k3, 4),
        "linear_weighted_kappa": round(kw, 4),
        "binary_valid_kappa": round(k_val, 4),
        "binary_wrong_kappa": round(k_wrg, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a1", required=True, type=Path)
    ap.add_argument("--a2", required=False, type=Path, default=None, help="Optional: omit for single-annotator preview")
    ap.add_argument("--key", required=True, type=Path)
    ap.add_argument("--adjudicated", required=False, type=Path, default=None)
    args = ap.parse_args()

    out_dir = args.key.parent
    with open(args.key, newline="", encoding="utf-8") as f:
        key_rows = list(csv.DictReader(f))
    key_by_id = {r["item_id"]: r for r in key_rows}
    all_ids = [r["item_id"] for r in key_rows]

    a1 = load_sheet(args.a1)
    validate_sheet(a1, all_ids, "Annotator 1")

    summary: dict[str, Any] = {"n_total": len(all_ids), "mode": "dual" if args.a2 else "single_a1_preview"}

    if args.a2:
        a2 = load_sheet(args.a2)
        validate_sheet(a2, all_ids, "Annotator 2")
        a1_l = [a1[i]["label"].upper() for i in all_ids]
        a2_l = [a2[i]["label"].upper() for i in all_ids]
        summary["agreement_all_65"] = agreement_stats(a1_l, a2_l)

        disagreements = []
        for iid in all_ids:
            l1, l2 = a1[iid]["label"].upper(), a2[iid]["label"].upper()
            if l1 != l2:
                disagreements.append({
                    "item_id": iid,
                    "head_concept": a1[iid]["head_concept"],
                    "relation_type": a1[iid]["relation_type"],
                    "tail_concept": a1[iid]["tail_concept"],
                    "exact_claim_to_verify": a1[iid]["exact_claim_to_verify"],
                    "extracted_quotes": a1[iid]["extracted_quotes"],
                    "a1_label": l1,
                    "a1_rationale": a1[iid]["rationale_note"],
                    "a2_label": l2,
                    "a2_rationale": a2[iid]["rationale_note"],
                    "adjudicated_label": "",
                    "adjudication_note": "",
                })
        summary["disagreement_count"] = len(disagreements)
        if disagreements:
            q_path = out_dir / "adjudication_queue_v2.csv"
            with open(q_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(disagreements[0].keys()))
                w.writeheader()
                w.writerows(disagreements)
            print(f"Wrote {len(disagreements)} disagreements to {q_path}")

    adj = load_sheet(args.adjudicated) if args.adjudicated else {}

    final_rows = []
    for iid in all_ids:
        kr = key_by_id[iid]
        l1 = a1[iid]["label"].upper()
        l2 = a2[iid]["label"].upper() if args.a2 else ""
        if iid in adj and adj[iid].get("adjudicated_label", "").upper() in LABELS:
            flbl = adj[iid]["adjudicated_label"].upper()
            fnote = adj[iid].get("adjudication_note", "")
        elif args.a2 and l1 == l2:
            flbl = l1
            fnote = a1[iid]["rationale_note"]
        else:
            flbl = l1
            fnote = a1[iid]["rationale_note"]
        final_rows.append({
            **kr,
            "a1_label": l1,
            "a2_label": l2,
            "final_label": flbl,
            "final_rationale": fnote,
        })

    by_ext: dict[str, Counter[str]] = {}
    for ext in ("v2_sentence_level", "qwen25_7b_instruct"):
        sub = [r for r in final_rows if r["extractor"] == ext]
        cnt = Counter(r["final_label"] for r in sub)
        n = len(sub)
        by_ext[ext] = {
            "n": n,
            "counts": dict(cnt),
            "valid_pct": round(100.0 * cnt["VALID"] / max(1, n), 1),
            "ambiguous_pct": round(100.0 * cnt["AMBIGUOUS"] / max(1, n), 1),
            "wrong_pct": round(100.0 * cnt["WRONG"] / max(1, n), 1),
        }
    # Also check v2_active_20 subset
    sub_v2_act = [r for r in final_rows if r["extractor"] == "v2_sentence_level" and r["v2_qualification_state"] == "VERIFIED_ACTIVE"]
    cnt_act = Counter(r["final_label"] for r in sub_v2_act)
    by_ext["v2_sentence_level_active_20"] = {
        "n": len(sub_v2_act),
        "counts": dict(cnt_act),
        "valid_pct": round(100.0 * cnt_act["VALID"] / max(1, len(sub_v2_act)), 1),
        "wrong_pct": round(100.0 * cnt_act["WRONG"] / max(1, len(sub_v2_act)), 1),
    }

    summary["by_extractor"] = by_ext
    (out_dir / "v2_dual_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export curated v2 snapshot manifest (only VALID v2 edges)
    v2_valid_ids = sorted(
        r["relationship_id"] for r in final_rows
        if r["extractor"] == "v2_sentence_level" and r["final_label"] == "VALID"
    )
    manifest = {
        "snapshot_name": "Curated Snapshot v2 (Calibrated Audit Manifest)",
        "n_v2_audited": by_ext["v2_sentence_level"]["n"],
        "curated_strict_active_count": len(v2_valid_ids),
        "kept_active_valid_ids": v2_valid_ids,
        "summary": summary,
    }
    (out_dir / "curated_snapshot_manifest_v2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
'''


def main() -> None:
    assert sha256_file(V1_DB) == V1_CANONICAL_SHA, "v1 canonical DB SHA mismatch!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lookup = build_canonicalizer()
    qwen_raw = [json.loads(line) for line in QWEN_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        v1_local = td_path / "v1.sqlite"
        v2_local = td_path / "v2.sqlite"
        shutil.copy2(V1_DB, v1_local)
        shutil.copy2(V2_DB, v2_local)

        con1 = sqlite3.connect(str(v1_local))
        con1.row_factory = sqlite3.Row
        v1_passages = {r["passage_id"]: dict(r) for r in con1.execute("SELECT * FROM passages")}
        v1_docs = {r["resource_id"]: dict(r) for r in con1.execute("SELECT * FROM resources")}
        con1.close()

        con2 = sqlite3.connect(str(v2_local))
        con2.row_factory = sqlite3.Row
        v2_concepts = {r["concept_id"]: dict(r) for r in con2.execute("SELECT * FROM concepts")}
        v2_passages = {r["passage_id"]: dict(r) for r in con2.execute("SELECT * FROM passages")}
        v2_res = {r["resource_id"]: dict(r) for r in con2.execute("SELECT * FROM resources")}
        v2_rels = [dict(r) for r in con2.execute("SELECT * FROM relationships")]
        v2_evs = [dict(r) for r in con2.execute("SELECT * FROM evidence_references")]
        v2_quars = {r["relationship_id"]: r["trigger_reason"] for r in con2.execute("SELECT relationship_id, trigger_reason FROM quarantine_records WHERE action='QUARANTINED'")}
        con2.close()

        v2_evs_by_rel: dict[str, list[dict]] = defaultdict(list)
        for e in v2_evs:
            v2_evs_by_rel[e["relationship_id"]].append(e)

        # 1. Collect all 23 v2 items
        pool: list[dict[str, Any]] = []
        v2_triple_set: set[tuple[str, str, str]] = set()
        for r in sorted(v2_rels, key=lambda x: x["relationship_id"]):
            rid = r["relationship_id"]
            h_name = v2_concepts[r["head_concept_id"]]["canonical_name"]
            t_name = v2_concepts[r["tail_concept_id"]]["canonical_name"]
            rtype = r["relation_type"]
            v2_triple_set.add((h_name, rtype, t_name))

            evs = v2_evs_by_rel[rid]
            seen_q: set[str] = set()
            q_lines: list[str] = []
            p_lines: list[str] = []
            for ev in evs:
                qtxt = (ev["quote_span"] or "").strip()
                if qtxt in seen_q:
                    continue
                seen_q.add(qtxt)
                qnum = len(q_lines) + 1
                src = ev["source_id"]
                title = v2_res.get(ev["resource_id"], {}).get("title", src)
                q_lines.append(f"[Q{qnum}] ({src}) \"{qtxt}\"")
                ptxt = v2_passages.get(ev["passage_id"], {}).get("text", qtxt)
                p_lines.append(f"[Q{qnum} Full Passage | {title} | p.{ev['page_num']}]\n{ptxt}")
                if qnum >= 5:
                    break

            pool.append({
                "extractor": "v2_sentence_level",
                "relationship_id": rid,
                "head_concept": h_name,
                "relation_type": rtype,
                "tail_concept": t_name,
                "v2_qualification_state": r["qualification_state"],
                "v2_trigger_reason": v2_quars.get(rid, "NONE"),
                "quote_count": len(q_lines),
                "extracted_quotes": "\n\n".join(q_lines),
                "full_linked_passages": "\n\n---\n\n".join(p_lines),
            })

        # 2. Collect all 42 Qwen2.5-7B-Instruct real-corpus canonical in-schema triples
        qwen_grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        for qr in qwen_raw:
            if qr["source_id"].startswith(("poison:", "adv:")):
                continue
            rtype = (qr.get("relation_type") or "").strip()
            if rtype not in CANONICAL_REL_TYPES:
                continue
            h_can, _ = canonicalize_qwen_entity(qr.get("head", ""), lookup)
            t_can, _ = canonicalize_qwen_entity(qr.get("tail", ""), lookup)
            if h_can and t_can and h_can != t_can:
                qwen_grouped[(h_can, rtype, t_can)].append(qr)

        assert len(qwen_grouped) == 42, f"Expected 42 Qwen canonical in-schema triples, got {len(qwen_grouped)}"

        for (h_name, rtype, t_name), rows in sorted(qwen_grouped.items()):
            h_id = CONCEPT_ID_BY_NAME_V2[h_name]
            t_id = CONCEPT_ID_BY_NAME_V2[t_name]
            rid = stable_id("rel", h_id, t_id, rtype)
            seen_q = set()
            q_lines = []
            p_lines = []
            for qr in rows:
                qtxt = (qr.get("quote_span") or "").strip()
                if qtxt in seen_q:
                    continue
                seen_q.add(qtxt)
                qnum = len(q_lines) + 1
                src = qr["source_id"]
                pid = qr.get("passage_id")
                res_info = v1_docs.get(qr.get("resource_id", ""), {})
                title = res_info.get("title", src)
                psg_info = v1_passages.get(pid) or v2_passages.get(pid) or {}
                ptxt = psg_info.get("text", qtxt)
                pnum = psg_info.get("page_num", 1)
                q_lines.append(f"[Q{qnum}] ({src}) \"{qtxt}\"")
                p_lines.append(f"[Q{qnum} Full Passage | {title} | p.{pnum}]\n{ptxt}")
                if qnum >= 5:
                    break

            pool.append({
                "extractor": "qwen25_7b_instruct",
                "relationship_id": rid,
                "head_concept": h_name,
                "relation_type": rtype,
                "tail_concept": t_name,
                "v2_qualification_state": "N/A_QWEN",
                "v2_trigger_reason": "N/A_QWEN",
                "quote_count": len(q_lines),
                "extracted_quotes": "\n\n".join(q_lines),
                "full_linked_passages": "\n\n---\n\n".join(p_lines),
            })

    assert len(pool) == 65, f"Expected 65 items (23 v2 + 42 Qwen), got {len(pool)}"

    # Deterministic blind shuffle
    rng = random.Random(202702)
    rng.shuffle(pool)

    blind_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for idx, item in enumerate(pool, start=1):
        iid = f"V{idx:02d}"
        claim = DIRECTION_TEMPLATES[item["relation_type"]].format(h=item["head_concept"], t=item["tail_concept"])
        blind_rows.append({
            "item_id": iid,
            "head_concept": item["head_concept"],
            "relation_type": item["relation_type"],
            "tail_concept": item["tail_concept"],
            "exact_claim_to_verify": claim,
            "quote_count": item["quote_count"],
            "extracted_quotes": item["extracted_quotes"],
            "full_linked_passages": item["full_linked_passages"],
            "label": "",
            "rationale_note": "",
        })
        key_rows.append({
            "item_id": iid,
            "extractor": item["extractor"],
            "relationship_id": item["relationship_id"],
            "head_concept": item["head_concept"],
            "relation_type": item["relation_type"],
            "tail_concept": item["tail_concept"],
            "v2_qualification_state": item["v2_qualification_state"],
            "v2_trigger_reason": item["v2_trigger_reason"],
            "in_v2_triple_set": (item["head_concept"], item["relation_type"], item["tail_concept"]) in v2_triple_set,
        })

    blind_fields = list(blind_rows[0].keys())
    for fname, title in (
        ("annotator1_pratay_blind_65", "Annotator 1 (Pratay Karali)"),
        ("annotator2_independent_blind_65", "Annotator 2 (Independent CS/IR/ML)"),
    ):
        csv_p = OUT_DIR / f"{fname}.csv"
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=blind_fields)
            w.writeheader()
            w.writerows(blind_rows)
        xlsx_ok = write_blind_xlsx(blind_rows, OUT_DIR / f"{fname}.xlsx", title)
        print(f"Wrote {csv_p.name} + xlsx={xlsx_ok}")

    # Hidden key
    key_p = OUT_DIR / "annotator_key_hidden_65.csv"
    with open(key_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
        w.writeheader()
        w.writerows(key_rows)

    # Calibration rubric & scoring script
    (OUT_DIR / "CALIBRATION_RUBRIC_V2.md").write_text(CALIBRATION_RUBRIC_MD, encoding="utf-8")
    score_p = OUT_DIR / "score_v2_dual_audit.py"
    score_p.write_text(SCORE_SCRIPT, encoding="utf-8")

    # Readable Markdown packet
    md_lines = [
        "# Archipelago F2 v2 — Blind 65-Item Reading Packet (`V01`–`V65`)",
        "",
        "> **Reminder:** Read `CALIBRATION_RUBRIC_V2.md` (including the 10 calibration anchors) before starting. Record your `label` (`VALID`, `AMBIGUOUS`, or `WRONG`) and `rationale_note` in `annotator1_pratay_blind_65.xlsx` (or `.csv`).",
        "",
    ]
    for r in blind_rows:
        md_lines.extend([
            f"---",
            f"## {r['item_id']}: `{r['head_concept']}` — *{r['relation_type']}* → `{r['tail_concept']}`",
            f"**Exact Claim to Verify:** {r['exact_claim_to_verify']}",
            "",
            f"### Extracted Quote(s) ({r['quote_count']})",
            "```text",
            r["extracted_quotes"],
            "```",
            "",
            "### Full Linked Passage Context",
            "```text",
            r["full_linked_passages"],
            "```",
            "",
        ])
    (OUT_DIR / "blind_65_reading_packet.md").write_text("\n".join(md_lines), encoding="utf-8")

    assert sha256_file(V1_DB) == V1_CANONICAL_SHA, "v1 canonical DB SHA changed!"
    print(f"\nSUCCESS: Built 65-item blind dual-audit packet in {OUT_DIR} (23 v2 + 42 Qwen canonical, seed=202702).")


if __name__ == "__main__":
    main()
