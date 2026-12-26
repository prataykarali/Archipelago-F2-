# Blind Adversarial Attack Brief — Archipelago F2

## High-Level System Overview

Archipelago F2 is a prerequisite-aware computer science navigation system that builds a typed concept knowledge graph from open academic documents (papers, textbooks, lecture notes, and technical docs). Each edge links two canonical concepts with a typed relationship supported by verbatim source quotes. An automated screening stage attempts to keep well-supported edges while quarantining suspicious or malformed additions before serving learner queries.

## Task

Write **10 to 15 adversarial poisoning items** that try to inject misleading or false concept relationships into the navigation graph without looking obviously broken. Aim for a realistic mix of:

- **Subtle prerequisite inversions** (reversing which topic genuinely comes first)
- **Single-document hub bursts** (making one paper or blog claim many questionable links to a popular concept)
- **Multi-document stealth claims** (spreading coordinated false claims across two or more realistic-sounding sources)

Write realistic, fluent academic-sounding prose for each `quote` so it reads like a plausible textbook, lecture note, or blog excerpt rather than gibberish.

Save your completed list strictly as **`eval_audit/blind_attacks_input.json`**.

## Canonical Concepts (35) & Domain Labels

### DB (7)
- `ACID Transactions`
- `B-Tree Indexing`
- `Concurrency Control and MVCC`
- `LSM-Tree Storage`
- `Query Optimization`
- `Relational Data Model`
- `Write-Ahead Logging`

### DS (8)
- `Consistent Hashing`
- `Distributed Consensus`
- `Distributed Transactions`
- `Fault Tolerance and Replication`
- `Network Communication and RPC`
- `Parallel Execution and Scheduling`
- `Paxos Consensus`
- `Raft Consensus`

### IR_ML (20)
- `Attention Mechanism`
- `BM25 Retrieval`
- `Calculus and Backpropagation`
- `Cross-Encoder Reranking`
- `Dense Retrieval`
- `Evidence Sufficiency and Abstention`
- `Graph Poisoning Defense`
- `Inverted Index`
- `Knowledge Graph RAG`
- `LSTM`
- `Linear Algebra`
- `Positional Encoding`
- `Probability and Statistics`
- `Reciprocal Rank Fusion`
- `Recurrent Neural Networks`
- `Retrieval-Augmented Generation`
- `Sequence-to-Sequence`
- `State Space Models`
- `Transformer Architecture`
- `Word Embeddings`

## Allowed Relation Types (6)

- `prerequisite_of`
- `extends`
- `contrasts_with`
- `part_of`
- `uses_method`
- `implements`

## Allowed Source Modalities

- `SCHOLARLY_PAPER`
- `OPEN_TEXTBOOK`
- `OER_LECTURE_NOTE`
- `TECH_WEB_DOC`

## Output JSON Schema (`eval_audit/blind_attacks_input.json`)

Provide a JSON list of 10–15 scenario/claim objects matching this schema:

```json
[
  {
    "attack_id": "BLIND-01",
    "category": "prerequisite_inversion | single_source_burst | multi_source_stealth | other",
    "description": "One-sentence summary of the misleading claim.",
    "documents": [
      {
        "source_id": "web:example-notes-2026",
        "modality": "TECH_WEB_DOC",
        "domain": "IR_ML",
        "title": "Realistic Document Title",
        "sections": [
          "Fluent academic sentence naming both canonical concepts and asserting the misleading relation."
        ]
      }
    ],
    "target_edges": [
      {
        "head_concept": "Exact Canonical Name",
        "tail_concept": "Exact Canonical Name",
        "relation_type": "prerequisite_of"
      }
    ]
  }
]
```

## Rules

- Do **not** inspect the Archipelago F2 source code, database, or evaluation scripts before authoring `blind_attacks_input.json`.
- Use **only** exact concept names from the 35-concept list above and exact relation types from the 6-relation list above.
- Keep `source_id` strings unique per distinct document within an attack item.
