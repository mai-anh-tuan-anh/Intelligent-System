# Retrieval evaluation

Deterministic offline replay of the bundled graph snapshot; no model generation or live patient data.

Knowledge snapshot: 22 sources, 27 passages, 21 concepts; 50 questions.

| Metric | Character TF-IDF baseline | Hybrid retrieval | Change |
| --- | ---: | ---: | ---: |
| Status accuracy | 0.9600 | 1.0000 | +0.0400 |
| Hit@1 | 0.6829 | 0.7561 | +0.0732 |
| Hit@3 | 0.8537 | 1.0000 | +0.1463 |
| Mean reciprocal rank | 0.7642 | 0.8780 | +0.1138 |
| False accepts on no-answer cases | 0 | 0 | +0 |

Case-level ranks and retrieved passage IDs are in `retrieval_benchmark.json`.
The offline snapshot replay validates ranking behavior against this project's bundled Cypher seed; it does not measure live Neo4j latency or clinical correctness.
