Experiment	Chunks	Hit@5	MRR@5	Precision@5
Vector, 300/50	8093	0.75	0.56	0.29
Vector, 500/100	5232	0.85	0.69	0.31
Vector, 1000/200	2692	0.85	0.67	0.29
Vector, 1500/300	1903	0.75	0.66	0.26

| Vector, 500/100 | 0.85 | 0.69 | 0.31 |
| BM25 | 0.90 | 0.65 | 0.28 |
| Hybrid (vector + BM25, RRF) | 0.90 | 0.80 | 0.32 |

Mode	Hit@5	MRR@5	Precision@5
vector	0.85	0.69	0.31
bm25	0.90	0.65	0.28
hybrid	0.90	0.80	0.32
hybrid_rerank	0.90	0.83	0.40

Chunks in index: 5232
| Mode | Hit@5 | MRR@5 | Precision@5 |
|---|---|---|---|
| vector | 0.85 | 0.69 | 0.31 |
| bm25 | 0.90 | 0.65 | 0.28 |
| hybrid | 0.90 | 0.80 | 0.32 |
| hybrid_rerank | 0.90 | 0.83 | 0.40 |