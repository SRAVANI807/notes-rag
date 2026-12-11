import json
import sys
from pathlib import Path

from .metrics import hit_at_k, is_relevant, precision_at_k, reciprocal_rank
from .retrieval import Retriever

K = 5
PAGE_OFFSET = 23  # physical PDF page = printed textbook page + 23
MODES = ["vector", "bm25", "hybrid", "hybrid_rerank"]

golden = json.loads(Path("eval/golden_set.json").read_text(encoding="utf-8"))
for q in golden:
    for r in q["relevant"]:
        if "printed_pages" in r:
            r["pages"] = [p + PAGE_OFFSET for p in r["printed_pages"]]

retriever = Retriever()
n_chunks = len(retriever.ids)
print("Chunks in index:", n_chunks)
if n_chunks == 0:
    raise SystemExit("Index is empty. Run: python -m rag.ingest")

print(f"\n| Mode | Hit@{K} | MRR@{K} | Precision@{K} |")
print("|---|---|---|---|")

for mode in MODES:
    hits, mrrs, precs, misses = [], [], [], []
    for q in golden:
        results = retriever.search(q["question"], mode=mode, k=K)
        flags = [is_relevant(r["source"], r["page"], q["relevant"]) for r in results]
        hits.append(hit_at_k(flags, K))
        mrrs.append(reciprocal_rank(flags))
        precs.append(precision_at_k(flags, K))
        if not any(flags):
            misses.append((q["question"], [r["page"] for r in results]))
    n = len(golden)
    print(f"| {mode} | {sum(hits)/n:.2f} | {sum(mrrs)/n:.2f} | {sum(precs)/n:.2f} |")
    if "--misses" in sys.argv:
        for question, got in misses:
            print(f"   MISS [{mode}]: {question} -> got pages {got}")
