import json
from pathlib import Path

from .ingest import get_db
from .metrics import hit_at_k, is_relevant, precision_at_k, reciprocal_rank

K = 5

golden = json.loads(Path("eval/golden_set.json").read_text(encoding="utf-8"))
PAGE_OFFSET = 23  # physical PDF page = printed textbook page + 23

for q in golden:
    for r in q["relevant"]:
        if "printed_pages" in r:
            r["pages"] = [p + PAGE_OFFSET for p in r["printed_pages"]]
db = get_db()
n_chunks = len(db.get()["ids"])
print("Chunks in index:", n_chunks)
if n_chunks == 0:
    raise SystemExit("Index is empty. Run: python -m rag.ingest")
hits, mrrs, precs = [], [], []

for q in golden:
    results = db.similarity_search(q["question"], k=K)
    flags = [is_relevant(d.metadata["source"], d.metadata["page"], q["relevant"]) for d in results]

    hits.append(hit_at_k(flags, K))
    mrrs.append(reciprocal_rank(flags))
    precs.append(precision_at_k(flags, K))

    if not any(flags):  # show failures so you can learn from them
        print("MISS:", q["question"])
        print("  expected pages:", [p for r in q["relevant"] for p in r["pages"]])
        print("  got pages     :", [d.metadata["page"] for d in results])

n = len(golden)
print(f"\nQuestions: {n}")
print(f"Hit@{K}:       {sum(hits) / n:.2f}")
print(f"MRR@{K}:       {sum(mrrs) / n:.2f}")
print(f"Precision@{K}: {sum(precs) / n:.2f}")