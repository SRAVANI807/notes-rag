import json
from pathlib import Path

from .retrieval import Retriever

OUT_OF_SCOPE = [
    "How does the Raft consensus algorithm elect a leader?",
    "Explain convolutional neural networks",
    "How does SQL indexing work?",
    "How does a REST API handle authentication?",
    "Explain how quicksort works",
    "What are Docker containers?",
    "What is the capital of France?",
    "What is the Paxos algorithm?",
    "Explain the PageRank algorithm",
    "How does gradient descent work?",
]

golden = json.loads(Path("eval/golden_set.json").read_text(encoding="utf-8"))
r = Retriever()


def top_score(q):
    return r.search(q, mode="hybrid_rerank", k=5)[0]["score"]


ins = sorted((top_score(q["question"]), q["question"]) for q in golden)
outs = sorted(((top_score(q), q) for q in OUT_OF_SCOPE), reverse=True)

print("\nIN-SCOPE, lowest first:")
for s, q in ins:
    print(f"  {s:.4f} | {q}")
print("\nOUT-OF-SCOPE, highest first:")
for s, q in outs:
    print(f"  {s:.4f} | {q}")

print(f"\n{'threshold':>9} | real questions refused (of {len(ins)}) | off-topic refused (of {len(outs)})")
for t in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9]:
    print(f"{t:>9} | {sum(s < t for s, _ in ins):>30} | {sum(s < t for s, _ in outs):>25}")
