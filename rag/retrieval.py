
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from .ingest import get_db


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def rrf(rankings, k=60):
    """Merge ranked lists of ids. Each list gives 1/(k+rank) to every id in it."""
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self):
        self.db = get_db()
        data = self.db.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.texts = data["documents"]
        self.metas = data["metadatas"]
        self.pos = {doc_id: n for n, doc_id in enumerate(self.ids)}
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts]) if self.texts else None
        self._reranker = None

    def _result(self, doc_id):
        n = self.pos[doc_id]
        return {
            "id": doc_id,
            "text": self.texts[n],
            "source": self.metas[n]["source"],
            "page": self.metas[n]["page"],
        }

    def _vector_ids(self, query, k):
        docs = self.db.similarity_search(query, k=k)
        return [d.metadata["chunk_id"] for d in docs]

    def _bm25_ids(self, query, k):
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.ids[i] for i in top if scores[i] > 0]

    def _rerank(self, query, ids, k):
        """Returns [(id, score)] best first. Score is 0..1 (higher = more relevant)."""
        if self._reranker is None:
            self._reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        raw = np.asarray(
            self._reranker.predict([(query, self.texts[self.pos[i]]) for i in ids]),
            dtype=float,
        )
        if raw.min() < 0 or raw.max() > 1:  # raw logits -> 0..1
            raw = 1.0 / (1.0 + np.exp(-raw))
        order = np.argsort(raw)[::-1][:k]
        return [(ids[n], float(raw[n])) for n in order]

    def search(self, query, mode="hybrid", k=5, candidates=20):
        if mode == "vector":
            ids = self._vector_ids(query, k)
        elif mode == "bm25":
            ids = self._bm25_ids(query, k)
        elif mode == "hybrid":
            ids = rrf([self._vector_ids(query, candidates),
                       self._bm25_ids(query, candidates)])[:k]
        elif mode == "hybrid_rerank":
            fused = rrf([self._vector_ids(query, candidates),
                         self._bm25_ids(query, candidates)])[:candidates]
            return [dict(self._result(i), score=s) for i, s in self._rerank(query, fused, k)]
        else:
            raise ValueError("mode must be vector, bm25, hybrid or hybrid_rerank")
        return [self._result(i) for i in ids]
