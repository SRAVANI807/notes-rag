# Notes Q&A: hybrid RAG over a 800-page textbook, with measured retrieval quality

Ask questions about a PDF textbook and get answers with PDF page citations.
The project focuses on what a plain "upload a file to a chatbot" doesn't give you:
**measured retrieval quality, incremental ingestion, and a calibrated refusal policy.**

## Architecture

## Results (20 hand-labelled questions, one 800-page textbook)

**Chunk size** (vector search only)

| Chunk / overlap | Chunks | Hit@5 | MRR@5 | Precision@5 |
|---|---|---|---|---|
| 300 / 50 | 8093 | 0.75 | 0.56 | 0.29 |
| **500 / 100** | 5232 | 0.85 | 0.69 | 0.31 |
| 1000 / 200 | 2692 | 0.85 | 0.67 | 0.29 |
| 1500 / 300 | 1903 | 0.75 | 0.66 | 0.26 |

500/100 and 1000/200 are a statistical tie on 20 questions. I chose 500/100 because it stays within
the embedding model's ~256-token limit and gives tighter citations.

**Retrieval method** (500/100 chunks)

| Method | Hit@5 | MRR@5 | Precision@5 |
|---|---|---|---|
| Vector | 0.85 | 0.69 | 0.31 |
| BM25 | 0.90 | 0.65 | 0.28 |
| Hybrid (RRF) | 0.90 | 0.80 | 0.32 |
| **Hybrid + rerank** | 0.90 | 0.83 | 0.40 |

Hybrid search fixed an acronym-heavy question (WRP) that vector search missed.
Reranking raised precision from 0.32 to 0.40 and did not change Hit@5, because it can only reorder
the 20 candidates it receives.

**Incremental ingestion**

| Run | Result | Time |
|---|---|---|
| First index | 5232 chunks written | 168.9 s |
| Re-run, nothing changed | skipped | 0.5 s |
| New 121-chunk PDF added | only the new file indexed | 3.7 s |
| That PDF removed | its 121 chunks deleted | 0.6 s |

**Refusal policy.** The lowest reranker score on a real question was 0.27, and fully off-topic questions score about 0.
`MIN_SCORE=0.2` therefore refuses none of the 20 real questions and catches clearly off-topic ones.
Near-topic questions are the weak spot: "How does Raft elect a leader?" scored 0.76 because the book discusses
cluster-head election, so the score check alone cannot catch it. The prompt rule (answer only from the excerpts)
caught it in testing, which is why there are two guardrails.

Typical latency per question: retrieve TODO ms, generate TODO ms (local llama3.2:3b on CPU).

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then edit it (LLM settings)
# put your PDF in data/
python -m rag.ingest            # incremental; add --reset to rebuild
python -m rag.evaluate          # compare vector / bm25 / hybrid / hybrid_rerank
streamlit run app.py
python -m pytest
```

The LLM is any OpenAI-compatible endpoint. Tested with Ollama (`llama3.2:3b`).

## Limitations

- Evaluation uses 20 questions on one book, so differences of 0.05 are one question and should be treated as noise.
- Generation quality (faithfulness) is not measured yet. RAGAS is the next step.
- A 3B local model writes thin answers and can ignore instructions.
- Text-only PDFs: no OCR, tables or diagrams. PDF ligatures (e.g. "fi") hurt keyword search.
- BM25 is built in memory at startup, which is fine for thousands of chunks, not millions.
- Vague questions ("Mobility of nodes") match several chapters and still miss.

## Next steps

Text normalisation experiment, RAGAS evaluation, regulation/subject metadata filtering, scheduled ingestion.
