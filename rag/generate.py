import os
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

from .retrieval import Retriever

load_dotenv(encoding="utf-8-sig")

MIN_SCORE = float(os.getenv("MIN_SCORE", 0.2))
REFUSAL = "I don't know based on the provided notes."

SYSTEM_PROMPT = (
    "You are a study assistant. Answer ONLY using the numbered context excerpts. "
    "Cite the excerpts you used inline like [1] or [2][3]. "
    f'If the excerpts do not contain the answer, reply exactly: "{REFUSAL}" '
    "Do not use outside knowledge. Be clear and well organised."
)


def format_context(results):
    return "\n\n".join(
        f"[{i}] ({r['source']}, PDF page {r['page']})\n{r['text']}"
        for i, r in enumerate(results, start=1)
    )


def get_client():
    key = os.getenv("LLM_API_KEY")
    if not key or key.startswith("paste"):
        raise SystemExit("Set LLM_API_KEY (and LLM_MODEL) in your .env file.")
    return OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL") or None)


def _chat(messages, max_tokens=700):
    response = get_client().chat.completions.create(
        model=os.getenv("LLM_MODEL"),
        messages=messages,
        temperature=0,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


def rewrite_query(history, question):
    """Turn a follow-up like 'what about its drawbacks?' into a standalone question."""
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    prompt = (
        "Rewrite the last user question as a standalone search query, resolving "
        "pronouns and references using the conversation. Return ONLY the rewritten "
        f"question.\n\nConversation:\n{convo}\n\nLast question: {question}"
    )
    rewritten = _chat([{"role": "user", "content": prompt}], max_tokens=100)
    return rewritten.strip().strip('"') or question


def answer(retriever, question, history=None, k=5):
    timings = {}

    t = time.perf_counter()
    query = rewrite_query(history or [], question)
    timings["rewrite_ms"] = round((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    results = retriever.search(query, mode="hybrid_rerank", k=k)
    timings["retrieve_ms"] = round((time.perf_counter() - t) * 1000)

    if not results or results[0]["score"] < MIN_SCORE:
        return {"answer": REFUSAL, "results": results, "refused": True,
                "query": query, "timings": timings}

    t = time.perf_counter()
    text = _chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{format_context(results)}\n\nQuestion: {query}"},
    ])
    timings["generate_ms"] = round((time.perf_counter() - t) * 1000)

    refused = "i don't know" in text.lower()[:40]
    return {"answer": text, "results": results, "refused": refused,
            "query": query, "timings": timings}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:])
    out = answer(Retriever(), question)
    print("\nREFUSED" if out["refused"] else "\nANSWER")
    print(out["answer"], "\n")
    print("Sources:")
    for i, r in enumerate(out["results"], start=1):
        print(f"  [{i}] {r['source']} PDF page {r['page']}  score={r['score']:.3f}")
    print("Timings (ms):", out["timings"])
