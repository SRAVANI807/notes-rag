import streamlit as st

from rag.generate import answer
from rag.retrieval import Retriever

st.set_page_config(page_title="Notes Q&A", page_icon="📚", layout="wide")
st.title("📚 Notes Q&A")
st.caption("Hybrid search (vector + BM25) with reranking, cited answers, and refusal when the notes don't cover it.")


@st.cache_resource(show_spinner="Loading index...")
def load_retriever():
    return Retriever()


retriever = load_retriever()
if not retriever.ids:
    st.warning("The index is empty. Put PDFs in data/ and run: python -m rag.ingest")
    st.stop()

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Chunks sent to the LLM", 1, 8, 5)
    st.caption(f"{len(retriever.ids)} chunks indexed")
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

st.session_state.setdefault("history", [])
for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("Ask a question about your notes"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                out = answer(retriever, question, history=st.session_state.history, k=top_k)
            if out["refused"]:
                st.warning(out["answer"])
            else:
                st.markdown(out["answer"])
            with st.expander("Sources, rewritten query and timings"):
                st.caption(f"Search query used: {out['query']}")
                for i, r in enumerate(out["results"], start=1):
                    st.markdown(f"**[{i}] {r['source']} - PDF page {r['page']}** (relevance {r['score']:.3f})")
                    st.caption(r["text"][:400] + ("..." if len(r["text"]) > 400 else ""))
                st.json(out["timings"])
            st.session_state.history += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": out["answer"]},
            ]
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
