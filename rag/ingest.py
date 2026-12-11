import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path("data")
DB_DIR = "chroma_db"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},  # makes cosine similarity = 1 - distance
)


def get_db():
    return Chroma(
        collection_name="notes",
        embedding_function=embeddings,
        persist_directory=DB_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )


def load_chunks(pdf_path: Path):
    pages = PyPDFLoader(str(pdf_path)).load()
    for p in pages:
        p.metadata = {"source": pdf_path.name, "page": p.metadata["page"] + 1}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(pages)

    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"{pdf_path.name}::{i}"
    return chunks

if __name__ == "__main__":
    all_chunks = []
    for pdf in sorted(DATA_DIR.glob("*.pdf")):
        chunks = load_chunks(pdf)
        print(f"{pdf.name}: {len(chunks)} chunks")
        all_chunks += chunks

    db = get_db()
    db.delete_collection()
    db = get_db()

    ids = [c.metadata["chunk_id"] for c in all_chunks]
    for i in range(0, len(all_chunks), 1000):
        db.add_documents(all_chunks[i:i + 1000], ids=ids[i:i + 1000])
    print("Total stored:", len(db.get()["ids"]))