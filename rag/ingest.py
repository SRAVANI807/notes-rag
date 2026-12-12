import argparse
import hashlib
import os
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from pypdf import PdfReader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path("data")
DB_DIR = "chroma_db"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)


def get_db():
    return Chroma(
        collection_name="notes",
        embedding_function=embeddings,
        persist_directory=DB_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def load_chunks(pdf_path, file_hash):
    reader = PdfReader(str(pdf_path))
    pages = [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": pdf_path.name, "page": i + 1, "file_hash": file_hash},
        )
        for i, page in enumerate(reader.pages)
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(pages)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"{pdf_path.name}::{file_hash[:10]}::{i}"
    return chunks


def indexed_sources(db):
    """source file -> hash currently stored in the index."""
    metas = db.get(include=["metadatas"])["metadatas"]
    return {m["source"]: m.get("file_hash") for m in metas}


def delete_source(db, source):
    ids = db.get(where={"source": source})["ids"]
    for i in range(0, len(ids), 1000):
        db.delete(ids=ids[i:i + 1000])
    return len(ids)


def add_chunks(db, chunks):
    ids = [c.metadata["chunk_id"] for c in chunks]
    for i in range(0, len(chunks), 1000):
        db.add_documents(chunks[i:i + 1000], ids=ids[i:i + 1000])


def ingest(reset=False):
    start = time.perf_counter()
    db = get_db()
    if reset:
        db.delete_collection()
        db = get_db()

    found = {p.name: p for p in sorted(DATA_DIR.glob("*.pdf"))}
    indexed = indexed_sources(db)
    stats = {"added": 0, "updated": 0, "deleted": 0, "skipped": 0,
             "chunks_written": 0, "chunks_deleted": 0}

    for source in sorted(indexed.keys() - found.keys()):
        stats["chunks_deleted"] += delete_source(db, source)
        stats["deleted"] += 1
        print("deleted:", source)

    for source, path in found.items():
        file_hash = sha256_file(path)
        if indexed.get(source) == file_hash:
            stats["skipped"] += 1
            print("skipped (unchanged):", source)
            continue
        if source in indexed:
            stats["chunks_deleted"] += delete_source(db, source)
            stats["updated"] += 1
            print("updating:", source)
        else:
            stats["added"] += 1
            print("adding:", source)
        chunks = load_chunks(path, file_hash)
        add_chunks(db, chunks)
        stats["chunks_written"] += len(chunks)

    stats["seconds"] = round(time.perf_counter() - start, 1)
    print("Summary:", stats)
    print("Total stored:", len(db.get()["ids"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="drop the index and rebuild all")
    ingest(reset=ap.parse_args().reset)
