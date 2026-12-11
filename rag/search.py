from .ingest import get_db

question = "What are the different types of routing protocols in ad hoc wireless networks?"

db = get_db()
results = db.similarity_search_with_score(question, k=4)

for doc, distance in results:
    print(f"{doc.metadata['source']} | page {doc.metadata['page']} | similarity {1 - distance:.3f}")
    print(doc.page_content[:200].replace("\n", " "))
    print("-" * 40)