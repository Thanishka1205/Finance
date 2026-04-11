"""
inspect_chroma.py - Peek inside your ChromaDB to see what's stored.
Run: python inspect_chroma.py
"""
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import json

PERSIST_DIR = "./chroma_db1"

def inspect(top_n: int = 5):
    print("Loading ChromaDB...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

    # --- Basic stats ---
    collection = db._collection
    total = collection.count()
    print(f"\n{'='*60}")
    print(f"  Total chunks stored in ChromaDB: {total}")
    print(f"{'='*60}")

    # --- Peek at first N documents ---
    result = collection.get(limit=top_n, include=["documents", "metadatas"])
    print(f"\n--- First {top_n} stored chunks ---\n")
    for idx, (doc, meta) in enumerate(zip(result["documents"], result["metadatas"]), 1):
        print(f"[{idx}] Metadata: {json.dumps(meta, indent=2)}")
        print(f"     Content : {doc[:300]}...")
        print()

    # --- Topic breakdown ---
    all_meta = collection.get(include=["metadatas"])["metadatas"]
    topics = {}
    statuses = {}
    years = {}
    for m in all_meta:
        t = m.get("topic", "Unknown")
        s = m.get("status", "Unknown")
        y = str(m.get("year_made", "Unknown"))
        topics[t] = topics.get(t, 0) + 1
        statuses[s] = statuses.get(s, 0) + 1
        years[y] = years.get(y, 0) + 1

    print(f"{'='*60}")
    print("  Chunks by Topic:")
    for k, v in sorted(topics.items(), key=lambda x: -x[1]):
        print(f"    {k:<25} : {v}")

    print(f"\n  Chunks by Status:")
    for k, v in sorted(statuses.items(), key=lambda x: -x[1]):
        print(f"    {k:<25} : {v}")

    print(f"\n  Chunks by Year:")
    for k, v in sorted(years.items()):
        print(f"    {k:<25} : {v}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    inspect(top_n=5)
