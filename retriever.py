import json
import os
import faiss
import numpy as np
from ingest import model, INDEX_PATH, CHUNKS_PATH


def search_index(query: str, top_k: int = 3) -> list[dict]:
    if not os.path.exists(INDEX_PATH) or not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError("No index found. Upload a PDF first.")

    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Embed query with the exact same normalized model
    query_vec = model.encode([query], normalize_embeddings=True)
    query_vec = np.array(query_vec, dtype="float32")

    scores, indices = index.search(query_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            results.append({
                "chunk": chunks[idx],
                "similarity_score": round(float(score), 4),
            })

    return results