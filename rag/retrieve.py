"""Retrieve sourced hotel passages through the persistent Chroma index."""
from __future__ import annotations

import os
from pathlib import Path
from rag.create_vectorstore import COLLECTION, DEFAULT_MODEL, DEFAULT_STORE, embed_texts

DEFAULT_MAX_DISTANCE = "0.565"


def get_retriever(persist_directory=DEFAULT_STORE, model=None):
    import chromadb
    path = Path(persist_directory)
    if not (path / "chroma.sqlite3").is_file():
        raise FileNotFoundError("Hotel index missing. Run python -m rag.create_vectorstore first.")
    client = chromadb.PersistentClient(path=str(path.resolve()))
    try:
        collection = client.get_collection(COLLECTION)
    except ValueError as exc:
        raise FileNotFoundError("Hotel collection missing; build the hotel index first.") from exc
    selected = model or os.getenv("HOTEL_EMBEDDING_MODEL", DEFAULT_MODEL)
    if (collection.metadata or {}).get("embedding_model") != selected:
        raise ValueError("Embedding model differs from the model used to build the hotel index")
    return collection


def retrieve_hotel_context(query, top_k=3, *, persist_directory=DEFAULT_STORE,
                           model=None, embedder=None, max_distance=None):
    """Return B's {status, passages:[{text, source}]} integration contract."""
    query = (query or "").strip()
    if not query:
        return {"status": "empty", "passages": []}
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    selected = model or os.getenv("HOTEL_EMBEDDING_MODEL", DEFAULT_MODEL)
    collection = get_retriever(persist_directory, selected)
    if not collection.count():
        return {"status": "empty", "passages": []}
    vectors = (embedder or (lambda texts: embed_texts(texts, selected)))([query])
    results = collection.query(query_embeddings=vectors, n_results=min(top_k, collection.count()),
                               include=["documents", "metadatas", "distances"])
    # Cosine distance cutoff is an adjustable heuristic, not a proof of relevance.
    cutoff = float(os.getenv("HOTEL_MAX_DISTANCE", DEFAULT_MAX_DISTANCE)) if max_distance is None else max_distance
    passages = []
    for text, meta, distance in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        if text and distance <= cutoff:
            passages.append({"text": text, "source": (meta or {}).get("source", "unknown")})
    return {"status": "ok" if passages else "empty", "passages": passages}
