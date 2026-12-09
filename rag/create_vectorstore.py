"""Build a persistent Chroma index using the course's explicit embedding approach."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv
from rag.load_documents import DEFAULT_DOCUMENTS, PROJECT_ROOT, load_hotel_documents

load_dotenv(PROJECT_ROOT / ".env")
DEFAULT_STORE = PROJECT_ROOT / "vectorstore"
COLLECTION = "hotel_documents"
DEFAULT_MODEL = "openai/text-embedding-3-large"


def split_documents(documents, chunk_size=500, overlap=100):
    """Split text into overlapping character chunks, keeping source metadata."""
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")
    chunks = []
    for doc in documents:
        text = doc["text"]
        for start in range(0, len(text), chunk_size - overlap):
            part = text[start:start + chunk_size].strip()
            if part:
                chunks.append({"text": part, "source": doc["source"]})
            if start + chunk_size >= len(text):
                break
    return chunks


def embed_texts(texts, model=DEFAULT_MODEL):
    """Call an OpenAI embedding model through OpenRouter's embeddings endpoint."""
    from openai import OpenAI
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key or api_key == "your_openrouter_api_key_here":
        raise RuntimeError("OPENROUTER_API_KEY is required for OpenRouter embeddings")
    # Return a provider error before the outer MCP timeout; no hidden retries.
    client = OpenAI(api_key=api_key,
                    base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
                    timeout=12.0, max_retries=0)
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]


def build_vectorstore(data_dir=DEFAULT_DOCUMENTS, persist_directory=DEFAULT_STORE,
                      chunk_size=500, overlap=100, model=DEFAULT_MODEL,
                      replace=False, embedder=None):
    import chromadb
    documents = load_hotel_documents(data_dir)
    chunks = split_documents(documents, chunk_size, overlap)
    # Finish embedding before touching a previously built index.
    embeddings = (embedder or (lambda texts: embed_texts(texts, model)))([c["text"] for c in chunks])
    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count does not match chunk count")
    client = chromadb.PersistentClient(path=str(Path(persist_directory).resolve()))
    existing = {c.name for c in client.list_collections()}
    if COLLECTION in existing:
        if not replace:
            raise FileExistsError("Index already exists. Use --replace to rebuild it.")
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        name=COLLECTION, metadata={"hnsw:space": "cosine", "embedding_model": model}
    )
    collection.add(ids=[f"chunk-{i}" for i in range(len(chunks))],
                   documents=[c["text"] for c in chunks],
                   metadatas=[{"source": c["source"]} for c in chunks], embeddings=embeddings)
    return {"documents": len(documents), "chunks": len(chunks), "path": str(Path(persist_directory).resolve()), "model": model}


def main():
    parser = argparse.ArgumentParser(description="Build the fictional hotel Chroma index")
    parser.add_argument("--replace", action="store_true", help="Replace the existing hotel index")
    parser.add_argument("--data-dir", default=str(DEFAULT_DOCUMENTS))
    parser.add_argument("--store", default=str(DEFAULT_STORE))
    parser.add_argument("--model", default=os.getenv("HOTEL_EMBEDDING_MODEL", DEFAULT_MODEL))
    args = parser.parse_args()
    summary = build_vectorstore(args.data_dir, args.store, model=args.model, replace=args.replace)
    print(f"Built index: {summary['documents']} documents, {summary['chunks']} chunks, model={summary['model']}, path={summary['path']}")


if __name__ == "__main__":
    main()
