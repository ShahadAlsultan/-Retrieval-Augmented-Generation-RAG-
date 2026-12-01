"""
Basic RAG (Retrieval-Augmented Generation) pipeline.

Stages, matching the Day 8 practical project:
  1. Load documents and split them into chunks.
  2. Generate embeddings for the chunks and store them in a vector database.
  3. Retrieve relevant chunks for a user query.
  4. Pass the retrieved context to an LLM and generate a grounded answer.

The vector store here is a small numpy-backed cosine-similarity index persisted
to disk as a .npz file, instead of a full vector DB engine like Chroma or
Pinecone. It demonstrates the same embed -> store -> search mechanics without
pulling in extra infrastructure; swapping it for Chroma/Pinecone later only
means replacing build_vector_store() and retrieve().

Usage:
    python rag.py "What is the deepest point in the ocean?"
    python rag.py "How many bones are in the human body?" --k 2
    python rag.py --rebuild "your question"   # force re-indexing of documents/
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

DOCS_DIR = Path(__file__).parent / "documents"
STORE_PATH = Path(__file__).parent / "vector_store.npz"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


# ---------------------------------------------------------------------------
# Stage 1: Load documents and split them into chunks
# ---------------------------------------------------------------------------

def load_documents(docs_dir: Path) -> list[dict]:
    documents = []
    for path in sorted(docs_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        documents.append({"source": path.name, "text": text})
    return documents


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def load_and_chunk_documents(docs_dir: Path) -> list[dict]:
    chunks = []
    for doc in load_documents(docs_dir):
        for i, chunk in enumerate(chunk_text(doc["text"])):
            chunks.append({
                "id": f"{doc['source']}::{i}",
                "text": chunk,
                "source": doc["source"],
            })
    return chunks


# ---------------------------------------------------------------------------
# Stage 2: Generate embeddings and store them in a vector store
# ---------------------------------------------------------------------------

def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def build_vector_store(chunks: list[dict], model: SentenceTransformer, rebuild: bool = False) -> dict:
    if STORE_PATH.exists() and not rebuild:
        data = np.load(STORE_PATH, allow_pickle=True)
        return {
            "embeddings": data["embeddings"],
            "chunks": json.loads(str(data["chunks_json"])),
        }

    embeddings = model.encode([c["text"] for c in chunks], normalize_embeddings=True)
    np.savez(
        STORE_PATH,
        embeddings=embeddings,
        chunks_json=json.dumps(chunks),
    )
    return {"embeddings": embeddings, "chunks": chunks}


# ---------------------------------------------------------------------------
# Stage 3: Retrieve relevant chunks for a query
# ---------------------------------------------------------------------------

def retrieve(query: str, store: dict, model: SentenceTransformer, k: int = 3) -> list[dict]:
    query_embedding = model.encode([query], normalize_embeddings=True)[0]
    similarities = store["embeddings"] @ query_embedding
    top_k_idx = np.argsort(similarities)[::-1][:k]

    retrieved = []
    for idx in top_k_idx:
        chunk = store["chunks"][idx]
        retrieved.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "similarity": float(similarities[idx]),
        })
    return retrieved


# ---------------------------------------------------------------------------
# Stage 4: Pass retrieved context to an LLM and generate a grounded answer
# ---------------------------------------------------------------------------

def generate_answer(query: str, retrieved_chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{c['source']}]\n{c['text']}" for c in retrieved_chunks
    )
    prompt = (
        "Answer the question using only the context below. "
        "If the context doesn't contain the answer, say so explicitly.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}"
    )

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "[No GEMINI_API_KEY set — skipping generation. Retrieved context above is what would be sent to the LLM.]"

    from google import genai

    client = genai.Client(api_key=api_key)
    model = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Basic RAG pipeline")
    parser.add_argument("query", help="Question to ask")
    parser.add_argument("--k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the vector index")
    args = parser.parse_args()

    print("Loading and chunking documents...")
    chunks = load_and_chunk_documents(DOCS_DIR)
    print(f"  {len(chunks)} chunks from {len(list(DOCS_DIR.glob('*.txt')))} documents")

    print("Loading embedding model and building vector store...")
    model = get_embedding_model()
    store = build_vector_store(chunks, model, rebuild=args.rebuild)

    print(f"\nQuery: {args.query}")
    print("Retrieving relevant chunks...")
    retrieved = retrieve(args.query, store, model, k=args.k)
    for r in retrieved:
        print(f"  - [{r['source']}] (similarity={r['similarity']:.4f}) {r['text'][:80]}...")

    print("\nGenerating grounded answer...")
    answer = generate_answer(args.query, retrieved)
    print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    main()
