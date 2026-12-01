# Nimbus Support Bot — RAG Demo

A Retrieval-Augmented Generation pipeline that answers customer-support
questions for **Nimbus**, a fictional cloud storage/file-sharing product
(demo only — not a real company). This doubles as the Day 8 practical
project:

1. Load the FAQ documents from `documents/` and split them into chunks.
2. Embed the chunks (`sentence-transformers`) and store them in a local vector index.
3. Retrieve the chunks most relevant to a support question (cosine similarity).
4. Pass the retrieved context to an LLM (Gemini) and generate a grounded answer.

## Setup

```
pip install -r requirements.txt
cp .env.example .env   # then add your GEMINI_API_KEY
```

Get a free Gemini API key at https://aistudio.google.com/apikey.

The embedding step runs fully locally (no API key needed). The generation step
needs an API key — without one, `rag.py` still runs and prints the retrieved
context instead of a generated answer.

## Run

```
python rag.py "Can I password protect a shared link, and which plans support it?"
python rag.py "I think someone else logged into my account, what should I do?"
python rag.py --rebuild "your question"   # re-index documents/ from scratch
```

The first run builds `vector_store.npz` (embeddings + chunk metadata); later
runs reuse it until you add new documents and pass `--rebuild`.

## Files

- `documents/` — Nimbus FAQ docs: billing & pricing, account & security, file
  sharing & storage, troubleshooting, integrations
- `rag.py` — the four-stage pipeline (chunking, embedding/storage, retrieval, generation)
- `vector_store.npz` — generated on first run, holds the embeddings and chunk text/metadata
- `demo.html` — a standalone writeup of the project (problem, pipeline diagram,
  two real example runs shown as terminal transcripts, tech notes). Open it
  directly in a browser, no server needed.

## Notes

- The embedding model (`all-MiniLM-L6-v2`) is English-only — queries in other
  languages retrieve poorly. Swap in a multilingual model (e.g.
  `paraphrase-multilingual-MiniLM-L12-v2`) in `rag.py` if you need non-English support.
- The vector store is a small numpy cosine-similarity index rather than a full
  vector DB engine (Chroma/Pinecone), since this machine's security policy
  blocks a native DLL that Chroma's current release pulls in via gRPC. The
  mechanics (embed → store → similarity search) are the same; swapping in a
  real vector DB later only means replacing `build_vector_store()` and `retrieve()`.
- Chunking is character-based with overlap (`CHUNK_SIZE=500`, `CHUNK_OVERLAP=50`
  in `rag.py`) — simple and good enough for short docs; swap in a sentence/token-aware
  splitter for larger or messier source material.
