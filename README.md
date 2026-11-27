# Local Context-Aware RAG API

An offline, zero-cost Retrieval-Augmented Generation (RAG) semantic search API built with **FastAPI**, **PyMuPDF**, **Sentence Transformers**, and **FAISS**. Upload any PDF document and query it in natural language over HTTP.

## Features
- **PDF Ingestion & Overlapping Chunking:** Extracts raw text via PyMuPDF (`fitz`) and splits it into 500-character chunks with a 100-character overlap to preserve cross-boundary context.
- **Local Dense Embeddings:** Encodes text into 384-dimensional normalized vectors using `all-MiniLM-L6-v2` (~80 MB) completely offline on CPU.
- **Cosine Similarity Search:** Uses FAISS `IndexFlatIP` on L2-normalized embeddings for fast Top-$k$ semantic retrieval.
- **REST API:** Clean FastAPI endpoints (`POST /upload` and `POST /query`) with automatic Swagger UI documentation.

## Tech Stack
- **Framework:** FastAPI, Uvicorn, Pydantic
- **PDF Processing:** PyMuPDF (`fitz`)
- **Embeddings & Vector Search:** Sentence Transformers (`all-MiniLM-L6-v2`), FAISS (`faiss-cpu`), NumPy

## Project Structure
```text
├── main.py            # FastAPI routes (/upload, /query)
├── ingest.py          # PDF extraction, overlapping chunker, FAISS index builder
├── retriever.py       # Query embedding and Top-k FAISS similarity search
├── requirements.txt   # Python dependencies
└── .gitignore