# PDF RAG Assistant – with Large-PDF Sharding

A local Retrieval-Augmented Generation (RAG) system that:
- Ingests PDFs of **any size** into ChromaDB
- Automatically shards large PDFs to avoid ChromaDB limits
- Queries across all shards in parallel for fast retrieval
- Answers questions via a local **Ollama** LLM with streaming

---

## Architecture

```
User
 │
 ▼
app.py  (Streamlit UI)
 │
 ├── ingest.py     PDF → chunks → ChromaDB shard(s)
 ├── retriever.py  Fan-out query across all shards → merge → TOP_K chunks
 ├── llm.py        Ollama streaming client
 ├── prompt.py     RAG + condense prompt templates
 └── config.py     All settings

ChromaDB on disk (chroma_db/)
 ├── pdf_manifests          ← tracks shard count per PDF
 ├── pdf_<id>_s00           ← shard 0 (up to 40 000 chunks)
 ├── pdf_<id>_s01           ← shard 1 (overflow)
 └── ...
```

## Large-PDF Handling

### The Problem
ChromaDB's default SQLite backend starts producing errors and slow queries
once a single collection exceeds ~40 000 documents. A 1 000-page PDF with
default chunk settings can easily produce 5 000–20 000 chunks; a 5 000-page
PDF can exceed 100 000.

### The Solution: Automatic Sharding

| Phase | Detail |
|-------|--------|
| **Ingest** | After extracting all chunks, `math.ceil(total_chunks / MAX_DOCS_PER_COLLECTION)` shards are created. Each shard is a separate ChromaDB collection named `pdf_<id>_s00`, `_s01`, … |
| **Batch upsert** | Within each shard, chunks are upserted in batches of 500 to avoid SQLite write timeouts. |
| **Manifest** | A lightweight `pdf_manifests` collection stores shard count + metadata so the retriever knows how many shards to query. |
| **Retrieve** | `retriever.py` fans out queries to all shards in parallel (ThreadPoolExecutor), merges results by distance, and returns the global TOP_K best chunks. |
| **Delete** | `delete_pdf()` removes every shard collection + the manifest entry. |

### Tuneable knobs (`config.py`)
```python
CHUNK_SIZE               = 800    # chars per chunk
CHUNK_OVERLAP            = 150    # overlap between chunks
MAX_DOCS_PER_COLLECTION  = 40_000 # ChromaDB shard limit
CHROMA_BATCH_SIZE        = 500    # upsert batch size
TOP_K                    = 5      # chunks returned per query
```

For very large PDFs on machines with plenty of RAM you can raise
`MAX_DOCS_PER_COLLECTION` to 100 000. On resource-constrained machines
lower it to 10 000–20 000.

---

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start Ollama
```bash
ollama serve
ollama pull llama3   # or any model you prefer
```

### 3. Run
```bash
streamlit run app.py
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3` | Default model tag |
| `EMBEDDING_BACKEND` | `local` | `local` (sentence-transformers) or `ollama` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Embedding model name |

---

## File Layout
```
vector_db_project/
├── app.py           Streamlit UI
├── ingest.py        PDF ingestion + sharding
├── retriever.py     Multi-shard fan-out retrieval
├── llm.py           Ollama streaming client
├── prompt.py        Prompt templates
├── config.py        All settings
├── utils.py         Collection name helpers
├── requirements.txt
├── uploads/         Uploaded PDFs (auto-created)
└── chroma_db/       Persistent ChromaDB data (auto-created)
```
