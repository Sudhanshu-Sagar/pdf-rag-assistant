import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR  = os.path.join(BASE_DIR, "uploads")
CHROMA_DIR  = os.path.join(BASE_DIR, "chroma_db")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

# ── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE          = 800      # characters per chunk
CHUNK_OVERLAP       = 150      # overlap between consecutive chunks

# ── ChromaDB limits & batching ───────────────────────────────────────────────
# ChromaDB's default SQLite build starts degrading around 40 000 documents.
# We keep each *collection* under MAX_DOCS_PER_COLLECTION and create multiple
# collections (shards) when a PDF produces more chunks than that.
MAX_DOCS_PER_COLLECTION = 40_000
CHROMA_BATCH_SIZE       = 500   # how many docs to upsert in one call

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K = 5  # number of chunks to retrieve per query

# ── Ollama ───────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "llama3")

# ── Embedding ─────────────────────────────────────────────────────────────────
# "local"  → sentence-transformers (all-MiniLM-L6-v2, free, runs on CPU)
# "ollama" → uses Ollama's /api/embeddings endpoint (same host as LLM)
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "local")
EMBEDDING_MODEL   = os.getenv("EMBEDDING_MODEL",   "all-MiniLM-L6-v2")
