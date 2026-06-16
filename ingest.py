"""
ingest.py – PDF → chunks → ChromaDB (with large-PDF sharding)

Large-PDF strategy
──────────────────
ChromaDB's embedded SQLite backend becomes unreliable when a single
collection approaches ~40 000 documents (slow queries, OOM on some
machines, occasional write errors).

Solution: we shard automatically.
  • Every PDF gets one *or more* ChromaDB collections.
  • A lightweight JSON manifest (stored in the `pdf_manifests` collection)
    records how many shards exist for each PDF so the retriever can fan-out
    queries across all of them.
  • Each shard holds at most MAX_DOCS_PER_COLLECTION chunks.
"""

import os
import json
import math
import time
import logging
from pathlib import Path
from typing import Generator

import chromadb
from chromadb.config import Settings

import config
from utils import collection_name_for_shard, short_hash

logger = logging.getLogger(__name__)

# ── Embedding function ────────────────────────────────────────────────────────

def _build_embedding_fn():
    if config.EMBEDDING_BACKEND == "local":
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        return SentenceTransformerEmbeddingFunction(model_name=config.EMBEDDING_MODEL)
    elif config.EMBEDDING_BACKEND == "ollama":
        from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
        return OllamaEmbeddingFunction(
            url=f"{config.OLLAMA_BASE_URL}/api/embeddings",
            model_name=config.EMBEDDING_MODEL,
        )
    else:
        raise ValueError(f"Unknown EMBEDDING_BACKEND: {config.EMBEDDING_BACKEND!r}")


EMBEDDING_FN = _build_embedding_fn()

# ── ChromaDB client (shared) ──────────────────────────────────────────────────

_client: chromadb.ClientAPI | None = None


def get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=config.CHROMA_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
    return _client


# ── Manifest helpers ──────────────────────────────────────────────────────────

MANIFEST_COLLECTION = "pdf_manifests"


def _get_manifest_collection():
    client = get_client()
    return client.get_or_create_collection(
        name=MANIFEST_COLLECTION,
        metadata={"description": "Tracks shard count per ingested PDF"},
    )


def save_manifest(pdf_id: str, num_shards: int, metadata: dict):
    col = _get_manifest_collection()
    doc = json.dumps({"num_shards": num_shards, **metadata})
    col.upsert(ids=[pdf_id], documents=[doc])


def load_manifest(pdf_id: str) -> dict | None:
    col = _get_manifest_collection()
    try:
        result = col.get(ids=[pdf_id])
        if result["documents"]:
            return json.loads(result["documents"][0])
    except Exception:
        pass
    return None


def list_ingested_pdfs() -> list[dict]:
    """Return all manifests as a list of dicts (includes pdf_id)."""
    col = _get_manifest_collection()
    result = col.get()
    out = []
    for pid, doc in zip(result["ids"], result["documents"]):
        info = json.loads(doc)
        info["pdf_id"] = pid
        out.append(info)
    return out


# ── Text extraction ───────────────────────────────────────────────────────────

def extract_text_by_page(pdf_path: str) -> Generator[tuple[int, str], None, None]:
    """
    Yield (page_number, page_text) for every page.
    Uses pdfplumber (best for mixed text/tables) with pypdf as fallback.
    """
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                yield i, text
        return
    except Exception as e:
        logger.warning("pdfplumber failed (%s), falling back to pypdf", e)

    from pypdf import PdfReader
    reader = PdfReader(pdf_path)
    for i, page in enumerate(reader.pages, start=1):
        yield i, page.extract_text() or ""


# ── Chunking ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split *text* into overlapping chunks."""
    if not text.strip():
        return []
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


# ── Core ingestion ────────────────────────────────────────────────────────────

def ingest_pdf(pdf_path: str, progress_callback=None) -> dict:
    """
    Ingest *pdf_path* into ChromaDB.

    Returns a summary dict:
      {
        "pdf_id": str,
        "filename": str,
        "total_pages": int,
        "total_chunks": int,
        "num_shards": int,
        "already_existed": bool,
      }
    """
    pdf_path = str(pdf_path)
    filename = Path(pdf_path).name
    pdf_id   = short_hash(filename + str(os.path.getsize(pdf_path)))

    # ── Check if already ingested ─────────────────────────────────────────────
    manifest = load_manifest(pdf_id)
    if manifest:
        return {
            "pdf_id": pdf_id,
            "filename": filename,
            "total_pages": manifest.get("total_pages", 0),
            "total_chunks": manifest.get("total_chunks", 0),
            "num_shards": manifest["num_shards"],
            "already_existed": True,
        }

    # ── Extract + chunk ───────────────────────────────────────────────────────
    all_chunks:    list[str] = []
    all_ids:       list[str] = []
    all_metadatas: list[dict] = []
    total_pages = 0

    for page_num, page_text in extract_text_by_page(pdf_path):
        total_pages = page_num
        for idx, chunk in enumerate(
            chunk_text(page_text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        ):
            chunk_id = f"{pdf_id}_p{page_num}_c{idx}"
            all_chunks.append(chunk)
            all_ids.append(chunk_id)
            all_metadatas.append({
                "pdf_id":   pdf_id,
                "filename": filename,
                "page":     page_num,
                "chunk":    idx,
            })

        if progress_callback:
            progress_callback(page_num, total_pages, len(all_chunks))

    total_chunks = len(all_chunks)
    if total_chunks == 0:
        raise ValueError(f"No text could be extracted from {filename!r}. "
                         "The PDF may be scanned/image-only.")

    # ── Shard assignment ──────────────────────────────────────────────────────
    num_shards = math.ceil(total_chunks / config.MAX_DOCS_PER_COLLECTION)
    client     = get_client()
    base_name  = f"pdf_{pdf_id}"

    for shard_idx in range(num_shards):
        lo = shard_idx * config.MAX_DOCS_PER_COLLECTION
        hi = lo + config.MAX_DOCS_PER_COLLECTION

        shard_chunks    = all_chunks[lo:hi]
        shard_ids       = all_ids[lo:hi]
        shard_metadatas = all_metadatas[lo:hi]

        col_name = collection_name_for_shard(base_name, shard_idx)
        collection = client.get_or_create_collection(
            name=col_name,
            embedding_function=EMBEDDING_FN,
            metadata={"pdf_id": pdf_id, "shard": shard_idx},
        )

        # Upsert in safe batches to avoid SQLite write limits
        for batch_start in range(0, len(shard_chunks), config.CHROMA_BATCH_SIZE):
            b_end = batch_start + config.CHROMA_BATCH_SIZE
            collection.upsert(
                documents=shard_chunks[batch_start:b_end],
                ids=shard_ids[batch_start:b_end],
                metadatas=shard_metadatas[batch_start:b_end],
            )
            logger.info(
                "Shard %d/%d – upserted batch %d–%d",
                shard_idx + 1, num_shards, batch_start, b_end,
            )

    # ── Persist manifest ──────────────────────────────────────────────────────
    save_manifest(pdf_id, num_shards, {
        "filename":     filename,
        "total_pages":  total_pages,
        "total_chunks": total_chunks,
        "ingested_at":  time.strftime("%Y-%m-%dT%H:%M:%S"),
    })

    return {
        "pdf_id":          pdf_id,
        "filename":        filename,
        "total_pages":     total_pages,
        "total_chunks":    total_chunks,
        "num_shards":      num_shards,
        "already_existed": False,
    }


def delete_pdf(pdf_id: str) -> bool:
    """Remove all shard collections and the manifest for *pdf_id*."""
    manifest = load_manifest(pdf_id)
    if not manifest:
        return False

    client    = get_client()
    base_name = f"pdf_{pdf_id}"

    for shard_idx in range(manifest["num_shards"]):
        col_name = collection_name_for_shard(base_name, shard_idx)
        try:
            client.delete_collection(col_name)
        except Exception as e:
            logger.warning("Could not delete collection %s: %s", col_name, e)

    # Remove from manifest
    _get_manifest_collection().delete(ids=[pdf_id])
    return True
