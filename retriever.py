"""
retriever.py – semantic search across all shards for a given PDF (or all PDFs)

Fan-out strategy
────────────────
When a PDF was sharded into N collections, we query every shard in parallel
(using a ThreadPoolExecutor) and merge the results by distance score, keeping
the global TOP_K best chunks.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import chromadb

import config
from ingest import get_client, load_manifest, list_ingested_pdfs, EMBEDDING_FN
from utils import collection_name_for_shard

logger = logging.getLogger(__name__)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _query_shard(
    client: chromadb.ClientAPI,
    col_name: str,
    query: str,
    top_k: int,
) -> list[dict]:
    """Query a single shard collection; return list of result dicts."""
    try:
        col = client.get_collection(name=col_name, embedding_function=EMBEDDING_FN)
        results = col.query(query_texts=[query], n_results=min(top_k, col.count()))
    except Exception as e:
        logger.warning("Shard %s query failed: %s", col_name, e)
        return []

    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({"text": doc, "metadata": meta, "distance": dist})
    return hits


def _merge_hits(all_hits: list[dict], top_k: int) -> list[dict]:
    """Sort by distance (ascending = more similar) and deduplicate."""
    seen  = set()
    dedup = []
    for hit in sorted(all_hits, key=lambda h: h["distance"]):
        key = hit["text"][:120]          # cheap dedup key
        if key not in seen:
            seen.add(key)
            dedup.append(hit)
        if len(dedup) >= top_k:
            break
    return dedup


# ── Public API ────────────────────────────────────────────────────────────────

def retrieve(
    query: str,
    pdf_id: str | None = None,
    top_k: int = config.TOP_K,
) -> list[dict]:
    """
    Search for chunks relevant to *query*.

    Parameters
    ----------
    query   : natural-language question
    pdf_id  : if given, restrict search to that PDF's shards only;
              if None, search across ALL ingested PDFs.
    top_k   : maximum number of results to return

    Returns
    -------
    List of dicts: [{"text": str, "metadata": dict, "distance": float}, ...]
    sorted best-first.
    """
    client = get_client()

    # Collect (col_name, shard_idx) pairs to query
    shard_specs: list[tuple[str, str]] = []   # (collection_name, label)

    if pdf_id:
        manifest = load_manifest(pdf_id)
        if not manifest:
            logger.warning("No manifest found for pdf_id=%s", pdf_id)
            return []
        base = f"pdf_{pdf_id}"
        for i in range(manifest["num_shards"]):
            shard_specs.append((collection_name_for_shard(base, i), f"shard {i}"))
    else:
        # All PDFs
        for info in list_ingested_pdfs():
            pid   = info["pdf_id"]
            base  = f"pdf_{pid}"
            n     = info.get("num_shards", 1)
            for i in range(n):
                shard_specs.append((collection_name_for_shard(base, i), f"{pid}:shard{i}"))

    if not shard_specs:
        return []

    # Fan-out in parallel (I/O-bound SQLite reads benefit from threads)
    all_hits: list[dict] = []
    workers = min(8, len(shard_specs))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_query_shard, client, col_name, query, top_k): label
            for col_name, label in shard_specs
        }
        for fut in as_completed(futures):
            label = futures[fut]
            try:
                hits = fut.result()
                all_hits.extend(hits)
            except Exception as e:
                logger.error("Error querying %s: %s", label, e)

    return _merge_hits(all_hits, top_k)


def format_context(hits: list[dict]) -> str:
    """Render retrieved chunks as a numbered context block for the LLM."""
    if not hits:
        return "No relevant context found."
    lines = []
    for i, hit in enumerate(hits, start=1):
        meta = hit["metadata"]
        src  = f"[{meta.get('filename','?')} – page {meta.get('page','?')}]"
        lines.append(f"--- Chunk {i} {src} ---\n{hit['text']}")
    return "\n\n".join(lines)
