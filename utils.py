"""
Utility helpers shared across modules.
"""
import re
import hashlib


def sanitize_collection_name(name: str) -> str:
    """
    ChromaDB collection names must:
      • be 3–63 characters
      • start and end with an alphanumeric character
      • contain only alphanumerics, underscores, or hyphens
      • not contain two consecutive periods
    """
    # Replace any forbidden char with underscore
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
    # Collapse runs of underscores
    name = re.sub(r"_+", "_", name)
    # Strip leading/trailing underscores or hyphens
    name = name.strip("_-")
    # Enforce max length (leave room for shard suffix)
    name = name[:55]
    # Ensure min length
    if len(name) < 3:
        name = name + "_db"
    return name


def collection_name_for_shard(base_name: str, shard_idx: int) -> str:
    """Return a per-shard collection name like `my_pdf_s00`."""
    safe = sanitize_collection_name(base_name)
    return f"{safe}_s{shard_idx:02d}"


def short_hash(text: str, length: int = 8) -> str:
    """Return the first `length` hex chars of the MD5 of *text*."""
    return hashlib.md5(text.encode()).hexdigest()[:length]


def estimate_chunks(total_chars: int, chunk_size: int, overlap: int) -> int:
    """Rough upper-bound on number of chunks produced from *total_chars*."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")
    stride = chunk_size - overlap
    return max(1, (total_chars - overlap + stride - 1) // stride)
