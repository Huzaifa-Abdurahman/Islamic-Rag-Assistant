"""
Migrate existing ChromaDB vectors → Pinecone (no re-embedding).

Usage (local or EC2):
  python migrate_chroma_to_pinecone.py

Env:
  PINECONE_API_KEY   (required)
  CHROMA_PATH        default: ./chroma_db
  PINECONE_INDEX     default: islamic-texts
  PINECONE_CLOUD     default: aws
  PINECONE_REGION    default: eu-west-1
"""
from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv

load_dotenv()

import chromadb
from pinecone import Pinecone, ServerlessSpec

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
COLLECTION = os.getenv("CHROMA_COLLECTION", "islamic_texts")
INDEX_NAME = os.getenv("PINECONE_INDEX", "islamic-texts")
CLOUD = os.getenv("PINECONE_CLOUD", "aws")
REGION = os.getenv("PINECONE_REGION", "us-east-1")
PAGE = int(os.getenv("MIGRATE_PAGE", "200"))
UPSERT_BATCH = int(os.getenv("MIGRATE_UPSERT_BATCH", "100"))
# Pinecone metadata soft limit ~40KB; keep text under this
MAX_TEXT_CHARS = int(os.getenv("MIGRATE_MAX_TEXT_CHARS", "35000"))


def _to_python(v: Any) -> Any:
    """Convert numpy / non-JSON types to plain Python."""
    if v is None:
        return None
    if isinstance(v, (str, bool)):
        return v
    if isinstance(v, int) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return float(v)
    # numpy scalars expose .item()
    item = getattr(v, "item", None)
    if callable(item):
        try:
            return _to_python(item())
        except Exception:
            pass
    return str(v)


def _clean_meta(meta: dict | None, text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        cleaned = _to_python(v)
        if cleaned is None:
            continue
        out[str(k)] = cleaned
    # Store document body for RAG answers
    out["text"] = (text or "")[:MAX_TEXT_CHARS]
    return out


def ensure_index(pc: Pinecone, dim: int) -> None:
    names = {i.name for i in pc.list_indexes()}
    if INDEX_NAME in names:
        print(f"Index exists: {INDEX_NAME}")
        return
    print(f"Creating index {INDEX_NAME} dim={dim} metric=cosine {CLOUD}/{REGION}")
    pc.create_index(
        name=INDEX_NAME,
        dimension=dim,
        metric="cosine",
        spec=ServerlessSpec(cloud=CLOUD, region=REGION),
    )
    # Wait until ready
    for _ in range(60):
        desc = pc.describe_index(INDEX_NAME)
        status = getattr(desc, "status", None)
        ready = False
        if isinstance(status, dict):
            ready = bool(status.get("ready"))
        else:
            ready = bool(getattr(status, "ready", False))
        if ready:
            break
        time.sleep(2)
    print("Index ready.")


def main() -> None:
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("PINECONE_API_KEY missing in environment / .env")

    print(f"Chroma path: {CHROMA_PATH}")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    col = client.get_collection(COLLECTION)
    total = col.count()
    print(f"Chroma collection '{COLLECTION}': {total:,} docs")

    # Probe dimension
    probe = col.get(limit=1, include=["embeddings"])
    if not probe["ids"]:
        raise SystemExit("Chroma collection is empty")
    dim = len(probe["embeddings"][0])
    print(f"Embedding dim: {dim}")

    pc = Pinecone(api_key=api_key)
    ensure_index(pc, dim)
    index = pc.Index(INDEX_NAME)

    offset = 0
    migrated = 0
    skipped = 0
    t0 = time.time()

    while offset < total:
        batch = col.get(
            include=["embeddings", "documents", "metadatas"],
            limit=PAGE,
            offset=offset,
        )
        ids = batch["ids"] or []
        if not ids:
            break

        vectors = []
        for i, _id in enumerate(ids):
            emb = batch["embeddings"][i]
            if emb is None:
                skipped += 1
                continue
            doc = batch["documents"][i] or ""
            meta = _clean_meta(batch["metadatas"][i], doc)
            # Pinecone IDs: keep original Chroma IDs
            values = [float(x) for x in emb]
            vectors.append({"id": str(_id), "values": values, "metadata": meta})

        if vectors:
            # Upsert in smaller chunks to avoid request size limits
            for j in range(0, len(vectors), UPSERT_BATCH):
                chunk = vectors[j : j + UPSERT_BATCH]
                index.upsert(vectors=chunk)
                migrated += len(chunk)

        offset += len(ids)
        elapsed = max(time.time() - t0, 0.001)
        rate = migrated / elapsed
        print(
            f"  progress {min(offset, total):,}/{total:,}  "
            f"upserted={migrated:,}  skipped={skipped}  "
            f"{rate:.0f} vec/s"
        )

    stats = index.describe_index_stats()
    print("\nDone.")
    print(f"Upserted: {migrated:,}  skipped: {skipped}")
    print(f"Pinecone stats: {stats}")


if __name__ == "__main__":
    main()
