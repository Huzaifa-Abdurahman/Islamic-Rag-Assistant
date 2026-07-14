"""
retriever.py — 2-stage hybrid retrieval engine.
Stage 1: Metadata-filtered vector search (Pinecone primary, Chroma fallback)
Stage 2: Re-rank by keyword overlap + source quality + grade + semantic score

ZERO HALLUCINATION — only returns verified database content.
"""
from __future__ import annotations

import os
import re

from pathlib import Path

from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv()  # also allow process cwd / shell env

from config import (
    CHROMA_PATH, COLLECTION_NAME, MIN_SCORE_THRESHOLD,
    MIN_CHUNK_LENGTH, NOISE_PATTERNS, MAX_CONTEXT_CHARS,
    INTENT_TYPE_FILTER, SOURCE_PRIORITY, GRADE_SCORES,
    INTENT_FIQH, INTENT_DUA, INTENT_HADITH,
    INTENT_QURAN, INTENT_TAFSEER, INTENT_MIXED, INTENT_GENERAL,
    VECTOR_BACKEND, PINECONE_INDEX,
)

_collection = None
_pinecone_index = None
_embedder = None
_active_backend: str | None = None


def _get_embedder():
    """
    Query embedder must match ingest: all-MiniLM-L6-v2 (384-d).
    Prefer Chroma DefaultEmbeddingFunction; fall back to sentence-transformers
    when onnxruntime is broken (common on some Windows / Python builds).
    """
    global _embedder
    if _embedder is not None:
        return _embedder

    # Probe Chroma ONNX embedder
    try:
        ef = embedding_functions.DefaultEmbeddingFunction()
        _ = ef(["ping"])
        _embedder = ("chroma", ef)
        return _embedder
    except Exception:
        pass

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    _embedder = ("st", model)
    return _embedder


def _embed_query(text: str) -> list[float]:
    kind, engine = _get_embedder()
    if kind == "chroma":
        vecs = engine([text])
        return [float(x) for x in vecs[0]]
    vec = engine.encode(text, normalize_embeddings=False)
    return [float(x) for x in vec]


def get_collection():
    """Lazy Chroma collection (fallback / legacy)."""
    global _collection
    if _collection is None:
        import chromadb
        ef = _get_embedder()
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = client.get_collection(
            name=COLLECTION_NAME, embedding_function=ef
        )
    return _collection


def get_pinecone_index():
    """Lazy Pinecone index handle."""
    global _pinecone_index
    if _pinecone_index is None:
        from pinecone import Pinecone
        api_key = os.getenv("PINECONE_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY missing")
        pc = Pinecone(api_key=api_key)
        _pinecone_index = pc.Index(PINECONE_INDEX)
    return _pinecone_index


def _resolve_backend() -> str:
    """Pick pinecone or chroma once; prefer configured backend."""
    global _active_backend
    if _active_backend:
        return _active_backend

    prefer = VECTOR_BACKEND if VECTOR_BACKEND in ("pinecone", "chroma") else "pinecone"

    if prefer == "pinecone":
        try:
            idx = get_pinecone_index()
            stats = idx.describe_index_stats()
            total = getattr(stats, "total_vector_count", None)
            if total is None and isinstance(stats, dict):
                total = stats.get("total_vector_count", 0)
            if int(total or 0) > 0:
                _active_backend = "pinecone"
                return _active_backend
        except Exception:
            pass
        # Fall back to Chroma if available
        try:
            col = get_collection()
            if col.count() > 0:
                _active_backend = "chroma"
                return _active_backend
        except Exception:
            pass
        _active_backend = "pinecone"  # keep attempted backend for error reporting
        return _active_backend

    # prefer chroma
    try:
        col = get_collection()
        if col.count() > 0:
            _active_backend = "chroma"
            return _active_backend
    except Exception:
        pass
    try:
        get_pinecone_index()
        _active_backend = "pinecone"
        return _active_backend
    except Exception:
        _active_backend = "chroma"
        return _active_backend


# ═══════════════════════════════════════════════════════
#  STAGE 1 HELPERS
# ═══════════════════════════════════════════════════════

def _validate_chunk(doc: str, meta: dict) -> bool:
    """Strict validation — reject invalid/noise chunks."""
    if not isinstance(meta, dict):
        return False
    if not meta.get("source") or not meta.get("type"):
        return False
    if not doc or len(doc.strip()) < MIN_CHUNK_LENGTH:
        return False
    doc_lower = doc.lower().strip()
    for pattern in NOISE_PATTERNS:
        if pattern in doc_lower and len(doc.strip()) < 250:
            return False
    return True


def _build_pinecone_filter(intent: str, source_filter: str) -> dict | None:
    """Pinecone metadata filter (same intent rules as before)."""
    ui_map = {
        "Hadith Only":       {"type": {"$eq": "hadith"}},
        "Quran Only":        {"type": {"$eq": "quran"}},
        "Dua Only":          {"type": {"$eq": "dua"}},
        "Hadith Qudsi Only": {"type": {"$eq": "hadith_qudsi"}},
        "Tafseer Only":      {"type": {"$eq": "tafseer"}},
        "Fiqh Only":         {"type": {"$eq": "fiqh"}},
    }
    if source_filter in ui_map:
        return ui_map[source_filter]

    if intent == INTENT_DUA:
        return {"type": {"$eq": "dua"}}
    if intent == INTENT_QURAN:
        return {"type": {"$eq": "quran"}}
    if intent == INTENT_TAFSEER:
        return {"type": {"$in": ["tafseer", "quran"]}}
    if intent == INTENT_HADITH:
        return {"type": {"$in": ["hadith", "hadith_qudsi"]}}
    if intent == INTENT_FIQH:
        return {"type": {"$in": ["fiqh", "hadith"]}}
    return None


def _build_where_filter(intent: str, source_filter: str) -> dict | None:
    """ChromaDB metadata filter (legacy fallback)."""
    ui_map = {
        "Hadith Only":       {"type": "hadith"},
        "Quran Only":        {"type": "quran"},
        "Dua Only":          {"type": "dua"},
        "Hadith Qudsi Only": {"type": "hadith_qudsi"},
        "Tafseer Only":      {"type": "tafseer"},
        "Fiqh Only":         {"type": "fiqh"},
    }
    if source_filter in ui_map:
        return ui_map[source_filter]

    if intent == INTENT_DUA:
        return {"type": "dua"}
    if intent == INTENT_QURAN:
        return {"type": "quran"}
    if intent == INTENT_TAFSEER:
        return {"$or": [{"type": "tafseer"}, {"type": "quran"}]}
    if intent == INTENT_HADITH:
        return {"$or": [{"type": "hadith"}, {"type": "hadith_qudsi"}]}
    if intent == INTENT_FIQH:
        return {"$or": [{"type": "fiqh"}, {"type": "hadith"}]}
    return None


def _chunk_from_meta(doc: str, meta: dict, score: float) -> dict:
    return {
        "text":          doc,
        "source":        str(meta.get("source", "Unknown")),
        "hadith_number": str(meta.get("hadith_number",
                             meta.get("idInBook",
                             meta.get("number", "?")))),
        "grade":         str(meta.get("grade", "")),
        "type":          str(meta.get("type", "text")),
        "score":         score,
        "chapter":       str(meta.get("chapter",
                             meta.get("chapter_name", ""))),
        "has_arabic":    str(meta.get("has_arabic", "no")),
        "surah":         str(meta.get("surah", "")),
        "ayah":          str(meta.get("ayah", "")),
    }


# ═══════════════════════════════════════════════════════
#  STAGE 2 — RE-RANKING
# ═══════════════════════════════════════════════════════

def _keyword_overlap_score(text: str, query: str) -> float:
    query_words = set(re.findall(r'\b\w{3,}\b', query.lower()))
    text_words  = set(re.findall(r'\b\w{3,}\b', text.lower()))
    if not query_words:
        return 0.0
    overlap = query_words & text_words
    return (len(overlap) / len(query_words)) * 15.0


def _exact_phrase_score(text: str, query: str) -> float:
    q = query.lower().strip()
    t = text.lower()
    words = q.split()
    if len(words) >= 3:
        for i in range(len(words) - 2):
            phrase = " ".join(words[i:i+3])
            if phrase in t:
                return 10.0
    return 0.0


def _source_quality_score(chunk: dict, intent: str) -> float:
    score = 0.0
    ctype = chunk.get("type", "")
    grade = str(chunk.get("grade", "")).lower().strip()

    priority = SOURCE_PRIORITY.get(ctype, 7)
    score += (8 - priority) * 2.0

    expected = INTENT_TYPE_FILTER.get(intent, [])
    if expected and ctype in expected:
        if ctype == expected[0]:
            score += 20.0
        else:
            score += 8.0
    elif expected and ctype not in expected:
        score -= 15.0

    for grade_key, grade_boost in GRADE_SCORES.items():
        if grade_key in grade:
            score += grade_boost
            break

    if chunk.get("has_arabic") == "yes":
        score += 3.0

    text_len = len(chunk.get("text", ""))
    if text_len > 500:
        score += 3.0
    elif text_len > 300:
        score += 1.5
    elif text_len < 150:
        score -= 2.0

    return score


def _rerank(chunks: list, original_query: str, intent: str) -> list:
    for c in chunks:
        semantic  = c["score"]
        keyword   = _keyword_overlap_score(c["text"], original_query)
        phrase    = _exact_phrase_score(c["text"], original_query)
        quality   = _source_quality_score(c, intent)
        c["final_score"] = round(semantic + keyword + phrase + quality, 2)

    chunks.sort(key=lambda x: x["final_score"], reverse=True)
    return chunks


def _deduplicate(chunks: list) -> list:
    seen_arabic = set()
    seen_ref    = set()
    out = []
    for c in chunks:
        text = c.get("text", "")

        ar_match = re.search(r'\[Arabic\]\n(.{30,})', text, re.DOTALL)
        if ar_match:
            ar_fp = ar_match.group(1)[:80].strip()
            if ar_fp in seen_arabic:
                continue
            seen_arabic.add(ar_fp)

        ref_key = f"{c.get('source','')}_{c.get('hadith_number','')}"
        if ref_key and ref_key not in ("_?", "_None", "_") and ref_key in seen_ref:
            continue
        seen_ref.add(ref_key)
        out.append(c)
    return out


# ═══════════════════════════════════════════════════════
#  STAGE 1 — BACKEND QUERIES
# ═══════════════════════════════════════════════════════

def _search_pinecone(queries: list, intent: str, n_candidates: int,
                     source_filter: str, seen_fp: dict) -> None:
    index = get_pinecone_index()
    filt = _build_pinecone_filter(intent, source_filter)

    for query in queries:
        try:
            vector = _embed_query(query)
        except Exception:
            continue

        kwargs = dict(
            vector=vector,
            top_k=n_candidates,
            include_metadata=True,
        )
        if filt:
            kwargs["filter"] = filt

        try:
            results = index.query(**kwargs)
        except Exception:
            if intent in (INTENT_MIXED, INTENT_GENERAL, "general") and filt:
                kwargs.pop("filter", None)
                try:
                    results = index.query(**kwargs)
                except Exception:
                    continue
            else:
                continue

        matches = getattr(results, "matches", None) or []
        for m in matches:
            meta = dict(getattr(m, "metadata", None) or {})
            doc = meta.pop("text", "") or ""
            # Pinecone cosine similarity → same 0–100 scale as Chroma path
            raw = float(getattr(m, "score", 0.0) or 0.0)
            score = round(raw * 100, 1)

            if score < MIN_SCORE_THRESHOLD:
                continue
            if not _validate_chunk(doc, meta):
                continue

            fp = doc[:100].strip()
            if fp not in seen_fp or score > seen_fp[fp]["score"]:
                seen_fp[fp] = _chunk_from_meta(doc, meta, score)


def _search_chroma(queries: list, intent: str, n_candidates: int,
                   source_filter: str, seen_fp: dict) -> None:
    col = get_collection()
    where = _build_where_filter(intent, source_filter)

    for query in queries:
        kwargs = dict(
            query_texts=[query],
            n_results=n_candidates,
            include=["documents", "distances", "metadatas"]
        )
        if where:
            kwargs["where"] = where

        try:
            results = col.query(**kwargs)
        except Exception:
            if intent in (INTENT_MIXED, INTENT_GENERAL, "general"):
                kwargs.pop("where", None)
                try:
                    results = col.query(**kwargs)
                except Exception:
                    continue
            else:
                continue

        docs      = results.get("documents",  [[]])[0] or []
        distances = results.get("distances",  [[]])[0] or []
        metadatas = results.get("metadatas",  [[]])[0] or []

        for doc, dist, meta in zip(docs, distances, metadatas):
            if not isinstance(meta, dict):
                meta = {}
            score = round((1 - dist) * 100, 1)
            if score < MIN_SCORE_THRESHOLD:
                continue
            if not _validate_chunk(doc, meta):
                continue
            fp = doc[:100].strip()
            if fp not in seen_fp or score > seen_fp[fp]["score"]:
                seen_fp[fp] = _chunk_from_meta(doc, meta, score)


# ═══════════════════════════════════════════════════════
#  MAIN SEARCH FUNCTION
# ═══════════════════════════════════════════════════════

def search(queries: list, intent: str, n: int = 7,
           source_filter: str = "All Sources") -> list:
    """
    2-stage hybrid retrieval:
    Stage 1 — metadata-filtered vector search (top 20 candidates)
    Stage 2 — re-rank by keyword + quality + grade + semantic score → top n
    """
    backend = _resolve_backend()
    seen_fp: dict = {}
    n_candidates = 20

    try:
        if backend == "pinecone":
            _search_pinecone(queries, intent, n_candidates, source_filter, seen_fp)
        else:
            col = get_collection()
            if col.count() == 0:
                return []
            n_candidates = min(20, col.count())
            _search_chroma(queries, intent, n_candidates, source_filter, seen_fp)
    except Exception:
        return []

    if not seen_fp:
        return []

    candidates = list(seen_fp.values())
    candidates = _rerank(candidates, queries[0], intent)
    candidates = _deduplicate(candidates)
    return candidates[:n]


def format_context(chunks: list) -> str:
    """Format retrieved chunks separated by type."""
    groups = {}
    for c in chunks:
        t = c.get("type", "text")
        groups.setdefault(t, []).append(c)

    type_labels = {
        "quran":        "QURAN CONTEXT",
        "tafseer":      "TAFSEER CONTEXT",
        "hadith_qudsi": "HADITH QUDSI CONTEXT",
        "hadith":       "HADITH CONTEXT",
        "fiqh":         "FIQH CONTEXT",
        "dua":          "DUA / DHIKR CONTEXT",
    }

    type_order = ["quran", "tafseer", "hadith_qudsi", "hadith", "fiqh", "dua"]
    remaining  = [t for t in groups if t not in type_order]

    sections = []
    for t in type_order + remaining:
        if t not in groups:
            continue
        label   = type_labels.get(t, t.upper() + " CONTEXT")
        section = [f"{'═'*55}", f"[{label}]", f"{'═'*55}"]

        for i, c in enumerate(groups[t]):
            lines = [f"\n[Source {i+1}]"]
            lines.append(f"Book    : {c['source']}")
            ref = c.get("hadith_number", "")
            if ref and ref not in ("?", "None", ""):
                lines.append(f"Ref     : #{ref}")
            surah = c.get("surah", "")
            ayah  = c.get("ayah", "")
            if surah and surah not in ("", "None"):
                lines.append(f"Verse   : {surah}:{ayah}")
            chapter = c.get("chapter", "")
            if chapter and chapter not in ("", "None"):
                lines.append(f"Chapter : {chapter[:60]}")
            grade = c.get("grade", "")
            lines.append(f"Grade   : {grade if grade and grade not in ('','None') else 'Not specified'}")
            lines.append(f"Type    : {c['type']}")
            lines.append(f"Match   : {c['score']}%")
            lines.append("")
            lines.append(c["text"])
            section.append("\n".join(lines))

        sections.append("\n".join(section))

    context = "\n\n".join(sections)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n\n[...truncated...]"
    return context


def db_stats() -> dict:
    try:
        backend = _resolve_backend()
        if backend == "pinecone":
            idx = get_pinecone_index()
            stats = idx.describe_index_stats()
            total = getattr(stats, "total_vector_count", None)
            if total is None and isinstance(stats, dict):
                total = stats.get("total_vector_count", 0)
            return {
                "total": int(total or 0),
                "ready": int(total or 0) > 0,
                "backend": "pinecone",
                "index": PINECONE_INDEX,
            }
        col = get_collection()
        return {
            "total": col.count(),
            "ready": True,
            "backend": "chroma",
        }
    except Exception as e:
        return {"total": 0, "ready": False, "error": str(e), "backend": VECTOR_BACKEND}
