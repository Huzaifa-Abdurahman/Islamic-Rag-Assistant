"""Quick retrieval smoke test against configured vector backend."""
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from retriever import db_stats, search, _embed_query

print("stats:", db_stats())
print("embed_dim:", len(_embed_query("prayer in congregation")))

cases = [
    ("hadith", "prayer in congregation"),
    ("quran", "Surah Al-Fatiha"),
    ("dua", "dua before sleeping"),
    ("fiqh", "ruling on wudu"),
]
ok = True
for intent, q in cases:
    chunks = search([q], intent=intent, n=3)
    print(f"{intent}: hits={len(chunks)}", end="")
    if chunks:
        c = chunks[0]
        print(f" top=({c['type']}, {c['score']}, {c['source'][:40]})")
    else:
        print(" FAIL")
        ok = False

raise SystemExit(0 if ok else 1)
