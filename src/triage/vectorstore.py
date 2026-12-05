"""Embed catalogue entries into ChromaDB and retrieve the closest request types.

Why these pieces:
- multilingual-e5-small: small (~470 MB), 384-dim, handles 100 languages, so a
  Spanish or Punjabi complaint lands near the right English catalogue entry.
  (Phase 1 used the English-only all-MiniLM-L6-v2; see eval/results.)
- Cosine similarity on normalized embeddings: standard for sentence embeddings.
- ChromaDB PersistentClient: the index lives on disk in data/chroma/, so we
  embed the catalogue once (`make index`) instead of on every run.
- We compute embeddings ourselves (not Chroma's built-in embedder) so the
  exact same model embeds both the catalogue and the queries.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from triage import config
from triage.catalog import CatalogEntry


@dataclass
class Candidate:
    request_type: str
    division: str
    description: str
    score: float  # cosine similarity, higher = closer (roughly 0..1 for this model)


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(config.EMBED_MODEL)


def _prefix(kind: str) -> str:
    """e5 models were trained with role labels: "query: " for what you search
    with, "passage: " for what you search through. Other models use none."""
    if "e5" in config.EMBED_MODEL.lower():
        return f"{kind}: "
    return ""


def embed(texts: list[str], kind: str = "query") -> list[list[float]]:
    """kind = "query" (a complaint) or "passage" (a catalogue entry)."""
    texts = [_prefix(kind) + t for t in texts]
    return get_embedder().encode(texts, normalize_embeddings=True).tolist()


def get_collection(chroma_dir: Path = config.CHROMA_DIR):
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        # Remember which model built the index (see the check in retrieve()).
        metadata={"hnsw:space": "cosine", "embed_model": config.EMBED_MODEL},
    )


def build_index(entries: list[CatalogEntry], chroma_dir: Path = config.CHROMA_DIR) -> int:
    """(Re)build the collection from scratch. Returns number of entries indexed."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    if config.COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION_NAME)  # rebuild = no stale entries
    collection = get_collection(chroma_dir)

    docs = [e.to_document() for e in entries]
    collection.add(
        ids=[f"type-{i:03d}" for i in range(len(entries))],
        documents=docs,
        embeddings=embed(docs, kind="passage"),
        metadatas=[
            {"request_type": e.request_type, "division": e.division, "description": e.description}
            for e in entries
        ],
    )
    return collection.count()


def retrieve(query: str, k: int = 5, chroma_dir: Path = config.CHROMA_DIR) -> list[Candidate]:
    """Return the k catalogue entries most similar to the complaint text, best first."""
    collection = get_collection(chroma_dir)
    if collection.count() == 0:
        raise RuntimeError("Vector index is empty. Run `make index` first.")
    # Vectors from two different models aren't comparable, even when both have
    # 384 numbers, so searching with the wrong model would silently give junk.
    built_with = (collection.metadata or {}).get("embed_model")
    if built_with != config.EMBED_MODEL:
        raise RuntimeError(
            f"Index was built with {built_with!r} but EMBED_MODEL is {config.EMBED_MODEL!r}. "
            "Rebuild it: python -m triage.build_index"
        )
    res = collection.query(query_embeddings=embed([query], kind="query"), n_results=k)
    return [
        Candidate(
            request_type=meta["request_type"],
            division=meta["division"],
            description=meta["description"],
            score=round(1 - dist, 4),  # Chroma returns cosine *distance*
        )
        for meta, dist in zip(res["metadatas"][0], res["distances"][0])
    ]
