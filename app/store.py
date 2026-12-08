"""Vector store wrapper around a local, persistent ChromaDB collection.

We compute embeddings ourselves (see embeddings.py) and hand Chroma plain
vectors. That keeps the embedding step visible and swappable, instead of
hidden inside Chroma's default embedding function.
"""

from __future__ import annotations

from dataclasses import dataclass

import chromadb

from app.chunking import Chunk
from app.config import Settings
from app.embeddings import Embedder, get_embedder


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    source: str
    score: float  # cosine similarity, higher is better


class VectorStore:
    def __init__(self, settings: Settings, embedder: Embedder | None = None):
        self.settings = settings
        self.embedder = embedder or get_embedder(settings.embedding_backend, settings.embedding_model)
        self.client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self.collection = self._get_collection()

    def _get_collection(self):
        return self.client.get_or_create_collection(
            name=self.settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.settings.collection_name)
        except Exception:
            pass
        self.collection = self._get_collection()

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=self.embedder.embed_passages([c.text for c in batch]),
                metadatas=[
                    {"doc_id": c.doc_id, "title": c.title, "section": c.section, "source": c.source}
                    for c in batch
                ],
            )

    def count(self) -> int:
        return self.collection.count()

    def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        k = k or self.settings.top_k
        res = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for cid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    section=meta["section"],
                    text=doc,
                    source=meta["source"],
                    score=round(1.0 - dist, 4),
                )
            )
        return out
