"""Build the vector index: load docs -> chunk -> embed -> store.

Usage:
    python -m app.ingest            # upsert into the existing index
    python -m app.ingest --reset    # rebuild from scratch
"""

from __future__ import annotations

import argparse
import time

from app.chunking import chunk_document, load_markdown_docs
from app.config import get_settings
from app.store import VectorStore


def build_index(reset: bool = False, store: VectorStore | None = None) -> VectorStore:
    settings = get_settings()
    store = store or VectorStore(settings)
    if reset:
        store.reset()

    docs = load_markdown_docs(settings.data_dir)
    chunks = [
        c
        for d in docs
        for c in chunk_document(d, settings.chunk_max_chars, settings.chunk_overlap)
    ]
    t0 = time.perf_counter()
    store.add_chunks(chunks)
    print(
        f"Indexed {len(docs)} docs -> {len(chunks)} chunks into '{settings.collection_name}' "
        f"({store.count()} total) in {time.perf_counter() - t0:.1f}s"
    )
    return store


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="drop and rebuild the collection")
    build_index(reset=parser.parse_args().reset)
