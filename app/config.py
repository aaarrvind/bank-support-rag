"""Central settings, read from environment variables (and a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    llm_model: str = os.getenv("LLM_MODEL", "claude-opus-5-5")
    judge_model: str = os.getenv("JUDGE_MODEL", "claude-opus-5-5")
    llm_effort: str = os.getenv("LLM_EFFORT", "low")

    embedding_backend: str = os.getenv("EMBEDDING_BACKEND", "fastembed")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    data_dir: Path = ROOT / os.getenv("DATA_DIR", "data/raw")
    chroma_dir: Path = ROOT / os.getenv("CHROMA_DIR", ".chroma")
    top_k: int = int(os.getenv("TOP_K", "4"))
    chunk_max_chars: int = int(os.getenv("CHUNK_MAX_CHARS", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))

    @property
    def collection_name(self) -> str:
        # One collection per embedding setup, so switching models never mixes vectors.
        safe = self.embedding_model.replace("/", "_").replace(".", "-")
        return f"support_{self.embedding_backend}_{safe}"[:60]


def get_settings() -> Settings:
    return Settings()
