"""FastAPI service.

    uvicorn app.main:app --reload
    open http://localhost:8000/docs
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import get_settings
from app.generator import Generator
from app.store import VectorStore


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=4, ge=1, le=20)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=4, ge=1, le=20)


class Source(BaseModel):
    doc_id: str
    title: str
    section: str
    source: str
    score: float
    text: str | None = None


class SearchResponse(BaseModel):
    results: list[Source]


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    sources: list[Source]
    model: str
    refused: bool
    latency_ms: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.store = VectorStore(settings)
    if app.state.store.count() == 0:
        print("WARNING: vector index is empty. Run `python -m app.ingest --reset` first.")
    app.state.generator = None  # created on first /chat so /search works without credentials
    app.state.settings = settings
    yield


app = FastAPI(title="Bank Support RAG Assistant", version="0.1.0", lifespan=lifespan)


def _generator(request: Request) -> Generator:
    if request.app.state.generator is None:
        request.app.state.generator = Generator(request.app.state.settings)
    return request.app.state.generator


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "indexed_chunks": request.app.state.store.count()}


@app.post("/search", response_model=SearchResponse)
def search(body: SearchRequest, request: Request):
    hits = request.app.state.store.search(body.query, body.k)
    return SearchResponse(
        results=[Source(**{**h.__dict__, "text": h.text}) for h in hits]
    )


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):
    t0 = time.perf_counter()
    hits = request.app.state.store.search(body.question, body.k)
    if not hits:
        raise HTTPException(503, "Index is empty. Run `python -m app.ingest --reset`.")
    ans = _generator(request).answer(body.question, hits)
    return ChatResponse(
        answer=ans.text,
        citations=ans.citations,
        sources=[Source(**{**h.__dict__, "text": None}) for h in hits],
        model=ans.model,
        refused=ans.refused,
        latency_ms=int((time.perf_counter() - t0) * 1000),
    )
