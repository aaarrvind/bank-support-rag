import pytest
from fastapi.testclient import TestClient

from app.generator import Answer, extract_citations


@pytest.fixture(scope="module")
def client():
    from app.ingest import build_index
    from app.main import app

    build_index(reset=True)
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["indexed_chunks"] > 0


def test_search_finds_relevant_article(client):
    r = client.post("/search", json={"query": "how do I freeze my card", "k": 3})
    assert r.status_code == 200
    doc_ids = [h["doc_id"] for h in r.json()["results"]]
    assert "card-freeze-lost-card" in doc_ids


def test_chat_with_stubbed_llm(client):
    class FakeGenerator:
        def answer(self, question, chunks):
            return Answer(text="Freeze it in the app [card-freeze-lost-card].",
                          citations=["card-freeze-lost-card"], model="fake")

    client.app.state.generator = FakeGenerator()
    r = client.post("/chat", json={"question": "I lost my card"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"] == ["card-freeze-lost-card"]
    assert len(body["sources"]) > 0


def test_extract_citations_drops_invented_ids():
    text = "Yes [a]. Also [b] and [a] and [made-up]."
    assert extract_citations(text, {"a", "b"}) == ["a", "b"]
