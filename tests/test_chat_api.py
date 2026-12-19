import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import main
from app.rag.llm import ChatProvider, LLMError
from app.rag.rag_pipeline import INSUFFICIENT


QUESTION = "How should I inspect fabric?"
TEXT = "Inspect both sides of the fabric under bright light."
CHUNK = {
    "source_filename": "Quality SOP.pdf",
    "page_number": 7,
    "total_pages": 10,
    "chunk_index": 0,
    "chunk_id": "sample-7",
    "text": TEXT,
    "character_count": len(TEXT),
    "similarity": 0.82,
}


@pytest.fixture
def client(monkeypatch):
    store = Mock()
    store.search.return_value = [CHUNK]
    monkeypatch.setattr(main, "VectorStore", lambda: store)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("LLM_MODEL", "demo")
    with TestClient(main.app) as api:
        yield api


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_returns_verified_answer_and_citations(client, monkeypatch):
    reply = json.dumps({"excerpts": [{"id": 1, "text": TEXT}]})
    monkeypatch.setattr(ChatProvider, "generate", Mock(return_value=reply))
    response = client.post("/api/chat", json={"question": f"  {QUESTION} "})
    assert response.status_code == 200
    assert response.json() == {
        "question": QUESTION,
        "answer": f"{TEXT} [Quality SOP.pdf, p. 7]",
        "sources": [{"source_filename": "Quality SOP.pdf", "page_number": 7}],
        "retrieved_chunks": [CHUNK],
        "similarities": [0.82],
    }


@pytest.mark.parametrize("question", ["", "  \t "])
def test_blank_question(client, question):
    assert client.post("/api/chat", json={"question": question}).status_code == 422
    client.app.state.store.search.assert_not_called()


def test_empty_index(client):
    client.app.state.store.search.return_value = []
    response = client.post("/api/chat", json={"question": QUESTION})
    assert response.status_code == 200
    result = response.json()
    assert result["answer"] == INSUFFICIENT
    assert result["sources"] == result["retrieved_chunks"] == result["similarities"] == []


def test_provider_unavailable(client, monkeypatch):
    monkeypatch.setattr(ChatProvider, "generate", Mock(side_effect=LLMError("Start Ollama.")))
    response = client.post("/api/chat", json={"question": QUESTION})
    assert response.status_code == 503
    assert response.json() == {"detail": "Start Ollama."}
