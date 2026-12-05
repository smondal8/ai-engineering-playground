"""Unit and API tests for Stage 5: Mini RAG Application."""

from fastapi.testclient import TestClient
import pytest

from backend.config import get_settings
from backend.main import app
from backend.schemas.rag import RAGQueryRequest
from backend.services.rag_service import get_rag_status, run_rag_pipeline

client = TestClient(app)


def test_rag_pipeline_without_api_key_returns_context_and_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "")
    get_settings.cache_clear()

    status = get_rag_status()
    assert status.llm_configured is False

    res = run_rag_pipeline(
        RAGQueryRequest(
            question="How do backend APIs verify user identity without server session memory?",
            top_k=3,
            source_mode="knowledge_base",
        )
    )
    assert res.tokenization.token_count > 0
    assert res.query_embedding.dimensions == 384
    assert len(res.query_embedding.first_10_values) == 10
    assert len(res.retrieved_chunks) == 3
    assert res.retrieved_chunks[0].source_id == "doc-01"
    assert "[doc-01]" in res.constructed_context
    assert "[doc-01]" in res.final_prompt_text
    assert res.prompt_token_count > res.tokenization.token_count
    assert res.llm_configured is False
    assert res.llm_status == "not_configured"
    assert res.generated_answer is None


def test_rag_pipeline_custom_document_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "")
    get_settings.cache_clear()

    custom_doc = (
        "Kafka consumers read partitioned commit logs asynchronously for event-driven resilience. " * 6
        + "Redis cache-aside reduces PostgreSQL load using a 300-second TTL. " * 6
    )
    res = run_rag_pipeline(
        RAGQueryRequest(
            question="How does Redis reduce PostgreSQL load?",
            top_k=2,
            source_mode="custom_document",
            custom_text=custom_doc,
            chunk_size=40,
            chunk_overlap=10,
        )
    )
    assert len(res.retrieved_chunks) == 2
    assert any("Redis" in ch.content for ch in res.retrieved_chunks)
    assert res.llm_status == "not_configured"


def test_rag_never_exposes_api_key_in_responses_or_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_value = "sk-super-secret-test-key-12345"
    monkeypatch.setenv("LLM_API_KEY", secret_value)
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9/v1")
    get_settings.cache_clear()

    try:
        status_resp = client.get("/api/rag/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["llm_configured"] is True
        assert secret_value not in status_resp.text

        query_resp = client.post(
            "/api/rag/query",
            json={"question": "How does JWT work?", "top_k": 2},
        )
        assert query_resp.status_code == 200
        data = query_resp.json()
        assert data["llm_status"] == "error"
        assert secret_value not in query_resp.text
    finally:
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("LLM_BASE_URL", raising=False)
        get_settings.cache_clear()


def test_rag_optional_llm_success_path_with_mocked_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test-only")
    get_settings.cache_clear()
    monkeypatch.setattr(
        "backend.services.rag_service._call_openai_compatible_llm",
        lambda system_prompt, user_prompt: "JWT enables stateless verification [doc-01].",
    )

    try:
        res = run_rag_pipeline(
            RAGQueryRequest(question="How does JWT enable stateless auth?", top_k=2)
        )
        assert res.llm_status == "generated"
        assert res.generated_answer == "JWT enables stateless verification [doc-01]."
        assert any("[doc-01]" in ref for ref in res.source_references)
    finally:
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        get_settings.cache_clear()


def test_rag_validation_errors() -> None:
    empty_q = client.post("/api/rag/query", json={"question": "   ", "top_k": 3})
    assert empty_q.status_code == 400

    empty_custom = client.post(
        "/api/rag/query",
        json={
            "question": "What is in the doc?",
            "source_mode": "custom_document",
            "custom_text": "   ",
        },
    )
    assert empty_custom.status_code == 400

    bad_k = client.post("/api/rag/query", json={"question": "JWT?", "top_k": 0})
    assert bad_k.status_code == 422


def test_rag_handles_literal_special_token_markers() -> None:
    """Regression test for issue #3 across RAG & chunking."""
    resp = client.post(
        "/api/rag/query",
        json={
            "question": "Why does <|endoftext|> appear in training docs?",
            "source_mode": "custom_document",
            "custom_text": "Special marker <|endoftext|> separates documents. " * 6,
            "chunk_size": 30,
            "chunk_overlap": 5,
            "top_k": 2,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["tokenization"]["token_count"] > 0
