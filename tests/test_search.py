"""Unit and API tests for Stage 3: Semantic Search."""

from fastapi.testclient import TestClient
import pytest

from backend.data.knowledge_base import SAMPLE_DOCUMENTS
from backend.main import app
from backend.schemas.search import DocumentInput
from backend.services.retrieval_service import (
    ingest_kb_documents,
    list_kb_documents,
    reset_kb_documents,
    search_knowledge_base,
)
from backend.services.vector_store import InMemoryVectorStore, VectorRecord

client = TestClient(app)


def test_sample_knowledge_base_has_at_least_15_documents() -> None:
    assert len(SAMPLE_DOCUMENTS) >= 15
    docs = list_kb_documents()
    assert len(docs) >= 15


def test_semantic_search_finds_synonym_match_over_keyword() -> None:
    reset_kb_documents()
    # Paraphrased query avoiding exact acronyms ("JWT", "Authorization", "Bearer")
    res = search_knowledge_base(
        query="How do I verify user logins without keeping session state in server memory?",
        top_k=3,
    )
    assert res.total_documents == len(SAMPLE_DOCUMENTS)
    assert len(res.semantic_results) == 3
    assert res.semantic_results[0].doc_id == "doc-01"
    assert res.semantic_results[0].score > 0.35


def test_keyword_search_returns_matched_terms_or_empty_on_zero_overlap() -> None:
    store = InMemoryVectorStore()
    store.add_records(
        [
            VectorRecord("d1", "PostgreSQL B-Tree indexing speeds up database queries."),
            VectorRecord("d2", "Baking sourdough bread requires patience and starter."),
        ]
    )
    hits = store.keyword_search("database queries", top_k=2)
    assert len(hits) == 1
    assert hits[0].record.item_id == "d1"
    assert "database" in hits[0].matched_terms

    no_hits = store.keyword_search("astronomy telescope nebula", top_k=2)
    assert no_hits == []


def test_ingest_and_reset_knowledge_base() -> None:
    reset_kb_documents()
    initial_count = len(list_kb_documents())

    ingest_res = ingest_kb_documents(
        [
            DocumentInput(
                title="GraphQL Federation",
                category="Backend",
                content="GraphQL Federation composes multiple subgraphs behind a single router.",
            )
        ]
    )
    assert ingest_res.ingested_count == 1
    assert ingest_res.total_documents == initial_count + 1
    assert ingest_res.dimensions == 384

    search_res = search_knowledge_base("unified schema across multiple subgraphs", top_k=2)
    assert search_res.semantic_results[0].title == "GraphQL Federation"

    reset_res = reset_kb_documents()
    assert reset_res.total_documents == initial_count


def test_search_validation_errors() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        search_knowledge_base("   ", top_k=3)

    with pytest.raises(ValueError, match="top_k must be at least 1"):
        search_knowledge_base("Spring Boot", top_k=0)

    with pytest.raises(ValueError, match="Document title must not be empty"):
        ingest_kb_documents([DocumentInput(title="  ", content="Valid body")])


def test_api_search_endpoints_and_errors() -> None:
    reset_resp = client.post("/api/search/reset")
    assert reset_resp.status_code == 200

    docs_resp = client.get("/api/search/documents")
    assert docs_resp.status_code == 200
    assert len(docs_resp.json()) >= 15

    query_resp = client.post(
        "/api/search/query",
        json={"query": "How do I stop traffic spikes from overwhelming my API?", "top_k": 3},
    )
    assert query_resp.status_code == 200
    qdata = query_resp.json()
    assert len(qdata["semantic_results"]) == 3
    assert qdata["semantic_results"][0]["doc_id"] == "doc-07"

    bad_query = client.post("/api/search/query", json={"query": "   ", "top_k": 3})
    assert bad_query.status_code == 400

    bad_k = client.post("/api/search/query", json={"query": "Spring Boot", "top_k": 0})
    assert bad_k.status_code == 422

    bad_ingest = client.post(
        "/api/search/ingest",
        json={"documents": [{"title": "Valid", "content": "   "}]},
    )
    assert bad_ingest.status_code == 400
