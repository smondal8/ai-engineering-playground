"""Unit and API tests for Stage 2: Embedding Explorer."""

from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.main import app
from backend.services.embedding_service import (
    analyze_embeddings,
    compute_cosine_similarity_matrix,
    compute_pairwise_similarity,
    generate_embeddings,
)

client = TestClient(app)


def test_generate_embeddings_shape_and_unit_norm() -> None:
    vectors = generate_embeddings(
        ["Spring Boot builds REST APIs.", "Baking bread requires yeast."]
    )
    assert vectors.shape == (2, 384)
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_pairwise_similarity_semantic_ordering() -> None:
    related = compute_pairwise_similarity(
        "How do I configure authentication in Spring Boot?",
        "Setting up security and login in a Java Spring service",
    )
    unrelated = compute_pairwise_similarity(
        "How do I configure authentication in Spring Boot?",
        "Preheat the oven to bake chocolate chip cookies.",
    )
    assert related.dimensions == 384
    assert len(related.first_10_a) == 10
    assert len(related.first_10_b) == 10
    assert related.cosine_similarity > unrelated.cosine_similarity
    assert related.cosine_similarity == pytest.approx(related.dot_product, abs=1e-4)


def test_analyze_embeddings_matrix_and_pca_2d() -> None:
    sentences = [
        "Spring Boot dependency injection wires Java beans.",
        "Angular uses dependency injection for frontend TypeScript services.",
        "Whisk flour, eggs, and sugar to make cake batter.",
    ]
    res = analyze_embeddings(sentences)

    assert res.dimensions == 384
    assert len(res.sentences) == 3
    for item in res.sentences:
        assert len(item.first_10_values) == 10
        assert item.l2_norm == pytest.approx(1.0, abs=1e-3)

    matrix = np.array(res.similarity_matrix)
    assert matrix.shape == (3, 3)
    assert np.allclose(np.diag(matrix), 1.0, atol=1e-3)
    assert np.allclose(matrix, matrix.T, atol=1e-4)

    assert res.most_similar_pair.label_a == "S1"
    assert res.most_similar_pair.label_b == "S2"
    assert len(res.points_2d) == 3
    assert len(res.pca_explained_variance_ratio) == 2


def test_embedding_validation_errors() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        generate_embeddings(["valid", "   "])

    with pytest.raises(ValueError, match="at least 2"):
        analyze_embeddings(["only one sentence"])

    with pytest.raises(ValueError, match="2D non-empty"):
        compute_cosine_similarity_matrix(np.empty((0, 384)))


def test_api_embeddings_endpoints() -> None:
    analyze_resp = client.post(
        "/api/embeddings/analyze",
        json={
            "sentences": [
                "REST APIs exchange JSON over HTTP.",
                "GraphQL and REST are web API styles.",
                "Mountain hiking requires sturdy boots.",
            ]
        },
    )
    assert analyze_resp.status_code == 200
    data = analyze_resp.json()
    assert data["dimensions"] == 384
    assert len(data["similarity_matrix"]) == 3
    assert len(data["points_2d"]) == 3

    pair_resp = client.post(
        "/api/embeddings/pairwise",
        json={
            "sentence_a": "Python FastAPI service",
            "sentence_b": "Java Spring Boot microservice",
        },
    )
    assert pair_resp.status_code == 200
    assert -1.0 <= pair_resp.json()["cosine_similarity"] <= 1.0


def test_api_embeddings_error_handling() -> None:
    blank_resp = client.post(
        "/api/embeddings/analyze",
        json={"sentences": ["valid sentence", "   "]},
    )
    assert blank_resp.status_code == 400

    short_resp = client.post(
        "/api/embeddings/analyze",
        json={"sentences": ["only one"]},
    )
    assert short_resp.status_code == 422

    pair_blank = client.post(
        "/api/embeddings/pairwise",
        json={"sentence_a": "", "sentence_b": "hello"},
    )
    assert pair_blank.status_code == 400


def test_api_embeddings_identical_sentences_no_pca_nan_500() -> None:
    """Regression test for issue #2: identical sentences must not crash PCA with NaN."""
    resp = client.post(
        "/api/embeddings/analyze",
        json={"sentences": ["Spring Boot REST API", "Spring Boot REST API"]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["pca_explained_variance_ratio"] == [0.0, 0.0]
    assert all(pt["x"] == 0.0 and pt["y"] == 0.0 for pt in data["points_2d"])
    assert data["most_similar_pair"]["cosine_similarity"] == pytest.approx(1.0, abs=1e-3)
