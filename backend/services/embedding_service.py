"""Embedding generation and vector math service using sentence-transformers, NumPy, and scikit-learn."""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import get_settings
from backend.schemas.embeddings import (
    EmbedAnalyzeResponse,
    PairSummary,
    PairwiseSimilarityResponse,
    Point2D,
    SentenceVectorSummary,
)


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model."""
    resolved_name = model_name or get_settings().embedding_model_name
    return SentenceTransformer(resolved_name)


def validate_sentences(sentences: list[str], min_count: int = 1) -> list[str]:
    """Validate that sentence list meets minimum count and contains no blank items."""
    if len(sentences) < min_count:
        raise ValueError(f"Provide at least {min_count} sentence(s).")
    cleaned: list[str] = []
    for idx, text in enumerate(sentences, start=1):
        if not text or not text.strip():
            raise ValueError(f"Sentence #{idx} must not be empty.")
        cleaned.append(text.strip())
    return cleaned


def generate_embeddings(
    texts: list[str],
    model_name: str | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Encode a list of non-empty strings into real float32 embedding vectors."""
    cleaned = validate_sentences(texts, min_count=1)
    model = get_embedding_model(model_name)
    vectors = model.encode(
        cleaned,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def compute_cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Compute the pairwise cosine similarity matrix using scikit-learn."""
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Expected a 2D non-empty matrix of embedding vectors.")
    return cosine_similarity(vectors)


def compute_pairwise_similarity(
    sentence_a: str,
    sentence_b: str,
    model_name: str | None = None,
) -> PairwiseSimilarityResponse:
    """Compute cosine similarity, dot product, and Euclidean distance between two sentences."""
    resolved_name = model_name or get_settings().embedding_model_name
    cleaned = validate_sentences([sentence_a, sentence_b], min_count=2)
    vectors = generate_embeddings(cleaned, model_name=resolved_name, normalize=True)
    vec_a, vec_b = vectors[0], vectors[1]

    cos_sim = float(cosine_similarity(vec_a.reshape(1, -1), vec_b.reshape(1, -1))[0, 0])
    dot_prod = float(np.dot(vec_a, vec_b))
    euclid_dist = float(np.linalg.norm(vec_a - vec_b))

    return PairwiseSimilarityResponse(
        model_name=resolved_name,
        dimensions=int(vectors.shape[1]),
        sentence_a=cleaned[0],
        sentence_b=cleaned[1],
        cosine_similarity=round(cos_sim, 6),
        dot_product=round(dot_prod, 6),
        euclidean_distance=round(euclid_dist, 6),
        first_10_a=[round(float(v), 6) for v in vec_a[:10]],
        first_10_b=[round(float(v), 6) for v in vec_b[:10]],
    )


def _find_extreme_pairs(
    matrix: np.ndarray,
    sentences: list[str],
    labels: list[str],
) -> tuple[PairSummary, PairSummary]:
    """Identify the highest and lowest similarity distinct sentence pairs."""
    n = len(sentences)
    best_pair: tuple[int, int, float] | None = None
    worst_pair: tuple[int, int, float] | None = None

    for i in range(n):
        for j in range(i + 1, n):
            score = float(matrix[i, j])
            if best_pair is None or score > best_pair[2]:
                best_pair = (i, j, score)
            if worst_pair is None or score < worst_pair[2]:
                worst_pair = (i, j, score)

    assert best_pair is not None and worst_pair is not None

    def _to_summary(pair: tuple[int, int, float]) -> PairSummary:
        i, j, score = pair
        return PairSummary(
            index_a=i,
            index_b=j,
            label_a=labels[i],
            label_b=labels[j],
            sentence_a=sentences[i],
            sentence_b=sentences[j],
            cosine_similarity=round(score, 4),
        )

    return _to_summary(best_pair), _to_summary(worst_pair)


def _project_to_2d(
    vectors: np.ndarray,
    sentences: list[str],
    labels: list[str],
) -> tuple[list[Point2D], list[float]]:
    """Project high-dimensional embeddings into 2D using PCA for visualization."""
    n_samples, n_features = vectors.shape
    if np.allclose(vectors, vectors[0], atol=1e-7):
        points = [
            Point2D(
                index=idx,
                label=labels[idx],
                sentence=sentences[idx],
                x=0.0,
                y=0.0,
            )
            for idx in range(n_samples)
        ]
        return points, [0.0, 0.0]

    n_components = min(2, n_samples, n_features)
    pca = PCA(n_components=n_components, random_state=42)
    coords = np.nan_to_num(pca.fit_transform(vectors), nan=0.0, posinf=0.0, neginf=0.0)
    raw_ratios = np.nan_to_num(pca.explained_variance_ratio_, nan=0.0, posinf=0.0, neginf=0.0)
    variance_ratio = [round(float(r), 4) for r in raw_ratios]

    points: list[Point2D] = []
    for idx in range(n_samples):
        x = round(float(coords[idx, 0]), 5)
        y = round(float(coords[idx, 1]), 5) if n_components >= 2 else 0.0
        points.append(
            Point2D(
                index=idx,
                label=labels[idx],
                sentence=sentences[idx],
                x=x,
                y=y,
            )
        )
    return points, variance_ratio


def analyze_embeddings(
    sentences: list[str],
    model_name: str | None = None,
) -> EmbedAnalyzeResponse:
    """Generate real embeddings, similarity matrix, extreme pairs, and 2D PCA projection."""
    resolved_name = model_name or get_settings().embedding_model_name
    cleaned = validate_sentences(sentences, min_count=2)
    vectors = generate_embeddings(cleaned, model_name=resolved_name, normalize=True)
    dimensions = int(vectors.shape[1])

    labels = [f"S{idx + 1}" for idx in range(len(cleaned))]
    summaries = [
        SentenceVectorSummary(
            index=idx,
            label=labels[idx],
            sentence=cleaned[idx],
            dimensions=dimensions,
            l2_norm=round(float(np.linalg.norm(vectors[idx])), 6),
            first_10_values=[round(float(v), 6) for v in vectors[idx, :10]],
        )
        for idx in range(len(cleaned))
    ]

    matrix = compute_cosine_similarity_matrix(vectors)
    rounded_matrix = [
        [round(float(val), 4) for val in row]
        for row in matrix
    ]
    most_similar, least_similar = _find_extreme_pairs(matrix, cleaned, labels)
    points_2d, variance_ratio = _project_to_2d(vectors, cleaned, labels)

    return EmbedAnalyzeResponse(
        model_name=resolved_name,
        dimensions=dimensions,
        sentences=summaries,
        similarity_matrix=rounded_matrix,
        most_similar_pair=most_similar,
        least_similar_pair=least_similar,
        points_2d=points_2d,
        pca_explained_variance_ratio=variance_ratio,
        projection_method="PCA (2D projection from 384D)",
    )
