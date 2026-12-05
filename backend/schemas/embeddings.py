"""Pydantic schemas for Module 2: Embedding Explorer."""

from pydantic import BaseModel, Field


class EmbedAnalyzeRequest(BaseModel):
    """Request to embed and analyze multiple sentences."""

    sentences: list[str] = Field(
        ...,
        min_length=2,
        max_length=20,
        description="Two to twenty sentences to embed and compare.",
    )


class PairwiseSimilarityRequest(BaseModel):
    """Request to compute similarity metrics between two sentences."""

    sentence_a: str = Field(..., description="First sentence.")
    sentence_b: str = Field(..., description="Second sentence.")


class SentenceVectorSummary(BaseModel):
    """Summary of one sentence's embedding vector."""

    index: int
    label: str
    sentence: str
    dimensions: int
    l2_norm: float
    first_10_values: list[float]


class PairSummary(BaseModel):
    """Similarity summary for a pair of sentences."""

    index_a: int
    index_b: int
    label_a: str
    label_b: str
    sentence_a: str
    sentence_b: str
    cosine_similarity: float


class Point2D(BaseModel):
    """2D PCA projection coordinates for one sentence."""

    index: int
    label: str
    sentence: str
    x: float
    y: float


class EmbedAnalyzeResponse(BaseModel):
    """Full embedding analysis including matrix and 2D PCA coordinates."""

    model_name: str
    dimensions: int
    sentences: list[SentenceVectorSummary]
    similarity_matrix: list[list[float]]
    most_similar_pair: PairSummary
    least_similar_pair: PairSummary
    points_2d: list[Point2D]
    pca_explained_variance_ratio: list[float]
    projection_method: str


class PairwiseSimilarityResponse(BaseModel):
    """Detailed vector comparison between two sentences."""

    model_name: str
    dimensions: int
    sentence_a: str
    sentence_b: str
    cosine_similarity: float
    dot_product: float
    euclidean_distance: float
    first_10_a: list[float]
    first_10_b: list[float]
