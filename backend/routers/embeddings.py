"""FastAPI endpoints for Module 2: Embedding Explorer."""

from fastapi import APIRouter, HTTPException

from backend.schemas.embeddings import (
    EmbedAnalyzeRequest,
    EmbedAnalyzeResponse,
    PairwiseSimilarityRequest,
    PairwiseSimilarityResponse,
)
from backend.services.embedding_service import (
    analyze_embeddings,
    compute_pairwise_similarity,
)

router = APIRouter(prefix="/api/embeddings", tags=["Embeddings"])


@router.post("/analyze", response_model=EmbedAnalyzeResponse)
def analyze_endpoint(payload: EmbedAnalyzeRequest) -> EmbedAnalyzeResponse:
    """Embed sentences, compute cosine similarity matrix, and project to 2D PCA coordinates."""
    try:
        return analyze_embeddings(sentences=payload.sentences)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/pairwise", response_model=PairwiseSimilarityResponse)
def pairwise_endpoint(payload: PairwiseSimilarityRequest) -> PairwiseSimilarityResponse:
    """Compute cosine similarity, dot product, and Euclidean distance between two sentences."""
    try:
        return compute_pairwise_similarity(
            sentence_a=payload.sentence_a,
            sentence_b=payload.sentence_b,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
