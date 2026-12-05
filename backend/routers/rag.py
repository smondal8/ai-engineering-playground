"""FastAPI endpoints for Module 5: Mini RAG Application."""

from fastapi import APIRouter, HTTPException

from backend.schemas.rag import (
    RAGQueryRequest,
    RAGQueryResponse,
    RAGStatusResponse,
)
from backend.services.rag_service import get_rag_status, run_rag_pipeline

router = APIRouter(prefix="/api/rag", tags=["Mini RAG"])


@router.get("/status", response_model=RAGStatusResponse)
def rag_status() -> RAGStatusResponse:
    """Return safe RAG configuration status without exposing any API key."""
    return get_rag_status()


@router.post("/query", response_model=RAGQueryResponse)
def rag_query(payload: RAGQueryRequest) -> RAGQueryResponse:
    """Run the complete RAG pipeline from question to retrieved context, prompt, and optional answer."""
    try:
        return run_rag_pipeline(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
