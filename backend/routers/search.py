"""FastAPI endpoints for Module 3: Semantic Search."""

from fastapi import APIRouter, HTTPException

from backend.schemas.search import (
    DocumentItem,
    IngestDocumentsRequest,
    IngestDocumentsResponse,
    SearchComparisonResponse,
    SearchRequest,
)
from backend.services.retrieval_service import (
    ingest_kb_documents,
    list_kb_documents,
    reset_kb_documents,
    search_knowledge_base,
)

router = APIRouter(prefix="/api/search", tags=["Semantic Search"])


@router.get("/documents", response_model=list[DocumentItem])
def get_documents() -> list[DocumentItem]:
    """List all documents currently stored in the in-memory knowledge base."""
    return list_kb_documents()


@router.post("/ingest", response_model=IngestDocumentsResponse)
def ingest_documents(payload: IngestDocumentsRequest) -> IngestDocumentsResponse:
    """Ingest custom documents into the in-memory vector store."""
    try:
        return ingest_kb_documents(
            documents=payload.documents,
            replace_existing=payload.replace_existing,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/reset", response_model=IngestDocumentsResponse)
def reset_documents() -> IngestDocumentsResponse:
    """Reset the in-memory knowledge base to the default 18 sample documents."""
    return reset_kb_documents()


@router.post("/query", response_model=SearchComparisonResponse)
def query_documents(payload: SearchRequest) -> SearchComparisonResponse:
    """Run Top-K semantic search alongside TF-IDF keyword search."""
    try:
        return search_knowledge_base(query=payload.query, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
