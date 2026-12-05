"""FastAPI endpoints for Module 4: Chunking Explorer."""

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.schemas.chunking import (
    ChunkCompareRequest,
    ChunkCompareResponse,
    ChunkExploreRequest,
    ChunkExploreResponse,
    ExtractedDocumentResponse,
)
from backend.services.chunking_service import compare_chunk_sizes, split_text_into_chunks
from backend.services.document_service import extract_text_from_bytes

router = APIRouter(prefix="/api/chunking", tags=["Chunking"])


@router.post("/upload", response_model=ExtractedDocumentResponse)
async def upload_document(file: UploadFile = File(...)) -> ExtractedDocumentResponse:
    """Upload a TXT, MD, or PDF document and extract its text."""
    try:
        content = await file.read()
        return extract_text_from_bytes(
            filename=file.filename or "",
            content=content,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/split", response_model=ChunkExploreResponse)
def split_document(payload: ChunkExploreRequest) -> ChunkExploreResponse:
    """Split document text into overlapping chunks and generate embeddings."""
    try:
        return split_text_into_chunks(
            text=payload.text,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            encoding_name=payload.encoding_name,
            generate_chunk_embeddings=payload.generate_chunk_embeddings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/compare", response_model=ChunkCompareResponse)
def compare_chunks(payload: ChunkCompareRequest) -> ChunkCompareResponse:
    """Compare semantic retrieval results across multiple chunk sizes."""
    try:
        return compare_chunk_sizes(
            text=payload.text,
            query=payload.query,
            chunk_sizes=payload.chunk_sizes,
            overlap_ratio=payload.overlap_ratio,
            top_k=payload.top_k,
            encoding_name=payload.encoding_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
