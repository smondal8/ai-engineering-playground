"""Pydantic schemas for Module 3: Semantic Search."""

from pydantic import BaseModel, Field


class DocumentInput(BaseModel):
    """Input model for ingesting a document into the knowledge base."""

    title: str = Field(..., description="Short document title.")
    content: str = Field(..., description="Document body text.")
    category: str = Field(default="Custom", description="Optional topic category.")


class DocumentItem(BaseModel):
    """Stored document metadata and content."""

    doc_id: str
    title: str
    category: str
    content: str


class IngestDocumentsRequest(BaseModel):
    """Request to ingest one or more documents into the in-memory vector store."""

    documents: list[DocumentInput] = Field(..., min_length=1, max_length=50)
    replace_existing: bool = Field(
        default=False,
        description="If true, replace existing knowledge base before ingesting.",
    )


class IngestDocumentsResponse(BaseModel):
    """Result summary after ingesting documents."""

    ingested_count: int
    total_documents: int
    dimensions: int


class SearchRequest(BaseModel):
    """Natural language search query request."""

    query: str = Field(..., description="Natural language search query.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of top results to return.")


class RetrievedDocument(BaseModel):
    """Single search hit with relevance score and optional matched keywords."""

    rank: int
    doc_id: str
    title: str
    category: str
    content: str
    score: float
    matched_terms: list[str] = Field(default_factory=list)


class SearchComparisonResponse(BaseModel):
    """Comparison of Top-K Semantic Search vs. Keyword (TF-IDF) Search."""

    query: str
    top_k: int
    total_documents: int
    semantic_results: list[RetrievedDocument]
    keyword_results: list[RetrievedDocument]
    semantic_only_ids: list[str]
    keyword_only_ids: list[str]
    overlap_ids: list[str]
