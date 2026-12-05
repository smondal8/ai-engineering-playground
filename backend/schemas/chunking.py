"""Pydantic schemas for Module 4: Chunking Explorer."""

from pydantic import BaseModel, Field


class ExtractedDocumentResponse(BaseModel):
    """Extracted text and metadata from an uploaded TXT or PDF file."""

    filename: str
    file_type: str
    page_count: int
    char_count: int
    token_count: int
    text: str


class ChunkItem(BaseModel):
    """Single document chunk with boundary offsets, token count, and embedding summary."""

    chunk_id: str
    chunk_index: int
    text: str
    token_count: int
    char_count: int
    start_token: int
    end_token: int
    start_char: int
    end_char: int
    overlap_tokens: int
    overlap_preview: str
    embedding_dimensions: int
    first_5_embedding_values: list[float]


class ChunkExploreRequest(BaseModel):
    """Request to split text into overlapping token chunks and embed them."""

    text: str = Field(..., description="Document text to split into chunks.")
    chunk_size: int = Field(default=100, ge=10, le=1000, description="Max tokens per chunk.")
    chunk_overlap: int = Field(default=20, ge=0, le=500, description="Overlapping tokens between consecutive chunks.")
    encoding_name: str = Field(default="cl100k_base", description="tiktoken encoding name.")
    generate_chunk_embeddings: bool = Field(
        default=True,
        description="Whether to generate dense embeddings for every chunk.",
    )


class ChunkExploreResponse(BaseModel):
    """Result of splitting a document into overlapping chunks."""

    encoding_name: str
    chunk_size: int
    chunk_overlap: int
    total_tokens: int
    total_chars: int
    total_chunks: int
    embedding_model: str
    embedding_dimensions: int
    chunks: list[ChunkItem]


class ChunkCompareRequest(BaseModel):
    """Request to compare semantic retrieval quality across different chunk sizes."""

    text: str = Field(..., description="Source document text.")
    query: str = Field(..., description="Natural language query to test retrieval.")
    chunk_sizes: list[int] = Field(
        default=[50, 120, 250],
        min_length=2,
        max_length=4,
        description="Two to four token chunk sizes to compare.",
    )
    overlap_ratio: float = Field(
        default=0.2,
        ge=0.0,
        le=0.5,
        description="Overlap as a fraction of each chunk size (e.g. 0.2 = 20%).",
    )
    top_k: int = Field(default=3, ge=1, le=10)
    encoding_name: str = Field(default="cl100k_base")


class RetrievedChunkHit(BaseModel):
    """Single retrieved chunk for a given chunk-size configuration."""

    rank: int
    chunk_id: str
    chunk_index: int
    score: float
    token_count: int
    start_char: int
    end_char: int
    text: str


class ChunkSizeComparisonItem(BaseModel):
    """Retrieval summary for one chunk-size setting."""

    chunk_size: int
    chunk_overlap: int
    total_chunks: int
    avg_tokens_per_chunk: float
    top_score: float
    hits: list[RetrievedChunkHit]


class ChunkCompareResponse(BaseModel):
    """Cross-chunk-size retrieval comparison results."""

    query: str
    encoding_name: str
    total_document_tokens: int
    comparisons: list[ChunkSizeComparisonItem]
