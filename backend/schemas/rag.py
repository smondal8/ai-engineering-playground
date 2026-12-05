"""Pydantic schemas for Module 5: Mini RAG Application."""

from typing import Literal

from pydantic import BaseModel, Field


class RAGStatusResponse(BaseModel):
    """Safe LLM configuration status (never exposes API keys)."""

    llm_configured: bool
    llm_model: str
    embedding_model: str
    tokenizer_encoding: str


class RAGTokenizationStep(BaseModel):
    """Step 1: Question tokenization output."""

    encoding_name: str
    token_count: int
    token_ids: list[int]


class RAGEmbeddingStep(BaseModel):
    """Step 2: Query embedding output."""

    model_name: str
    dimensions: int
    first_10_values: list[float]


class RAGRetrievedChunk(BaseModel):
    """Step 3: Single retrieved chunk or document with similarity score."""

    rank: int
    source_id: str
    title: str
    category: str
    score: float
    token_count: int
    content: str


class RAGQueryRequest(BaseModel):
    """Request to run the complete Mini RAG pipeline."""

    question: str = Field(..., description="User's natural language question.")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve.")
    source_mode: Literal["knowledge_base", "custom_document"] = Field(
        default="knowledge_base",
        description="Retrieve from the built-in 18-doc KB or from custom_text chunks.",
    )
    custom_text: str | None = Field(
        default=None,
        description="Custom document text used when source_mode == 'custom_document'.",
    )
    chunk_size: int = Field(default=100, ge=20, le=500)
    chunk_overlap: int = Field(default=20, ge=0, le=250)
    min_score: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description="Optional cosine similarity threshold for filtering weak matches.",
    )


class RAGQueryResponse(BaseModel):
    """Full end-to-end trace of the Mini RAG pipeline."""

    question: str
    source_mode: str
    tokenization: RAGTokenizationStep
    query_embedding: RAGEmbeddingStep
    retrieved_chunks: list[RAGRetrievedChunk]
    constructed_context: str
    system_prompt: str
    user_prompt: str
    final_prompt_text: str
    prompt_token_count: int
    llm_configured: bool
    llm_model: str
    llm_status: Literal["generated", "not_configured", "error"]
    generated_answer: str | None = None
    source_references: list[str] = Field(default_factory=list)
    llm_error: str | None = None
