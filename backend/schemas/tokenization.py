"""Pydantic request and response models for Tokenization Explorer."""

from pydantic import BaseModel, Field


class EncodingInfo(BaseModel):
    """Metadata describing a supported tiktoken BPE encoding."""

    name: str
    vocab_size: int
    description: str


class TokenPiece(BaseModel):
    """Breakdown of a single BPE token."""

    index: int
    token_id: int
    text: str
    display_text: str
    byte_length: int
    hex_bytes: str
    is_partial_utf8: bool


class SplitWordExample(BaseModel):
    """Shows how an individual word from the input was split across multiple tokens."""

    word: str
    token_count: int
    pieces: list[str]
    token_ids: list[int]


class CostEstimate(BaseModel):
    """Illustrative LLM token cost breakdown (for educational estimation)."""

    input_price_per_1m_usd: float
    output_price_per_1m_usd: float
    single_input_cost_usd: float
    single_output_cost_same_len_usd: float
    input_cost_1k_requests_usd: float
    input_cost_100k_requests_usd: float


class TokenizeRequest(BaseModel):
    """Request body for encoding text into BPE tokens."""

    text: str = Field(..., description="Input text to tokenize.")
    encoding_name: str = Field(
        default="cl100k_base",
        description="tiktoken encoding name (e.g., cl100k_base, o200k_base).",
    )
    input_price_per_1m_usd: float = Field(
        default=0.15,
        ge=0.0,
        description="Illustrative input cost per 1M tokens in USD.",
    )
    output_price_per_1m_usd: float = Field(
        default=0.60,
        ge=0.0,
        description="Illustrative output cost per 1M tokens in USD.",
    )


class TokenizeResponse(BaseModel):
    """Response body containing token IDs, breakdown, and cost estimate."""

    encoding_name: str
    vocab_size: int
    text: str
    decoded_text: str
    round_trip_matches: bool
    token_ids: list[int]
    tokens: list[TokenPiece]
    token_count: int
    char_count: int
    word_count: int
    chars_per_token: float
    split_words: list[SplitWordExample]
    cost_estimate: CostEstimate


class DecodeRequest(BaseModel):
    """Request body for decoding token IDs back into text."""

    token_ids: list[int] = Field(..., description="List of BPE token IDs to decode.")
    encoding_name: str = Field(
        default="cl100k_base",
        description="tiktoken encoding name used to decode the token IDs.",
    )


class DecodeResponse(BaseModel):
    """Response body containing decoded text and per-token breakdown."""

    encoding_name: str
    token_ids: list[int]
    token_count: int
    decoded_text: str
    tokens: list[TokenPiece]


class CompareRequest(BaseModel):
    """Request body for comparing tokenization across multiple texts."""

    texts: list[str] = Field(
        ...,
        min_length=2,
        max_length=5,
        description="Two to five texts to compare.",
    )
    encoding_name: str = Field(
        default="cl100k_base",
        description="tiktoken encoding name.",
    )
    input_price_per_1m_usd: float = Field(
        default=0.15,
        ge=0.0,
        description="Illustrative input cost per 1M tokens in USD.",
    )


class ComparedTextResult(BaseModel):
    """Summary tokenization result for one compared text."""

    label: str
    text: str
    token_count: int
    char_count: int
    word_count: int
    chars_per_token: float
    token_ids: list[int]
    tokens: list[TokenPiece]
    single_input_cost_usd: float


class CompareResponse(BaseModel):
    """Comparison summary across two or more texts."""

    encoding_name: str
    results: list[ComparedTextResult]
    min_tokens: int
    max_tokens: int
    token_delta: int
    most_compact_label: str
    most_expensive_label: str
