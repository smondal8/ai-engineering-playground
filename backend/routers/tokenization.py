"""FastAPI endpoints for Module 1: Tokenization Explorer."""

from fastapi import APIRouter, HTTPException

from backend.schemas.tokenization import (
    CompareRequest,
    CompareResponse,
    DecodeRequest,
    DecodeResponse,
    EncodingInfo,
    TokenizeRequest,
    TokenizeResponse,
)
from backend.services.tokenization_service import (
    compare_texts,
    decode_tokens,
    list_supported_encodings,
    tokenize_text,
)

router = APIRouter(prefix="/api/tokenization", tags=["Tokenization"])


@router.get("/encodings", response_model=list[EncodingInfo])
def get_encodings() -> list[EncodingInfo]:
    """List supported tiktoken encodings and vocabulary sizes."""
    return list_supported_encodings()


@router.post("/encode", response_model=TokenizeResponse)
def encode_endpoint(payload: TokenizeRequest) -> TokenizeResponse:
    """Encode text into BPE tokens, token IDs, split word examples, and cost estimate."""
    try:
        return tokenize_text(
            text=payload.text,
            encoding_name=payload.encoding_name,
            input_price_per_1m_usd=payload.input_price_per_1m_usd,
            output_price_per_1m_usd=payload.output_price_per_1m_usd,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/decode", response_model=DecodeResponse)
def decode_endpoint(payload: DecodeRequest) -> DecodeResponse:
    """Decode a list of BPE token IDs back into text."""
    try:
        return decode_tokens(
            token_ids=payload.token_ids,
            encoding_name=payload.encoding_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/compare", response_model=CompareResponse)
def compare_endpoint(payload: CompareRequest) -> CompareResponse:
    """Compare token counts and efficiency across two or more texts."""
    try:
        return compare_texts(
            texts=payload.texts,
            encoding_name=payload.encoding_name,
            input_price_per_1m_usd=payload.input_price_per_1m_usd,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
