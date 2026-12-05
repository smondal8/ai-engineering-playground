"""HTTP client helper for communicating with the FastAPI backend."""

import os
from typing import Any

import httpx


def get_backend_url() -> str:
    """Return configured FastAPI base URL."""
    return os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


class BackendAPIError(Exception):
    """Raised when the FastAPI backend returns an error or is unreachable."""


def _request(method: str, path: str, json_payload: dict[str, Any] | None = None) -> Any:
    url = f"{get_backend_url()}{path}"
    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.request(method=method, url=url, json=json_payload)
    except httpx.RequestError as exc:
        raise BackendAPIError(
            f"Cannot reach FastAPI backend at {get_backend_url()}. "
            f"Ensure uvicorn is running. ({exc})"
        ) from exc

    if response.status_code >= 400:
        detail = response.text
        try:
            data = response.json()
            if isinstance(data, dict) and "detail" in data:
                detail = str(data["detail"])
        except ValueError:
            pass
        raise BackendAPIError(f"Backend error ({response.status_code}): {detail}")

    return response.json()


def check_health() -> dict[str, Any]:
    """Fetch backend health metadata."""
    return _request("GET", "/health")


def list_encodings() -> list[dict[str, Any]]:
    """Fetch supported tiktoken encodings."""
    return _request("GET", "/api/tokenization/encodings")


def encode_text(
    text: str,
    encoding_name: str,
    input_price_per_1m_usd: float,
    output_price_per_1m_usd: float,
) -> dict[str, Any]:
    """Call POST /api/tokenization/encode."""
    return _request(
        "POST",
        "/api/tokenization/encode",
        {
            "text": text,
            "encoding_name": encoding_name,
            "input_price_per_1m_usd": input_price_per_1m_usd,
            "output_price_per_1m_usd": output_price_per_1m_usd,
        },
    )


def decode_token_ids(token_ids: list[int], encoding_name: str) -> dict[str, Any]:
    """Call POST /api/tokenization/decode."""
    return _request(
        "POST",
        "/api/tokenization/decode",
        {
            "token_ids": token_ids,
            "encoding_name": encoding_name,
        },
    )


def compare_sentences(
    texts: list[str],
    encoding_name: str,
    input_price_per_1m_usd: float,
) -> dict[str, Any]:
    """Call POST /api/tokenization/compare."""
    return _request(
        "POST",
        "/api/tokenization/compare",
        {
            "texts": texts,
            "encoding_name": encoding_name,
            "input_price_per_1m_usd": input_price_per_1m_usd,
        },
    )


def analyze_embeddings(sentences: list[str]) -> dict[str, Any]:
    """Call POST /api/embeddings/analyze."""
    return _request(
        "POST",
        "/api/embeddings/analyze",
        {"sentences": sentences},
    )


def pairwise_similarity(sentence_a: str, sentence_b: str) -> dict[str, Any]:
    """Call POST /api/embeddings/pairwise."""
    return _request(
        "POST",
        "/api/embeddings/pairwise",
        {"sentence_a": sentence_a, "sentence_b": sentence_b},
    )


def list_kb_documents() -> list[dict[str, Any]]:
    """Call GET /api/search/documents."""
    return _request("GET", "/api/search/documents")


def ingest_kb_documents(
    documents: list[dict[str, str]],
    replace_existing: bool = False,
) -> dict[str, Any]:
    """Call POST /api/search/ingest."""
    return _request(
        "POST",
        "/api/search/ingest",
        {"documents": documents, "replace_existing": replace_existing},
    )


def reset_kb_documents() -> dict[str, Any]:
    """Call POST /api/search/reset."""
    return _request("POST", "/api/search/reset")


def search_kb(query: str, top_k: int = 5) -> dict[str, Any]:
    """Call POST /api/search/query."""
    return _request(
        "POST",
        "/api/search/query",
        {"query": query, "top_k": top_k},
    )


def upload_document_for_chunking(filename: str, file_bytes: bytes) -> dict[str, Any]:
    """Call POST /api/chunking/upload with multipart file data."""
    url = f"{get_backend_url()}/api/chunking/upload"
    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                url,
                files={"file": (filename, file_bytes)},
            )
    except httpx.RequestError as exc:
        raise BackendAPIError(
            f"Cannot reach FastAPI backend at {get_backend_url()}. ({exc})"
        ) from exc

    if response.status_code >= 400:
        detail = response.text
        try:
            data = response.json()
            if isinstance(data, dict) and "detail" in data:
                detail = str(data["detail"])
        except ValueError:
            pass
        raise BackendAPIError(f"Backend error ({response.status_code}): {detail}")
    return response.json()


def split_chunks(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    encoding_name: str = "cl100k_base",
    generate_chunk_embeddings: bool = True,
) -> dict[str, Any]:
    """Call POST /api/chunking/split."""
    return _request(
        "POST",
        "/api/chunking/split",
        {
            "text": text,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "encoding_name": encoding_name,
            "generate_chunk_embeddings": generate_chunk_embeddings,
        },
    )


def compare_chunk_sizes(
    text: str,
    query: str,
    chunk_sizes: list[int],
    overlap_ratio: float = 0.2,
    top_k: int = 3,
    encoding_name: str = "cl100k_base",
) -> dict[str, Any]:
    """Call POST /api/chunking/compare."""
    return _request(
        "POST",
        "/api/chunking/compare",
        {
            "text": text,
            "query": query,
            "chunk_sizes": chunk_sizes,
            "overlap_ratio": overlap_ratio,
            "top_k": top_k,
            "encoding_name": encoding_name,
        },
    )


def get_rag_status() -> dict[str, Any]:
    """Call GET /api/rag/status."""
    return _request("GET", "/api/rag/status")


def run_rag_query(
    question: str,
    top_k: int = 3,
    source_mode: str = "knowledge_base",
    custom_text: str | None = None,
    chunk_size: int = 100,
    chunk_overlap: int = 20,
    min_score: float = 0.0,
) -> dict[str, Any]:
    """Call POST /api/rag/query."""
    return _request(
        "POST",
        "/api/rag/query",
        {
            "question": question,
            "top_k": top_k,
            "source_mode": source_mode,
            "custom_text": custom_text,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "min_score": min_score,
        },
    )
