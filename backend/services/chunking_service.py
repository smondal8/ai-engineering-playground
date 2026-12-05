"""Document chunking service with configurable token size, overlap, and retrieval comparison."""

from backend.config import get_settings
from backend.schemas.chunking import (
    ChunkCompareResponse,
    ChunkExploreResponse,
    ChunkItem,
    ChunkSizeComparisonItem,
    RetrievedChunkHit,
)
from backend.services.embedding_service import generate_embeddings
from backend.services.tokenization_service import get_encoding
from backend.services.vector_store import InMemoryVectorStore, VectorRecord


def _validate_chunk_params(text: str, chunk_size: int, chunk_overlap: int) -> str:
    if not text or not text.strip():
        raise ValueError("Document text must not be empty.")
    if chunk_size < 10:
        raise ValueError("chunk_size must be at least 10 tokens.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly smaller than chunk_size.")
    return text.strip()


def split_text_into_chunks(
    text: str,
    chunk_size: int = 100,
    chunk_overlap: int = 20,
    encoding_name: str = "cl100k_base",
    generate_chunk_embeddings: bool = True,
) -> ChunkExploreResponse:
    """Split text into overlapping token windows, recording boundaries and optional embeddings."""
    clean_text = _validate_chunk_params(text, chunk_size, chunk_overlap)
    enc = get_encoding(encoding_name)
    token_ids = enc.encode(clean_text, disallowed_special=())
    total_tokens = len(token_ids)

    step = chunk_size - chunk_overlap
    windows: list[tuple[int, int]] = []
    for start_tok in range(0, total_tokens, step):
        end_tok = min(start_tok + chunk_size, total_tokens)
        windows.append((start_tok, end_tok))
        if end_tok == total_tokens:
            break

    chunk_texts: list[str] = []
    chunk_meta: list[dict] = []

    for idx, (start_tok, end_tok) in enumerate(windows):
        chunk_toks = token_ids[start_tok:end_tok]
        chunk_text = enc.decode(chunk_toks)
        start_char = len(enc.decode(token_ids[:start_tok])) if start_tok > 0 else 0
        end_char = start_char + len(chunk_text)

        overlap_toks = chunk_overlap if idx > 0 else 0
        overlap_preview = (
            enc.decode(token_ids[start_tok : min(start_tok + overlap_toks, end_tok)])
            if overlap_toks > 0
            else ""
        )

        chunk_texts.append(chunk_text)
        chunk_meta.append(
            {
                "chunk_id": f"chunk-{idx + 1:02d}",
                "chunk_index": idx + 1,
                "text": chunk_text,
                "token_count": len(chunk_toks),
                "char_count": len(chunk_text),
                "start_token": start_tok,
                "end_token": end_tok,
                "start_char": start_char,
                "end_char": end_char,
                "overlap_tokens": overlap_toks,
                "overlap_preview": overlap_preview,
            }
        )

    model_name = get_settings().embedding_model_name
    emb_dims = 0
    embeddings = None
    if generate_chunk_embeddings and chunk_texts:
        embeddings = generate_embeddings(chunk_texts, model_name=model_name, normalize=True)
        emb_dims = int(embeddings.shape[1])

    chunks: list[ChunkItem] = []
    for idx, meta in enumerate(chunk_meta):
        first_5 = (
            [round(float(v), 6) for v in embeddings[idx, :5]]
            if embeddings is not None
            else []
        )
        chunks.append(
            ChunkItem(
                **meta,
                embedding_dimensions=emb_dims,
                first_5_embedding_values=first_5,
            )
        )

    return ChunkExploreResponse(
        encoding_name=encoding_name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        total_tokens=total_tokens,
        total_chars=len(clean_text),
        total_chunks=len(chunks),
        embedding_model=model_name,
        embedding_dimensions=emb_dims,
        chunks=chunks,
    )


def compare_chunk_sizes(
    text: str,
    query: str,
    chunk_sizes: list[int],
    overlap_ratio: float = 0.2,
    top_k: int = 3,
    encoding_name: str = "cl100k_base",
) -> ChunkCompareResponse:
    """Compare semantic retrieval scores and chunk counts across multiple chunk sizes."""
    if not text or not text.strip():
        raise ValueError("Document text must not be empty.")
    if not query or not query.strip():
        raise ValueError("Comparison query must not be empty.")
    if len(chunk_sizes) < 2:
        raise ValueError("Provide at least two chunk sizes to compare.")
    if overlap_ratio < 0.0 or overlap_ratio >= 1.0:
        raise ValueError("overlap_ratio must be in [0.0, 1.0).")

    seen_sizes: set[int] = set()
    ordered_sizes: list[int] = []
    for size in chunk_sizes:
        if size < 10:
            raise ValueError("Every chunk size must be at least 10 tokens.")
        if size not in seen_sizes:
            seen_sizes.add(size)
            ordered_sizes.append(size)

    if len(ordered_sizes) < 2:
        raise ValueError("Provide at least two distinct chunk sizes to compare.")

    comparisons: list[ChunkSizeComparisonItem] = []
    total_doc_tokens = 0

    for size in ordered_sizes:
        overlap = min(int(round(size * overlap_ratio)), size - 1)
        split_res = split_text_into_chunks(
            text=text,
            chunk_size=size,
            chunk_overlap=overlap,
            encoding_name=encoding_name,
            generate_chunk_embeddings=False,
        )
        total_doc_tokens = split_res.total_tokens

        store = InMemoryVectorStore()
        records = [
            VectorRecord(
                item_id=ch.chunk_id,
                text=ch.text,
                metadata={
                    "chunk_index": ch.chunk_index,
                    "token_count": ch.token_count,
                    "start_char": ch.start_char,
                    "end_char": ch.end_char,
                },
            )
            for ch in split_res.chunks
        ]
        store.add_records(records, replace=True)
        hits = store.semantic_search(query=query.strip(), top_k=top_k)

        retrieved_hits = [
            RetrievedChunkHit(
                rank=rank,
                chunk_id=hit.record.item_id,
                chunk_index=hit.record.metadata["chunk_index"],
                score=hit.score,
                token_count=hit.record.metadata["token_count"],
                start_char=hit.record.metadata["start_char"],
                end_char=hit.record.metadata["end_char"],
                text=hit.record.text,
            )
            for rank, hit in enumerate(hits, start=1)
        ]

        avg_tokens = round(
            sum(ch.token_count for ch in split_res.chunks) / split_res.total_chunks,
            1,
        )
        top_score = retrieved_hits[0].score if retrieved_hits else 0.0

        comparisons.append(
            ChunkSizeComparisonItem(
                chunk_size=size,
                chunk_overlap=overlap,
                total_chunks=split_res.total_chunks,
                avg_tokens_per_chunk=avg_tokens,
                top_score=top_score,
                hits=retrieved_hits,
            )
        )

    return ChunkCompareResponse(
        query=query.strip(),
        encoding_name=encoding_name,
        total_document_tokens=total_doc_tokens,
        comparisons=comparisons,
    )
