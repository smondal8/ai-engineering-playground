"""Mini RAG orchestration service chaining tokenization, embeddings, retrieval, prompting, and optional LLM generation."""

import httpx

from backend.config import get_settings
from backend.schemas.rag import (
    RAGEmbeddingStep,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGRetrievedChunk,
    RAGStatusResponse,
    RAGTokenizationStep,
)
from backend.services.chunking_service import split_text_into_chunks
from backend.services.embedding_service import generate_embeddings
from backend.services.retrieval_service import get_kb_store
from backend.services.tokenization_service import tokenize_text
from backend.services.vector_store import InMemoryVectorStore, VectorRecord

_SYSTEM_PROMPT = (
    "You are a concise, accurate AI Engineering assistant. "
    "Answer the user's question using ONLY the provided context passages. "
    "Cite supporting sources inline using their bracketed IDs such as [doc-01] or [chunk-01]. "
    "If the context does not contain enough information to answer, clearly state that "
    "the provided context does not cover the question."
)


def get_rag_status() -> RAGStatusResponse:
    """Return non-sensitive LLM and pipeline configuration status."""
    settings = get_settings()
    return RAGStatusResponse(
        llm_configured=bool(settings.llm_api_key and settings.llm_api_key.strip()),
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model_name,
        tokenizer_encoding=settings.default_tokenizer_encoding,
    )


def _retrieve_from_knowledge_base(
    question: str,
    top_k: int,
    encoding_name: str,
) -> list[RAGRetrievedChunk]:
    """Retrieve Top-K documents from the pre-indexed knowledge base."""
    store = get_kb_store()
    hits = store.semantic_search(query=question, top_k=top_k)
    chunks: list[RAGRetrievedChunk] = []
    for rank, hit in enumerate(hits, start=1):
        content = hit.record.metadata["content"]
        tok_count = tokenize_text(content, encoding_name=encoding_name).token_count
        chunks.append(
            RAGRetrievedChunk(
                rank=rank,
                source_id=hit.record.item_id,
                title=hit.record.metadata["title"],
                category=hit.record.metadata["category"],
                score=hit.score,
                token_count=tok_count,
                content=content,
            )
        )
    return chunks


def _retrieve_from_custom_document(
    question: str,
    custom_text: str,
    chunk_size: int,
    chunk_overlap: int,
    top_k: int,
    encoding_name: str,
) -> list[RAGRetrievedChunk]:
    """Chunk custom text, embed chunks in memory, and retrieve Top-K chunks."""
    if not custom_text or not custom_text.strip():
        raise ValueError("custom_text must not be empty when source_mode is 'custom_document'.")

    split_res = split_text_into_chunks(
        text=custom_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        encoding_name=encoding_name,
        generate_chunk_embeddings=False,
    )
    store = InMemoryVectorStore()
    records = [
        VectorRecord(
            item_id=ch.chunk_id,
            text=ch.text,
            metadata={
                "title": f"Uploaded/Custom Chunk #{ch.chunk_index}",
                "category": f"Chars [{ch.start_char}..{ch.end_char})",
                "token_count": ch.token_count,
            },
        )
        for ch in split_res.chunks
    ]
    store.add_records(records, replace=True)
    hits = store.semantic_search(query=question, top_k=top_k)

    return [
        RAGRetrievedChunk(
            rank=rank,
            source_id=hit.record.item_id,
            title=hit.record.metadata["title"],
            category=hit.record.metadata["category"],
            score=hit.score,
            token_count=hit.record.metadata["token_count"],
            content=hit.record.text,
        )
        for rank, hit in enumerate(hits, start=1)
    ]


def _construct_context(chunks: list[RAGRetrievedChunk]) -> str:
    """Format retrieved chunks into a cited context block for the LLM prompt."""
    if not chunks:
        return "No passages met the similarity threshold."

    sections = [
        f"[{ch.source_id}] {ch.title} (similarity={ch.score:.4f})\n{ch.content}"
        for ch in chunks
    ]
    return "\n\n---\n\n".join(sections)


def _call_openai_compatible_llm(
    system_prompt: str,
    user_prompt: str,
) -> str:
    """Call an OpenAI-compatible Chat Completions endpoint without exposing API keys."""
    settings = get_settings()
    endpoint = f"{settings.llm_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key.strip()}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.llm_model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    with httpx.Client(timeout=30.0) as client:
        response = client.post(endpoint, headers=headers, json=payload)

    if response.status_code >= 400:
        raise RuntimeError(f"LLM provider returned HTTP {response.status_code}.")

    data = response.json()
    choices = data.get("choices") or []
    if not choices or "message" not in choices[0]:
        raise RuntimeError("LLM provider returned an unexpected response format.")
    content = choices[0]["message"].get("content", "").strip()
    if not content:
        raise RuntimeError("LLM provider returned an empty answer.")
    return content


def run_rag_pipeline(request: RAGQueryRequest) -> RAGQueryResponse:
    """Execute the full Mini RAG pipeline from question tokenization to optional LLM answer."""
    if not request.question or not request.question.strip():
        raise ValueError("Question must not be empty.")

    settings = get_settings()
    clean_question = request.question.strip()
    encoding_name = settings.default_tokenizer_encoding

    # 1. Tokenization
    tok_res = tokenize_text(clean_question, encoding_name=encoding_name)
    tokenization_step = RAGTokenizationStep(
        encoding_name=tok_res.encoding_name,
        token_count=tok_res.token_count,
        token_ids=tok_res.token_ids,
    )

    # 2. Query Embedding
    q_vec = generate_embeddings(
        [clean_question],
        model_name=settings.embedding_model_name,
        normalize=True,
    )[0]
    embedding_step = RAGEmbeddingStep(
        model_name=settings.embedding_model_name,
        dimensions=int(q_vec.shape[0]),
        first_10_values=[round(float(v), 6) for v in q_vec[:10]],
    )

    # 3. Vector Similarity Search & Top-K Retrieval
    if request.source_mode == "custom_document":
        raw_chunks = _retrieve_from_custom_document(
            question=clean_question,
            custom_text=request.custom_text or "",
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            top_k=request.top_k,
            encoding_name=encoding_name,
        )
    else:
        raw_chunks = _retrieve_from_knowledge_base(
            question=clean_question,
            top_k=request.top_k,
            encoding_name=encoding_name,
        )

    filtered_chunks = [ch for ch in raw_chunks if ch.score >= request.min_score]
    for new_rank, ch in enumerate(filtered_chunks, start=1):
        ch.rank = new_rank

    # 4. Context Construction & Prompt Assembly
    constructed_context = _construct_context(filtered_chunks)
    user_prompt = (
        f"Context:\n{constructed_context}\n\n"
        f"Question:\n{clean_question}\n\n"
        "Answer with source citations:"
    )
    final_prompt_text = f"[SYSTEM]\n{_SYSTEM_PROMPT}\n\n[USER]\n{user_prompt}"
    prompt_token_count = tokenize_text(final_prompt_text, encoding_name=encoding_name).token_count
    source_refs = [f"[{ch.source_id}] {ch.title}" for ch in filtered_chunks]

    # 5. Optional LLM Generation
    llm_configured = bool(settings.llm_api_key and settings.llm_api_key.strip())
    if not llm_configured:
        return RAGQueryResponse(
            question=clean_question,
            source_mode=request.source_mode,
            tokenization=tokenization_step,
            query_embedding=embedding_step,
            retrieved_chunks=filtered_chunks,
            constructed_context=constructed_context,
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            final_prompt_text=final_prompt_text,
            prompt_token_count=prompt_token_count,
            llm_configured=False,
            llm_model=settings.llm_model,
            llm_status="not_configured",
            generated_answer=None,
            source_references=source_refs,
            llm_error=None,
        )

    try:
        answer = _call_openai_compatible_llm(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        llm_status = "generated"
        llm_error = None
    except Exception as exc:
        answer = None
        llm_status = "error"
        llm_error = f"LLM generation failed safely: {type(exc).__name__}: {exc}"

    return RAGQueryResponse(
        question=clean_question,
        source_mode=request.source_mode,
        tokenization=tokenization_step,
        query_embedding=embedding_step,
        retrieved_chunks=filtered_chunks,
        constructed_context=constructed_context,
        system_prompt=_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        final_prompt_text=final_prompt_text,
        prompt_token_count=prompt_token_count,
        llm_configured=True,
        llm_model=settings.llm_model,
        llm_status=llm_status,
        generated_answer=answer,
        source_references=source_refs,
        llm_error=llm_error,
    )
