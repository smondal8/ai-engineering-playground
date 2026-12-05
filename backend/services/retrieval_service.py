"""Semantic and keyword retrieval service for Module 3: Semantic Search."""

from backend.data.knowledge_base import SAMPLE_DOCUMENTS
from backend.schemas.search import (
    DocumentInput,
    DocumentItem,
    IngestDocumentsResponse,
    RetrievedDocument,
    SearchComparisonResponse,
)
from backend.services.vector_store import InMemoryVectorStore, SearchHit, VectorRecord

_kb_store: InMemoryVectorStore | None = None


def _build_record(doc_id: str, title: str, category: str, content: str) -> VectorRecord:
    """Combine title and content for richer semantic and keyword indexing."""
    if not title or not title.strip():
        raise ValueError("Document title must not be empty.")
    if not content or not content.strip():
        raise ValueError("Document content must not be empty.")

    clean_title = title.strip()
    clean_content = content.strip()
    clean_category = category.strip() if category and category.strip() else "Custom"
    combined_text = f"{clean_title}. {clean_content}"

    return VectorRecord(
        item_id=doc_id,
        text=combined_text,
        metadata={
            "title": clean_title,
            "category": clean_category,
            "content": clean_content,
        },
    )


def get_kb_store() -> InMemoryVectorStore:
    """Return the lazily initialized in-memory knowledge base vector store."""
    global _kb_store
    if _kb_store is None:
        store = InMemoryVectorStore()
        records = [
            _build_record(
                doc_id=doc["doc_id"],
                title=doc["title"],
                category=doc["category"],
                content=doc["content"],
            )
            for doc in SAMPLE_DOCUMENTS
        ]
        store.add_records(records, replace=True)
        _kb_store = store
    return _kb_store


def list_kb_documents() -> list[DocumentItem]:
    """List all documents currently indexed in the knowledge base."""
    store = get_kb_store()
    return [
        DocumentItem(
            doc_id=rec.item_id,
            title=rec.metadata["title"],
            category=rec.metadata["category"],
            content=rec.metadata["content"],
        )
        for rec in store.records
    ]


def ingest_kb_documents(
    documents: list[DocumentInput],
    replace_existing: bool = False,
) -> IngestDocumentsResponse:
    """Ingest custom documents into the knowledge base vector store."""
    if not documents:
        raise ValueError("Provide at least one document to ingest.")

    store = get_kb_store()
    base_index = 1 if replace_existing else store.count + 1
    records: list[VectorRecord] = []

    for offset, doc in enumerate(documents):
        doc_id = f"doc-{base_index + offset:02d}"
        records.append(
            _build_record(
                doc_id=doc_id,
                title=doc.title,
                category=doc.category,
                content=doc.content,
            )
        )

    added = store.add_records(records, replace=replace_existing)
    return IngestDocumentsResponse(
        ingested_count=added,
        total_documents=store.count,
        dimensions=store.dimensions,
    )


def reset_kb_documents() -> IngestDocumentsResponse:
    """Reset the knowledge base back to the default sample documents."""
    global _kb_store
    _kb_store = None
    store = get_kb_store()
    return IngestDocumentsResponse(
        ingested_count=store.count,
        total_documents=store.count,
        dimensions=store.dimensions,
    )


def _hits_to_schema(hits: list[SearchHit]) -> list[RetrievedDocument]:
    return [
        RetrievedDocument(
            rank=rank,
            doc_id=hit.record.item_id,
            title=hit.record.metadata["title"],
            category=hit.record.metadata["category"],
            content=hit.record.metadata["content"],
            score=hit.score,
            matched_terms=hit.matched_terms,
        )
        for rank, hit in enumerate(hits, start=1)
    ]


def search_knowledge_base(query: str, top_k: int = 5) -> SearchComparisonResponse:
    """Run semantic search and keyword search side-by-side on the knowledge base."""
    store = get_kb_store()
    semantic_hits = store.semantic_search(query=query, top_k=top_k)
    keyword_hits = store.keyword_search(query=query, top_k=top_k)

    sem_docs = _hits_to_schema(semantic_hits)
    kw_docs = _hits_to_schema(keyword_hits)

    sem_ids = [d.doc_id for d in sem_docs]
    kw_ids = [d.doc_id for d in kw_docs]
    sem_set, kw_set = set(sem_ids), set(kw_ids)

    return SearchComparisonResponse(
        query=query.strip(),
        top_k=top_k,
        total_documents=store.count,
        semantic_results=sem_docs,
        keyword_results=kw_docs,
        semantic_only_ids=[doc_id for doc_id in sem_ids if doc_id not in kw_set],
        keyword_only_ids=[doc_id for doc_id in kw_ids if doc_id not in sem_set],
        overlap_ids=[doc_id for doc_id in sem_ids if doc_id in kw_set],
    )
