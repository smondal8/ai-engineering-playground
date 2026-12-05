"""FastAPI application entrypoint for AI Engineering Playground."""

from fastapi import FastAPI

from backend.config import get_settings
from backend.routers.chunking import router as chunking_router
from backend.routers.embeddings import router as embeddings_router
from backend.routers.rag import router as rag_router
from backend.routers.search import router as search_router
from backend.routers.tokenization import router as tokenization_router

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Hands-on AI Engineering Playground backend powering Tokenization, "
        "Embeddings, Semantic Search, Chunking, and Mini RAG."
    ),
)

app.include_router(tokenization_router)
app.include_router(embeddings_router)
app.include_router(search_router)
app.include_router(chunking_router)
app.include_router(rag_router)


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    """Return service health status without exposing secrets."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "default_encoding": settings.default_tokenizer_encoding,
    }
