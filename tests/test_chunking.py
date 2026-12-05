"""Unit and API tests for Stage 4: Chunking Explorer and Document Processing."""

from fastapi.testclient import TestClient
import pytest

from backend.main import app
from backend.services.chunking_service import compare_chunk_sizes, split_text_into_chunks
from backend.services.document_service import extract_text_from_bytes

client = TestClient(app)


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid minimal single-page PDF containing extractable ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
    ]
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_start = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(body)


def test_extract_txt_and_pdf_documents() -> None:
    txt_res = extract_text_from_bytes("notes.txt", b"Spring Boot and FastAPI guide.")
    assert txt_res.file_type == "txt"
    assert txt_res.page_count == 1
    assert txt_res.token_count > 0
    assert txt_res.text == "Spring Boot and FastAPI guide."

    pdf_bytes = _build_minimal_pdf("Retrieval Augmented Generation uses vector chunks.")
    pdf_res = extract_text_from_bytes("rag.pdf", pdf_bytes)
    assert pdf_res.file_type == "pdf"
    assert pdf_res.page_count == 1
    assert "Retrieval Augmented Generation" in pdf_res.text
    assert pdf_res.token_count > 0


def test_extract_invalid_documents_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        extract_text_from_bytes("empty.txt", b"")

    with pytest.raises(ValueError, match="whitespace"):
        extract_text_from_bytes("blank.txt", b"   \n\t  ")

    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text_from_bytes("bad.docx", b"content")

    with pytest.raises(ValueError, match="UTF-8"):
        extract_text_from_bytes("binary.txt", b"\xff\xfe\x00\x01")

    with pytest.raises(ValueError, match="Invalid or unreadable PDF"):
        extract_text_from_bytes("corrupt.pdf", b"%PDF-not-actually-valid")


def test_split_text_into_chunks_overlap_and_embeddings() -> None:
    sample = " ".join(f"Sentence number {i} discusses microservice caching and indexing." for i in range(25))
    res = split_text_into_chunks(
        text=sample,
        chunk_size=40,
        chunk_overlap=10,
        generate_chunk_embeddings=True,
    )
    assert res.total_chunks >= 3
    assert res.embedding_dimensions == 384
    assert res.chunks[0].overlap_tokens == 0
    assert res.chunks[0].start_char == 0
    assert res.chunks[1].overlap_tokens == 10
    assert res.chunks[1].overlap_preview != ""
    assert len(res.chunks[0].first_5_embedding_values) == 5
    assert res.chunks[1].start_token == res.chunks[0].end_token - 10


def test_chunk_validation_errors() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        split_text_into_chunks("   ", chunk_size=40, chunk_overlap=10)

    with pytest.raises(ValueError, match="strictly smaller"):
        split_text_into_chunks("Valid text here.", chunk_size=30, chunk_overlap=30)

    with pytest.raises(ValueError, match="at least 10"):
        split_text_into_chunks("Valid text here.", chunk_size=5, chunk_overlap=0)


def test_compare_chunk_sizes_retrieval() -> None:
    doc = (
        "JWT tokens verify stateless authentication in API gateways. " * 12
        + "PostgreSQL B-Tree indexes speed up queries on large tables with composite keys. " * 12
        + "Kubernetes readiness probes wait until ML models finish loading before routing traffic. " * 12
    )
    comp = compare_chunk_sizes(
        text=doc,
        query="How do B-Tree indexes improve database query speed?",
        chunk_sizes=[35, 110],
        overlap_ratio=0.2,
        top_k=2,
    )
    assert len(comp.comparisons) == 2
    small, large = comp.comparisons
    assert small.total_chunks > large.total_chunks
    assert len(small.hits) == 2
    assert small.top_score > 0.3


def test_api_chunking_endpoints_and_errors() -> None:
    pdf_bytes = _build_minimal_pdf("API gateway rate limiting uses token bucket.")
    up_resp = client.post(
        "/api/chunking/upload",
        files={"file": ("gateway.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_resp.status_code == 200
    assert "token bucket" in up_resp.json()["text"]

    bad_up = client.post(
        "/api/chunking/upload",
        files={"file": ("bad.pdf", b"not a pdf", "application/pdf")},
    )
    assert bad_up.status_code == 400

    long_text = "Spring Boot and FastAPI handle REST API validation cleanly. " * 20
    split_resp = client.post(
        "/api/chunking/split",
        json={
            "text": long_text,
            "chunk_size": 40,
            "chunk_overlap": 10,
            "generate_chunk_embeddings": True,
        },
    )
    assert split_resp.status_code == 200
    assert split_resp.json()["total_chunks"] >= 2

    bad_split = client.post(
        "/api/chunking/split",
        json={"text": long_text, "chunk_size": 40, "chunk_overlap": 40},
    )
    assert bad_split.status_code == 400

    cmp_resp = client.post(
        "/api/chunking/compare",
        json={
            "text": long_text,
            "query": "How is REST validation handled?",
            "chunk_sizes": [30, 80],
            "top_k": 2,
        },
    )
    assert cmp_resp.status_code == 200
    assert len(cmp_resp.json()["comparisons"]) == 2


def test_chunking_multibyte_utf8_emojis_preserves_clean_boundaries() -> None:
    """Regression test for issue #4: chunking must not split multi-byte UTF-8 emojis."""
    text = ("Hello 🚀🔥💡 world! " * 8).strip()
    res = split_text_into_chunks(
        text=text,
        chunk_size=12,
        chunk_overlap=3,
        generate_chunk_embeddings=False,
    )
    assert res.total_chunks >= 4
    for ch in res.chunks:
        assert "\ufffd" not in ch.text
        assert "\ufffd" not in ch.overlap_preview
        assert text[ch.start_char : ch.end_char] == ch.text
