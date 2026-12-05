"""Document processing service for TXT and PDF extraction using PyPDF."""

import io
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from backend.schemas.chunking import ExtractedDocumentResponse
from backend.services.tokenization_service import get_encoding

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def extract_text_from_bytes(
    filename: str,
    content: bytes,
    encoding_name: str = "cl100k_base",
) -> ExtractedDocumentResponse:
    """Validate and extract text from an uploaded TXT/MD or PDF file."""
    if not filename or not filename.strip():
        raise ValueError("Uploaded filename must not be empty.")
    if not content:
        raise ValueError("Uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '{ext or 'none'}'. Supported extensions: {supported}."
        )

    if ext in {".txt", ".md"}:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(
                "Could not decode text file as UTF-8. Ensure it is a valid plain-text file."
            ) from exc
        page_count = 1
        file_type = ext.lstrip(".")
    else:
        try:
            reader = PdfReader(io.BytesIO(content))
            page_texts = [(page.extract_text() or "").strip() for page in reader.pages]
        except (PdfReadError, Exception) as exc:
            raise ValueError(f"Invalid or unreadable PDF document: {exc}") from exc

        page_count = len(reader.pages)
        text = "\n\n".join(part for part in page_texts if part)
        file_type = "pdf"

    if not text or not text.strip():
        if file_type == "pdf":
            raise ValueError(
                "PDF contains no extractable text (it may be empty or consist only of scanned images)."
            )
        raise ValueError("Uploaded text document contains only whitespace.")

    clean_text = text.strip()
    enc = get_encoding(encoding_name)
    token_count = len(enc.encode(clean_text, disallowed_special=()))

    return ExtractedDocumentResponse(
        filename=Path(filename).name,
        file_type=file_type,
        page_count=page_count,
        char_count=len(clean_text),
        token_count=token_count,
        text=clean_text,
    )
