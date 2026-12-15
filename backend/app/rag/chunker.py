"""Text normalization and metadata-preserving document chunking."""

from collections.abc import Sequence
from dataclasses import dataclass
import re

_MULTISPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTINEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class ExtractedPage:
    """Normalized extracted text for a single document page (or section 1 for TXT/DOCX)."""

    page_number: int
    text: str


@dataclass(frozen=True)
class DocumentChunk:
    """Single text chunk carrying owner, source document, page, and index metadata."""

    document_id: str
    user_id: str
    filename: str
    file_type: str
    page_number: int
    chunk_index: int
    text: str


def normalize_text(raw_text: str) -> str:
    """Normalize line endings and whitespace while preserving paragraph boundaries."""
    if not raw_text:
        return ""
    cleaned = raw_text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [_MULTISPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTINEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def _split_text_with_overlap(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split text into bounded chunks along natural boundaries with overlap."""
    if len(text) <= chunk_size:
        return [text]

    effective_overlap = min(max(chunk_overlap, 0), max(chunk_size // 2, 0))
    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        hard_end = min(start + chunk_size, text_len)
        end = hard_end

        if hard_end < text_len:
            window = text[start:hard_end]
            split_idx = -1
            for sep in ("\n\n", "\n", ". ", " "):
                candidate = window.rfind(sep)
                if candidate >= chunk_size // 3:
                    split_idx = candidate + len(sep)
                    break
            if split_idx > 0:
                end = start + split_idx

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - effective_overlap, start + 1)
        start = next_start

    return chunks


def chunk_extracted_pages(
    pages: Sequence[ExtractedPage],
    *,
    document_id: str,
    user_id: str,
    filename: str,
    file_type: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    """Convert extracted pages into metadata-enriched chunks with sequential chunk_index."""
    if chunk_size < 50:
        raise ValueError("chunk_size must be at least 50 characters.")

    all_chunks: list[DocumentChunk] = []
    global_index = 0

    for page in pages:
        normalized_page = normalize_text(page.text)
        if not normalized_page:
            continue
        pieces = _split_text_with_overlap(
            normalized_page,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for piece in pieces:
            all_chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    user_id=user_id,
                    filename=filename,
                    file_type=file_type,
                    page_number=page.page_number,
                    chunk_index=global_index,
                    text=piece,
                )
            )
            global_index += 1

    return all_chunks

