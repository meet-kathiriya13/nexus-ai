"""Secure file validation and text extraction for PDF, TXT, and DOCX uploads."""

from dataclasses import dataclass
import io
from pathlib import PurePosixPath, PureWindowsPath
import re
import zipfile
import zlib

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.core.exceptions import BadRequestError
from app.rag.chunker import ExtractedPage, normalize_text

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")

# Defensive DOCX ZIP archive limits (zip-bomb and path-traversal protection)
_MAX_DOCX_ZIP_ENTRIES = 500
_MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MB
_MAX_DOCX_ENTRY_UNCOMPRESSED_BYTES = 20 * 1024 * 1024  # 20 MB
_MAX_DOCX_COMPRESSION_RATIO = 100.0
_ZIP_STREAM_CHUNK_BYTES = 64 * 1024
_PDF_MAX_HARD_PAGE_LIMIT = 1000

_ALLOWED_EXTENSIONS: dict[str, set[str]] = {
    ".pdf": {"application/pdf", "application/x-pdf", "application/octet-stream"},
    ".txt": {"text/plain", "text/markdown", "application/octet-stream"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/octet-stream",
    },
}


@dataclass(frozen=True)
class ExtractedDocument:
    """Validated and extracted document text organized by page."""

    filename: str
    file_type: str
    mime_type: str
    pages: tuple[ExtractedPage, ...]
    page_count: int
    total_chars: int


def sanitize_filename(raw_filename: str | None) -> str:
    """Strip path components and unsafe characters to prevent path traversal."""
    if not raw_filename or not raw_filename.strip():
        raise BadRequestError("Uploaded filename is required.")

    cleaned = raw_filename.replace("\x00", "").strip()
    # Strip both Windows and POSIX directory paths cleanly
    cleaned = PureWindowsPath(cleaned).name
    cleaned = PurePosixPath(cleaned).name
    cleaned = _SAFE_FILENAME_RE.sub("_", cleaned).strip(" .")

    if not cleaned or cleaned in {".", ".."}:
        raise BadRequestError("Invalid filename.")

    if len(cleaned) > 200:
        stem = cleaned[:180]
        suffix = PurePosixPath(cleaned).suffix[:20]
        cleaned = f"{stem}{suffix}"

    return cleaned


def validate_upload_metadata(
    *,
    filename: str | None,
    content_type: str | None,
    raw_bytes: bytes,
    max_size_mb: int,
) -> tuple[str, str, str]:
    """Validate filename, extension, MIME type, and file size bounds."""
    safe_name = sanitize_filename(filename)
    ext = PurePosixPath(safe_name).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise BadRequestError(
            "Unsupported file type. Only PDF (.pdf), TXT (.txt), and DOCX (.docx) files are allowed."
        )

    normalized_mime = (content_type or "application/octet-stream").split(";", 1)[0].strip().lower()
    if normalized_mime not in _ALLOWED_EXTENSIONS[ext]:
        raise BadRequestError(
            f"MIME type '{normalized_mime}' does not match '{ext}' file extension."
        )

    if not raw_bytes:
        raise BadRequestError("Uploaded file is empty.")

    max_bytes = max_size_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise BadRequestError(
            f"File exceeds the maximum allowed size of {max_size_mb} MB."
        )

    return safe_name, ext.lstrip("."), normalized_mime


def _extract_pdf_pages(
    raw_bytes: bytes,
    *,
    max_pages: int,
    max_chars: int,
) -> tuple[tuple[ExtractedPage, ...], int]:
    """Extract normalized text per page from a non-encrypted PDF with streaming bounds."""
    if not raw_bytes[:1024].lstrip().startswith(b"%PDF-"):
        raise BadRequestError("File content is not a valid PDF document.")

    effective_max_pages = max(1, min(int(max_pages), _PDF_MAX_HARD_PAGE_LIMIT))
    effective_max_chars = max(1, int(max_chars))
    raw_char_cap = max(effective_max_chars * 4, 65536)

    try:
        reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
        if reader.is_encrypted:
            raise BadRequestError("Encrypted or password-protected PDF documents are not supported.")
        page_count = len(reader.pages)
    except BadRequestError:
        raise
    except Exception as exc:
        raise BadRequestError("Unable to parse PDF document; file may be malformed.") from exc

    if page_count == 0:
        raise BadRequestError("PDF document contains no pages.")
    if page_count > effective_max_pages:
        raise BadRequestError(
            f"PDF exceeds maximum allowed page limit of {effective_max_pages} pages."
        )

    pages: list[ExtractedPage] = []
    total_chars = 0
    total_raw_chars = 0
    for idx in range(page_count):
        if idx >= effective_max_pages:
            raise BadRequestError(
                f"PDF exceeds maximum allowed page limit of {effective_max_pages} pages."
            )
        try:
            page = reader.pages[idx]
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise BadRequestError("Failed to extract text from PDF page.") from exc

        total_raw_chars += len(raw_text)
        if total_raw_chars > raw_char_cap:
            raise BadRequestError(
                f"Extracted document text exceeds maximum limit of {effective_max_chars} characters."
            )

        normalized = normalize_text(raw_text)
        del raw_text
        if not normalized:
            continue
        total_chars += len(normalized)
        if total_chars > effective_max_chars:
            raise BadRequestError(
                f"Extracted document text exceeds maximum limit of {effective_max_chars} characters."
            )
        pages.append(ExtractedPage(page_number=idx + 1, text=normalized))

    if not pages:
        raise BadRequestError("No extractable text found in the uploaded PDF.")

    return tuple(pages), page_count


def _validate_docx_zip_entry_name(entry_name: str) -> None:
    """Reject empty, absolute, drive-qualified, null-byte, or traversal ZIP entry names."""
    if not entry_name or "\x00" in entry_name:
        raise BadRequestError("DOCX archive contains invalid entry names.")
    if entry_name.startswith(("/", "\\")):
        raise BadRequestError("DOCX archive contains suspicious path entries.")
    if len(entry_name) >= 2 and entry_name[1] == ":" and entry_name[0].isalpha():
        raise BadRequestError("DOCX archive contains suspicious path entries.")
    normalized = entry_name.replace("\\", "/")
    parts = PurePosixPath(normalized).parts
    if ".." in parts:
        raise BadRequestError("DOCX archive contains suspicious path entries.")


def _validate_docx_zip_archive(raw_bytes: bytes) -> None:
    """Validate DOCX ZIP structure, encryption flags, paths, and decompression bounds in memory."""
    try:
        zf_cm = zipfile.ZipFile(io.BytesIO(raw_bytes), "r")
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise BadRequestError("File content is not a valid DOCX document.") from exc

    with zf_cm as zf:
        infos = zf.infolist()
        if not infos:
            raise BadRequestError("Unable to parse DOCX document; file may be malformed.")
        if len(infos) > _MAX_DOCX_ZIP_ENTRIES:
            raise BadRequestError("DOCX archive exceeds the maximum permitted entry count.")

        declared_total = 0
        entry_names: set[str] = set()

        for info in infos:
            _validate_docx_zip_entry_name(info.filename)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise BadRequestError("DOCX archive contains suspicious path entries.")
            if info.flag_bits & 0x1:
                raise BadRequestError("Encrypted DOCX archives are not supported.")
            if info.file_size < 0 or info.compress_size < 0:
                raise BadRequestError("Unable to parse DOCX document; file may be malformed.")
            if info.file_size > _MAX_DOCX_ENTRY_UNCOMPRESSED_BYTES:
                raise BadRequestError(
                    "DOCX archive contains an entry exceeding the maximum allowed size."
                )
            declared_total += info.file_size
            if declared_total > _MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES:
                raise BadRequestError(
                    "DOCX uncompressed content exceeds the maximum allowed size."
                )

            if not info.is_dir() and info.file_size > 0:
                if info.compress_size == 0 or (
                    info.file_size / info.compress_size
                ) > _MAX_DOCX_COMPRESSION_RATIO:
                    raise BadRequestError("DOCX archive failed compression safety checks.")

            entry_names.add(info.filename)

        if "word/document.xml" not in entry_names:
            raise BadRequestError("File is missing required DOCX document structure.")

        # Stream-verify actual decompressed bytes to defeat spoofed central-directory sizes.
        actual_total = 0
        for info in infos:
            if info.is_dir():
                continue
            actual_entry = 0
            try:
                with zf.open(info, "r") as member:
                    while True:
                        chunk = member.read(_ZIP_STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        actual_entry += len(chunk)
                        actual_total += len(chunk)
                        if actual_entry > _MAX_DOCX_ENTRY_UNCOMPRESSED_BYTES:
                            raise BadRequestError(
                                "DOCX archive contains an entry exceeding the maximum allowed size."
                            )
                        if actual_total > _MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES:
                            raise BadRequestError(
                                "DOCX uncompressed content exceeds the maximum allowed size."
                            )
                        if actual_entry > 0 and (
                            info.compress_size == 0
                            or (actual_entry / info.compress_size) > _MAX_DOCX_COMPRESSION_RATIO
                        ):
                            raise BadRequestError(
                                "DOCX archive failed compression safety checks."
                            )
            except BadRequestError:
                raise
            except RuntimeError as exc:
                raise BadRequestError("Encrypted or unreadable DOCX entry is not supported.") from exc
            except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, OSError) as exc:
                raise BadRequestError("Unable to parse DOCX document; file may be malformed.") from exc


def _extract_docx_pages(raw_bytes: bytes, *, max_chars: int) -> tuple[tuple[ExtractedPage, ...], int]:
    """Extract normalized text from DOCX paragraphs and tables after ZIP safety verification."""
    _validate_docx_zip_archive(raw_bytes)

    try:
        document = DocxDocument(io.BytesIO(raw_bytes))
    except BadRequestError:
        raise
    except Exception as exc:
        raise BadRequestError("Unable to parse DOCX document; file may be malformed.") from exc

    effective_max_chars = max(1, int(max_chars))
    blocks: list[str] = []
    running_chars = 0

    def _append_block(text: str) -> None:
        nonlocal running_chars
        separator_len = 2 if blocks else 0
        running_chars += separator_len + len(text)
        if running_chars > effective_max_chars:
            raise BadRequestError(
                f"Extracted document text exceeds maximum limit of {effective_max_chars} characters."
            )
        blocks.append(text)

    for para in document.paragraphs:
        txt = normalize_text(para.text)
        if txt:
            _append_block(txt)

    for table in document.tables:
        for row in table.rows:
            row_cells = [normalize_text(cell.text) for cell in row.cells]
            non_empty = [c for c in row_cells if c]
            if non_empty:
                _append_block(" | ".join(non_empty))

    combined = normalize_text("\n\n".join(blocks))
    if not combined:
        raise BadRequestError("No extractable text found in the uploaded DOCX document.")
    if len(combined) > effective_max_chars:
        raise BadRequestError(
            f"Extracted document text exceeds maximum limit of {effective_max_chars} characters."
        )

    return (ExtractedPage(page_number=1, text=combined),), 1


def _extract_txt_pages(raw_bytes: bytes, *, max_chars: int) -> tuple[tuple[ExtractedPage, ...], int]:
    """Decode and normalize plain UTF-8 / UTF-16 / Latin-1 text uploads."""
    is_utf16 = raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff"))
    if not is_utf16 and b"\x00" in raw_bytes:
        raise BadRequestError("Binary content is not allowed in TXT uploads.")

    decoded: str | None = None
    encodings = ("utf-16", "utf-8-sig", "utf-8", "cp1252") if is_utf16 else ("utf-8-sig", "utf-8", "cp1252")
    for enc in encodings:
        try:
            decoded = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise BadRequestError("TXT file encoding could not be decoded safely.")

    normalized = normalize_text(decoded)
    if not normalized:
        raise BadRequestError("No extractable text found in the uploaded TXT file.")
    if len(normalized) > max_chars:
        raise BadRequestError(
            f"Extracted document text exceeds maximum limit of {max_chars} characters."
        )

    return (ExtractedPage(page_number=1, text=normalized),), 1


def extract_document_content(
    *,
    filename: str | None,
    content_type: str | None,
    raw_bytes: bytes,
    max_size_mb: int,
    max_pdf_pages: int,
    max_extracted_chars: int,
) -> ExtractedDocument:
    """Validate an uploaded file and extract normalized page-level text."""
    safe_name, file_type, mime_type = validate_upload_metadata(
        filename=filename,
        content_type=content_type,
        raw_bytes=raw_bytes,
        max_size_mb=max_size_mb,
    )

    if file_type == "pdf":
        pages, page_count = _extract_pdf_pages(
            raw_bytes,
            max_pages=max_pdf_pages,
            max_chars=max_extracted_chars,
        )
    elif file_type == "docx":
        pages, page_count = _extract_docx_pages(
            raw_bytes,
            max_chars=max_extracted_chars,
        )
    else:
        pages, page_count = _extract_txt_pages(
            raw_bytes,
            max_chars=max_extracted_chars,
        )

    total_chars = sum(len(p.text) for p in pages)
    return ExtractedDocument(
        filename=safe_name,
        file_type=file_type,
        mime_type=mime_type,
        pages=pages,
        page_count=page_count,
        total_chars=total_chars,
    )

