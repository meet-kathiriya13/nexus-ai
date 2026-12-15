"""Pydantic schemas for RAG document ingestion, management, search, and citations."""

from datetime import datetime
import uuid

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.ai import TokenUsage


class DocumentResponse(BaseModel):
    """Public metadata for a user-owned document (never exposes server paths)."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    file_type: str
    mime_type: str
    file_size_bytes: int
    status: str
    page_count: int
    chunk_count: int
    embedding_model: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(DocumentResponse):
    """Upload response indicating whether an identical document was deduplicated."""

    deduplicated: bool = False


class DocumentListResponse(BaseModel):
    """Paginated/listed documents belonging to the authenticated user."""

    documents: list[DocumentResponse]
    total: int


class DocumentStatusResponse(BaseModel):
    """Processing status snapshot for a single user-owned document."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    status: str
    page_count: int
    chunk_count: int
    error_message: str | None = None
    updated_at: datetime


class DocumentDeleteResponse(BaseModel):
    """Confirmation returned after deleting a document and its vectors."""

    deleted: bool = True
    document_id: uuid.UUID
    vectors_deleted: int


class DocumentSearchRequest(BaseModel):
    """Semantic search and optional RAG answer request scoped to the current user."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    document_ids: list[uuid.UUID] | None = Field(default=None, max_length=20)
    generate_answer: bool = True

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank search queries."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query must not be empty.")
        return cleaned


class CitationSource(BaseModel):
    """Grounded citation derived strictly from retrieved document chunk metadata."""

    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    score: float
    excerpt: str


class DocumentSearchResponse(BaseModel):
    """Structured RAG retrieval and grounded response payload."""

    query: str
    found_context: bool
    answer: str
    citations: list[CitationSource]
    usage: TokenUsage | None = None

