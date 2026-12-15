"""Authenticated RAG document upload, management, status, deletion, and search endpoints."""

import uuid

from fastapi import APIRouter, Depends, File, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import (
    get_current_user,
    get_rag_service,
    require_crud_rate_limit,
    require_rag_search_rate_limit,
)
from app.core.config import Settings, get_settings
from app.core.exceptions import BadRequestError
from app.core.rate_limit import (
    RateLimiterBackend,
    acquire_upload_ingestion_lease,
    enforce_upload_rate_limits,
    get_rate_limiter,
)
from app.database.session import get_db
from app.models.user import User
from app.schemas.rag import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentSearchRequest,
    DocumentSearchResponse,
    DocumentStatusResponse,
    DocumentUploadResponse,
)
from app.services.rag_service import RAGService

router = APIRouter(prefix="/documents", tags=["Documents (RAG)"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF, TXT, or DOCX document",
)
async def upload_document(
    file: UploadFile = File(...),
    reprocess: bool = Query(default=False, description="Re-embed if identical content already exists."),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    rag_service: RAGService = Depends(get_rag_service),
    settings: Settings = Depends(get_settings),
    limiter: RateLimiterBackend = Depends(get_rate_limiter),
) -> DocumentUploadResponse:
    """Validate, extract, chunk, embed, and store a user-owned knowledge base document."""
    uid = str(current_user.id)
    lease = None
    max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    try:
        await enforce_upload_rate_limits(user_id=uid, limiter=limiter, settings=settings)
        lease = await acquire_upload_ingestion_lease(user_id=uid, limiter=limiter, settings=settings)

        # Read bounded by max_bytes + 1 so oversized uploads fail fast without buffering huge files
        raw_bytes = await file.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            raise BadRequestError(
                f"File exceeds the maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB."
            )

        doc, deduplicated = await rag_service.ingest_document(
            db=db,
            user_id=current_user.id,
            filename=file.filename,
            content_type=file.content_type,
            raw_bytes=raw_bytes,
            reprocess=reprocess,
        )
    finally:
        await file.close()
        if lease is not None:
            await lease.release_async()

    base = DocumentResponse.model_validate(doc)
    return DocumentUploadResponse(**base.model_dump(), deduplicated=deduplicated)


@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List current user's uploaded documents",
    dependencies=[Depends(require_crud_rate_limit)],
)
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    rag_service: RAGService = Depends(get_rag_service),
) -> DocumentListResponse:
    """Return metadata for all documents owned by the authenticated user."""
    docs = rag_service.list_documents(db=db, user_id=current_user.id)
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(doc) for doc in docs],
        total=len(docs),
    )


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get document processing status",
    dependencies=[Depends(require_crud_rate_limit)],
)
def get_document_status(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    rag_service: RAGService = Depends(get_rag_service),
) -> DocumentStatusResponse:
    """Return processing status and chunk counts for a user-owned document."""
    doc = rag_service.get_document(db=db, user_id=current_user.id, document_id=document_id)
    return DocumentStatusResponse.model_validate(doc)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete a document and its vector embeddings",
    dependencies=[Depends(require_crud_rate_limit)],
)
def delete_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    rag_service: RAGService = Depends(get_rag_service),
) -> DocumentDeleteResponse:
    """Delete a user-owned document record and clean up its ChromaDB vectors."""
    vectors_deleted = rag_service.delete_document(
        db=db,
        user_id=current_user.id,
        document_id=document_id,
    )
    return DocumentDeleteResponse(
        deleted=True,
        document_id=document_id,
        vectors_deleted=vectors_deleted,
    )


@router.post(
    "/search",
    response_model=DocumentSearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Search user's documents and generate grounded RAG answer",
    dependencies=[Depends(require_rag_search_rate_limit)],
)
async def search_documents(
    payload: DocumentSearchRequest,
    current_user: User = Depends(get_current_user),
    rag_service: RAGService = Depends(get_rag_service),
) -> DocumentSearchResponse:
    """Run user-scoped semantic similarity search and return grounded citations."""
    return await rag_service.search_documents(
        user_id=current_user.id,
        query=payload.query,
        top_k=payload.top_k,
        min_score=payload.min_score,
        document_ids=payload.document_ids,
        generate_answer=payload.generate_answer,
    )

