"""User-isolated ChromaDB vector storage with metadata filtering."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from app.core.logging import get_logger
from app.rag.chunker import DocumentChunk

logger = get_logger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved passage with similarity score and source metadata."""

    document_id: str
    user_id: str
    filename: str
    file_type: str
    page_number: int
    chunk_index: int
    score: float
    text: str


class ChromaVectorStore:
    """Persistent ChromaDB wrapper enforcing per-user collection AND metadata isolation."""

    def __init__(
        self,
        *,
        persist_directory: str,
        base_collection_name: str = "nexus_knowledge_base",
        client: Any | None = None,
    ) -> None:
        self._persist_directory = persist_directory
        self._base_collection_name = base_collection_name
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            path = Path(self._persist_directory)
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path))
        return self._client

    def _collection_name_for_user(self, user_id: str) -> str:
        """Build a valid, deterministic Chroma collection name scoped to one user."""
        safe_uid = user_id.replace("-", "").lower()[:32]
        prefix = self._base_collection_name[:24].strip("_") or "nexus"
        return f"{prefix}_u_{safe_uid}"

    def _get_user_collection(self, user_id: str) -> Any:
        client = self._get_client()
        return client.get_or_create_collection(
            name=self._collection_name_for_user(user_id),
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        *,
        user_id: str,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Store document chunks and embeddings under the owner's isolated collection."""
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings lengths must match.")
        if not chunks:
            return 0

        for chunk in chunks:
            if chunk.user_id != user_id:
                raise PermissionError("Chunk owner mismatch during vector upsert.")

        collection = self._get_user_collection(user_id)
        ids = [f"{chunk.document_id}:{chunk.chunk_index}" for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "document_id": chunk.document_id,
                "user_id": user_id,
                "filename": chunk.filename,
                "file_type": chunk.file_type,
                "page_number": int(chunk.page_number),
                "chunk_index": int(chunk.chunk_index),
            }
            for chunk in chunks
        ]

        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=[list(vec) for vec in embeddings],
            metadatas=metadatas,
        )
        return len(chunks)

    def query(
        self,
        *,
        user_id: str,
        query_embedding: Sequence[float],
        top_k: int = 5,
        min_score: float | None = None,
        document_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run semantic similarity search strictly scoped to `user_id`."""
        collection = self._get_user_collection(user_id)
        count = int(collection.count())
        if count == 0:
            return []

        where_filter: dict[str, Any]
        if document_ids:
            doc_id_list = [str(d) for d in document_ids if str(d).strip()]
            where_filter = {
                "$and": [
                    {"user_id": user_id},
                    {"document_id": {"$in": doc_id_list}},
                ]
            }
        else:
            where_filter = {"user_id": user_id}

        n_results = min(max(top_k, 1), count)
        raw = collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for text, meta, dist in zip(docs_list, metas_list, dists_list):
            if not isinstance(meta, dict):
                continue
            if str(meta.get("user_id", "")) != user_id:
                continue
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            if min_score is not None and similarity < min_score:
                continue
            results.append(
                RetrievedChunk(
                    document_id=str(meta.get("document_id", "")),
                    user_id=user_id,
                    filename=str(meta.get("filename", "")),
                    file_type=str(meta.get("file_type", "")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=round(similarity, 4),
                    text=str(text or ""),
                )
            )

        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    def delete_document(self, *, user_id: str, document_id: str) -> int:
        """Delete all vectors belonging to `(user_id, document_id)`."""
        collection = self._get_user_collection(user_id)
        where_filter = {
            "$and": [
                {"user_id": user_id},
                {"document_id": document_id},
            ]
        }
        existing = collection.get(where=where_filter, include=[])
        existing_ids = list(existing.get("ids") or [])
        if not existing_ids:
            return 0
        collection.delete(ids=existing_ids)
        return len(existing_ids)

