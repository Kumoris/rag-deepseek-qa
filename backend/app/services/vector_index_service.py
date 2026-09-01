from __future__ import annotations

from datetime import datetime, timezone

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.chunk import ChunkedDocument, DocumentChunk
from app.schemas.indexing import (
    DeleteDocumentIndexResponse,
    IndexDocumentResponse,
    IndexedDocumentItem,
    IndexedDocumentsResponse,
)
from app.security.prompt_injection import detect_prompt_injection_text
from app.services.chroma_service import CHROMA_COLLECTION_NAME, ChromaService
from app.services.chunk_store import ChunkStore
from app.services.document_store import DocumentStore
from app.services.embedding_service import (
    EXPECTED_BGE_M3_DENSE_DIMENSION,
    MAX_EMBEDDING_BATCH_SIZE,
    EmbeddingService,
)
from app.utils.id_utils import validate_document_id


class VectorIndexService:
    def __init__(
        self,
        *,
        settings: Settings,
        document_store: DocumentStore,
        embedding_service: EmbeddingService,
        chroma_service: ChromaService,
    ):
        self.settings = settings
        self.document_store = document_store
        self.embedding_service = embedding_service
        self.chroma_service = chroma_service
        self.chunk_store = ChunkStore(settings.chunks_path)

    def index_document(self, document_id: str) -> IndexDocumentResponse:
        safe_id = validate_document_id(document_id)
        document = self.document_store.get_document(safe_id)
        if document is None:
            raise AppError("Document not found.", 404, "DOCUMENT_NOT_FOUND")

        try:
            chunked = self._load_chunks(safe_id)
            self._validate_chunks(chunked, safe_id)
            chunks = chunked.chunks
            embeddings = self._embed_chunks(chunks)
            self._validate_embeddings(embeddings, len(chunks))
            indexed_at = datetime.now(timezone.utc).isoformat()

            # Replace the complete document index only after all embeddings exist.
            # A failed replacement is intentionally left unindexed, never stale.
            self.chroma_service.delete_document(safe_id)
            self.chroma_service.upsert_chunks(
                ids=[chunk.chunk_id for chunk in chunks],
                documents=[chunk.text for chunk in chunks],
                embeddings=embeddings,
                metadatas=[self._metadata_for_chunk(chunk, indexed_at) for chunk in chunks],
            )
            expected_ids = {chunk.chunk_id for chunk in chunks}
            actual_ids = set(self.chroma_service.get_document_ids(safe_id))
            if actual_ids != expected_ids:
                raise AppError(
                    "ChromaDB index verification failed.",
                    503,
                    "CHROMA_INDEX_VERIFY_FAILED",
                )
            self.document_store.update_document(
                safe_id,
                {
                    "status": "indexed",
                    "indexed_at": indexed_at,
                    "indexed_chunk_count": len(chunks),
                    "embedding_model": self.embedding_service.model_name,
                    "embedding_dimension": EXPECTED_BGE_M3_DENSE_DIMENSION,
                    "vector_collection": CHROMA_COLLECTION_NAME,
                    "index_error": None,
                },
            )
        except AppError as exc:
            self._record_index_error(safe_id, exc.error_code)
            raise

        return IndexDocumentResponse(
            document_id=safe_id,
            status="indexed",
            collection=CHROMA_COLLECTION_NAME,
            embedding_model=self.embedding_service.model_name,
            embedding_dimension=EXPECTED_BGE_M3_DENSE_DIMENSION,
            indexed_chunk_count=len(chunks),
            indexed_at=indexed_at,
        )

    def delete_document_index(self, document_id: str) -> DeleteDocumentIndexResponse:
        safe_id = validate_document_id(document_id)
        document = self.document_store.get_document(safe_id)
        deleted_count = self.chroma_service.delete_document(safe_id)
        if document is None and deleted_count == 0:
            raise AppError("Index not found.", 404, "INDEX_NOT_FOUND")

        if document is not None:
            self.document_store.update_document(
                safe_id,
                {
                    "status": "chunked",
                    "indexed_at": None,
                    "indexed_chunk_count": None,
                    "embedding_model": None,
                    "embedding_dimension": None,
                    "vector_collection": None,
                    "index_error": None,
                },
            )

        return DeleteDocumentIndexResponse(
            document_id=safe_id,
            deleted=True,
            collection=CHROMA_COLLECTION_NAME,
            deleted_vector_count=deleted_count,
        )

    def invalidate_document_index(self, document_id: str, *, fallback_status: str) -> int | None:
        safe_id = validate_document_id(document_id)
        if self.document_store.get_document(safe_id) is None:
            raise AppError("Document not found.", 404, "DOCUMENT_NOT_FOUND")
        deleted_count = self.chroma_service.delete_document(safe_id)
        self.document_store.update_document(
            safe_id,
            {
                "status": fallback_status,
                "indexed_at": None,
                "indexed_chunk_count": None,
                "embedding_model": None,
                "embedding_dimension": None,
                "vector_collection": None,
                "index_error": None,
            },
        )
        return deleted_count

    def list_indexed_documents(self) -> IndexedDocumentsResponse:
        documents = [
            IndexedDocumentItem(
                document_id=document.document_id,
                original_filename=document.original_filename,
                file_ext=document.file_ext,
                status=document.status,
                indexed_chunk_count=document.indexed_chunk_count,
                embedding_model=document.embedding_model,
                indexed_at=document.indexed_at,
            )
            for document in self.document_store.list_documents()
            if document.status == "indexed"
        ]
        return IndexedDocumentsResponse(
            collection=CHROMA_COLLECTION_NAME,
            documents=documents,
            count=len(documents),
        )

    def _load_chunks(self, document_id: str) -> ChunkedDocument:
        try:
            chunked = self.chunk_store.load_chunked_document(document_id)
        except AppError as exc:
            if exc.error_code == "CHUNK_STORE_ERROR":
                raise AppError("Chunks JSON is invalid.", 422, "CHUNKS_INVALID") from exc
            raise
        if chunked is None:
            raise AppError("Chunks not found.", 404, "CHUNKS_NOT_FOUND")
        return chunked

    def _validate_chunks(self, chunked: ChunkedDocument, document_id: str) -> None:
        if not chunked.chunks:
            raise AppError("Chunks are empty.", 422, "CHUNKS_EMPTY")
        for chunk in chunked.chunks:
            if (
                chunk.document_id != document_id
                or not chunk.chunk_id
                or chunk.chunk_index is None
                or chunk.page_number is None
                or not chunk.text.strip()
                or chunk.char_count is None
                or chunk.start_char is None
                or chunk.end_char is None
            ):
                raise AppError("Chunks JSON is invalid.", 422, "CHUNKS_INVALID")

    def _embed_chunks(self, chunks: list[DocumentChunk]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for start in range(0, len(chunks), MAX_EMBEDDING_BATCH_SIZE):
            batch = chunks[start : start + MAX_EMBEDDING_BATCH_SIZE]
            embeddings.extend(self.embedding_service.embed_texts([chunk.text for chunk in batch]))
        return embeddings

    def _validate_embeddings(self, embeddings: list[list[float]], expected_count: int) -> None:
        if len(embeddings) != expected_count:
            raise AppError(
                "Embedding result count does not match chunks count.",
                500,
                "EMBEDDING_RESULT_COUNT_MISMATCH",
            )
        if any(len(vector) != EXPECTED_BGE_M3_DENSE_DIMENSION for vector in embeddings):
            raise AppError(
                "Embedding dimension mismatch.",
                500,
                "EMBEDDING_DIMENSION_MISMATCH",
            )

    def _metadata_for_chunk(self, chunk: DocumentChunk, indexed_at: str) -> dict:
        return {
            "document_id": chunk.document_id,
            "chunk_id": chunk.chunk_id,
            "chunk_index": chunk.chunk_index,
            "page_number": chunk.page_number,
            "original_filename": chunk.metadata.original_filename,
            "stored_filename": chunk.metadata.stored_filename,
            "file_ext": chunk.metadata.file_ext,
            "char_count": chunk.char_count,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
            "embedding_model": self.embedding_service.model_name,
            "embedding_dimension": EXPECTED_BGE_M3_DENSE_DIMENSION,
            "indexed_at": indexed_at,
            "source_type": "chunk",
            "possible_prompt_injection": detect_prompt_injection_text(chunk.text),
        }

    def _record_index_error(self, document_id: str, error_code: str) -> None:
        document = self.document_store.get_document(document_id)
        if document is None:
            return
        updates = {
            "status": "chunked",
            "indexed_at": None,
            "indexed_chunk_count": None,
            "embedding_model": None,
            "embedding_dimension": None,
            "vector_collection": None,
            "index_error": error_code,
        }
        self.document_store.update_document(document_id, updates)
