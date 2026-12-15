import asyncio
from datetime import datetime, timezone

from arq import create_pool
from arq.connections import RedisSettings
from sqlalchemy import delete, select

from app.core.config import get_settings
from app.core.db import AsyncSessionLocal
from app.models.document import Document, DocumentChunk
from app.services.embeddings import embed_texts_sync
from app.services.parser import parse_file_to_chunks

settings = get_settings()


def _parse_redis_settings(redis_url: str) -> RedisSettings:
    return RedisSettings.from_dsn(redis_url)


async def enqueue_document_processing(document_id: int, file_path: str) -> None:
    """Enqueue an asynchronous document parsing and embedding job into Redis."""
    redis = await create_pool(_parse_redis_settings(settings.redis_url))
    try:
        await redis.enqueue_job("process_document_task", document_id, file_path)
    finally:
        await redis.aclose()


def _build_chunk_row(doc_id: int, item, embedding: list[float] | None) -> DocumentChunk:
    """Build a DocumentChunk ORM instance matching the active table columns."""
    columns = set(DocumentChunk.__table__.columns.keys())
    kwargs: dict = {
        "document_id": doc_id,
        "chunk_index": item.chunk_index,
        "page_number": item.page_number,
        "content": item.content,
    }
    if "extra_metadata" in columns:
        kwargs["extra_metadata"] = item.metadata
    elif "chunk_metadata" in columns:
        kwargs["chunk_metadata"] = item.metadata
    elif "metadata" in columns:
        kwargs["metadata"] = item.metadata
    if "embedding" in columns:
        kwargs["embedding"] = embedding
    return DocumentChunk(**kwargs)


async def process_document_task(ctx: dict, document_id: int, file_path: str) -> dict:
    """Parse a document into chunks, generate embeddings, and persist them."""
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Document).where(Document.id == document_id))
        doc = result.scalar_one_or_none()
        if doc is None:
            return {"status": "missing", "document_id": document_id}

        doc.status = "processing"
        if hasattr(doc, "error_message"):
            doc.error_message = None
        await db.commit()

        try:
            parsed = parse_file_to_chunks(
                file_path=file_path,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )

            # Generate embeddings in a worker thread so the async event loop stays responsive.
            chunk_texts = [item.content for item in parsed.chunks]
            embeddings = await asyncio.to_thread(embed_texts_sync, chunk_texts)

            await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
            chunk_rows = [
                _build_chunk_row(doc.id, item, emb)
                for item, emb in zip(parsed.chunks, embeddings)
            ]
            db.add_all(chunk_rows)

            if hasattr(doc, "page_count"):
                doc.page_count = parsed.page_count
            doc.status = "completed"
            if hasattr(doc, "processed_at"):
                doc.processed_at = datetime.now(timezone.utc)
            await db.commit()

            return {
                "status": "completed",
                "document_id": document_id,
                "chunk_count": len(chunk_rows),
            }
        except Exception as exc:
            await db.rollback()
            refreshed = await db.execute(select(Document).where(Document.id == document_id))
            target_doc = refreshed.scalar_one_or_none()
            if target_doc is not None:
                target_doc.status = "failed"
                if hasattr(target_doc, "error_message"):
                    target_doc.error_message = str(exc)[:1000]
                await db.commit()
            return {"status": "failed", "document_id": document_id, "error": str(exc)}


class WorkerSettings:
    functions = [process_document_task]
    redis_settings = _parse_redis_settings(settings.redis_url)
    max_jobs = 5
    job_timeout = 300
