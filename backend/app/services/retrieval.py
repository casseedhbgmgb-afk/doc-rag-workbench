import asyncio
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document, DocumentChunk, DocumentStatus
from app.services.embeddings import embed_texts_sync


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    filename: str
    chunk_index: int
    page_number: int | None
    content: str
    score: float


async def search_similar_chunks(
    db: AsyncSession,
    query: str,
    top_k: int = 5,
    document_id: int | None = None,
    min_score: float | None = None,
) -> list[RetrievedChunk]:
    """Embed the user query and retrieve the top-k most similar document chunks via pgvector."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    vectors = await asyncio.to_thread(embed_texts_sync, [cleaned_query])
    query_vector = vectors[0]

    distance_expr = DocumentChunk.embedding.cosine_distance(query_vector).label("distance")

    stmt = (
        select(DocumentChunk, Document.filename, distance_expr)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == DocumentStatus.COMPLETED.value)
        .where(DocumentChunk.embedding.is_not(None))
    )

    if document_id is not None:
        stmt = stmt.where(DocumentChunk.document_id == document_id)

    stmt = stmt.order_by(distance_expr.asc()).limit(max(1, min(top_k, 20)))

    rows = (await db.execute(stmt)).all()

    results: list[RetrievedChunk] = []
    for chunk, filename, distance in rows:
        # pgvector cosine_distance = 1 - cosine_similarity
        score = round(max(0.0, min(1.0, 1.0 - float(distance))), 4)
        if min_score is not None and score < min_score:
            continue
        results.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                filename=filename,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                content=chunk.content,
                score=score,
            )
        )

    return results
