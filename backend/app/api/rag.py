from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from app.services.agent import run_rag_agent
from app.core.config import get_settings
from app.core.db import get_db
from app.services.rag import generate_rag_answer
from app.services.retrieval import RetrievedChunk, search_similar_chunks

router = APIRouter(prefix="/api/rag", tags=["rag"])
settings = get_settings()


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="用户检索问题或关键词")
    top_k: int = Field(default=settings.default_top_k, ge=1, le=20, description="返回最相关的分块数量")
    document_id: int | None = Field(default=None, description="可选：限定只在指定文档内检索")
    min_score: float | None = Field(default=None, ge=0.0, le=1.0, description="可选：最低余弦相似度阈值")


class CitationItem(BaseModel):
    ref_index: int
    chunk_id: int
    document_id: int
    filename: str
    chunk_index: int
    page_number: int | None
    score: float
    content: str


class SearchResponse(BaseModel):
    query: str
    total: int
    results: list[CitationItem]


class AgentRequest(BaseModel):
    question: str = Field(..., min_length=1)
    max_steps: int = Field(default=6, ge=1, le=10)

class AgentStepItem(BaseModel):
    step: int
    tool_name: str
    tool_args: dict
    result_preview: str

class AgentResponse(BaseModel):
    question: str
    answer: str
    model: str
    steps: list[AgentStepItem]

class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户提问")
    top_k: int = Field(default=settings.default_top_k, ge=1, le=20, description="用于生成回答的参考分块数量")
    document_id: int | None = Field(default=None, description="可选：限定只在指定文档内提问")
    min_score: float | None = Field(default=None, ge=0.0, le=1.0, description="可选：最低相似度过滤阈值")


class AskResponse(BaseModel):
    question: str
    answer: str
    model: str
    citations: list[CitationItem]


def _to_citations(chunks: list[RetrievedChunk]) -> list[CitationItem]:
    return [
        CitationItem(
            ref_index=idx,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            score=chunk.score,
            content=chunk.content,
        )
        for idx, chunk in enumerate(chunks, start=1)
    ]


@router.post("/search", response_model=SearchResponse)
async def search_documents(
    payload: SearchRequest,
    db: AsyncSession = Depends(get_db),
) -> SearchResponse:
    chunks = await search_similar_chunks(
        db=db,
        query=payload.query,
        top_k=payload.top_k,
        document_id=payload.document_id,
        min_score=payload.min_score,
    )
    items = _to_citations(chunks)
    return SearchResponse(query=payload.query, total=len(items), results=items)


@router.post("/ask", response_model=AskResponse)
async def ask_documents(
    payload: AskRequest,
    db: AsyncSession = Depends(get_db),
) -> AskResponse:
    chunks = await search_similar_chunks(
        db=db,
        query=payload.question,
        top_k=payload.top_k,
        document_id=payload.document_id,
        min_score=payload.min_score,
    )
    citations = _to_citations(chunks)

    try:
        answer, model_name = await generate_rag_answer(payload.question, chunks)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM request failed: {exc}",
        ) from exc

    return AskResponse(
        question=payload.question,
        answer=answer,
        model=model_name,
        citations=citations,
    )

@router.post("/agent", response_model=AgentResponse)
async def agent_research(
    payload: AgentRequest,
    db: AsyncSession = Depends(get_db),
) -> AgentResponse:
    try:
        result = await run_rag_agent(db=db, question=payload.question, max_steps=payload.max_steps)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM request failed: {exc}",
        ) from exc
    step_items = []
    for s in result.steps:
        step_items.append(
            AgentStepItem(
                step=s.step,
                tool_name=s.tool_name,
                tool_args=s.tool_args,
                result_preview=s.result_preview,
            )
        )

    return AgentResponse(
        question=payload.question,
        answer=result.answer,
        model=result.model,
        steps=step_items,
    )