import json
from dataclasses import dataclass

from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.config import get_settings
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.services.retrieval import search_similar_chunks

@dataclass
class AgentStep:
    step:int
    tool_name:str
    tool_args:dict
    result_preview:str

@dataclass
class AgentResult:
    answer:str
    model:str
    steps: list[AgentStep]

async def tool_list_documents(db : AsyncSession) ->str:
    stmt = (
        select(Document)
        .where(Document.status == DocumentStatus.COMPLETED.value)
        .order_by(Document.id.desc())
    )
    docs = (await db.execute(stmt)).scalars().all()
    if not docs:
        return "当前知识库暂无已完成的文档"
    lines = []
    for d in docs:
        lines.append(f"ID={d.id} | 文件名={d.filename} | 页数={d.page_count}")
    return "\n".join(lines)
async def tool_search_chunks(db: AsyncSession, query: str, top_k: int = 4, document_id: int | None = None) -> str:
    chunks = await search_similar_chunks(db=db, query=query, top_k=top_k, document_id=document_id)
    if not chunks:
        return "未检错到相关内容"
    lines = []
    for c in chunks:
        lines.append(
            f"[文档ID={c.document_id} | 文件={c.filename} | 第{c.page_number}页 | 相似度={c.score}]\n{c.content}"
        )
    return "\n\n---\n\n".join(lines)

async def tool_read_page(db:AsyncSession,document_id:int,page_number:int)->str:
    stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document_id)
        .where(DocumentChunk.page_number == page_number)
        .order_by(DocumentChunk.chunk_index.asc())
    )
    chunks = (await db.execute(stmt)).scalars().all()
    if not chunks:
        return "未找到该页内容"
    line = []
    for c in chunks:
        line.append(c.content)
    return "\n".join(line)
tools = [
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "列出当前知识库中所有已处理完成的文档，返回文档 ID、文件名和总页数",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
         },
    },
    {
        "type": "function",
        "function": {
            "name": "search_chunks",
            "description": "搜索相关文档",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索的关键词或问题",
                    },
                    "document_id":{
                        "type":"integer"
                    },
                    "top_k":{
                        "type":"integer",
                        "description": "可选：返回的相关分块数量，默认 4",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": "读取指定文档某一页的完整文本内容，用于补充上下文",
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "integer",
                        "description": "文档 ID",
                    },
                    "page_number": {
                        "type": "integer",
                        "description": "页码（从 1 开始）",
                    },
                },
                "required": ["document_id", "page_number"],
            },
        },
    },
]
AGENT_SYSTEM_PROMPT = """你是一个严谨的文档知识库研究 Agent。
你可以按需调用以下工具搜集证据：
1. list_documents：查看当前知识库有哪些已完成的文档及 ID。
2. search_chunks：用关键词或问题做向量语义检索。
3. read_page：当某个分块上下文不完整时，读取该文档指定页码的完整内容。

回答要求：
- 严格基于工具查到的真实文档内容作答，不要编造。
- 在回答中注明引用的文档名和页码。
- 如果查完后仍未找到相关信息，请直接说明。"""
async def run_rag_agent(db:AsyncSession,question:str,max_steps:int = 6)->AgentResult:
    settings = get_settings()
    if not settings.llm_api_key or settings.llm_api_key == "your_api_key_here":
        raise RuntimeError(
            "LLM_API_KEY is not configured. Please copy backend/.env.example to backend/.env "
            "and set LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL."
        )
    client = AsyncOpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
    messages = [{"role":"system","content":AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    steps : list[AgentStep] = []
    for step in range(max_steps):
        res = await client.chat.completions.create(model=settings.llm_model, messages=messages, tools=tools)
        msg = res.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return AgentResult(answer=msg.content or "",model=settings.llm_model,steps=steps)

        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            args = {}
            try:
                args = json.loads(tool_call.function.arguments or "{}")
                if name == "list_documents":
                    tool_result = await tool_list_documents(db)
                elif name == "search_chunks":
                    tool_result = await tool_search_chunks(db, **args)
                elif name == "read_page":
                    tool_result = await tool_read_page(db, **args)
                else:
                    tool_result = f"未知工具: {name}"
            except Exception as exc:
                tool_result = f"工具 {name} 执行失败: {exc}"
            steps.append(
                AgentStep(
                    step=step + 1,
                    tool_name=name,
                    tool_args=args,
                    result_preview=tool_result[:200],
                )
            )
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result,
            }
            )
    return AgentResult(answer="超过最大推理步数，未能完成回答。", model=settings.llm_model, steps=steps)
