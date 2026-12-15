from openai import AsyncOpenAI

from app.core.config import get_settings
from app.services.retrieval import RetrievedChunk

SYSTEM_PROMPT = """你是一个严谨的文档知识库问答助手。请严格基于下面提供的【参考资料】回答用户问题：
1. 只能使用参考资料中的信息作答，不要编造资料中不存在的事实。
2. 在回答的关键结论处，使用 [1]、[2] 这样的编号标注对应的参考资料来源。
3. 如果参考资料中没有足够信息回答问题，请直接说明“当前文档库中未找到足够的相关信息”。
4. 回答尽量简洁、条理清晰。"""


def build_rag_messages(question: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    """Format retrieved chunks with numbered source headers into chat messages."""
    context_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        page_label = f"第 {chunk.page_number} 页" if chunk.page_number is not None else "未知页码"
        context_blocks.append(
            f"[{idx}] 文档: {chunk.filename} ({page_label}, 相似度: {chunk.score:.4f})\n{chunk.content}"
        )

    context_text = "\n\n---\n\n".join(context_blocks)
    user_prompt = f"【参考资料】\n{context_text}\n\n【用户问题】\n{question}"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


async def generate_rag_answer(question: str, chunks: list[RetrievedChunk]) -> tuple[str, str]:
    """Call an OpenAI-compatible chat model to synthesize a grounded answer with citations."""
    settings = get_settings()
    if not settings.llm_api_key or settings.llm_api_key == "your_api_key_here":
        raise RuntimeError(
            "LLM_API_KEY is not configured. Please copy backend/.env.example to backend/.env "
            "and set LLM_API_KEY, LLM_BASE_URL, and LLM_MODEL."
        )

    if not chunks:
        return "当前文档库中未检索到与该问题相关的片段，无法回答。", settings.llm_model

    client = AsyncOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
    )

    messages = build_rag_messages(question, chunks)
    response = await client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,
        temperature=settings.llm_temperature,
    )

    answer = (response.choices[0].message.content or "").strip()
    return answer, settings.llm_model
