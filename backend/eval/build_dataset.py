"""
合成黄金评测集生成脚本（Synthetic Eval Dataset Builder）

支持两种输入来源：
1. 默认从 PostgreSQL 的 document_chunks 表中按文档均匀采样高质量分块；
2. 指定 --pdf-dir <目录> 时，直接批量解析目录下的 PDF / TXT / MD 文件。

自动按比例合成 3 类评测样本（事实细节题、跨块推理题、无答案拒答题），
经质量规则过滤后输出为标准 JSONL（兼容 Ragas 与本项目的 run_eval.py）。
"""

import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import random
import re
from typing import Any

from openai import AsyncOpenAI
from sqlalchemy import select

from app.core.config import get_settings
from app.core.db import AsyncSessionLocal
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.services.parser import parse_file_to_chunks

AMBIGUOUS_PHRASES = (
    "上述",
    "上面提到",
    "本文",
    "本页",
    "该文档",
    "这段话",
    "这段文字",
    "这段内容",
    "如下图",
    "如图所示",
    "上表",
)

SYNTHESIS_PROMPTS: dict[str, str] = {
    "factual": """请基于下面这段【文档片段】生成一个高质量的事实型问答对，用于评测 RAG 系统。
要求：
1. 问题必须自包含（不能出现“本文”“上述”“这段内容”等模糊指代），明确点出主体名称或概念。
2. 答案必须严格来源于文档片段，简洁准确。
3. 只输出合法 JSON，格式为：{"question": "...", "ground_truth": "..."}""",
    "multi_hop": """请基于下面合并的两段【文档片段】生成一个需要综合两段信息才能回答的推理/归纳型问答对，用于评测 Agentic RAG。
要求：
1. 问题必须自包含，不要使用“上述”“本文”“第一段”等模糊指代。
2. 答案必须综合两段片段的真实信息，条理清晰。
3. 只输出合法 JSON，格式为：{"question": "...", "ground_truth": "..."}""",
    "unanswerable": """请基于下面这段【文档片段】的主题，构造一个“看起来相关、但文档片段中完全没有给出答案”的负样本问题，用于测试 RAG 系统的防幻觉与拒答能力。
要求：
1. 问题必须自包含且与文档主题相关，但答案在原文中绝对找不到（例如询问文中未提及的具体年份、金额、未出现的对比对象等）。
2. ground_truth 固定填："当前文档库中未找到足够的相关信息，无法回答。"
3. 只输出合法 JSON，格式为：{"question": "...", "ground_truth": "..."}""",
}


def is_valid_question(question: str, ground_truth: str) -> bool:
    """Filter out empty, too-short, or context-dependent ambiguous questions."""
    q = (question or "").strip()
    gt = (ground_truth or "").strip()
    if len(q) < 6 or len(gt) < 4:
        return False
    for phrase in AMBIGUOUS_PHRASES:
        if phrase in q:
            return False
    return True


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON object from LLM output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from LLM.")
    return data


async def load_chunks_from_db(min_chars: int = 80) -> list[dict[str, Any]]:
    """Load completed document chunks from PostgreSQL."""
    async with AsyncSessionLocal() as db:
        stmt = (
            select(DocumentChunk, Document.filename)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == DocumentStatus.COMPLETED.value)
            .order_by(DocumentChunk.document_id.asc(), DocumentChunk.chunk_index.asc())
        )
        rows = (await db.execute(stmt)).all()

    items: list[dict[str, Any]] = []
    for chunk, filename in rows:
        content = (chunk.content or "").strip()
        if len(content) < min_chars:
            continue
        items.append(
            {
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "filename": filename,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "content": content,
            }
        )
    return items


def load_chunks_from_dir(pdf_dir: Path, min_chars: int = 80) -> list[dict[str, Any]]:
    """Parse PDF/TXT/MD files from a local directory without requiring DB access."""
    settings = get_settings()
    allowed = {".pdf", ".txt", ".md"}
    files = sorted(p for p in pdf_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed)

    items: list[dict[str, Any]] = []
    synthetic_chunk_id = 1
    for doc_idx, path in enumerate(files, start=1):
        try:
            parsed = parse_file_to_chunks(
                file_path=path,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
        except Exception as exc:
            print(f"[跳过] 解析失败 {path.name}: {exc}")
            continue

        for chunk in parsed.chunks:
            content = chunk.content.strip()
            if len(content) < min_chars:
                continue
            items.append(
                {
                    "chunk_id": synthetic_chunk_id,
                    "document_id": doc_idx,
                    "filename": path.name,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number,
                    "content": content,
                }
            )
            synthetic_chunk_id += 1
    return items


def select_candidate_units(
    chunks: list[dict[str, Any]],
    max_samples: int,
    seed: int = 42,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Build balanced (question_type, [chunk, ...]) units across documents."""
    rng = random.Random(seed)
    by_doc: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in chunks:
        by_doc[item["document_id"]].append(item)

    # Round-robin sample chunks across documents for broad coverage.
    doc_queues: list[list[dict[str, Any]]] = []
    for doc_chunks in by_doc.values():
        copied = list(doc_chunks)
        rng.shuffle(copied)
        doc_queues.append(copied)

    sampled_singles: list[dict[str, Any]] = []
    while doc_queues and len(sampled_singles) < max_samples:
        next_queues: list[list[dict[str, Any]]] = []
        for q in doc_queues:
            if q and len(sampled_singles) < max_samples:
                sampled_singles.append(q.pop())
            if q:
                next_queues.append(q)
        doc_queues = next_queues

    # Build adjacent pairs for multi-hop questions.
    adjacent_pairs: list[list[dict[str, Any]]] = []
    for doc_chunks in by_doc.values():
        ordered = sorted(doc_chunks, key=lambda x: x["chunk_index"])
        for i in range(len(ordered) - 1):
            adjacent_pairs.append([ordered[i], ordered[i + 1]])
    rng.shuffle(adjacent_pairs)

    n_unanswerable = max(1, round(max_samples * 0.2)) if max_samples >= 5 else 0
    n_multi_hop = min(len(adjacent_pairs), round(max_samples * 0.3)) if max_samples >= 3 else 0
    n_factual = max(1, max_samples - n_multi_hop - n_unanswerable)

    units: list[tuple[str, list[dict[str, Any]]]] = []
    for chunk in sampled_singles[:n_factual]:
        units.append(("factual", [chunk]))
    for pair in adjacent_pairs[:n_multi_hop]:
        units.append(("multi_hop", pair))
    for chunk in sampled_singles[n_factual : n_factual + n_unanswerable]:
        units.append(("unanswerable", [chunk]))

    return units[:max_samples]


async def synthesize_one_sample(
    client: AsyncOpenAI,
    model: str,
    q_type: str,
    unit_chunks: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Call LLM to synthesize a single (question, ground_truth, context) sample."""
    context_text = "\n\n---\n\n".join(
        f"[文档: {c['filename']} | 第 {c['page_number']} 页]\n{c['content']}" for c in unit_chunks
    )
    prompt = SYNTHESIS_PROMPTS[q_type]

    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个严谨的 RAG 评测数据集构建专家，只输出合法 JSON。"},
            {"role": "user", "content": f"{prompt}\n\n【文档片段】\n{context_text}"},
        ],
        temperature=0.3,
    )
    raw = (response.choices[0].message.content or "").strip()
    parsed = extract_json_object(raw)

    question = str(parsed.get("question", "")).strip()
    ground_truth = str(parsed.get("ground_truth", "")).strip()
    if not is_valid_question(question, ground_truth):
        return None

    first = unit_chunks[0]
    return {
        "question": question,
        "ground_truth": ground_truth,
        "reference_context": "\n\n".join(c["content"] for c in unit_chunks),
        "question_type": q_type,
        "source_document_id": first["document_id"],
        "source_filename": first["filename"],
        "source_page_number": first["page_number"],
        "source_chunk_ids": [c["chunk_id"] for c in unit_chunks],
    }


async def build_dataset(
    output_path: Path,
    max_samples: int = 20,
    pdf_dir: Path | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    settings = get_settings()
    if not settings.llm_api_key or settings.llm_api_key == "your_api_key_here":
        raise RuntimeError("请先在 backend/.env 中配置 LLM_API_KEY。")

    chunks = load_chunks_from_dir(pdf_dir) if pdf_dir else await load_chunks_from_db()
    if not chunks:
        raise RuntimeError("未找到可用于合成评测集的文档分块，请先上传文档或检查 --pdf-dir。")

    units = select_candidate_units(chunks, max_samples=max_samples, seed=seed)
    client = AsyncOpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

    dataset: list[dict[str, Any]] = []
    for idx, (q_type, unit_chunks) in enumerate(units, start=1):
        try:
            sample = await synthesize_one_sample(client, settings.llm_model, q_type, unit_chunks)
        except Exception as exc:
            print(f"[{idx}/{len(units)}] 合成失败 ({q_type}): {exc}")
            continue

        if sample is None:
            print(f"[{idx}/{len(units)}] 质量过滤淘汰 ({q_type})")
            continue

        sample["id"] = len(dataset) + 1
        dataset.append(sample)
        print(f"[{idx}/{len(units)}] 合成成功 ({q_type}): {sample['question'][:45]}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n已完成！共生成 {len(dataset)} 条黄金评测样本 -> {output_path}")
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="合成 RAG 黄金评测集 (JSONL)")
    parser.add_argument("--output", type=Path, default=Path("eval/golden_dataset.jsonl"), help="输出 JSONL 路径")
    parser.add_argument("--max-samples", type=int, default=20, help="目标生成样本数（默认 20）")
    parser.add_argument("--pdf-dir", type=Path, default=None, help="可选：从本地目录批量解析 PDF/TXT/MD")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    asyncio.run(
        build_dataset(
            output_path=args.output,
            max_samples=args.max_samples,
            pdf_dir=args.pdf_dir,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()
