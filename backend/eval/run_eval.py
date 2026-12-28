"""
RAG & Agentic RAG 自动化评测脚本（Evaluation Runner）

读取 eval/golden_dataset.jsonl，支持：
1. 检索层客观评测（0 API 成本）：Hit Rate@K（召回命中率）、MRR（平均倒数排名）
2. 生成层评测（LLM-as-a-Judge，对齐 Ragas 核心维度）：
   - Faithfulness（忠实度 / 防幻觉，0~1）
   - Answer Correctness（答案准确度，0~1）
   - Refusal Accuracy（负样本拒答准确率，0~1）
3. 支持对比模式：--mode ask | agent | both | retrieval-only
"""

import argparse
import asyncio
import json
from pathlib import Path
import time
from typing import Any

from openai import AsyncOpenAI

from app.core.config import get_settings
from app.core.db import AsyncSessionLocal
from app.services.agent import run_rag_agent
from app.services.rag import generate_rag_answer
from app.services.retrieval import RetrievedChunk, search_similar_chunks
from eval.build_dataset import extract_json_object

JUDGE_PROMPT = """你是一个极其严格的 RAG 自动化评测裁判（类似 Ragas 框架）。请根据以下输入打分：
- question: 用户问题
- question_type: 题型（factual / multi_hop / unanswerable）
- ground_truth: 参考标准答案
- contexts: 系统检索到的参考上下文
- answer: 系统生成的实际回答

请按以下标准输出 0.0 到 1.0 之间的小数分数：
1. faithfulness（忠实度）：回答中的陈述是否严格基于 contexts，没有编造原文不存在的事实？（无幻觉给 1.0，部分编造给 0.5，严重幻觉给 0.0；若系统诚实拒答且无编造，给 1.0）
2. answer_correctness（答案准确度）：
   - 若 question_type 是 unanswerable：系统明确表示“文档中未找到/无法回答”则给 1.0，胡乱编造答案则给 0.0。
   - 若 question_type 是 factual / multi_hop：对比 ground_truth，核心事实完全覆盖给 1.0，部分覆盖给 0.5，答错或漏答给 0.0。

只输出合法 JSON：
{"faithfulness": 0.0, "answer_correctness": 0.0, "reason": "一句话简评"}"""


def load_dataset(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            cleaned = line.strip()
            if cleaned:
                rows.append(json.loads(cleaned))
    return rows


def compute_retrieval_metrics(
    retrieved_chunks: list[RetrievedChunk],
    expected_chunk_ids: list[int],
    expected_filename: str | None = None,
    expected_page: int | None = None,
) -> tuple[float, float]:
    """Compute Hit@K (1.0 or 0.0) and Reciprocal Rank for one query."""
    expected_id_set = set(expected_chunk_ids or [])
    for rank, chunk in enumerate(retrieved_chunks, start=1):
        id_hit = chunk.chunk_id in expected_id_set
        file_page_hit = (
            expected_filename is not None
            and chunk.filename == expected_filename
            and (expected_page is None or chunk.page_number == expected_page)
        )
        if id_hit or file_page_hit:
            return 1.0, round(1.0 / rank, 4)
    return 0.0, 0.0


async def judge_answer(
    client: AsyncOpenAI,
    model: str,
    sample: dict[str, Any],
    contexts: list[str],
    answer: str,
) -> dict[str, Any]:
    """Score faithfulness and answer_correctness via LLM-as-a-Judge."""
    payload = {
        "question": sample["question"],
        "question_type": sample.get("question_type", "factual"),
        "ground_truth": sample["ground_truth"],
        "contexts": contexts[:5],
        "answer": answer,
    }
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是严谨的 RAG 评测裁判，只输出合法 JSON。"},
            {"role": "user", "content": f"{JUDGE_PROMPT}\n\n【待评测数据】\n{json.dumps(payload, ensure_ascii=False)}"},
        ],
        temperature=0.0,
    )
    raw = (resp.choices[0].message.content or "").strip()
    parsed = extract_json_object(raw)
    return {
        "faithfulness": max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0)))),
        "answer_correctness": max(0.0, min(1.0, float(parsed.get("answer_correctness", 0.0)))),
        "reason": str(parsed.get("reason", "")).strip(),
    }


def summarize_records(records: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    answerable = [r for r in records if r["question_type"] != "unanswerable"]
    unanswerable = [r for r in records if r["question_type"] == "unanswerable"]

    def avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    summary: dict[str, Any] = {
        "mode": mode,
        "total_samples": len(records),
        "answerable_samples": len(answerable),
        "unanswerable_samples": len(unanswerable),
    }
    if answerable and "hit_at_k" in answerable[0]:
        summary["hit_rate_at_k"] = avg([r["hit_at_k"] for r in answerable])
        summary["mrr"] = avg([r["rr"] for r in answerable])

    if mode != "retrieval-only" and records:
        summary["faithfulness"] = avg([r["faithfulness"] for r in records])
        summary["answer_correctness_all"] = avg([r["answer_correctness"] for r in records])
        summary["answer_correctness_answerable"] = avg([r["answer_correctness"] for r in answerable])
        if unanswerable:
            summary["refusal_accuracy"] = avg([r["answer_correctness"] for r in unanswerable])
        summary["avg_latency_sec"] = avg([r["latency_sec"] for r in records])

    return summary


def render_markdown_report(summaries: list[dict[str, Any]], top_k: int) -> str:
    lines = [
        "# Doc RAG Workbench 自动化评测报告",
        "",
        f"- 检索参数：`Top-{top_k}`",
        "",
        "| 评测模式 | 样本数 | Hit Rate@K | MRR | Faithfulness (忠实度) | Answer Correctness (准确度) | Refusal Acc (拒答率) | 平均耗时 (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        hit = f"{s['hit_rate_at_k'] * 100:.1f}%" if "hit_rate_at_k" in s else "-"
        mrr = f"{s['mrr']:.4f}" if "mrr" in s else "-"
        faith = f"{s['faithfulness'] * 100:.1f}%" if "faithfulness" in s else "-"
        corr = f"{s['answer_correctness_all'] * 100:.1f}%" if "answer_correctness_all" in s else "-"
        refusal = f"{s['refusal_accuracy'] * 100:.1f}%" if "refusal_accuracy" in s else "-"
        lat = f"{s['avg_latency_sec']:.2f}s" if "avg_latency_sec" in s else "-"
        lines.append(
            f"| `{s['mode']}` | {s['total_samples']} | {hit} | {mrr} | {faith} | {corr} | {refusal} | {lat} |"
        )
    lines.append("")
    return "\n".join(lines)


async def evaluate_mode(
    dataset: list[dict[str, Any]],
    mode: str,
    top_k: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    settings = get_settings()
    judge_client: AsyncOpenAI | None = None
    if mode != "retrieval-only":
        if not settings.llm_api_key or settings.llm_api_key == "your_api_key_here":
            raise RuntimeError("运行生成层评测前请在 backend/.env 配置 LLM_API_KEY。")
        judge_client = AsyncOpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

    records: list[dict[str, Any]] = []
    async with AsyncSessionLocal() as db:
        for idx, sample in enumerate(dataset, start=1):
            t0 = time.perf_counter()
            chunks = await search_similar_chunks(db=db, query=sample["question"], top_k=top_k)
            hit, rr = compute_retrieval_metrics(
                retrieved_chunks=chunks,
                expected_chunk_ids=sample.get("source_chunk_ids", []),
                expected_filename=sample.get("source_filename"),
                expected_page=sample.get("source_page_number"),
            )

            record: dict[str, Any] = {
                "id": sample.get("id", idx),
                "mode": mode,
                "question": sample["question"],
                "question_type": sample.get("question_type", "factual"),
                "ground_truth": sample["ground_truth"],
                "retrieved_contexts": [c.content for c in chunks],
                "hit_at_k": hit,
                "rr": rr,
            }

            if mode == "ask":
                answer, _ = await generate_rag_answer(sample["question"], chunks)
                record["answer"] = answer
                record["latency_sec"] = round(time.perf_counter() - t0, 2)
                scores = await judge_answer(judge_client, settings.llm_model, sample, record["retrieved_contexts"], answer)
                record.update(scores)
            elif mode == "agent":
                agent_res = await run_rag_agent(db=db, question=sample["question"], max_steps=6)
                record["answer"] = agent_res.answer
                record["agent_steps"] = len(agent_res.steps)
                record["latency_sec"] = round(time.perf_counter() - t0, 2)
                agent_contexts = [s.result_preview for s in agent_res.steps] or record["retrieved_contexts"]
                scores = await judge_answer(judge_client, settings.llm_model, sample, agent_contexts, agent_res.answer)
                record.update(scores)
            else:
                record["latency_sec"] = round(time.perf_counter() - t0, 2)

            records.append(record)
            print(
                f"[{mode}] ({idx}/{len(dataset)}) type={record['question_type']} "
                f"Hit@{top_k}={hit:.0f} RR={rr:.2f}"
                + (
                    f" Faith={record['faithfulness']:.2f} Corr={record['answer_correctness']:.2f}"
                    if mode != "retrieval-only"
                    else ""
                )
            )

    summary = summarize_records(records, mode=mode)
    return summary, records


async def run_evaluation(
    dataset_path: Path,
    mode: str,
    top_k: int,
    results_json: Path,
    report_md: Path,
) -> None:
    dataset = load_dataset(dataset_path)
    if not dataset:
        raise RuntimeError(f"评测集为空：{dataset_path}")

    modes = ["ask", "agent"] if mode == "both" else [mode]
    summaries: list[dict[str, Any]] = []
    all_records: dict[str, list[dict[str, Any]]] = {}

    for m in modes:
        summary, records = await evaluate_mode(dataset, mode=m, top_k=top_k)
        summaries.append(summary)
        all_records[m] = records

    results_json.parent.mkdir(parents=True, exist_ok=True)
    results_json.write_text(
        json.dumps({"summaries": summaries, "records": all_records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md = render_markdown_report(summaries, top_k=top_k)
    report_md.write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"详细评测数据已写入: {results_json}")
    print(f"Markdown 评测报告已写入: {report_md}")


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 RAG / Agentic RAG 自动化评测")
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.jsonl"), help="黄金评测集 JSONL 路径")
    parser.add_argument(
        "--mode",
        choices=["retrieval-only", "ask", "agent", "both"],
        default="both",
        help="评测模式：retrieval-only(0成本) / ask(普通RAG) / agent(Agentic RAG) / both(对比)",
    )
    parser.add_argument("--top-k", type=int, default=5, help="向量检索 Top-K")
    parser.add_argument("--output-json", type=Path, default=Path("eval/eval_results.json"), help="输出详细结果 JSON")
    parser.add_argument("--output-md", type=Path, default=Path("eval/eval_report.md"), help="输出 Markdown 汇总报告")
    args = parser.parse_args()

    asyncio.run(
        run_evaluation(
            dataset_path=args.dataset,
            mode=args.mode,
            top_k=args.top_k,
            results_json=args.output_json,
            report_md=args.output_md,
        )
    )


if __name__ == "__main__":
    main()
