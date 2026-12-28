from app.services.retrieval import RetrievedChunk
from eval.build_dataset import extract_json_object, is_valid_question, select_candidate_units
from eval.run_eval import compute_retrieval_metrics, render_markdown_report, summarize_records


def test_is_valid_question_filters_ambiguous_references():
    assert is_valid_question("FastAPI 和 Arq Worker 分别承担什么职责？", "FastAPI 负责接收上传，Arq 负责后台解析。")
    assert not is_valid_question("上述内容提到了什么？", "提到了异步处理。")
    assert not is_valid_question("本文的核心观点是什么？", "自主可控。")
    assert not is_valid_question("短", "太短")


def test_extract_json_object_handles_markdown_fences():
    raw = '```json\n{"question": "什么是 pgvector？", "ground_truth": "PostgreSQL 的向量扩展。"}\n```'
    parsed = extract_json_object(raw)
    assert parsed["question"] == "什么是 pgvector？"
    assert parsed["ground_truth"] == "PostgreSQL 的向量扩展。"


def test_select_candidate_units_covers_three_question_types():
    chunks = [
        {"chunk_id": i, "document_id": (i % 2) + 1, "filename": f"doc{(i % 2) + 1}.pdf", "chunk_index": i, "page_number": 1, "content": "x" * 120}
        for i in range(1, 13)
    ]
    units = select_candidate_units(chunks, max_samples=10, seed=42)
    q_types = {t for t, _ in units}
    assert len(units) == 10
    assert {"factual", "multi_hop", "unanswerable"}.issubset(q_types)


def test_compute_retrieval_metrics_hit_and_mrr():
    chunks = [
        RetrievedChunk(chunk_id=10, document_id=1, filename="a.pdf", chunk_index=0, page_number=1, content="...", score=0.8),
        RetrievedChunk(chunk_id=21, document_id=2, filename="b.pdf", chunk_index=0, page_number=3, content="...", score=0.7),
    ]
    hit, rr = compute_retrieval_metrics(chunks, expected_chunk_ids=[21])
    assert hit == 1.0
    assert rr == 0.5

    miss_hit, miss_rr = compute_retrieval_metrics(chunks, expected_chunk_ids=[999], expected_filename="other.pdf", expected_page=1)
    assert miss_hit == 0.0
    assert miss_rr == 0.0


def test_summarize_and_render_markdown_report():
    records = [
        {"question_type": "factual", "hit_at_k": 1.0, "rr": 1.0, "faithfulness": 1.0, "answer_correctness": 1.0, "latency_sec": 1.2},
        {"question_type": "unanswerable", "hit_at_k": 0.0, "rr": 0.0, "faithfulness": 1.0, "answer_correctness": 1.0, "latency_sec": 0.8},
    ]
    summary = summarize_records(records, mode="ask")
    assert summary["hit_rate_at_k"] == 1.0
    assert summary["refusal_accuracy"] == 1.0
    md = render_markdown_report([summary], top_k=5)
    assert "| `ask` |" in md
    assert "100.0%" in md
