import pytest
from app.services.parser import parse_file_to_chunks
from app.services.parser import split_text_with_overlap

def test_split_text_with_overlap_basic():
    chunks = split_text_with_overlap("ABCDEFGHIJ",page_number=2,chunk_size=4,chunk_overlap=1,start_index=5)
    assert len(chunks) == 3
    assert chunks[0].content == "ABCD"
    assert chunks[1].content == "DEFG"
    assert chunks[2].content == "GHIJ"
    assert chunks[0].chunk_index == 5
    assert chunks[1].chunk_index == 6
    assert chunks[0].page_number == 2
def test_split_text_empty_returns_empty_list():
    assert split_text_with_overlap("  \n\t  ",page_number=1) == []
    assert split_text_with_overlap("", page_number=1) == []
def test_parse_txt_file(tmp_path):
    file = tmp_path/"sample.txt"
    file.write_text("FastAPI 和 pgvector 组成异步文档问答系统。", encoding="utf-8")
    parsed = parse_file_to_chunks(file,chunk_size=10,chunk_overlap=2)
    assert parsed.page_count == 1
    assert len(parsed.chunks) >= 2
    assert "FastAPI" in parsed.chunks[0].content
def test_parse_unsupported_extension_raises_error(tmp_path):
    fake = tmp_path/"pic.png"
    fake.write_text("fake",encoding="utf-8")
    with pytest.raises(ValueError):
        parse_file_to_chunks(fake)