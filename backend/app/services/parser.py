from dataclasses import dataclass
from pathlib import Path
import pymupdf as fitz


@dataclass
class ParsedChunk:
    chunk_index: int
    page_number: int | None
    content: str
    metadata: dict


@dataclass
class ParsedDocument:
    page_count: int
    chunks: list[ParsedChunk]


def split_text_with_overlap(
    text: str,
    page_number: int | None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    start_index: int = 0,
) -> list[ParsedChunk]:
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip()).strip()
    if not cleaned:
        return []

    step = max(1, chunk_size - chunk_overlap)
    chunks: list[ParsedChunk] = []
    idx = start_index
    pos = 0
    length = len(cleaned)

    while pos < length:
        piece = cleaned[pos : pos + chunk_size].strip()
        if piece:
            chunks.append(
                ParsedChunk(
                    chunk_index=idx,
                    page_number=page_number,
                    content=piece,
                    metadata={"char_len": len(piece), "start_offset": pos},
                )
            )
            idx += 1
        if pos + chunk_size >= length:
            break
        pos += step

    return chunks


def parse_file_to_chunks(
    file_path: str | Path,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> ParsedDocument:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        all_chunks: list[ParsedChunk] = []
        with fitz.open(path) as doc:
            page_count = len(doc)
            for page_idx in range(page_count):
                page = doc[page_idx]
                page_text = page.get_text("text") or ""
                page_chunks = split_text_with_overlap(
                    text=page_text,
                    page_number=page_idx + 1,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    start_index=len(all_chunks),
                )
                all_chunks.extend(page_chunks)

        if not all_chunks:
            raise ValueError("PDF contains no extractable text (may be a scanned image PDF).")

        return ParsedDocument(page_count=page_count, chunks=all_chunks)

    if suffix in {".txt", ".md"}:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
        chunks = split_text_with_overlap(
            text=raw_text,
            page_number=1,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            start_index=0,
        )
        if not chunks:
            raise ValueError("Text file is empty.")
        return ParsedDocument(page_count=1, chunks=chunks)

    raise ValueError(f"Unsupported file type: {suffix}")
