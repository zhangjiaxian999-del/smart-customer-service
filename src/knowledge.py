"""知识库加载与分块。

按 Markdown 标题切分文档，过长的章节再按段落二次切分，
保证每个知识片段语义完整且长度可控。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import KNOWLEDGE_DIR

MAX_CHARS = 520


@dataclass
class Document:
    doc_id: str
    title: str
    source: str
    text: str
    sections: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    source: str
    chunk_index: int
    text: str


def load_documents(kb_dir: Path = KNOWLEDGE_DIR) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        title = path.stem
        sections: list[tuple[str, str]] = []
        current_heading = "概述"
        buffer: list[str] = []

        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip()
                continue
            if stripped.startswith("## "):
                if buffer:
                    sections.append((current_heading, "\n".join(buffer).strip()))
                current_heading = stripped[3:].strip()
                buffer = []
                continue
            if stripped:
                buffer.append(stripped)
        if buffer:
            sections.append((current_heading, "\n".join(buffer).strip()))

        docs.append(
            Document(
                doc_id=path.stem,
                title=title,
                source=f"data/knowledge/{path.name}",
                text=raw,
                sections=[(h, t) for h, t in sections if t],
            )
        )
    return docs


def _split_long_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """把超长章节按句子边界切成若干段。"""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    sentences = re.split(r"(?<=[。！？；])", text)
    buf = ""
    for sent in sentences:
        if not sent.strip():
            continue
        if len(buf) + len(sent) > max_chars and buf:
            pieces.append(buf.strip())
            buf = sent
        else:
            buf += sent
    if buf.strip():
        pieces.append(buf.strip())
    return pieces


def split_documents(docs: list[Document]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        index = 0
        for heading, text in doc.sections:
            for piece in _split_long_text(text):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#{index:02d}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        section=heading,
                        source=doc.source,
                        chunk_index=index,
                        text=piece,
                    )
                )
                index += 1
    return chunks
